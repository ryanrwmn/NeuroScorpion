"""Optuna hybrid VRAM+RAM mixed-precision solver + llama-quantize / llama-server recipe builder."""

from __future__ import annotations

import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import optuna
import tomli_w

from neuroscorpion.calib.profiler import LayerSensitivity

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Effective bits-per-weight (bpw) and relative distortion penalty per ggml quant type
QUANT_SPECS: dict[str, tuple[float, float]] = {
    "IQ2_XXS": (2.06, 1.00),
    "Q2_K":    (2.63, 0.72),
    "IQ3_XXS": (3.06, 0.52),
    "Q3_K_M":  (3.89, 0.34),
    "Q4_K_M":  (4.85, 0.18),
    "Q5_K_M":  (5.69, 0.09),
    "Q6_K":    (6.56, 0.035),
    "Q8_0":    (8.50, 0.005),
}

GGML_TENSOR_TYPE_MAP: dict[str, str] = {
    "IQ2_XXS": "iq2_xxs",
    "Q2_K": "q2_k",
    "IQ3_XXS": "iq3_xxs",
    "Q3_K_M": "q3_k",
    "Q4_K_M": "q4_k",
    "Q5_K_M": "q5_k",
    "Q6_K": "q6_k",
    "Q8_0": "q8_0",
}


def _to_ggml_type(q_name: str) -> str:
    return GGML_TENSOR_TYPE_MAP.get(q_name, q_name.lower())


QUANT_ORDER = list(QUANT_SPECS.keys())


@dataclass
class QuantRecipe:
    target_vram_gb: float
    target_ram_gb: float
    estimated_vram_gb: float
    estimated_ram_gb: float
    estimated_model_gb: float
    total_params_b: float
    moe_expert_fraction: float
    avg_bpw: float
    distortion_score: float
    locks: dict[str, str]
    layer_quants: dict[int, str]
    layer_placements: dict[int, str] = field(default_factory=dict)  # "GPU" | "GPU_ATTN+CPU_EXPS"
    tensor_type_args: list[str] = field(default_factory=list)
    server_offload_args: list[str] = field(default_factory=list)


def _allowed_quants(min_q: str, max_q: str) -> list[str]:
    lo = QUANT_ORDER.index(min_q)
    hi = QUANT_ORDER.index(max_q)
    return QUANT_ORDER[lo : hi + 1]


def _compress_layer_regex(layer_indices: list[int]) -> list[str]:
    """Build compact llama-server -ot regexes for CPU-offloaded MoE expert layers."""
    if not layer_indices:
        return []
    ordered = sorted(set(layer_indices))
    joined = "|".join(str(i) for i in ordered)
    return ["-ot", f"blk\\.({joined})\\.ffn_.*_exps\\.=CPU"]


def solve_mixed_precision(
    sensitivities: list[LayerSensitivity],
    budget_config_path: Path,
    target_vram_gb_override: float | None = None,
    target_ram_gb_override: float | None = None,
    total_params_b_override: float | None = None,
    moe_expert_fraction_override: float | None = None,
    n_trials_override: int | None = None,
    outlier_tensor_locks: dict[str, str] | None = None,
) -> QuantRecipe:
    """Jointly optimize per-layer bit-width and GPU/CPU-expert placement under VRAM + RAM budgets."""
    with budget_config_path.open("rb") as f:
        cfg = tomllib.load(f)

    budget_cfg = cfg["budget"]
    target_vram_gb = target_vram_gb_override if target_vram_gb_override is not None else float(budget_cfg["target_vram_gb"])
    target_ram_gb = target_ram_gb_override if target_ram_gb_override is not None else float(budget_cfg.get("target_ram_gb", 0.0))
    total_params_b = total_params_b_override if total_params_b_override is not None else float(budget_cfg["total_params_b"])
    embed_fraction = float(budget_cfg.get("embed_fraction", 0.05))
    moe_frac = (
        moe_expert_fraction_override
        if moe_expert_fraction_override is not None
        else float(budget_cfg.get("moe_expert_fraction", 0.0))
    )
    moe_frac = max(0.0, min(0.95, moe_frac))
    n_trials = n_trials_override or int(budget_cfg.get("optuna_trials", 160))

    locks: dict[str, str] = dict(cfg.get("locks", {}))
    region_bounds: dict[str, Any] = cfg.get("region_bounds", {})

    n_layers = max(len(sensitivities), 1)
    params_per_layer_b = (total_params_b * (1.0 - embed_fraction)) / n_layers
    embed_bpw = QUANT_SPECS[locks.get("token_embd", "Q6_K")][0]
    embed_vram_gb = (total_params_b * embed_fraction) * (embed_bpw / 8.0)

    n_groups = min(8, n_layers)
    groups: list[list[LayerSensitivity]] = [[] for _ in range(n_groups)]
    for idx, item in enumerate(sensitivities):
        g = min(n_groups - 1, (idx * n_groups) // n_layers)
        groups[g].append(item)

    def objective(trial: optuna.Trial) -> float:
        vram_gb = embed_vram_gb
        ram_gb = 0.0
        total_distortion = 0.0
        offload_latency_penalty = 0.0

        for g_idx, g_items in enumerate(groups):
            if not g_items:
                continue
            dom_region = g_items[len(g_items) // 2].region_id
            rb = region_bounds.get(dom_region, {})
            choices = _allowed_quants(rb.get("min_quant", "IQ2_XXS"), rb.get("max_quant", "Q8_0"))
            reg_weight = float(rb.get("sensitivity_weight", 1.0))
            allow_cpu = bool(rb.get("allow_cpu_experts", False)) and moe_frac > 0.0 and target_ram_gb > 0.0

            q_attn = trial.suggest_categorical(f"group_{g_idx}_attn", choices)
            bpw_attn, dist_attn = QUANT_SPECS[q_attn]

            if allow_cpu:
                place = trial.suggest_categorical(f"group_{g_idx}_place", ["GPU", "GPU_ATTN+CPU_EXPS"])
                # Allow experts to use aggressive quant even when attention stays high-precision
                exp_choices = _allowed_quants("IQ2_XXS", rb.get("max_quant", "Q8_0"))
                q_exp = trial.suggest_categorical(f"group_{g_idx}_exp", exp_choices)
                bpw_exp, dist_exp = QUANT_SPECS[q_exp]
            else:
                place = "GPU"
                q_exp = q_attn
                bpw_exp, dist_exp = bpw_attn, dist_attn

            for item in g_items:
                attn_gb = params_per_layer_b * (1.0 - moe_frac) * (bpw_attn / 8.0)
                exp_gb = params_per_layer_b * moe_frac * (bpw_exp / 8.0)
                vram_gb += attn_gb
                if place == "GPU":
                    vram_gb += exp_gb
                else:
                    ram_gb += exp_gb
                    # Small tie-breaker favoring GPU placement when VRAM allows
                    offload_latency_penalty += 0.015 * item.sensitivity

                # Weight attention distortion higher than expert distortion (attention preserves superposition)
                layer_dist = 0.65 * dist_attn + 0.35 * dist_exp
                total_distortion += (0.25 + item.sensitivity) * reg_weight * layer_dist

        penalty = 0.0
        if vram_gb > target_vram_gb:
            over_v = vram_gb - target_vram_gb
            penalty += 100.0 * (1.0 + over_v * over_v)
        if target_ram_gb > 0.0 and ram_gb > target_ram_gb:
            over_r = ram_gb - target_ram_gb
            penalty += 100.0 * (1.0 + over_r * over_r)

        return total_distortion + offload_latency_penalty + penalty

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params

    layer_quants: dict[int, str] = {}
    layer_exp_quants: dict[int, str] = {}
    layer_placements: dict[int, str] = {}
    vram_gb = embed_vram_gb
    ram_gb = 0.0
    weighted_bpw_sum = 0.0
    cpu_exp_layers: list[int] = []

    for g_idx, g_items in enumerate(groups):
        if not g_items:
            continue
        q_attn = str(best[f"group_{g_idx}_attn"])
        place = str(best.get(f"group_{g_idx}_place", "GPU"))
        q_exp = str(best.get(f"group_{g_idx}_exp", q_attn))
        bpw_attn, _ = QUANT_SPECS[q_attn]
        bpw_exp, _ = QUANT_SPECS[q_exp]

        for item in g_items:
            layer_quants[item.layer_idx] = q_attn if q_attn == q_exp else f"{q_attn}/{q_exp}"
            layer_exp_quants[item.layer_idx] = q_exp
            layer_placements[item.layer_idx] = place

            attn_gb = params_per_layer_b * (1.0 - moe_frac) * (bpw_attn / 8.0)
            exp_gb = params_per_layer_b * moe_frac * (bpw_exp / 8.0)
            vram_gb += attn_gb
            if place == "GPU":
                vram_gb += exp_gb
            else:
                ram_gb += exp_gb
                cpu_exp_layers.append(item.layer_idx)

            eff_bpw = (1.0 - moe_frac) * bpw_attn + moe_frac * bpw_exp
            weighted_bpw_sum += eff_bpw

    # Emit llama-quantize --tensor-type arguments
    tt_args: list[str] = []
    if "token_embd" in locks:
        tt_args.extend(["--tensor-type", f"token_embd\\.weight={_to_ggml_type(locks['token_embd'])}"])
    if "output" in locks:
        tt_args.extend(["--tensor-type", f"output\\.weight={_to_ggml_type(locks['output'])}"])
    if "ffn_gate_inp" in locks:
        tt_args.extend(["--tensor-type", f"ffn_gate_inp\\.weight={_to_ggml_type(locks['ffn_gate_inp'])}"])
    if outlier_tensor_locks:
        for t_name, q_type in sorted(outlier_tensor_locks.items()):
            escaped = t_name.replace(".", "\\.")
            tt_args.extend(["--tensor-type", f"{escaped}={_to_ggml_type(q_type)}"])

    for layer_idx in sorted(layer_quants):
        q_label = layer_quants[layer_idx]
        if "/" in q_label:
            q_attn, q_exp = q_label.split("/", 1)
            tt_args.extend(["--tensor-type", f"blk\\.{layer_idx}\\.attn_={_to_ggml_type(q_attn)}"])
            tt_args.extend(["--tensor-type", f"blk\\.{layer_idx}\\.ffn_.*_exps\\.={_to_ggml_type(q_exp)}"])
        else:
            tt_args.extend(["--tensor-type", f"blk\\.{layer_idx}\\.={_to_ggml_type(q_label)}"])

    server_offload_args = _compress_layer_regex(cpu_exp_layers)

    return QuantRecipe(
        target_vram_gb=round(target_vram_gb, 2),
        target_ram_gb=round(target_ram_gb, 2),
        estimated_vram_gb=round(vram_gb, 2),
        estimated_ram_gb=round(ram_gb, 2),
        estimated_model_gb=round(vram_gb + ram_gb, 2),
        total_params_b=round(total_params_b, 2),
        moe_expert_fraction=round(moe_frac, 2),
        avg_bpw=round(weighted_bpw_sum / n_layers, 2),
        distortion_score=round(float(study.best_value), 4),
        locks=locks,
        layer_quants=layer_quants,
        layer_placements=layer_placements,
        tensor_type_args=tt_args,
        server_offload_args=server_offload_args,
    )


def save_recipe(recipe: QuantRecipe, output_path: Path, base_quant: str = "Q4_K_M") -> Path:
    """Persist hybrid VRAM+RAM mixed-precision recipe to TOML."""
    payload = {
        "summary": {
            "target_vram_gb": recipe.target_vram_gb,
            "target_ram_gb": recipe.target_ram_gb,
            "estimated_vram_gb": recipe.estimated_vram_gb,
            "estimated_ram_gb": recipe.estimated_ram_gb,
            "estimated_model_gb": recipe.estimated_model_gb,
            "total_params_b": recipe.total_params_b,
            "moe_expert_fraction": recipe.moe_expert_fraction,
            "avg_bpw": recipe.avg_bpw,
            "distortion_score": recipe.distortion_score,
            "base_quant": base_quant,
        },
        "locks": recipe.locks,
        "layers": {str(k): v for k, v in sorted(recipe.layer_quants.items())},
        "placements": {str(k): v for k, v in sorted(recipe.layer_placements.items())},
        "llama_quantize_args": recipe.tensor_type_args,
        "llama_server_offload_args": recipe.server_offload_args,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(tomli_w.dumps(payload), encoding="utf-8")
    return output_path


def run_imatrix(
    llama_imatrix_bin: Path,
    model_path: Path,
    corpus_path: Path,
    output_imatrix: Path,
    ngl: int = 99,
    chunks: int = 16,
) -> Path:
    """Invoke llama-imatrix on the contrastive probe corpus."""
    output_imatrix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(llama_imatrix_bin),
        "-m", str(model_path),
        "-f", str(corpus_path),
        "-o", str(output_imatrix),
        "-ngl", str(ngl),
        "--chunks", str(chunks),
    ]
    subprocess.run(cmd, check=True)
    return output_imatrix


def build_quantize_command(
    llama_quantize_bin: Path,
    input_gguf: Path,
    output_gguf: Path,
    recipe: QuantRecipe,
    imatrix_path: Path | None = None,
    base_quant: str = "Q4_K_M",
    allow_requantize: bool = False,
) -> list[str]:
    cmd = [str(llama_quantize_bin)]
    if allow_requantize:
        cmd.append("--allow-requantize")
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(imatrix_path)])
    cmd.extend(recipe.tensor_type_args)
    cmd.extend([str(input_gguf), str(output_gguf), base_quant])
    return cmd


def run_quantize(
    llama_quantize_bin: Path,
    input_gguf: Path,
    output_gguf: Path,
    recipe: QuantRecipe,
    imatrix_path: Path | None = None,
    base_quant: str = "Q4_K_M",
    allow_requantize: bool = False,
) -> Path:
    """Execute llama-quantize with the solved mixed-precision recipe and optional imatrix."""
    cmd = build_quantize_command(
        llama_quantize_bin=llama_quantize_bin,
        input_gguf=input_gguf,
        output_gguf=output_gguf,
        recipe=recipe,
        imatrix_path=imatrix_path,
        base_quant=base_quant,
        allow_requantize=allow_requantize,
    )
    subprocess.run(cmd, check=True)
    return output_gguf
