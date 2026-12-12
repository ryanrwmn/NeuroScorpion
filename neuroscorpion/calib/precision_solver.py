"""Optuna mixed-precision bit-width allocator + llama-imatrix / llama-quantize recipe builder."""

from __future__ import annotations

import subprocess
import tomllib
from dataclasses import dataclass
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

QUANT_ORDER = list(QUANT_SPECS.keys())


@dataclass
class QuantRecipe:
    target_vram_gb: float
    estimated_model_gb: float
    total_params_b: float
    avg_bpw: float
    distortion_score: float
    locks: dict[str, str]
    layer_quants: dict[int, str]
    tensor_type_args: list[str]


def _allowed_quants(min_q: str, max_q: str) -> list[str]:
    lo = QUANT_ORDER.index(min_q)
    hi = QUANT_ORDER.index(max_q)
    return QUANT_ORDER[lo : hi + 1]


def solve_mixed_precision(
    sensitivities: list[LayerSensitivity],
    budget_config_path: Path,
    target_vram_gb_override: float | None = None,
    total_params_b_override: float | None = None,
    n_trials_override: int | None = None,
) -> QuantRecipe:
    """Allocate per-layer bit-widths maximizing superposition fidelity under strict GB budget."""
    with budget_config_path.open("rb") as f:
        cfg = tomllib.load(f)

    budget_cfg = cfg["budget"]
    target_vram_gb = target_vram_gb_override or float(budget_cfg["target_vram_gb"])
    total_params_b = total_params_b_override or float(budget_cfg["total_params_b"])
    n_trials = n_trials_override or int(budget_cfg.get("optuna_trials", 80))
    locks: dict[str, str] = dict(cfg.get("locks", {}))
    region_bounds: dict[str, Any] = cfg.get("region_bounds", {})

    n_layers = max(len(sensitivities), 1)
    # Reserve ~6% of parameters for embeddings + output head
    params_per_layer_b = (total_params_b * 0.94) / n_layers
    embed_overhead_gb = (total_params_b * 0.06) * (QUANT_SPECS[locks.get("token_embd", "Q6_K")][0] / 8.0)

    # Group layers into 8 contiguous blocks so Optuna converges cleanly even for 80+ layer models
    n_groups = min(8, n_layers)
    groups: list[list[LayerSensitivity]] = [[] for _ in range(n_groups)]
    for idx, item in enumerate(sensitivities):
        g = min(n_groups - 1, (idx * n_groups) // n_layers)
        groups[g].append(item)

    def objective(trial: optuna.Trial) -> float:
        total_gb = embed_overhead_gb
        total_distortion = 0.0

        for g_idx, g_items in enumerate(groups):
            if not g_items:
                continue
            dom_region = g_items[len(g_items) // 2].region_id
            rb = region_bounds.get(dom_region, {})
            choices = _allowed_quants(rb.get("min_quant", "IQ2_XXS"), rb.get("max_quant", "Q8_0"))
            reg_weight = float(rb.get("sensitivity_weight", 1.0))

            q_name = trial.suggest_categorical(f"group_{g_idx}", choices)
            bpw, dist = QUANT_SPECS[q_name]
            for item in g_items:
                total_gb += params_per_layer_b * (bpw / 8.0)
                total_distortion += (0.25 + item.sensitivity) * reg_weight * dist

        if total_gb > target_vram_gb:
            # Steep quadratic penalty for exceeding VRAM budget
            over = total_gb - target_vram_gb
            return total_distortion + 50.0 * (1.0 + over * over)
        return total_distortion

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params

    layer_quants: dict[int, str] = {}
    total_gb = embed_overhead_gb
    total_bpw_sum = 0.0

    for g_idx, g_items in enumerate(groups):
        if not g_items:
            continue
        q_name = str(best[f"group_{g_idx}"])
        bpw, _ = QUANT_SPECS[q_name]
        for item in g_items:
            layer_quants[item.layer_idx] = q_name
            total_gb += params_per_layer_b * (bpw / 8.0)
            total_bpw_sum += bpw

    # Emit llama-quantize --tensor-type arguments
    tt_args: list[str] = []
    if "token_embd" in locks:
        tt_args.extend(["--tensor-type", f"token_embd\\.weight={locks['token_embd']}"])
    if "output" in locks:
        tt_args.extend(["--tensor-type", f"output\\.weight={locks['output']}"])
    if "ffn_gate_inp" in locks:
        tt_args.extend(["--tensor-type", f"ffn_gate_inp\\.weight={locks['ffn_gate_inp']}"])

    for layer_idx, q_name in sorted(layer_quants.items()):
        tt_args.extend(["--tensor-type", f"blk\\.{layer_idx}\\.={q_name}"])

    return QuantRecipe(
        target_vram_gb=round(target_vram_gb, 2),
        estimated_model_gb=round(total_gb, 2),
        total_params_b=round(total_params_b, 2),
        avg_bpw=round(total_bpw_sum / n_layers, 2),
        distortion_score=round(float(study.best_value), 4),
        locks=locks,
        layer_quants=layer_quants,
        tensor_type_args=tt_args,
    )


def save_recipe(recipe: QuantRecipe, output_path: Path, base_quant: str = "Q4_K_M") -> Path:
    """Persist mixed-precision recipe to TOML."""
    payload = {
        "summary": {
            "target_vram_gb": recipe.target_vram_gb,
            "estimated_model_gb": recipe.estimated_model_gb,
            "total_params_b": recipe.total_params_b,
            "avg_bpw": recipe.avg_bpw,
            "distortion_score": recipe.distortion_score,
            "base_quant": base_quant,
        },
        "locks": recipe.locks,
        "layers": {str(k): v for k, v in sorted(recipe.layer_quants.items())},
        "llama_quantize_args": recipe.tensor_type_args,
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
) -> list[str]:
    cmd = [str(llama_quantize_bin)]
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(imatrix_path)])
    cmd.extend(recipe.tensor_type_args)
    cmd.extend([str(input_gguf), str(output_gguf), base_quant])
    return cmd
