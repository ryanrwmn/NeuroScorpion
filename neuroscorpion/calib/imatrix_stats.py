"""Parse llama-imatrix --show-statistics (Kurtosis, Energy, H-Norm) into sensitivity scores."""

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from neuroscorpion.calib.profiler import LayerSensitivity
from neuroscorpion.core.region_mapper import RegionMapper

TENSOR_LINE_RE = re.compile(r"(blk\.(\d+)\.([a-zA-Z0-9_.\-]+))")
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")


@dataclass
class TensorImatrixStat:
    tensor_name: str
    layer_idx: int
    sub_name: str
    energy: float
    kurtosis: float
    entropy: float
    std_dev: float


def run_imatrix_statistics(
    llama_imatrix_bin: Path,
    imatrix_path: Path,
    model_path: Path | None = None,
) -> str:
    """Invoke llama-imatrix --show-statistics on an existing imatrix GGUF/dat file."""
    cmd = [str(llama_imatrix_bin)]
    if model_path is not None:
        cmd.extend(["-m", str(model_path)])
    cmd.extend(["--in-file", str(imatrix_path), "--show-statistics"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return (proc.stdout or "") + "\n" + (proc.stderr or "")


def parse_imatrix_statistics(raw_output: str) -> list[TensorImatrixStat]:
    """Extract per-tensor energy, kurtosis, entropy, and std_dev from --show-statistics output."""
    stats: list[TensorImatrixStat] = []
    col_map: dict[str, int] = {}

    for line in raw_output.splitlines():
        low = line.lower()
        # Detect table header row to map numeric column positions dynamically
        if ("kurt" in low or "skew" in low) and ("std" in low or "mean" in low or "energy" in low):
            tokens = [t.strip("| ") for t in re.split(r"\s{2,}|\|", low) if t.strip("| ")]
            # Drop the leading tensor-name column when indexing numeric values
            num_cols = [t for t in tokens if "tensor" not in t and "name" not in t and "layer" not in t]
            for idx, col in enumerate(num_cols):
                if "std" in col or "σ" in col:
                    col_map["std"] = idx
                elif "kurt" in col:
                    col_map["kurt"] = idx
                elif "ent" in col or "h norm" in col or "h_norm" in col:
                    col_map["entropy"] = idx
                elif "energy" in col or "a^2" in col or "a²" in col or "e[a" in col:
                    col_map["energy"] = idx
            continue

        m = TENSOR_LINE_RE.search(line)
        if not m:
            continue

        tensor_name = m.group(1)
        layer_idx = int(m.group(2))
        sub_name = m.group(3)
        tail = line[m.end() :]
        nums = [float(x) for x in FLOAT_RE.findall(tail)]
        if len(nums) < 2:
            continue

        def _pick(key: str, fallback_idx: int, default: float = 0.0) -> float:
            idx = col_map.get(key, fallback_idx)
            if 0 <= idx < len(nums):
                val = nums[idx]
                return val if math.isfinite(val) else default
            return default

        # Fallback order matches llama.cpp stats layout: Mean, StdDev, Skew, Kurt, H-Norm, Energy
        std_dev = abs(_pick("std", 1, 0.0))
        kurtosis = max(0.0, _pick("kurt", 3, 0.0))
        entropy = max(0.0, _pick("entropy", 4, 0.5))
        energy = max(0.0, _pick("energy", len(nums) - 1, std_dev * std_dev))

        stats.append(
            TensorImatrixStat(
                tensor_name=tensor_name,
                layer_idx=layer_idx,
                sub_name=sub_name,
                energy=energy,
                kurtosis=kurtosis,
                entropy=entropy,
                std_dev=std_dev,
            )
        )

    return stats


def detect_outlier_tensor_locks(
    stats: list[TensorImatrixStat],
    kurtosis_threshold: float = 20.0,
    max_locks: int = 12,
    lock_quant: str = "Q6_K",
) -> dict[str, str]:
    """Identify heavy-tailed outlier tensors (high kurtosis) that must be locked at higher precision."""
    candidates = [s for s in stats if s.kurtosis >= kurtosis_threshold]
    candidates.sort(key=lambda s: (s.kurtosis, s.energy), reverse=True)
    return {s.tensor_name: lock_quant for s in candidates[:max_locks]}


def fuse_imatrix_into_sensitivities(
    sensitivities: list[LayerSensitivity],
    stats: list[TensorImatrixStat],
    total_layers: int,
) -> list[LayerSensitivity]:
    """Blend per-tensor imatrix kurtosis & log-energy into LayerSensitivity scores."""
    if not stats:
        return sensitivities

    by_layer: dict[int, list[TensorImatrixStat]] = {}
    for s in stats:
        by_layer.setdefault(s.layer_idx, []).append(s)

    mapper = RegionMapper()
    layer_raw: dict[int, float] = {}
    for idx in range(total_layers):
        t_list = by_layer.get(idx, [])
        if not t_list:
            layer_raw[idx] = 0.0
            continue
        max_kurt = max(t.kurtosis for t in t_list)
        mean_energy = sum(t.energy for t in t_list) / len(t_list)
        # Log-scale kurtosis and energy so single extreme outliers don't crush dynamic range
        layer_raw[idx] = 0.60 * math.log1p(max_kurt) + 0.40 * math.log1p(mean_energy)

    max_raw = max(layer_raw.values()) if layer_raw and max(layer_raw.values()) > 0 else 1.0

    fused: list[LayerSensitivity] = []
    sens_by_layer = {s.layer_idx: s for s in sensitivities}
    for idx in range(total_layers):
        base = sens_by_layer.get(idx)
        imatrix_norm = layer_raw.get(idx, 0.0) / max_raw
        if base is not None:
            combined = round(0.45 * base.sensitivity + 0.55 * imatrix_norm, 4)
            fused.append(
                LayerSensitivity(
                    layer_idx=idx,
                    region_id=base.region_id,
                    mean_energy=base.mean_energy,
                    contrast_delta=base.contrast_delta,
                    peak_abs=base.peak_abs,
                    sensitivity=combined,
                    active_experts=base.active_experts,
                )
            )
        else:
            spec = mapper.region_for_layer(idx, total_layers)
            fused.append(
                LayerSensitivity(
                    layer_idx=idx,
                    region_id=spec.id,
                    mean_energy=round(imatrix_norm, 4),
                    contrast_delta=0.0,
                    peak_abs=0.0,
                    sensitivity=round(imatrix_norm, 4),
                )
            )
    return fused
