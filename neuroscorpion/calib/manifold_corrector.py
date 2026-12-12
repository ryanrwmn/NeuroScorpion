"""Post-quantization activation steering vector builder (manifold corrector)."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def compute_steering_vectors(
    ref_activations: dict[int, np.ndarray],
    quant_activations: dict[int, np.ndarray],
    strength: float = 1.0,
) -> dict[int, np.ndarray]:
    """Compute per-layer mean-shift steering deltas: alpha * (mu_ref - mu_quant)."""
    steering: dict[int, np.ndarray] = {}
    for layer_idx, ref_arr in ref_activations.items():
        if layer_idx not in quant_activations:
            continue
        mu_ref = np.mean(np.asarray(ref_arr, dtype=np.float32), axis=0)
        mu_quant = np.mean(np.asarray(quant_activations[layer_idx], dtype=np.float32), axis=0)
        steering[layer_idx] = (strength * (mu_ref - mu_quant)).astype(np.float32)
    return steering


def save_steering_profile(steering: dict[int, np.ndarray], output_path: Path) -> Path:
    """Save steering vectors as a compressed .npz artifact for live inference injection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **{f"layer_{k}": v for k, v in sorted(steering.items())})
    return output_path


def load_steering_profile(profile_path: Path) -> dict[int, np.ndarray]:
    """Load per-layer steering vectors from a .npz artifact."""
    data = np.load(profile_path)
    return {int(k.split("_", 1)[1]): data[k] for k in data.files}
