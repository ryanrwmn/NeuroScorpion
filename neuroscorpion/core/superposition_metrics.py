"""Superposition preservation metrics: cosine drift, linear CKA, and quantization SNR."""

from __future__ import annotations

import numpy as np


def cosine_drift(ref: np.ndarray, quant: np.ndarray, eps: float = 1e-8) -> float:
    """Return 1 - cosine_similarity(ref, quant) in [0, 2]; 0.0 means identical direction."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(quant, dtype=np.float64).ravel()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
    sim = float(np.dot(a, b) / denom)
    return max(0.0, 1.0 - max(-1.0, min(1.0, sim)))


def quantization_snr_db(ref: np.ndarray, quant: np.ndarray, eps: float = 1e-12) -> float:
    """Signal-to-quantization-noise ratio in dB (higher is better)."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(quant, dtype=np.float64).ravel()
    signal_power = float(np.mean(a * a)) + eps
    noise_power = float(np.mean((a - b) ** 2)) + eps
    return float(10.0 * np.log10(signal_power / noise_power))


def linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Linear Centered Kernel Alignment between two (N, D) activation matrices in [0, 1]."""
    X = np.asarray(x, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    cross = Xc.T @ Yc
    hsic_xy = float(np.sum(cross * cross))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = float(np.sqrt(hsic_xx * hsic_yy)) + eps
    return max(0.0, min(1.0, hsic_xy / denom))


def superposition_integrity_score(
    ref_energy: np.ndarray,
    quant_energy: np.ndarray,
) -> dict[str, float]:
    """Composite preservation metrics between reference and quantized layer profiles."""
    drift = cosine_drift(ref_energy, quant_energy)
    snr = quantization_snr_db(ref_energy, quant_energy)
    cka = linear_cka(ref_energy, quant_energy)
    # Normalized 0..100 health score
    integrity = max(0.0, min(100.0, 100.0 * (0.5 * (1.0 - min(drift, 1.0)) + 0.5 * cka)))
    return {
        "cosine_drift": round(drift, 6),
        "snr_db": round(snr, 3),
        "linear_cka": round(cka, 6),
        "integrity_score": round(integrity, 2),
    }
