"""Calibration pipeline tests: superposition metrics, imatrix kurtosis parser, and precision solver."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from neuroscorpion.calib.imatrix_stats import (
    detect_outlier_tensor_locks,
    fuse_imatrix_into_sensitivities,
    parse_imatrix_statistics,
)
from neuroscorpion.calib.precision_solver import solve_mixed_precision
from neuroscorpion.calib.profiler import ContrastiveProfiler
from neuroscorpion.core.superposition_metrics import superposition_integrity_score

REPO_ROOT = Path(__file__).resolve().parents[1]
BUDGET_TOML = REPO_ROOT / "configs" / "vram_16gb_100b.toml"


def test_superposition_metrics_identity_vs_drift() -> None:
    ref = np.linspace(0.2, 0.9, 36)
    exact = superposition_integrity_score(ref, ref)
    assert exact["cosine_drift"] == 0.0
    assert exact["integrity_score"] == 100.0

    noisy = ref + np.sin(np.arange(36)) * 0.15
    degraded = superposition_integrity_score(ref, noisy)
    assert degraded["cosine_drift"] > 0.0
    assert degraded["integrity_score"] < 100.0


def test_imatrix_stats_parser_and_outlier_locks() -> None:
    sample_output = """
    Tensor                      Mean     StdDev    Skew     Kurt    H-Norm   Energy
    blk.0.attn_q.weight        0.0012    0.4500    0.12     4.20     0.81    12.50
    blk.1.ffn_gate.weight      0.0041    1.2100    2.30    42.80     0.64   185.00
    blk.2.ffn_down.weight     -0.0005    0.8800    1.10    28.50     0.72    94.30
    """
    parsed = parse_imatrix_statistics(sample_output)
    assert len(parsed) == 3
    locks = detect_outlier_tensor_locks(parsed, kurtosis_threshold=20.0, lock_quant="Q6_K")
    assert set(locks.keys()) == {"blk.1.ffn_gate.weight", "blk.2.ffn_down.weight"}

    prior = ContrastiveProfiler(total_layers=4).profile_prior()
    fused = fuse_imatrix_into_sensitivities(prior, parsed, total_layers=4)
    assert len(fused) == 4


def test_precision_solver_dense_and_raw_ggml_types() -> None:
    sens = ContrastiveProfiler(total_layers=36).profile_prior()
    recipe = solve_mixed_precision(
        sensitivities=sens,
        budget_config_path=BUDGET_TOML,
        target_vram_gb_override=2.2,
        target_ram_gb_override=0.0,
        total_params_b_override=3.0,
        moe_expert_fraction_override=0.0,
        n_trials_override=30,
    )
    assert recipe.estimated_vram_gb <= 2.25
    assert recipe.estimated_ram_gb == 0.0
    # Verify --tensor-type emits raw ggml_type names (never Q4_K_M / Q3_K_M / Q5_K_M)
    joined = " ".join(recipe.tensor_type_args)
    assert "=Q4_K_M" not in joined
    assert "=Q3_K_M" not in joined
    assert "=Q5_K_M" not in joined


def test_precision_solver_hybrid_moe_offload() -> None:
    sens = ContrastiveProfiler(total_layers=80).profile_prior()
    recipe = solve_mixed_precision(
        sensitivities=sens,
        budget_config_path=BUDGET_TOML,
        n_trials_override=120,
    )
    assert "-ot" in recipe.server_offload_args
    assert recipe.estimated_ram_gb > 0.0
    assert recipe.estimated_vram_gb < recipe.estimated_model_gb
