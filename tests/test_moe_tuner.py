"""Unit tests for MoE --n-cpu-moe candidate generation."""

from __future__ import annotations

from neuroscorpion.calib.moe_tuner import generate_n_cpu_moe_candidates


def test_candidate_generation_includes_all_cpu_and_zero() -> None:
    cands = generate_n_cpu_moe_candidates(total_layers=48, step=8)
    assert cands[0] is None
    assert 40 in cands
    assert 0 in cands


def test_candidate_generation_handles_zero_layers() -> None:
    assert generate_n_cpu_moe_candidates(total_layers=0) == [None]
