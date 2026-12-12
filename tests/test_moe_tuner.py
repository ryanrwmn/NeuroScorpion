"""Unit tests for MoE --n-cpu-moe candidate generation."""

from __future__ import annotations

from neuroscorpion.calib.moe_tuner import generate_n_cpu_moe_candidates, parse_share_list


def test_candidate_generation_includes_all_cpu_and_zero() -> None:
    cands = generate_n_cpu_moe_candidates(total_layers=48, step=8)
    assert cands[0] is None
    assert 40 in cands
    assert 0 in cands


def test_candidate_generation_handles_zero_layers() -> None:
    assert generate_n_cpu_moe_candidates(total_layers=0) == [None]


def test_parse_share_list_clamps_and_deduplicates() -> None:
    assert parse_share_list("0.0, 0.5, 1.5, -0.2, 0.5", 0.0) == [0.0, 0.5, 1.0]
    assert parse_share_list(None, 0.25) == [0.25]
