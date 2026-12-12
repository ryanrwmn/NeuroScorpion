"""Unit tests for MoE sweep candidate generation, parsing, and near-tie selection."""

from __future__ import annotations

from neuroscorpion.calib.moe_tuner import (
    TuneCandidateResult,
    generate_n_cpu_moe_candidates,
    parse_cache_mib_list,
    parse_share_list,
    select_best_candidate,
)


def test_candidate_generation_includes_all_cpu_and_zero() -> None:
    cands = generate_n_cpu_moe_candidates(total_layers=48, step=8)
    assert cands[0] is None
    assert 40 in cands
    assert 0 in cands


def test_candidate_generation_handles_zero_layers() -> None:
    assert generate_n_cpu_moe_candidates(total_layers=0) == [None]


def test_parse_share_and_cache_lists() -> None:
    assert parse_share_list("0.0, 0.5, 1.5, -0.2, 0.5", 0.0) == [0.0, 0.5, 1.0]
    assert parse_share_list(None, 0.25) == [0.25]
    assert parse_cache_mib_list("512, 1536, -10, 512", 1024) == [512, 1536, 0]
    assert parse_cache_mib_list(None, 768) == [768]


def test_select_best_prefers_lowest_cpu_share_within_five_percent() -> None:
    cands = [
        TuneCandidateResult(
            n_cpu_moe=40, cpu_moe_flag=False, moe_cache_mib=1024, moe_cache_cpu_share=0.0,
            vram_used_mb=4900.0, vram_total_mb=6144.0, tokens_per_sec=28.8, ok=True,
        ),
        TuneCandidateResult(
            n_cpu_moe=40, cpu_moe_flag=False, moe_cache_mib=1024, moe_cache_cpu_share=0.5,
            vram_used_mb=4920.0, vram_total_mb=6144.0, tokens_per_sec=30.0, ok=True,
        ),
        TuneCandidateResult(
            n_cpu_moe=20, cpu_moe_flag=False, moe_cache_mib=2048, moe_cache_cpu_share=0.0,
            vram_used_mb=6050.0, vram_total_mb=6144.0, tokens_per_sec=42.0, ok=False,
            error="VRAM 6050 MiB > cap 5400 MiB",
        ),
    ]
    # 28.8 is within 5% of 30.0 (floor = 28.5), so share=0.0 wins over share=0.5
    best = select_best_candidate(cands, near_tie_tolerance=0.05)
    assert best is not None
    assert best.moe_cache_cpu_share == 0.0
    assert best.tokens_per_sec == 28.8


def test_load_tune_profile_roundtrip(tmp_path) -> None:
    import json
    from neuroscorpion.calib.moe_tuner import load_tune_profile

    report = tmp_path / "tune_report.json"
    report.write_text(
        json.dumps(
            {
                "best": {
                    "n_cpu_moe": 36,
                    "cpu_moe_flag": False,
                    "moe_cache_mib": 1024,
                    "moe_cache_cpu_share": 0.0,
                    "tokens_per_sec": 34.5,
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_tune_profile(report)
    assert loaded["n_cpu_moe"] == 36
    assert loaded["moe_cache_mib"] == 1024
