"""Tests for hybrid VRAM+RAM MoE llama-server command generation."""

from __future__ import annotations

from pathlib import Path

from neuroscorpion.proxy.launcher import LlamaServerConfig, build_llama_server_cmd


def test_cpu_moe_with_gpu_cache_and_kv_quant() -> None:
    cmd = build_llama_server_cmd(
        LlamaServerConfig(
            binary=Path("/bin/llama-server"),
            model=Path("models/qwen3-30b-a3b.gguf"),
            ctx_size=8192,
            cpu_moe=True,
            moe_cache_mib=1024,
            kv_quant="q8_0",
            fit_off=True,
        )
    )
    assert "--cpu-moe" in cmd
    assert "--moe-cache-mib" in cmd and "1024" in cmd
    assert "-ctk" in cmd and "-ctv" in cmd and "q8_0" in cmd
    assert "-fit" in cmd and "off" in cmd


def test_partial_n_cpu_moe_and_override_tensor() -> None:
    cmd = build_llama_server_cmd(
        LlamaServerConfig(
            binary=Path("/bin/llama-server"),
            model=Path("models/qwen3-30b-a3b.gguf"),
            n_cpu_moe=40,
            override_tensor="blk\\.0\\.=CUDA0",
        )
    )
    assert "--cpu-moe" not in cmd
    assert "--n-cpu-moe" in cmd and "40" in cmd
    assert "-ot" in cmd and "blk\\.0\\.=CUDA0" in cmd


def test_moe_cache_cpu_share_flag_emitted() -> None:
    cmd = build_llama_server_cmd(
        LlamaServerConfig(
            binary=Path("/bin/llama-server"),
            model=Path("models/qwen3-30b-a3b.gguf"),
            cpu_moe=True,
            moe_cache_mib=1024,
            moe_cache_cpu_share=0.5,
            verbose_cache_stats=True,
        )
    )
    assert "--moe-cache-cpu-share" in cmd
    assert "0.50" in cmd
    assert "-lv" in cmd and "4" in cmd
