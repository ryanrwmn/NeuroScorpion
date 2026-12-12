"""Build llama-server launch commands with hybrid VRAM+RAM MoE offload and cache flags."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class LlamaServerConfig:
    binary: Path
    model: Path
    host: str = "127.0.0.1"
    port: int = 8080
    ngl: int = 99
    ctx_size: int = 4096
    flash_attn: bool = True
    cpu_moe: bool = False
    n_cpu_moe: int | None = None
    moe_cache_mib: int = 0
    moe_cache_cpu_share: float = 0.0
    verbose_cache_stats: bool = False
    kv_quant: str | None = None
    fit_off: bool = False
    override_tensor: str | None = None


def build_llama_server_cmd(cfg: LlamaServerConfig) -> list[str]:
    """Construct a llama-server argv list for dense or hybrid VRAM+RAM MoE execution."""
    cmd: list[str] = [
        str(cfg.binary),
        "-m",
        str(cfg.model),
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "-ngl",
        str(cfg.ngl),
        "-c",
        str(cfg.ctx_size),
    ]
    if cfg.flash_attn:
        cmd.extend(["--flash-attn", "on"])
    if cfg.fit_off:
        cmd.extend(["-fit", "off"])
    if cfg.cpu_moe:
        cmd.append("--cpu-moe")
    elif cfg.n_cpu_moe is not None and cfg.n_cpu_moe > 0:
        cmd.extend(["--n-cpu-moe", str(cfg.n_cpu_moe)])
    if cfg.moe_cache_mib > 0:
        cmd.extend(["--moe-cache-mib", str(cfg.moe_cache_mib)])
        share = max(0.0, min(1.0, float(cfg.moe_cache_cpu_share)))
        if share > 0.0:
            cmd.extend(["--moe-cache-cpu-share", f"{share:.2f}"])
        if cfg.verbose_cache_stats:
            cmd.extend(["-lv", "4"])
    if cfg.kv_quant:
        cmd.extend(["-ctk", cfg.kv_quant, "-ctv", cfg.kv_quant])
    if cfg.override_tensor:
        cmd.extend(["-ot", cfg.override_tensor])
    return cmd
