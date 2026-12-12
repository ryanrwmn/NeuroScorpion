"""Automated --n-cpu-moe VRAM & throughput sweep tuner for hybrid VRAM+RAM MoE inference."""

from __future__ import annotations

import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from neuroscorpion.proxy.llamacpp_hook import SystemMetricsSampler
from neuroscorpion.proxy.launcher import LlamaServerConfig, build_llama_server_cmd


@dataclass
class TuneCandidateResult:
    n_cpu_moe: int | None  # None represents full --cpu-moe
    cpu_moe_flag: bool
    vram_used_mb: float
    vram_total_mb: float
    tokens_per_sec: float
    ok: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_n_cpu_moe_candidates(total_layers: int, step: int = 4) -> list[int | None]:
    """Generate candidate --n-cpu-moe values from high offload (safe) down to lower offload, plus full --cpu-moe."""
    if total_layers <= 0:
        return [None]
    step = max(1, step)
    vals: list[int | None] = [None]  # start with full --cpu-moe fallback
    start = max(1, total_layers - step)
    for n in range(start, -1, -step):
        vals.append(n)
    if 0 not in vals:
        vals.append(0)
    return vals


def _wait_for_server(url: str, timeout_sec: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(f"{url}/health")
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.5)
    return False


def _measure_tps(url: str, max_tokens: int = 24) -> float:
    t0 = time.perf_counter()
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{url}/v1/chat/completions",
            json={
                "model": "local",
                "max_tokens": max_tokens,
                "temperature": 0.1,
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain how mixture-of-experts routing reduces active FLOPs in two concise sentences.",
                    }
                ],
            },
        )
        resp.raise_for_status()
        data = resp.json()
    elapsed = max(time.perf_counter() - t0, 1e-3)
    usage = data.get("usage") or {}
    comp_tokens = int(usage.get("completion_tokens") or 0)
    if comp_tokens <= 0:
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        comp_tokens = max(1, len(text.split()))
    return round(comp_tokens / elapsed, 2)


def sweep_moe_offload(
    llama_server_bin: Path,
    model_path: Path,
    total_layers: int,
    max_vram_mb: float = 5400.0,
    ctx_size: int = 4096,
    moe_cache_mib: int = 512,
    kv_quant: str | None = "q8_0",
    step: int = 4,
    port: int = 18080,
) -> tuple[TuneCandidateResult | None, list[TuneCandidateResult]]:
    """Sweep --n-cpu-moe splits and return (best_candidate, all_results)."""
    base_url = f"http://127.0.0.1:{port}"
    sampler = SystemMetricsSampler(interval_sec=0.1)
    candidates = generate_n_cpu_moe_candidates(total_layers=total_layers, step=step)
    results: list[TuneCandidateResult] = []

    for n_cpu in candidates:
        use_all_cpu = n_cpu is None
        cfg = LlamaServerConfig(
            binary=llama_server_bin,
            model=model_path,
            host="127.0.0.1",
            port=port,
            ngl=99,
            ctx_size=ctx_size,
            flash_attn=True,
            cpu_moe=use_all_cpu,
            n_cpu_moe=None if use_all_cpu else n_cpu,
            moe_cache_mib=moe_cache_mib,
            kv_quant=kv_quant,
            fit_off=True,
        )
        cmd = build_llama_server_cmd(cfg)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            ready = _wait_for_server(base_url, timeout_sec=50.0)
            if not ready:
                results.append(
                    TuneCandidateResult(
                        n_cpu_moe=n_cpu,
                        cpu_moe_flag=use_all_cpu,
                        vram_used_mb=0.0,
                        vram_total_mb=0.0,
                        tokens_per_sec=0.0,
                        ok=False,
                        error="server failed readiness check",
                    )
                )
                continue

            vram_u, vram_t, _ = sampler.sample()
            tps = _measure_tps(base_url, max_tokens=24)
            within_budget = (max_vram_mb <= 0.0) or (vram_u <= max_vram_mb)
            results.append(
                TuneCandidateResult(
                    n_cpu_moe=n_cpu,
                    cpu_moe_flag=use_all_cpu,
                    vram_used_mb=round(vram_u, 1),
                    vram_total_mb=round(vram_t, 1),
                    tokens_per_sec=tps,
                    ok=within_budget,
                    error=None if within_budget else f"VRAM {vram_u:.0f} MiB > cap {max_vram_mb:.0f} MiB",
                )
            )
        except Exception as exc:
            results.append(
                TuneCandidateResult(
                    n_cpu_moe=n_cpu,
                    cpu_moe_flag=use_all_cpu,
                    vram_used_mb=0.0,
                    vram_total_mb=0.0,
                    tokens_per_sec=0.0,
                    ok=False,
                    error=str(exc),
                )
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=4.0)
            time.sleep(0.5)

    viable = [r for r in results if r.ok and r.tokens_per_sec > 0]
    best = max(viable, key=lambda r: r.tokens_per_sec) if viable else None
    return best, results
