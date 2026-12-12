"""Automated --n-cpu-moe, --moe-cache-mib & --moe-cache-cpu-share VRAM sweep tuner."""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from neuroscorpion.proxy.launcher import LlamaServerConfig, build_llama_server_cmd
from neuroscorpion.proxy.llamacpp_hook import SystemMetricsSampler

MOE_CACHE_LINE_RE = re.compile(r"llama_moe_cache:\s*(.+)")


@dataclass
class TuneCandidateResult:
    n_cpu_moe: int | None  # None represents full --cpu-moe
    cpu_moe_flag: bool
    moe_cache_mib: int
    moe_cache_cpu_share: float
    vram_used_mb: float
    vram_total_mb: float
    tokens_per_sec: float
    ok: bool
    error: str | None = None
    cache_stats: str | None = None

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


def parse_share_list(raw_shares: str | None, fallback_share: float) -> list[float]:
    """Parse comma-separated CPU cache-miss shares (0.0..1.0) or fall back to a single share."""
    if not raw_shares or not raw_shares.strip():
        return [round(max(0.0, min(1.0, float(fallback_share))), 2)]
    parsed: list[float] = []
    for part in raw_shares.split(","):
        token = part.strip()
        if not token:
            continue
        val = round(max(0.0, min(1.0, float(token))), 2)
        if val not in parsed:
            parsed.append(val)
    return parsed or [round(max(0.0, min(1.0, float(fallback_share))), 2)]


def parse_cache_mib_list(raw_caches: str | None, fallback_mib: int) -> list[int]:
    """Parse comma-separated --moe-cache-mib values or fall back to a single cache size."""
    if not raw_caches or not raw_caches.strip():
        return [max(0, int(fallback_mib))]
    parsed: list[int] = []
    for part in raw_caches.split(","):
        token = part.strip()
        if not token:
            continue
        val = max(0, int(token))
        if val not in parsed:
            parsed.append(val)
    return parsed or [max(0, int(fallback_mib))]


def select_best_candidate(
    results: list[TuneCandidateResult],
    near_tie_tolerance: float = 0.05,
) -> TuneCandidateResult | None:
    """Pick highest TPS within budget; among candidates within 5% of peak TPS, prefer lowest CPU share."""
    viable = [r for r in results if r.ok and r.tokens_per_sec > 0]
    if not viable:
        return None
    peak_tps = max(r.tokens_per_sec for r in viable)
    floor_tps = peak_tps * (1.0 - max(0.0, near_tie_tolerance))
    near_peak = [r for r in viable if r.tokens_per_sec >= floor_tps]
    return min(
        near_peak,
        key=lambda r: (
            r.moe_cache_cpu_share,
            -r.tokens_per_sec,
            r.vram_used_mb,
        ),
    )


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


def _extract_cache_stats(log_path: Path) -> str | None:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = MOE_CACHE_LINE_RE.findall(text)
    return matches[-1].strip() if matches else None


def sweep_moe_offload(
    llama_server_bin: Path,
    model_path: Path,
    total_layers: int,
    max_vram_mb: float = 5400.0,
    ctx_size: int = 4096,
    moe_cache_mib: int = 512,
    sweep_cache_mib: str | None = None,
    moe_cache_cpu_share: float = 0.0,
    sweep_shares: str | None = None,
    kv_quant: str | None = "q8_0",
    step: int = 4,
    port: int = 18080,
) -> tuple[TuneCandidateResult | None, list[TuneCandidateResult]]:
    """Sweep --n-cpu-moe, --moe-cache-mib, and --moe-cache-cpu-share and return (best_candidate, all_results)."""
    base_url = f"http://127.0.0.1:{port}"
    sampler = SystemMetricsSampler(interval_sec=0.1)
    candidates = generate_n_cpu_moe_candidates(total_layers=total_layers, step=step)
    cache_sizes = parse_cache_mib_list(sweep_cache_mib, moe_cache_mib)
    shares = parse_share_list(sweep_shares, moe_cache_cpu_share)
    results: list[TuneCandidateResult] = []
    run_idx = 0

    with tempfile.TemporaryDirectory(prefix="ns_tune_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for cache_mib in cache_sizes:
            for share in shares:
                for n_cpu in candidates:
                    run_idx += 1
                    use_all_cpu = n_cpu is None
                    log_file = tmp_path / f"cand_{run_idx}.log"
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
                        moe_cache_mib=cache_mib,
                        kv_quant=kv_quant,
                        fit_off=True,
                    )
                    cmd = build_llama_server_cmd(cfg)
                    if cache_mib > 0 and share > 0.0:
                        cmd.extend(["--moe-cache-cpu-share", f"{share:.2f}"])
                    if cache_mib > 0:
                        cmd.extend(["-lv", "4"])

                    with log_file.open("wb") as log_fp:
                        proc = subprocess.Popen(
                            cmd,
                            stdout=log_fp,
                            stderr=subprocess.STDOUT,
                        )
                        try:
                            ready = _wait_for_server(base_url, timeout_sec=50.0)
                            if not ready:
                                proc.terminate()
                                try:
                                    proc.wait(timeout=5.0)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                    proc.wait(timeout=3.0)
                                results.append(
                                    TuneCandidateResult(
                                        n_cpu_moe=n_cpu,
                                        cpu_moe_flag=use_all_cpu,
                                        moe_cache_mib=cache_mib,
                                        moe_cache_cpu_share=share,
                                        vram_used_mb=0.0,
                                        vram_total_mb=0.0,
                                        tokens_per_sec=0.0,
                                        ok=False,
                                        error="server failed readiness check",
                                        cache_stats=_extract_cache_stats(log_file),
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
                                    moe_cache_mib=cache_mib,
                                    moe_cache_cpu_share=share,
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
                                    moe_cache_mib=cache_mib,
                                    moe_cache_cpu_share=share,
                                    vram_used_mb=0.0,
                                    vram_total_mb=0.0,
                                    tokens_per_sec=0.0,
                                    ok=False,
                                    error=str(exc),
                                )
                            )
                        finally:
                            if proc.poll() is None:
                                proc.terminate()
                                try:
                                    proc.wait(timeout=8.0)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                    proc.wait(timeout=4.0)
                            time.sleep(0.5)

                    if results and results[-1].cache_stats is None:
                        results[-1].cache_stats = _extract_cache_stats(log_file)

    best = select_best_candidate(results, near_tie_tolerance=0.05)
    return best, results


def load_tune_profile(profile_path: Path) -> dict[str, Any]:
    """Load a JSON sweep report produced by `neuroscorpion tune --out-json` and return its `best` entry."""
    import json

    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    best = payload.get("best") if isinstance(payload, dict) else None
    if not isinstance(best, dict):
        raise ValueError(f"No viable `best` candidate found in {profile_path}")
    return best
