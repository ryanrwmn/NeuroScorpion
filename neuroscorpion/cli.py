"""Unified CLI entrypoint for NeuroScorpion."""

from __future__ import annotations

import atexit
import json
import os
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Optional

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from neuroscorpion.proxy.llamacpp_hook import SHM_PATH, SystemMetricsSampler
from neuroscorpion.proxy.launcher import LlamaServerConfig, build_llama_server_cmd
from neuroscorpion.proxy.server import create_proxy_app

app = typer.Typer(
    name="neuroscorpion",
    help="NeuroScorpion: 4D Neural Telemetry & Mixed-Precision Engine",
    no_args_is_help=True,
)
console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
LLAMA_BIN_DIR = REPO_ROOT / "third_party" / "llama.cpp" / "build" / "bin"


def _load_recipe_offload_args(recipe_path: Optional[Path]) -> list[str]:
    if recipe_path is None or not recipe_path.exists():
        return []
    with recipe_path.open("rb") as f:
        data = tomllib.load(f)
    return list(data.get("llama_server_offload_args", []))


@app.command()
def status() -> None:
    """Verify llama.cpp binaries, GPU VRAM, and /dev/shm telemetry tap."""
    table = Table(title="NeuroScorpion Environment Status")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")

    for binary in ("llama-server", "llama-cli", "llama-quantize", "llama-imatrix"):
        path = LLAMA_BIN_DIR / binary
        ok = path.exists()
        table.add_row(binary, "[green]OK[/green]" if ok else "[red]MISSING[/red]", str(path))

    vram_u, vram_t, ram_u = SystemMetricsSampler(interval_sec=0.0).sample()
    table.add_row(
        "GPU VRAM",
        "[green]ONLINE[/green]" if vram_t > 0 else "[yellow]CPU ONLY[/yellow]",
        f"{vram_u:.0f} / {vram_t:.0f} MiB",
    )
    table.add_row("Host RAM", "[green]OK[/green]", f"{ram_u:.0f} MiB used")
    table.add_row(
        "/dev/shm Tap",
        "[green]ATTACHED[/green]" if SHM_PATH.exists() else "[yellow]FALLBACK (logprob)[/yellow]",
        str(SHM_PATH),
    )
    console.print(table)


@app.command()
def proxy(
    host: str = typer.Option("127.0.0.1", help="Proxy bind host"),
    port: int = typer.Option(8081, help="Proxy listen port (point IDEs/harnesses here)"),
    upstream: str = typer.Option("http://127.0.0.1:8080", help="Upstream llama-server URL"),
    model: Optional[Path] = typer.Option(None, "--model", "-m", help="Optional local GGUF to auto-spawn llama-server"),
    recipe: Optional[Path] = typer.Option(None, "--recipe", help="Optional calibration recipe TOML (applies -ot MoE offload flags)"),
    ngl: int = typer.Option(99, help="GPU layers to offload when auto-spawning llama-server"),
    ctx_size: int = typer.Option(4096, help="Context size when auto-spawning llama-server"),
    layers: int = typer.Option(36, help="Model layer count for R1-R4 depth mapping"),
) -> None:
    """Run the OpenAI-compatible SSE telemetry proxy (optionally spawning llama-server)."""
    server_proc: subprocess.Popen[bytes] | None = None

    def _cleanup(*_args: object) -> None:
        if server_proc and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()

    if model is not None:
        llama_server = LLAMA_BIN_DIR / "llama-server"
        if not llama_server.exists():
            console.print(f"[red]llama-server not found at {llama_server}[/red]")
            raise typer.Exit(1)
        if not model.exists():
            console.print(f"[red]Model file not found: {model}[/red]")
            raise typer.Exit(1)

        upstream_port = upstream.rsplit(":", 1)[-1].split("/")[0]
        cmd = [
            str(llama_server),
            "-m", str(model),
            "--host", "127.0.0.1",
            "--port", upstream_port,
            "-ngl", str(ngl),
            "-c", str(ctx_size),
            "--flash-attn", "on",
            *_load_recipe_offload_args(recipe),
        ]
        console.print(f"[cyan]Spawning llama-server:[/cyan] {' '.join(cmd)}")
        env = os.environ.copy()
        env["NEUROSCORPION_SHM_TAP"] = "1"
        env["NEUROSCORPION_LAYERS"] = str(layers)
        server_proc = subprocess.Popen(cmd, env=env)
        atexit.register(_cleanup)
        signal.signal(signal.SIGTERM, lambda s, f: (_cleanup(), sys.exit(0)))

        for _ in range(60):
            try:
                r = httpx.get(f"{upstream.rstrip('/')}/health", timeout=0.5)
                if r.status_code == 200:
                    console.print("[green]Upstream llama-server is ready.[/green]")
                    break
            except Exception:
                pass
            time.sleep(0.5)

    console.print(
        f"[bold green]NeuroScorpion Proxy listening on http://{host}:{port}/v1[/bold green]\n"
        f"  Telemetry WS: ws://{host}:{port}/ws/telemetry\n"
        f"  Upstream:     {upstream}"
    )
    proxy_app = create_proxy_app(upstream_url=upstream, total_layers=layers)
    try:
        uvicorn.run(proxy_app, host=host, port=port, log_level="info")
    finally:
        _cleanup()


@app.command()
def tui(
    ws_url: str = typer.Option("ws://127.0.0.1:8081/ws/telemetry", help="Proxy telemetry WebSocket URL"),
) -> None:
    """Launch the live Textual neural telemetry sidebar."""
    from neuroscorpion.tui.app import run_tui

    run_tui(ws_url=ws_url)


@app.command()
def gui(
    host: str = typer.Option("127.0.0.1", help="4D GUI bind host"),
    port: int = typer.Option(8082, help="4D GUI HTTP port"),
    ws_url: str = typer.Option("ws://127.0.0.1:8081/ws/telemetry", help="Proxy telemetry WebSocket URL"),
) -> None:
    """Launch the 4D WebGL Neural Scope."""
    from neuroscorpion.gui.backend import run_gui

    run_gui(host=host, port=port, ws_url=ws_url)


@app.command()
def launch(
    model: Path = typer.Option(..., "--model", "-m", help="Local GGUF checkpoint to serve"),
    recipe: Optional[Path] = typer.Option(None, "--recipe", help="Optional calibration recipe TOML (applies -ot offload flags)"),
    layers: int = typer.Option(36, help="Model transformer layer count"),
    ctx_size: int = typer.Option(4096, "--ctx-size", "-c", help="Context window size"),
    cpu_moe: bool = typer.Option(False, "--cpu-moe", help="Offload all MoE expert weights to system RAM"),
    n_cpu_moe: Optional[int] = typer.Option(None, "--n-cpu-moe", help="Keep first N layers of MoE experts in system RAM"),
    moe_cache_mib: int = typer.Option(0, "--moe-cache-mib", help="GPU cache size (MiB) for CPU-resident MoE experts"),
    kv_quant: Optional[str] = typer.Option(None, "--kv-quant", help="Quantize KV cache (e.g. q8_0) to save VRAM"),
    fit_off: bool = typer.Option(False, "--fit-off", help="Pass -fit off to llama-server for deterministic tuning"),
    override_tensor: Optional[str] = typer.Option(None, "-ot", "--override-tensor", help="Raw llama-server -ot regex"),
    tune_profile: Optional[Path] = typer.Option(None, "--tune-profile", help="Apply winning split/cache settings from a `neuroscorpion tune --out-json` report"),
    ngl: int = typer.Option(99, help="GPU layers to offload"),
    ctx_size: int = typer.Option(4096, help="Context size"),
    proxy_port: int = typer.Option(8081, help="OpenAI proxy port"),
    gui_port: int = typer.Option(8082, help="4D WebGL Scope HTTP port"),
    no_gui: bool = typer.Option(False, help="Skip launching the 4D WebGL Scope server"),
) -> None:
    """One-command stack launcher: llama-server + SSE proxy + 4D Scope + foreground TUI."""
    if not model.exists():
        console.print(f"[red]Model file not found: {model}[/red]")
        raise typer.Exit(1)

    proxy_log = open("/tmp/neuroscorpion_proxy.log", "wb")
    gui_log = open("/tmp/neuroscorpion_gui.log", "wb")
    procs: list[subprocess.Popen[bytes]] = []

    try:
        proxy_cmd = [
            sys.executable, "-m", "neuroscorpion.cli", "proxy",
            "--model", str(model),
            "--layers", str(layers),
            "--ngl", str(ngl),
            "--ctx-size", str(ctx_size),
            "--port", str(proxy_port),
        ]
        if recipe is not None:
            proxy_cmd.extend(["--recipe", str(recipe)])

        procs.append(subprocess.Popen(proxy_cmd, stdout=proxy_log, stderr=subprocess.STDOUT))

        if not no_gui:
            gui_cmd = [
                sys.executable, "-m", "neuroscorpion.cli", "gui",
                "--port", str(gui_port),
                "--ws-url", f"ws://127.0.0.1:{proxy_port}/ws/telemetry",
            ]
            procs.append(subprocess.Popen(gui_cmd, stdout=gui_log, stderr=subprocess.STDOUT))

        # Wait for proxy /health
        console.print(
            f"[cyan]Starting NeuroScorpion stack...[/cyan]\n"
            f"  OpenAI Endpoint: http://127.0.0.1:{proxy_port}/v1\n"
            f"  4D WebGL Scope:  http://127.0.0.1:{gui_port}\n"
            f"  Logs:            /tmp/neuroscorpion_proxy.log"
        )
        for _ in range(90):
            try:
                r = httpx.get(f"http://127.0.0.1:{proxy_port}/health", timeout=0.5)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)

        from neuroscorpion.tui.app import run_tui

        run_tui(ws_url=f"ws://127.0.0.1:{proxy_port}/ws/telemetry")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        proxy_log.close()
        gui_log.close()


@app.command()
def harness(
    port: int = typer.Option(8081, help="NeuroScorpion proxy port"),
    model_name: str = typer.Option("neuroscorpion-local", help="Model alias exposed to IDE harnesses"),
) -> None:
    """Print drop-in OpenAI-compatible configs for Continue, Cline/Roo, and OpenCode/Hermes."""
    base_url = f"http://127.0.0.1:{port}/v1"

    continue_cfg = {
        "models": [
            {
                "title": "NeuroScorpion Local",
                "provider": "openai",
                "model": model_name,
                "apiBase": base_url,
                "apiKey": "neuroscorpion-local",
            }
        ]
    }
    cline_cfg = {
        "apiProvider": "openai",
        "openAiBaseUrl": base_url,
        "openAiApiKey": "neuroscorpion-local",
        "openAiModelId": model_name,
    }
    env_snippet = (
        f"export OPENAI_API_BASE={base_url}\n"
        f"export OPENAI_BASE_URL={base_url}\n"
        f"export OPENAI_API_KEY=neuroscorpion-local\n"
        f"export OPENAI_MODEL={model_name}"
    )

    console.print(Panel(json.dumps(continue_cfg, indent=2), title="VS Code — Continue (~/.continue/config.json)", border_style="cyan"))
    console.print(Panel(json.dumps(cline_cfg, indent=2), title="VS Code — Cline / Roo Code (OpenAI Compatible)", border_style="green"))
    console.print(Panel(env_snippet, title="Terminal Agents — OpenCode / Hermes / Aider", border_style="yellow"))


@app.command()
def calibrate(
    model: Optional[Path] = typer.Option(None, "--model", "-m", help="Local GGUF checkpoint to profile/quantize"),
    budget: Path = typer.Option(REPO_ROOT / "configs" / "vram_16gb_100b.toml", help="VRAM+RAM budget profile TOML"),
    target_vram_gb: Optional[float] = typer.Option(None, help="Override target GPU VRAM budget in GB"),
    target_ram_gb: Optional[float] = typer.Option(None, help="Override target system RAM offload budget in GB"),
    params_b: Optional[float] = typer.Option(None, help="Override model parameter count in billions (e.g. 3.0, 27.0, 100.0)"),
    moe_fraction: Optional[float] = typer.Option(None, help="Fraction of layer weights in MoE experts (0.0 for dense, ~0.82 for MoE)"),
    layers: int = typer.Option(36, help="Model transformer layer count"),
    server_url: str = typer.Option("http://127.0.0.1:8080", help="Running llama-server URL (with SHM tap)"),
    live_probe: bool = typer.Option(False, help="Run contrastive probes live against llama-server + /dev/shm"),
    imatrix: Optional[Path] = typer.Option(None, help="Existing .imatrix GGUF to read kurtosis/energy stats from"),
    gen_imatrix: bool = typer.Option(False, help="Run llama-imatrix on contrastive probe corpus"),
    use_imatrix_stats: bool = typer.Option(False, help="Parse llama-imatrix --show-statistics to lock high-kurtosis outlier tensors"),
    execute_quantize: bool = typer.Option(False, help="Execute llama-quantize immediately after solving the recipe"),
    base_quant: str = typer.Option("Q4_K_M", help="Fallback base quant for llama-quantize"),
    allow_requantize: bool = typer.Option(False, help="Pass --allow-requantize when input GGUF is already quantized"),
    out_recipe: Path = typer.Option(REPO_ROOT / "models" / "mixed_precision_recipe.toml", help="Output recipe TOML"),
) -> None:
    """Profile layer sensitivity and solve a hybrid VRAM+RAM mixed-precision recipe."""
    from neuroscorpion.calib.precision_solver import (
        build_quantize_command,
        run_imatrix,
        save_recipe,
        solve_mixed_precision,
    )
    from neuroscorpion.calib.profiler import ContrastiveProfiler, export_calibration_corpus

    profiler = ContrastiveProfiler(server_url=server_url, total_layers=layers)
    if live_probe:
        console.print(f"[cyan]Running live contrastive probes against {server_url} (/dev/shm tap)...[/cyan]")
        sensitivities = profiler.profile_live()
    else:
        console.print("[yellow]Using analytical depth-prior sensitivity profile (pass --live-probe with llama-server running for /dev/shm capture).[/yellow]")
        sensitivities = profiler.profile_prior()

    from neuroscorpion.calib.imatrix_stats import (
        detect_outlier_tensor_locks,
        fuse_imatrix_into_sensitivities,
        parse_imatrix_statistics,
        run_imatrix_statistics,
    )
    from neuroscorpion.calib.precision_solver import run_quantize

    imatrix_file: Optional[Path] = imatrix
    if gen_imatrix:
        if model is None or not model.exists():
            console.print("[red]--gen-imatrix requires a valid --model path.[/red]")
            raise typer.Exit(1)
        corpus_path = REPO_ROOT / "models" / "contrastive_corpus.txt"
        export_calibration_corpus(corpus_path)
        imatrix_file = model.with_suffix(".imatrix")
        console.print(f"[cyan]Running llama-imatrix -> {imatrix_file}[/cyan]")
        run_imatrix(LLAMA_BIN_DIR / "llama-imatrix", model, corpus_path, imatrix_file)

    outlier_locks: dict[str, str] = {}
    if use_imatrix_stats and imatrix_file is not None and imatrix_file.exists():
        console.print(f"[cyan]Parsing kurtosis & energy statistics from {imatrix_file}...[/cyan]")
        raw_stats = run_imatrix_statistics(LLAMA_BIN_DIR / "llama-imatrix", imatrix_file, model_path=model)
        parsed = parse_imatrix_statistics(raw_stats)
        outlier_locks = detect_outlier_tensor_locks(parsed)
        sensitivities = fuse_imatrix_into_sensitivities(sensitivities, parsed, total_layers=layers)
        console.print(
            f"[green]Parsed {len(parsed)} tensors; locked {len(outlier_locks)} high-kurtosis outlier tensors at Q6_K.[/green]"
        )

    recipe = solve_mixed_precision(
        sensitivities=sensitivities,
        budget_config_path=budget,
        target_vram_gb_override=target_vram_gb,
        target_ram_gb_override=target_ram_gb,
        total_params_b_override=params_b,
        moe_expert_fraction_override=moe_fraction,
        outlier_tensor_locks=outlier_locks,
    )
    save_recipe(recipe, out_recipe)

    title = (
        f"Hybrid Calibration Recipe | VRAM {recipe.estimated_vram_gb:.2f}/{recipe.target_vram_gb:.2f} GB "
        f"| RAM {recipe.estimated_ram_gb:.2f}/{recipe.target_ram_gb:.2f} GB"
    )
    table = Table(title=title)
    table.add_column("Region", style="cyan")
    table.add_column("Layers")
    table.add_column("Avg Sens.", justify="right")
    table.add_column("Attn / Exp Quants", style="bold green")
    table.add_column("Placement", style="yellow")

    by_region: dict[str, list[tuple[int, float, str, str]]] = {}
    for s in sensitivities:
        by_region.setdefault(s.region_id, []).append(
            (s.layer_idx, s.sensitivity, recipe.layer_quants[s.layer_idx], recipe.layer_placements[s.layer_idx])
        )

    for rid, items in by_region.items():
        idxs = [x[0] for x in items]
        avg_s = sum(x[1] for x in items) / len(items)
        quants = sorted({x[2] for x in items})
        places = sorted({x[3] for x in items})
        table.add_row(rid, f"{min(idxs)}-{max(idxs)}", f"{avg_s:.3f}", ", ".join(quants), ", ".join(places))

    console.print(table)
    console.print(
        f"[green]Saved recipe:[/green] {out_recipe} "
        f"(total [bold]{recipe.estimated_model_gb:.2f} GB[/bold], avg [bold]{recipe.avg_bpw} bpw[/bold], distortion {recipe.distortion_score})"
    )

    if recipe.server_offload_args:
        console.print("\n[bold yellow]llama-server hybrid MoE offload flags (-ngl 99 keeps attention on GPU):[/bold yellow]")
        console.print("llama-server -ngl 99 " + " ".join(recipe.server_offload_args))

    if model is not None:
        out_gguf = model.with_name(f"{model.stem}-neuroscorpion-mixed.gguf")
        if execute_quantize:
            console.print(f"[cyan]Executing llama-quantize -> {out_gguf}[/cyan]")
            run_quantize(
                LLAMA_BIN_DIR / "llama-quantize",
                model,
                out_gguf,
                recipe,
                imatrix_path=imatrix_file,
                base_quant=base_quant,
                allow_requantize=allow_requantize,
            )
            console.print(f"[bold green]Quantized checkpoint written to {out_gguf}[/bold green]")
        else:
            cmd = build_quantize_command(
                LLAMA_BIN_DIR / "llama-quantize",
                model,
                out_gguf,
                recipe,
                imatrix_path=imatrix_file,
                base_quant=base_quant,
                allow_requantize=allow_requantize,
            )
            console.print("\n[bold cyan]Ready-to-run llama-quantize command:[/bold cyan]")
            console.print(" ".join(cmd[:12]) + (" ..." if len(cmd) > 12 else ""))


@app.command()
def benchmark(
    baseline_profile: Path = typer.Option(..., help="Baseline sensitivity JSON/NPZ or save target"),
    layers: int = typer.Option(36, help="Model transformer layer count"),
    server_url: str = typer.Option("http://127.0.0.1:8080", help="Running llama-server URL with /dev/shm tap"),
    record_baseline: bool = typer.Option(False, help="Record current server layer energies as baseline NPZ"),
) -> None:
    """Record baseline or score current quantized model's Superposition Integrity (Cosine Drift, CKA, SNR)."""
    import numpy as np
    from neuroscorpion.calib.profiler import ContrastiveProfiler
    from neuroscorpion.core.superposition_metrics import superposition_integrity_score

    profiler = ContrastiveProfiler(server_url=server_url, total_layers=layers)
    sens = profiler.profile_live()
    vec = np.array([s.mean_energy for s in sens], dtype=np.float64)

    if record_baseline:
        baseline_profile.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(baseline_profile, layer_energies=vec)
        console.print(f"[green]Recorded baseline profile ({layers} layers) -> {baseline_profile}[/green]")
        return

    if not baseline_profile.exists():
        console.print(f"[red]Baseline file not found: {baseline_profile} (run with --record-baseline first)[/red]")
        raise typer.Exit(1)

    ref = np.load(baseline_profile)["layer_energies"]
    metrics = superposition_integrity_score(ref, vec)

    table = Table(title="Superposition Integrity Benchmark (Baseline vs. Current)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_row("Cosine Drift (lower is better)", f"{metrics['cosine_drift']:.6f}")
    table.add_row("Linear CKA (higher is better)", f"{metrics['linear_cka']:.6f}")
    table.add_row("Quantization SNR (dB)", f"{metrics['snr_db']:.2f} dB")
    table.add_row("Superposition Integrity Score", f"{metrics['integrity_score']:.2f} / 100")
    console.print(table)




@app.command()
def steer(
    profile: Optional[Path] = typer.Option(None, "--profile", "-p", help="Path to .npz steering vector profile"),
    alpha: float = typer.Option(1.0, help="Steering strength multiplier"),
    disable: bool = typer.Option(False, help="Disable active directional steering"),
    proxy_url: str = typer.Option("http://127.0.0.1:8081", help="Running NeuroScorpion proxy URL"),
    generate_probe: bool = typer.Option(False, help="Generate a tiny deterministic test .npz profile (layers x dim)"),
    layers: int = typer.Option(36, help="Layer count when using --generate-probe"),
    dim: int = typer.Option(2048, help="Embedding dimension when using --generate-probe (Qwen2.5-3B = 2048)"),
) -> None:
    """Load, arm, or disarm per-layer directional steering vectors via /dev/shm/neuroscorpion_steering."""
    if generate_probe:
        import numpy as np
        from neuroscorpion.calib.manifold_corrector import save_steering_profile

        out = profile or (REPO_ROOT / "models" / "demo_steering.npz")
        rng = np.random.default_rng(42)
        vecs = {i: (rng.standard_normal(dim).astype(np.float32) * 0.02) for i in range(layers)}
        save_steering_profile(vecs, out)
        console.print(f"[green]Generated probe steering profile ({layers}x{dim}) -> {out}[/green]")
        profile = out

    payload: dict[str, object] = {"enabled": not disable, "alpha": alpha}
    if profile is not None:
        payload["profile_path"] = str(profile.resolve())

    resp = httpx.post(f"{proxy_url.rstrip('/')}/control/steering", json=payload, timeout=10.0)
    resp.raise_for_status()
    console.print_json(data=resp.json())




@app.command()
def tune(
    model: Path = typer.Option(..., "--model", "-m", help="Path to MoE GGUF checkpoint"),
    layers: int = typer.Option(48, help="Total transformer layers in the MoE model"),
    max_vram_mb: float = typer.Option(5400.0, help="Target VRAM ceiling in MiB (leaves headroom for KV/display)"),
    ctx_size: int = typer.Option(4096, "--ctx-size", "-c", help="Context window size"),
    moe_cache_mib: int = typer.Option(512, help="GPU cache size (MiB) for CPU-resident MoE experts"),
    sweep_cache_mib: Optional[str] = typer.Option(None, help="Comma-separated GPU MoE cache sizes (MiB) to sweep, e.g. 512,1536"),
    moe_cache_cpu_share: float = typer.Option(0.0, help="Share (0.0-1.0) of MoE cache misses computed on CPU"),
    sweep_shares: Optional[str] = typer.Option(None, help="Comma-separated CPU cache-miss shares to sweep, e.g. 0.0,0.5,0.95"),
    kv_quant: Optional[str] = typer.Option("q8_0", help="KV cache quant type (e.g. q8_0 or none)"),
    step: int = typer.Option(4, help="Step size when sweeping --n-cpu-moe"),
    out_json: Optional[Path] = typer.Option(None, help="Optional path to write sweep results JSON"),
) -> None:
    """Sweep --n-cpu-moe splits to maximize tokens/sec within a VRAM budget."""
    import json
    from neuroscorpion.calib.moe_tuner import sweep_moe_offload

    if not model.exists():
        console.print(f"[red]Model file not found: {model}[/red]")
        raise typer.Exit(1)

    norm_kv = None if (kv_quant is None or kv_quant.lower() in ("none", "off", "")) else kv_quant
    console.print(
        f"[cyan]Sweeping --n-cpu-moe on {model.name} ({layers} layers, VRAM cap {max_vram_mb:.0f} MiB)...[/cyan]"
    )
    best, results = sweep_moe_offload(
        llama_server_bin=LLAMA_BIN_DIR / "llama-server",
        model_path=model,
        total_layers=layers,
        max_vram_mb=max_vram_mb,
        ctx_size=ctx_size,
        moe_cache_mib=moe_cache_mib,
        sweep_cache_mib=sweep_cache_mib,
        moe_cache_cpu_share=moe_cache_cpu_share,
        sweep_shares=sweep_shares,
        kv_quant=norm_kv,
        step=step,
    )

    table = Table(title="MoE Hybrid Offload Sweep (--n-cpu-moe)")
    table.add_column("Split", style="cyan")
    table.add_column("VRAM (MiB)", justify="right")
    table.add_column("Speed", justify="right", style="bold green")
    table.add_column("Status")

    for r in results:
        tags: list[str] = []
        if r.moe_cache_mib > 0 and (sweep_cache_mib or r.moe_cache_mib != moe_cache_mib):
            tags.append(f"cache={r.moe_cache_mib}MiB")
        if r.moe_cache_mib > 0 and (sweep_shares or r.moe_cache_cpu_share > 0):
            tags.append(f"share={r.moe_cache_cpu_share:.2f}")
        tag_str = f" [{' '.join(tags)}]" if tags else ""
        label = ("--cpu-moe (all)" if r.cpu_moe_flag else f"--n-cpu-moe {r.n_cpu_moe}") + tag_str
        vram_str = f"{r.vram_used_mb:.0f}/{r.vram_total_mb:.0f}" if r.vram_total_mb > 0 else "-"
        tps_str = f"{r.tokens_per_sec:.2f} tk/s" if r.tokens_per_sec > 0 else "-"
        status_str = "[green]OK[/green]" if r.ok else f"[yellow]{r.error or 'SKIP'}[/yellow]"
        table.add_row(label, vram_str, tps_str, status_str)

    console.print(table)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(
                {
                    "best": best.to_dict() if best else None,
                    "results": [r.to_dict() for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        console.print(f"[green]Saved sweep report -> {out_json}[/green]")

    if best is None:
        console.print("[red]No candidate fit within the VRAM budget.[/red]")
        raise typer.Exit(1)

    split_flag = "--cpu-moe" if best.cpu_moe_flag else f"--n-cpu-moe {best.n_cpu_moe}"
    kv_flag = f" --kv-quant {norm_kv}" if norm_kv else ""
    console.print(
        f"\n[bold green]Best split:[/bold green] {split_flag} "
        f"({best.tokens_per_sec:.2f} tk/s @ {best.vram_used_mb:.0f} MiB VRAM)"
    )
    console.print(
        f"[cyan]Launch command:[/cyan]\n"
        f"uv run neuroscorpion launch --model {model} --layers {layers} "
        f"--ctx-size {ctx_size} {split_flag} --moe-cache-mib {best.moe_cache_mib}{kv_flag} --fit-off"
    )


if __name__ == "__main__":
    app()
