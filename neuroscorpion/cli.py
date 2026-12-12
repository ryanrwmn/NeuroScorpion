"""Unified CLI entrypoint for NeuroScorpion."""

from __future__ import annotations

import atexit
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from neuroscorpion.proxy.llamacpp_hook import SHM_PATH, SystemMetricsSampler
from neuroscorpion.proxy.server import create_proxy_app

app = typer.Typer(
    name="neuroscorpion",
    help="NeuroScorpion: 4D Neural Telemetry & Mixed-Precision Engine",
    no_args_is_help=True,
)
console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
LLAMA_BIN_DIR = REPO_ROOT / "third_party" / "llama.cpp" / "build" / "bin"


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
    table.add_row("GPU VRAM", "[green]ONLINE[/green]" if vram_t > 0 else "[yellow]CPU ONLY[/yellow]", f"{vram_u:.0f} / {vram_t:.0f} MiB")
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
    ngl: int = typer.Option(99, help="GPU layers to offload when auto-spawning llama-server"),
    ctx_size: int = typer.Option(4096, help="Context size when auto-spawning llama-server"),
    layers: int = typer.Option(32, help="Model layer count for R1-R4 depth mapping"),
) -> None:
    """Run the OpenAI-compatible SSE telemetry proxy (optionally spawning llama-server)."""
    server_proc: subprocess.Popen[bytes] | None = None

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
        ]
        console.print(f"[cyan]Spawning llama-server:[/cyan] {' '.join(cmd)}")
        env = os.environ.copy()
        env["NEUROSCORPION_SHM_TAP"] = "1"
        env["NEUROSCORPION_LAYERS"] = str(layers)
        server_proc = subprocess.Popen(cmd, env=env)
        atexit.register(lambda: server_proc.terminate() if server_proc and server_proc.poll() is None else None)

        # Wait up to 30s for llama-server /health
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
    uvicorn.run(proxy_app, host=host, port=port, log_level="info")


@app.command()
def tui(
    ws_url: str = typer.Option("ws://127.0.0.1:8081/ws/telemetry", help="Proxy telemetry WebSocket URL"),
) -> None:
    """Launch the live Textual neural telemetry sidebar."""
    try:
        from neuroscorpion.tui.app import run_tui
    except ImportError as exc:
        console.print(f"[yellow]TUI module not installed yet (Stage 1B): {exc}[/yellow]")
        raise typer.Exit(1)
    run_tui(ws_url=ws_url)


@app.command()
def gui(
    host: str = typer.Option("127.0.0.1", help="4D GUI bind host"),
    port: int = typer.Option(8082, help="4D GUI HTTP port"),
    ws_url: str = typer.Option("ws://127.0.0.1:8081/ws/telemetry", help="Proxy telemetry WebSocket URL"),
) -> None:
    """Launch the 4D WebGL Neural Scope."""
    try:
        from neuroscorpion.gui.backend import run_gui
    except ImportError as exc:
        console.print(f"[yellow]4D GUI module not installed yet (Stage 1B): {exc}[/yellow]")
        raise typer.Exit(1)
    run_gui(host=host, port=port, ws_url=ws_url)


if __name__ == "__main__":
    app()
