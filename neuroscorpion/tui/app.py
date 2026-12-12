"""Live Textual TUI sidebar for NeuroScorpion neural telemetry."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import websockets
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Footer, Header, RichLog, Static


def _energy_bar(value: float, width: int = 18) -> str:
    clamped = max(0.0, min(1.0, value))
    filled = int(round(clamped * width))
    return "█" * filled + "░" * (width - filled)


class NeuroScorpionTUI(App[None]):
    """Narrow-friendly live telemetry monitor for R1-R4 neural regions."""

    TITLE = "NeuroScorpion // 4D Neural Telemetry"
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("c", "clear_log", "Clear Stream"),
    ]

    CSS = """
    Screen {
        background: #0b0f17;
        color: #e2e8f0;
    }
    #status_bar {
        height: auto;
        padding: 0 1;
        border: solid #1e293b;
        background: #111827;
    }
    #regions_panel {
        height: auto;
        padding: 0 1;
        border: solid #1e293b;
        background: #0f172a;
    }
    #token_stream {
        height: 1fr;
        border: solid #1e293b;
        background: #090d14;
        padding: 0 1;
    }
    """

    def __init__(self, ws_url: str = "ws://127.0.0.1:8081/ws/telemetry") -> None:
        super().__init__()
        self.ws_url = ws_url
        self._connected = False
        self._last_frame: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical():
            yield Static(id="status_bar")
            yield Static(id="regions_panel")
            yield RichLog(id="token_stream", highlight=False, markup=True, wrap=True)
        yield Footer()

    def on_mount(self) -> None:
        self._render_status("CONNECTING", self.ws_url)
        self._render_regions({})
        self.run_worker(self._ws_loop(), exclusive=True)

    def action_clear_log(self) -> None:
        self.query_one("#token_stream", RichLog).clear()

    def _render_status(self, state: str, detail: str = "") -> None:
        widget = self.query_one("#status_bar", Static)
        f = self._last_frame or {}
        color = "green" if state == "LIVE" else ("yellow" if state == "CONNECTING" else "red")
        vram_u = f.get("vram_used_mb", 0.0)
        vram_t = f.get("vram_total_mb", 0.0)
        ram_u = f.get("ram_used_mb", 0.0)
        tps = f.get("tokens_per_sec", 0.0)
        ent = f.get("entropy", 0.0)
        prob = f.get("top_prob", 1.0)
        src = f.get("source", "idle")
        step = f.get("step", 0)

        txt = Text()
        txt.append(f"[{state}] ", style=f"bold {color}")
        txt.append(f"Step:{step}  ", style="bold cyan")
        txt.append(f"Tap:{src}  ", style="magenta")
        txt.append(f"TPS:{tps:.1f}  ", style="green")
        txt.append(f"H:{ent:.2f}b  ", style="yellow")
        txt.append(f"P1:{prob:.2f}\n", style="white")
        txt.append(f"VRAM: {vram_u:.0f}/{vram_t:.0f} MiB  |  RAM: {ram_u:.0f} MiB", style="dim")
        if detail:
            txt.append(f"  |  {detail}", style="dim cyan")
        widget.update(txt)

    def _render_regions(self, regions: dict[str, Any]) -> None:
        widget = self.query_one("#regions_panel", Static)
        table = Table(expand=True, box=None, padding=(0, 1))
        table.add_column("Region", style="bold cyan", no_wrap=True)
        table.add_column("Energy", no_wrap=True)
        table.add_column("Quant Target", style="dim")
        table.add_column("Experts", style="yellow")

        if not regions:
            table.add_row("Waiting for telemetry...", _energy_bar(0.0), "-", "-")
        else:
            for rid, info in regions.items():
                energy = float(info.get("energy", 0.0))
                bar = _energy_bar(energy)
                bar_style = "green" if energy < 0.55 else ("yellow" if energy < 0.80 else "bold red")
                experts = info.get("active_experts") or []
                exp_str = ",".join(str(e) for e in experts[:6]) if experts else "-"
                table.add_row(
                    rid,
                    f"[{bar_style}]{bar}[/{bar_style}] {energy:.2f}",
                    str(info.get("target_quant", "")),
                    exp_str,
                )
        widget.update(Panel(table, title="Functional Neural Regions (R1-R4)", border_style="#334155"))

    async def _ws_loop(self) -> None:
        stream_log = self.query_one("#token_stream", RichLog)
        while True:
            try:
                async with websockets.connect(self.ws_url) as ws:
                    self._connected = True
                    self._render_status("LIVE", self.ws_url)
                    async for raw in ws:
                        frame = json.loads(raw)
                        self._last_frame = frame
                        self._render_status("LIVE")
                        self._render_regions(frame.get("regions") or {})
                        tok = frame.get("token", "")
                        if tok:
                            ent = frame.get("entropy", 0.0)
                            color = "green" if ent < 1.0 else ("yellow" if ent < 2.2 else "red")
                            safe_tok = tok.replace("[", r"\[")
                            stream_log.write(f"[{color}]{safe_tok}[/{color}]", scroll_end=True)
            except Exception as exc:
                self._connected = False
                self._render_status("RECONNECTING", str(exc)[:48])
                await asyncio.sleep(1.5)


def run_tui(ws_url: str = "ws://127.0.0.1:8081/ws/telemetry") -> None:
    NeuroScorpionTUI(ws_url=ws_url).run()
