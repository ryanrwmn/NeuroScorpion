from __future__ import annotations

def _safe_update_cell(table, row_key, col_key, value) -> None:
    rk = getattr(row_key, "value", row_key)
    ck = getattr(col_key, "value", col_key)
    try:
        table.update_cell(rk, ck, value)
    except Exception:
        pass

"""Live Textual TUI sidebar for NeuroScorpion neural telemetry."""


import asyncio
import json
from typing import Any

import websockets
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import DataTable, Footer, Header, Static

REGION_ORDER = ("R1_LEXICAL", "R2_COMMON_SENSE", "R3_LOGIC_BANKS", "R4_SYNTHESIS")
MAX_STREAM_CHARS = 8000


def _energy_bar(energy: float, width: int = 18) -> str:
    clamped = max(0.0, min(1.0, energy))
    filled = int(round(clamped * width))
    return "█" * filled + "░" * (width - filled)


class NeuroScorpionTUI(App[None]):
    TITLE = "NeuroScorpion // 4D Neural Telemetry"
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("c", "clear_stream", "Clear Stream"),
    ]

    CSS = """
    Screen {
        layout: vertical;
        background: #060911;
    }
    #stats-bar {
        height: 4;
        padding: 0 1;
        border: round #1e293b;
        color: #38bdf8;
    }
    #region-table {
        height: 8;
        border: round #1e293b;
    }
    #token-scroll {
        height: 1fr;
        border: round #1e293b;
        padding: 0 1;
    }
    #token-stream {
        width: 100%;
    }
    """

    def __init__(self, ws_url: str = "ws://127.0.0.1:8081/ws/telemetry") -> None:
        super().__init__()
        self.ws_url = ws_url
        self._stream_text = Text()
        self._last_regions: dict[str, dict[str, Any]] = {}

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("[yellow]Connecting to telemetry proxy...[/yellow]", id="stats-bar")
        yield DataTable(id="region-table")
        with VerticalScroll(id="token-scroll"):
            yield Static("", id="token-stream")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#region-table", DataTable)
        table.border_title = "Functional Neural Regions (R1-R4)"
        table.cursor_type = "none"
        for col_name in ("Region", "Energy", "Score", "Quant Target", "Experts"):
            table.add_column(col_name, key=col_name)
        for rid in REGION_ORDER:
            table.add_row(rid, _energy_bar(0.0), "0.00", "-", "-", key=rid)

        self.run_worker(self._consume_ws(), exclusive=True)

    def action_clear_stream(self) -> None:
        self._stream_text = Text()
        self.query_one("#token-stream", Static).update(self._stream_text)

    async def _consume_ws(self) -> None:
        while True:
            try:
                async with websockets.connect(self.ws_url) as ws:
                    async for raw in ws:
                        frame = json.loads(raw)
                        self._apply_frame(frame)
            except Exception as exc:
                self.query_one("#stats-bar", Static).update(
                    f"[red]DISCONNECTED[/red] ({self.ws_url}) — {exc}"
                )
                await asyncio.sleep(1.5)

    def _apply_frame(self, frame: dict[str, Any]) -> None:
        step = frame.get("step", 0)
        source = frame.get("source", "idle")
        tps = float(frame.get("tokens_per_sec", 0.0))
        entropy = float(frame.get("entropy", 0.0))
        top_prob = float(frame.get("top_prob", 1.0))
        vram_u = float(frame.get("vram_used_mb", 0.0))
        vram_t = float(frame.get("vram_total_mb", 0.0))
        ram_u = float(frame.get("ram_used_mb", 0.0))

        self.query_one("#stats-bar", Static).update(
            f"[bold green][LIVE][/bold green] Step:{step}  Tap:[cyan]{source}[/cyan]  "
            f"TPS:[bold]{tps:.1f}[/bold]  H:{entropy:.2f}b  P1:{top_prob:.2f}\n"
            f"VRAM: {vram_u:.0f}/{vram_t:.0f} MiB  |  RAM: {ram_u:.0f} MiB"
        )

        regions = frame.get("regions") or {}
        if source != "idle" and regions:
            self._last_regions = regions
        active_regions = regions if source != "idle" else (self._last_regions or regions)

        table = self.query_one("#region-table", DataTable)
        for rid in REGION_ORDER:
            info = active_regions.get(rid) or {}
            energy = float(info.get("energy", 0.0))
            quant = str(info.get("target_quant", "-"))
            exps = info.get("active_experts") or []
            exp_str = ",".join(str(e) for e in exps[:6]) if exps else "-"
            _safe_update_cell(table, rid, "Energy", _energy_bar(energy))
            _safe_update_cell(table, rid, "Score", f"{energy:.2f}")
            _safe_update_cell(table, rid, "Quant Target", quant)
            _safe_update_cell(table, rid, "Experts", exp_str)

        tok = frame.get("token") or ""
        if tok:
            style = "green" if entropy < 1.0 else ("yellow" if entropy < 2.2 else "red")
            self._stream_text.append(tok, style=style)
            if len(self._stream_text.plain) > MAX_STREAM_CHARS:
                self._stream_text = self._stream_text[-MAX_STREAM_CHARS:]
            self.query_one("#token-stream", Static).update(self._stream_text)
            self.query_one("#token-scroll", VerticalScroll).scroll_end(animate=False)


def run_tui(ws_url: str = "ws://127.0.0.1:8081/ws/telemetry") -> None:
    NeuroScorpionTUI(ws_url=ws_url).run()
