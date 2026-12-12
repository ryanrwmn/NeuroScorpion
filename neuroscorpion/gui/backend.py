"""FastAPI host for the NeuroScorpion 4D WebGL Neural Scope."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_gui_app(ws_url: str = "ws://127.0.0.1:8081/ws/telemetry") -> FastAPI:
    app = FastAPI(title="NeuroScorpion 4D Scope", version="0.1.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("__WS_URL__", ws_url))

    return app


def run_gui(
    host: str = "127.0.0.1",
    port: int = 8082,
    ws_url: str = "ws://127.0.0.1:8081/ws/telemetry",
) -> None:
    app = create_gui_app(ws_url=ws_url)
    uvicorn.run(app, host=host, port=port, log_level="info")
