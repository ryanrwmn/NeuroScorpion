"""In-memory ring buffer and async pub-sub telemetry bus for TUI & 4D GUI."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TelemetryFrame:
    step: int
    timestamp: float
    model: str
    token: str
    token_id: int
    entropy: float
    top_prob: float
    tokens_per_sec: float
    source: str  # "shm" | "logprob_synth"
    regions: dict[str, dict[str, Any]] = field(default_factory=dict)
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    ram_used_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TelemetryBus:
    """Lock-free style bounded history + async WebSocket fan-out."""

    def __init__(self, maxlen: int = 2048) -> None:
        self._history: deque[TelemetryFrame] = deque(maxlen=maxlen)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._step: int = 0

    @property
    def step(self) -> int:
        return self._step

    def next_step(self) -> int:
        self._step += 1
        return self._step

    def publish(self, frame: TelemetryFrame) -> None:
        self._history.append(frame)
        payload = frame.to_dict()
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self._subscribers:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(payload)
            except Exception:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    def subscribe(self, queue_size: int = 128) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_size)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def recent(self, limit: int = 64) -> list[dict[str, Any]]:
        items = list(self._history)[-limit:]
        return [f.to_dict() for f in items]

    def latest(self) -> dict[str, Any] | None:
        if not self._history:
            return None
        return self._history[-1].to_dict()

    def heartbeat_frame(
        self,
        model: str,
        regions: dict[str, dict[str, Any]],
        vram_used_mb: float,
        vram_total_mb: float,
        ram_used_mb: float,
    ) -> TelemetryFrame:
        return TelemetryFrame(
            step=self._step,
            timestamp=time.time(),
            model=model,
            token="",
            token_id=-1,
            entropy=0.0,
            top_prob=1.0,
            tokens_per_sec=0.0,
            source="idle",
            regions=regions,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
            ram_used_mb=ram_used_mb,
        )
