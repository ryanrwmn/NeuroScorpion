"""Shared-memory control writer for live Stage 4 neural region interventions."""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CTRL_PATH = Path("/dev/shm/neuroscorpion_control")
CTRL_MAGIC = 0x4E534354  # "NSCT"
CTRL_VERSION = 1
CTRL_STRUCT = struct.Struct("<IIIIQ4f4f4f")  # 72 bytes

REGION_IDS = ("R1_LEXICAL", "R2_COMMON_SENSE", "R3_LOGIC_BANKS", "R4_SYNTHESIS")


@dataclass
class InterventionState:
    enabled: bool = False
    total_layers: int = 36
    seq: int = 0
    region_gain: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    region_clamp: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    region_bias: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "total_layers": self.total_layers,
            "seq": self.seq,
            "regions": {
                rid: {
                    "gain": round(self.region_gain[i], 3),
                    "clamp": round(self.region_clamp[i], 3),
                    "bias": round(self.region_bias[i], 3),
                }
                for i, rid in enumerate(REGION_IDS)
            },
        }


class ShmControlWriter:
    """Manages /dev/shm/neuroscorpion_control for lock-free C++ reads."""

    def __init__(self, total_layers: int = 36, path: Path = CTRL_PATH) -> None:
        self.path = path
        self.state = InterventionState(total_layers=total_layers)
        self._fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(self._fd, CTRL_STRUCT.size)
        self._mm = mmap.mmap(self._fd, CTRL_STRUCT.size, access=mmap.ACCESS_WRITE)
        self._flush()

    def _flush(self) -> None:
        self.state.seq += 1
        CTRL_STRUCT.pack_into(
            self._mm,
            0,
            CTRL_MAGIC,
            CTRL_VERSION,
            1 if self.state.enabled else 0,
            self.state.total_layers,
            self.state.seq,
            *self.state.region_gain,
            *self.state.region_clamp,
            *self.state.region_bias,
        )

    def update(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "enabled" in payload:
            self.state.enabled = bool(payload["enabled"])
        regions = payload.get("regions") or {}
        for i, rid in enumerate(REGION_IDS):
            if rid not in regions:
                continue
            r = regions[rid]
            if "gain" in r:
                self.state.region_gain[i] = max(0.0, min(2.5, float(r["gain"])))
            if "clamp" in r:
                self.state.region_clamp[i] = max(0.0, min(50.0, float(r["clamp"])))
            if "bias" in r:
                self.state.region_bias[i] = max(-5.0, min(5.0, float(r["bias"])))
        self._flush()
        return self.state.to_dict()

    def reset(self) -> dict[str, Any]:
        self.state.enabled = False
        self.state.region_gain = [1.0, 1.0, 1.0, 1.0]
        self.state.region_clamp = [0.0, 0.0, 0.0, 0.0]
        self.state.region_bias = [0.0, 0.0, 0.0, 0.0]
        self._flush()
        return self.state.to_dict()

    def close(self) -> None:
        self.reset()
        self._mm.close()
        os.close(self._fd)
