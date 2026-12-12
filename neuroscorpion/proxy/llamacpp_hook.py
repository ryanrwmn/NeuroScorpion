"""Shared-memory ring buffer reader for C++ ggml_backend_sched_eval_callback tap."""

from __future__ import annotations

import mmap
import os
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

SHM_PATH = Path("/dev/shm/neuroscorpion_telemetry")
SHM_MAGIC = 0x4E534350  # "NSCP"
RING_CAPACITY = 256

# Header: magic (I), version (I), write_idx (Q), total_layers (I), reserved (I) = 24 bytes
HEADER_STRUCT = struct.Struct("<IIQII")
# Slot: step (Q), layer_idx (I), l2_energy (f), max_abs (f), n_experts (I),
#       expert_ids (8i), expert_weights (8f) = 88 bytes
SLOT_STRUCT = struct.Struct("<QIffI8i8f")


@dataclass
class ShmLayerSample:
    step: int
    layer_idx: int
    l2_energy: float
    max_abs: float
    expert_ids: list[int]
    expert_weights: list[float]


class ShmTelemetryReader:
    """Non-blocking reader for /dev/shm/neuroscorpion_telemetry."""

    def __init__(self, path: Path = SHM_PATH) -> None:
        self.path = path
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._last_read_idx: int = 0
        self.total_layers: int = 32

    @property
    def active(self) -> bool:
        return self._mm is not None

    def try_attach(self) -> bool:
        if self._mm is not None:
            return True
        if not self.path.exists():
            return False
        expected_size = HEADER_STRUCT.size + RING_CAPACITY * SLOT_STRUCT.size
        if self.path.stat().st_size < expected_size:
            return False
        try:
            fd = os.open(self.path, os.O_RDONLY)
            mm = mmap.mmap(fd, expected_size, access=mmap.ACCESS_READ)
            magic, _ver, write_idx, total_layers, _res = HEADER_STRUCT.unpack_from(mm, 0)
            if magic != SHM_MAGIC:
                mm.close()
                os.close(fd)
                return False
            self._fd = fd
            self._mm = mm
            self._last_read_idx = write_idx
            self.total_layers = max(total_layers, 1)
            return True
        except OSError:
            return False

    def poll_samples(self) -> list[ShmLayerSample]:
        if not self.try_attach() or self._mm is None:
            return []
        magic, _ver, write_idx, total_layers, _res = HEADER_STRUCT.unpack_from(self._mm, 0)
        if magic != SHM_MAGIC:
            return []
        if total_layers > 0:
            self.total_layers = total_layers
        if write_idx <= self._last_read_idx:
            return []

        start = max(self._last_read_idx, write_idx - RING_CAPACITY)
        samples: list[ShmLayerSample] = []
        for idx in range(start, write_idx):
            slot_offset = HEADER_STRUCT.size + (idx % RING_CAPACITY) * SLOT_STRUCT.size
            unpacked = SLOT_STRUCT.unpack_from(self._mm, slot_offset)
            step, layer_idx, l2_energy, max_abs, n_experts = unpacked[:5]
            raw_ids = unpacked[5:13]
            raw_wts = unpacked[13:21]
            k = min(n_experts, 8)
            samples.append(
                ShmLayerSample(
                    step=step,
                    layer_idx=layer_idx,
                    l2_energy=l2_energy,
                    max_abs=max_abs,
                    expert_ids=list(raw_ids[:k]),
                    expert_weights=list(raw_wts[:k]),
                )
            )
        self._last_read_idx = write_idx
        return samples

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


class SystemMetricsSampler:
    """Lightweight 1Hz GPU VRAM + host RAM sampler."""

    def __init__(self, interval_sec: float = 1.0) -> None:
        self._interval = interval_sec
        self._last_ts = 0.0
        self.vram_used_mb = 0.0
        self.vram_total_mb = 0.0
        self.ram_used_mb = 0.0

    def sample(self) -> tuple[float, float, float]:
        now = time.monotonic()
        if now - self._last_ts < self._interval:
            return self.vram_used_mb, self.vram_total_mb, self.ram_used_mb
        self._last_ts = now
        self.ram_used_mb = round(psutil.virtual_memory().used / (1024 * 1024), 1)
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=1.0,
            ).strip()
            if out:
                first_line = out.splitlines()[0]
                used_s, total_s = [x.strip() for x in first_line.split(",")[:2]]
                self.vram_used_mb = float(used_s)
                self.vram_total_mb = float(total_s)
        except Exception:
            pass
        return self.vram_used_mb, self.vram_total_mb, self.ram_used_mb
