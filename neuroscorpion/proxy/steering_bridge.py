"""Shared-memory writer for per-layer directional steering vectors (/dev/shm/neuroscorpion_steering)."""

from __future__ import annotations

import mmap
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

from neuroscorpion.calib.manifold_corrector import load_steering_profile

STEER_PATH = Path("/dev/shm/neuroscorpion_steering")
STEER_MAGIC = 0x4E535354  # "NSST"
STEER_VERSION = 1
STEER_HEADER = struct.Struct("<IIIIIfQ8I")  # 64 bytes


class ShmSteeringWriter:
    """Manages /dev/shm/neuroscorpion_steering for lock-free C++ vector injection."""

    def __init__(self, path: Path = STEER_PATH) -> None:
        self.path = path
        self.enabled: bool = False
        self.alpha: float = 1.0
        self.n_layers: int = 0
        self.n_embd: int = 0
        self.seq: int = 0
        self.profile_path: str | None = None
        self._fd: int = -1
        self._mm: mmap.mmap | None = None

    def _allocate(self, n_layers: int, n_embd: int) -> None:
        self.close(unlink=False)
        total_bytes = STEER_HEADER.size + (n_layers * n_embd * 4)
        self._fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(self._fd, total_bytes)
        self._mm = mmap.mmap(self._fd, total_bytes, access=mmap.ACCESS_WRITE)
        self.n_layers = n_layers
        self.n_embd = n_embd

    def _write_header(self) -> None:
        if self._mm is None:
            return
        self.seq += 1
        STEER_HEADER.pack_into(
            self._mm,
            0,
            STEER_MAGIC,
            STEER_VERSION,
            1 if self.enabled else 0,
            self.n_layers,
            self.n_embd,
            float(self.alpha),
            self.seq,
            0, 0, 0, 0, 0, 0, 0, 0,
        )

    def load_npz(self, profile_path: Path, alpha: float = 1.0, enable: bool = True) -> dict[str, Any]:
        vectors = load_steering_profile(profile_path)
        if not vectors:
            raise ValueError(f"No layer vectors found in {profile_path}")

        max_layer = max(vectors.keys())
        n_layers = max_layer + 1
        first_vec = next(iter(vectors.values()))
        n_embd = int(np.asarray(first_vec).ravel().shape[0])

        table = np.zeros((n_layers, n_embd), dtype=np.float32)
        for idx, vec in vectors.items():
            arr = np.asarray(vec, dtype=np.float32).ravel()
            if arr.shape[0] != n_embd:
                raise ValueError(f"Layer {idx} dim {arr.shape[0]} != expected {n_embd}")
            table[idx] = arr

        self._allocate(n_layers=n_layers, n_embd=n_embd)
        assert self._mm is not None
        self._mm[STEER_HEADER.size : STEER_HEADER.size + table.nbytes] = table.tobytes()

        self.alpha = max(-5.0, min(5.0, float(alpha)))
        self.enabled = bool(enable)
        self.profile_path = str(profile_path)
        self._write_header()
        return self.status()

    def set_state(self, enabled: bool | None = None, alpha: float | None = None) -> dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
        if alpha is not None:
            self.alpha = max(-5.0, min(5.0, float(alpha)))
        self._write_header()
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "alpha": round(self.alpha, 3),
            "n_layers": self.n_layers,
            "n_embd": self.n_embd,
            "seq": self.seq,
            "profile_path": self.profile_path,
            "shm_path": str(self.path),
        }

    def close(self, unlink: bool = False) -> None:
        if self._mm is not None:
            self.enabled = False
            self._write_header()
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        if unlink and self.path.exists():
            self.path.unlink(missing_ok=True)
