"""ABI layout and shared-memory bridge round-trip tests."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from neuroscorpion.calib.manifold_corrector import compute_steering_vectors, save_steering_profile
from neuroscorpion.core.region_mapper import RegionMapper
from neuroscorpion.proxy.control_bridge import CTRL_MAGIC, CTRL_STRUCT, ShmControlWriter
from neuroscorpion.proxy.steering_bridge import STEER_HEADER, STEER_MAGIC, ShmSteeringWriter


def test_shm_abi_sizes() -> None:
    # Must match static_assert sizes in neuroscorpion_control.hpp and neuroscorpion_steering.hpp
    assert CTRL_STRUCT.size == 72
    assert STEER_HEADER.size == 64


def test_control_bridge_roundtrip(tmp_path: Path) -> None:
    shm_file = tmp_path / "ctrl.shm"
    writer = ShmControlWriter(total_layers=36, path=shm_file)
    try:
        state = writer.update(
            {
                "enabled": True,
                "regions": {
                    "R3_LOGIC_BANKS": {"gain": 0.45, "clamp": 2.5, "bias": -0.1},
                },
            }
        )
        assert state["enabled"] is True
        assert state["regions"]["R3_LOGIC_BANKS"]["gain"] == 0.45

        raw = shm_file.read_bytes()
        assert len(raw) == 72
        unpacked = CTRL_STRUCT.unpack(raw)
        assert unpacked[0] == CTRL_MAGIC
        assert unpacked[2] == 1  # enabled
        assert unpacked[3] == 36  # total_layers
        assert abs(unpacked[7] - 0.45) < 1e-5  # region_gain[2]
        assert abs(unpacked[11] - 2.5) < 1e-5  # region_clamp[2]
        assert abs(unpacked[15] - (-0.1)) < 1e-5  # region_bias[2]
    finally:
        writer.close()


def test_steering_bridge_roundtrip(tmp_path: Path) -> None:
    ref = {0: np.ones((4, 16), dtype=np.float32) * 2.0, 1: np.ones((4, 16), dtype=np.float32) * 3.0}
    quant = {0: np.ones((4, 16), dtype=np.float32) * 1.5, 1: np.ones((4, 16), dtype=np.float32) * 2.0}
    vecs = compute_steering_vectors(ref, quant, strength=1.0)
    npz_path = save_steering_profile(vecs, tmp_path / "steer.npz")

    shm_file = tmp_path / "steer.shm"
    writer = ShmSteeringWriter(path=shm_file)
    try:
        st = writer.load_npz(npz_path, alpha=0.75, enable=True)
        assert st["enabled"] is True
        assert st["n_layers"] == 2
        assert st["n_embd"] == 16

        raw = shm_file.read_bytes()
        assert len(raw) == 64 + (2 * 16 * 4)
        hdr = STEER_HEADER.unpack(raw[:64])
        assert hdr[0] == STEER_MAGIC
        assert hdr[2] == 1  # enabled
        assert hdr[3] == 2  # n_layers
        assert hdr[4] == 16  # n_embd
        assert abs(hdr[5] - 0.75) < 1e-5  # alpha

        table = np.frombuffer(raw[64:], dtype=np.float32).reshape(2, 16)
        assert np.allclose(table[0], 0.5)
        assert np.allclose(table[1], 1.0)
    finally:
        writer.close(unlink=True)


def test_region_mapper_coverage() -> None:
    mapper = RegionMapper()
    seen = {mapper.region_for_layer(i, total_layers=36).id for i in range(36)}
    assert seen == {"R1_LEXICAL", "R2_COMMON_SENSE", "R3_LOGIC_BANKS", "R4_SYNTHESIS"}
