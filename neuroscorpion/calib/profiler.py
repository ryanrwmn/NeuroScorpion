"""Multi-domain contrastive activation profiler using live /dev/shm telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from neuroscorpion.core.region_mapper import RegionMapper
from neuroscorpion.proxy.llamacpp_hook import ShmTelemetryReader


CONTRASTIVE_PROBES: dict[str, list[tuple[str, str]]] = {
    "common_sense": [
        (
            "A glass bottle is dropped onto a concrete floor from two meters. What happens to the bottle?",
            "A glass bottle is gently placed onto a thick feather pillow. What happens to the bottle?",
        ),
        (
            "If you put an ice cube inside a hot oven for twenty minutes, what state of matter is it in?",
            "If you put an ice cube inside a deep freezer for twenty minutes, what state of matter is it in?",
        ),
    ],
    "symbolic_logic": [
        (
            "All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? Answer yes or no and explain.",
            "Some bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? Answer yes or no and explain.",
        ),
        (
            "If P implies Q, and Q is false, what must be true about P?",
            "If P implies Q, and P is false, what can be concluded about Q?",
        ),
    ],
    "code": [
        (
            "Write a Python function to reverse a singly linked list in-place in O(n) time and O(1) space.",
            "Find the subtle bug in: `def avg(xs): return sum(xs) / len(xs)` and fix it safely.",
        ),
        (
            "Explain why holding a mutex across an `.await` point in Rust async code can deadlock.",
            "Explain why `Vec::with_capacity(n)` reduces heap reallocations compared to `Vec::new()`.",
        ),
    ],
}


@dataclass
class LayerSensitivity:
    layer_idx: int
    region_id: str
    mean_energy: float
    contrast_delta: float
    peak_abs: float
    sensitivity: float
    active_experts: list[int] = field(default_factory=list)


def export_calibration_corpus(output_path: Path) -> Path:
    """Write contrastive probes as a plain-text corpus for llama-imatrix."""
    lines: list[str] = []
    for domain, pairs in CONTRASTIVE_PROBES.items():
        for pos, neg in pairs:
            lines.append(f"[{domain.upper()} PROBE A]\n{pos}\n")
            lines.append(f"[{domain.upper()} PROBE B]\n{neg}\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


class ContrastiveProfiler:
    """Runs contrastive probes against llama-server and reads /dev/shm layer energies."""

    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8080",
        total_layers: int = 36,
        max_tokens: int = 24,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.total_layers = total_layers
        self.max_tokens = max_tokens
        self.mapper = RegionMapper()
        self.shm = ShmTelemetryReader()

    def _run_prompt(self, client: httpx.Client, prompt: str) -> tuple[dict[int, float], dict[int, float], dict[int, set[int]]]:
        # Drain stale ring entries
        self.shm.poll_samples()
        resp = client.post(
            f"{self.server_url}/v1/chat/completions",
            json={
                "model": "local",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "temperature": 0.0,
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        time.sleep(0.05)
        samples = self.shm.poll_samples()

        energies: dict[int, list[float]] = {}
        peaks: dict[int, float] = {}
        experts: dict[int, set[int]] = {}

        for s in samples:
            energies.setdefault(s.layer_idx, []).append(s.l2_energy)
            peaks[s.layer_idx] = max(peaks.get(s.layer_idx, 0.0), s.max_abs)
            if s.expert_ids:
                experts.setdefault(s.layer_idx, set()).update(s.expert_ids)

        mean_e = {k: float(np.mean(v)) for k, v in energies.items()}
        return mean_e, peaks, experts

    def profile_live(self) -> list[LayerSensitivity]:
        """Run all contrastive probe pairs against a running llama-server with SHM tap."""
        layer_energies: dict[int, list[float]] = {i: [] for i in range(self.total_layers)}
        layer_deltas: dict[int, list[float]] = {i: [] for i in range(self.total_layers)}
        layer_peaks: dict[int, float] = {i: 0.0 for i in range(self.total_layers)}
        layer_experts: dict[int, set[int]] = {i: set() for i in range(self.total_layers)}

        with httpx.Client() as client:
            for pairs in CONTRASTIVE_PROBES.values():
                for prompt_a, prompt_b in pairs:
                    e_a, p_a, exp_a = self._run_prompt(client, prompt_a)
                    e_b, p_b, exp_b = self._run_prompt(client, prompt_b)
                    for i in range(self.total_layers):
                        va = e_a.get(i, 0.0)
                        vb = e_b.get(i, 0.0)
                        layer_energies[i].extend([va, vb])
                        layer_deltas[i].append(abs(va - vb))
                        layer_peaks[i] = max(layer_peaks[i], p_a.get(i, 0.0), p_b.get(i, 0.0))
                        layer_experts[i].update(exp_a.get(i, set()))
                        layer_experts[i].update(exp_b.get(i, set()))

        self.shm.close()
        return self._finalize(layer_energies, layer_deltas, layer_peaks, layer_experts)

    def profile_prior(self) -> list[LayerSensitivity]:
        """Analytical depth-prior profile when running offline without a live server."""
        layer_energies: dict[int, list[float]] = {}
        layer_deltas: dict[int, list[float]] = {}
        layer_peaks: dict[int, float] = {}
        layer_experts: dict[int, set[int]] = {i: set() for i in range(self.total_layers)}

        for i in range(self.total_layers):
            depth = i / max(self.total_layers - 1, 1)
            # U-shaped sensitivity curve: early lexical + common-sense manifold + final synthesis
            base = 0.85 * np.exp(-((depth - 0.08) ** 2) / 0.02)
            mid = 0.90 * np.exp(-((depth - 0.30) ** 2) / 0.03)
            tail = 0.85 * np.exp(-((depth - 0.92) ** 2) / 0.02)
            score = float(min(1.0, 0.25 + base + mid + tail))
            layer_energies[i] = [score]
            layer_deltas[i] = [score * 0.35]
            layer_peaks[i] = score * 6.0

        return self._finalize(layer_energies, layer_deltas, layer_peaks, layer_experts)

    def _finalize(
        self,
        layer_energies: dict[int, list[float]],
        layer_deltas: dict[int, list[float]],
        layer_peaks: dict[int, float],
        layer_experts: dict[int, set[int]],
    ) -> list[LayerSensitivity]:
        results: list[LayerSensitivity] = []
        raw_scores: list[float] = []

        for i in range(self.total_layers):
            mean_e = float(np.mean(layer_energies[i])) if layer_energies[i] else 0.0
            delta = float(np.mean(layer_deltas[i])) if layer_deltas[i] else 0.0
            peak = layer_peaks.get(i, 0.0)
            raw = 0.45 * mean_e + 0.40 * (delta * 3.0) + 0.15 * min(peak / 10.0, 1.0)
            raw_scores.append(raw)

        max_raw = max(raw_scores) if raw_scores and max(raw_scores) > 0 else 1.0
        for i in range(self.total_layers):
            spec = self.mapper.region_for_layer(i, self.total_layers)
            results.append(
                LayerSensitivity(
                    layer_idx=i,
                    region_id=spec.id,
                    mean_energy=round(float(np.mean(layer_energies[i])) if layer_energies[i] else 0.0, 4),
                    contrast_delta=round(float(np.mean(layer_deltas[i])) if layer_deltas[i] else 0.0, 4),
                    peak_abs=round(layer_peaks.get(i, 0.0), 4),
                    sensitivity=round(raw_scores[i] / max_raw, 4),
                    active_experts=sorted(layer_experts[i])[:16],
                )
            )
        return results
