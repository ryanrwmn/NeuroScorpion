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


CALIBRATION_PASSAGES: list[str] = [
    """[COMMON_SENSE // PHYSICAL CAUSALITY]
When a sealed glass jar filled with warm air is placed into an ice bath, the temperature of the trapped air drops, reducing the average kinetic energy of the gas molecules. Because the jar is rigid and its volume remains constant, the internal pressure decreases proportionally to the absolute temperature according to Gay-Lussac's law. This pressure differential causes atmospheric pressure outside the jar to push inward on the metal lid, making it significantly harder to twist open until the jar warms back up or the seal is broken with a utensil. By contrast, a thin plastic bottle placed in the same ice bath partially collapses inward because its flexible walls yield to the external atmospheric force.""",
    """[COMMON_SENSE // EVERYDAY PLANNING]
A commuter leaves home at 7:15 AM for an 8:00 AM meeting located 18 miles away. Normally the highway drive takes 25 minutes, leaving 20 minutes of buffer for parking and walking to the lobby. Today a heavy rainstorm reduces visibility and slows average highway speed from 45 mph to 24 mph. At 24 mph, covering 18 miles requires 45 minutes of driving alone, meaning the commuter will arrive at the parking garage at 8:00 AM and miss the start of the meeting unless they leave earlier, take an alternate transit route, or notify the organizers before departing.""",
    """[SYMBOLIC_LOGIC // DEDUCTIVE REASONING]
Consider a formal system with propositions P, Q, R, and S. Assume the following premises hold simultaneously: (1) P -> Q, (2) Q -> (R and S), (3) not S. By modus tollens applied to premise (3) and the conjunction in premise (2), since S is false, the conjunction (R and S) must also be false. Therefore Q must be false. Applying modus tollens again to premise (1) yields not P. Notice that nothing in these premises determines the truth value of R: R may be either true or false without creating a contradiction, because a conjunction is falsified as soon as at least one conjunct is false.""",
    """[SYMBOLIC_LOGIC // QUANTITATIVE INVARIANTS]
In any finite undirected graph G = (V, E), the sum of the degrees of all vertices equals twice the number of edges: sum_{v in V} deg(v) = 2|E|. An immediate corollary is the handshaking lemma: the number of vertices of odd degree must be even. Suppose a network topology has 11 routers and an engineer proposes connecting every router to exactly 3 other routers for redundancy. The sum of degrees would be 11 * 3 = 33, which is odd and therefore impossible. To achieve 3-regularity, the network must contain an even number of routers, such as 10 or 12.""",
    """[CODE // SYSTEMS & CONCURRENCY (RUST)]
use std::sync::atomic::{AtomicU64, Ordering};

pub struct RingBuffer<T, const N: usize> {
    slots: [std::cell::UnsafeCell<std::mem::MaybeUninit<T>>; N],
    head: AtomicU64,
    tail: AtomicU64,
}

impl<T, const N: usize> RingBuffer<T, N> {
    pub fn try_push(&self, value: T) -> Result<(), T> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= N as u64 {
            return Err(value);
        }
        let idx = (head as usize) % N;
        unsafe { (*self.slots[idx].get()).write(value); }
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}
Why does try_push use Ordering::Release on head.store and Ordering::Acquire on tail.load? Release guarantees that the non-atomic write into slots[idx] happens-before the consumer observes the incremented head index, preventing data races on weakly ordered architectures like ARM64.""",
    """[CODE // NUMERICAL STABILITY (PYTHON)]
import numpy as np

def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp

def kl_divergence_from_logits(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    log_p = log_softmax(p_logits)
    log_q = log_softmax(q_logits)
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))
Subtracting the row maximum before exponentiation prevents float32 overflow when raw transformer logits exceed 88.7, while preserving exact mathematical equivalence because the constant shift cancels inside the ratio.""",
    """[SYNTHESIS // QUANTIZATION & SUPERPOSITION]
Neural networks represent more features than they have orthogonal dimensions by packing sparse concepts into almost-orthogonal directions—a phenomenon called superposition. Aggressive uniform 2-bit quantization introduces isotropic rounding noise that disproportionately collapses low-norm polysemantic directions in mid-depth residual streams and corrupts high-kurtosis outlier channels in attention value projections and FFN down-projections. By profiling per-tensor kurtosis and activation energy with an importance matrix, mixed-precision allocation locks sensitive embeddings, router gates, and outlier channels at 6-bit or 8-bit precision while compressing redundant MoE experts to 2-bit blocks.""",
    """[SYNTHESIS // STRUCTURED SCHEMA OUTPUT]
{
  "pipeline": "neuroscorpion-mixed-precision",
  "regions": [
    {"id": "R1_LEXICAL", "depth": [0.0, 0.15], "priority": "high", "target_bpw": 6.56},
    {"id": "R2_COMMON_SENSE", "depth": [0.15, 0.45], "priority": "critical", "target_bpw": 5.69},
    {"id": "R3_LOGIC_BANKS", "depth": [0.45, 0.80], "priority": "adaptive_moe", "target_bpw": 2.63},
    {"id": "R4_SYNTHESIS", "depth": [0.80, 1.0], "priority": "high", "target_bpw": 6.56}
  ],
  "invariants": {"preserve_router_gates": "Q8_0", "preserve_outliers": "Q6_K"}
}""",
]


def export_calibration_corpus(output_path: Path, min_chars: int = 20000) -> Path:
    """Write multi-domain contrastive probes + rich passages (>= 4096 tokens) for llama-imatrix."""
    blocks: list[str] = []
    for domain, pairs in CONTRASTIVE_PROBES.items():
        for pos, neg in pairs:
            blocks.append(f"[{domain.upper()} PROBE A]\n{pos}")
            blocks.append(f"[{domain.upper()} PROBE B]\n{neg}")
    blocks.extend(CALIBRATION_PASSAGES)

    # Repeat diverse multi-domain blocks if needed so llama-imatrix always has >= 8 full 512-token chunks
    corpus_parts = list(blocks)
    while sum(len(x) for x in corpus_parts) < min_chars:
        corpus_parts.extend(CALIBRATION_PASSAGES)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(corpus_parts) + "\n", encoding="utf-8")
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
