"""Maps model layer depths and MoE experts into R1-R4 functional neural regions."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default_regions.toml"


@dataclass(frozen=True)
class RegionSpec:
    id: str
    label: str
    depth_start: float
    depth_end: float
    target_quant: str
    color: str


class RegionMapper:
    """Assigns transformer layers (0..N-1) into functional neural regions."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        with path.open("rb") as f:
            raw = tomllib.load(f)
        self.regions: list[RegionSpec] = [
            RegionSpec(
                id=r["id"],
                label=r["label"],
                depth_start=float(r["depth_start"]),
                depth_end=float(r["depth_end"]),
                target_quant=r["target_quant"],
                color=r.get("color", "#38bdf8"),
            )
            for r in raw["regions"]
        ]

    def region_for_layer(self, layer_idx: int, total_layers: int) -> RegionSpec:
        if total_layers <= 0:
            return self.regions[0]
        depth = layer_idx / total_layers
        for spec in self.regions:
            if spec.depth_start <= depth < spec.depth_end:
                return spec
        return self.regions[-1]

    def layer_ranges(self, total_layers: int) -> dict[str, tuple[int, int]]:
        ranges: dict[str, list[int]] = {r.id: [] for r in self.regions}
        for idx in range(max(total_layers, 1)):
            spec = self.region_for_layer(idx, total_layers)
            ranges[spec.id].append(idx)
        return {
            rid: (idxs[0], idxs[-1]) if idxs else (0, 0)
            for rid, idxs in ranges.items()
        }

    def aggregate_layer_energies(
        self,
        layer_energies: dict[int, float],
        total_layers: int,
        active_experts_by_layer: dict[int, list[int]] | None = None,
        drift_by_region: dict[str, float] | None = None,
    ) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[float]] = {r.id: [] for r in self.regions}
        experts: dict[str, set[int]] = {r.id: set() for r in self.regions}
        ranges = self.layer_ranges(total_layers)

        for layer_idx, energy in layer_energies.items():
            spec = self.region_for_layer(layer_idx, total_layers)
            buckets[spec.id].append(energy)
            if active_experts_by_layer and layer_idx in active_experts_by_layer:
                experts[spec.id].update(active_experts_by_layer[layer_idx])

        result: dict[str, dict[str, Any]] = {}
        for spec in self.regions:
            vals = buckets[spec.id]
            mean_energy = sum(vals) / len(vals) if vals else 0.0
            lo, hi = ranges[spec.id]
            result[spec.id] = {
                "label": spec.label,
                "target_quant": spec.target_quant,
                "color": spec.color,
                "layer_range": [lo, hi],
                "energy": round(mean_energy, 4),
                "drift": round((drift_by_region or {}).get(spec.id, 0.0), 4),
                "active_experts": sorted(experts[spec.id])[:16],
            }
        return result
