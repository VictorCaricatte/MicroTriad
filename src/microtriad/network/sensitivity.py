"""Edge classes recomputed under alternative thresholds, pseudocounts, k ± 1 and error sd."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from microtriad.network.classify import NetworkResult, edge_classes

NO_EDGE = "none"


def thresholds(result: NetworkResult) -> tuple[float, float]:
    high, low = result.params["high_threshold"], result.params["low_threshold"]
    assert isinstance(high, float | int) and isinstance(low, float | int)
    return float(high), float(low)


@dataclass(frozen=True)
class Frequencies:
    marginal: np.ndarray
    conditional: np.ndarray
    latent: np.ndarray | None
    high: float
    low: float

    @classmethod
    def of(
        cls, result: NetworkResult, high: float | None = None, low: float | None = None
    ) -> Frequencies:
        base_high, base_low = thresholds(result)
        return cls(
            result.marginal.frequencies,
            result.conditional.frequencies,
            None if result.latent is None else result.latent.frequencies,
            base_high if high is None else high,
            base_low if low is None else low,
        )

    def classes(self) -> np.ndarray:
        i, j = np.triu_indices(self.marginal.shape[0], 1)
        lat = None if self.latent is None else self.latent[i, j]
        out = edge_classes(self.marginal[i, j], self.conditional[i, j], lat, self.high, self.low)
        return np.where(out == None, NO_EDGE, out)  # noqa: E711 (elementwise)


def threshold_scenarios(base: NetworkResult) -> dict[str, Frequencies]:
    high, low = thresholds(base)
    out = {}
    for name, h, lo in (
        ("high-0.1", high - 0.1, low),
        ("high+0.1", high + 0.1, low),
        ("low-0.1", high, low - 0.1),
        ("low+0.1", high, low + 0.1),
    ):
        if 0 <= lo < h <= 1:
            out[name] = Frequencies.of(base, h, lo)
    return out


def sensitivity_table(
    base: NetworkResult,
    taxa: list[str],
    scenarios: Mapping[str, Frequencies],
) -> pd.DataFrame:
    baseline = Frequencies.of(base).classes()
    classes = {name: f.classes() for name, f in scenarios.items()}
    any_edge = baseline != NO_EDGE
    for c in classes.values():
        any_edge |= c != NO_EDGE
    i, j = np.triu_indices(len(taxa), 1)
    names = np.asarray(taxa, dtype=object)
    a, b = names[i[any_edge]], names[j[any_edge]]
    swap = a > b
    table = pd.DataFrame(
        {
            "taxon_a": np.where(swap, b, a),
            "taxon_b": np.where(swap, a, b),
            "baseline": baseline[any_edge],
            **{name: c[any_edge] for name, c in classes.items()},
        }
    )
    if classes:
        same = np.mean([table[name] == table["baseline"] for name in classes], axis=0)
        table["class_stability"] = same
        table["n_scenarios"] = len(classes)
    else:
        table["class_stability"] = np.nan
        table["n_scenarios"] = 0
    return table.sort_values(["taxon_a", "taxon_b"]).reset_index(drop=True)
