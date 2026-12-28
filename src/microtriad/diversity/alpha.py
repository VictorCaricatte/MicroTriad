"""Hill numbers of order q, the effective number of taxa (Hill 1973; Jost 2006)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError


def hill_number(counts: np.ndarray | Sequence[float], q: float) -> float:
    if q < 0:
        raise ConfigError("C001", f"order q must be >= 0: {q}")
    c = np.asarray(counts, dtype=float)
    total = c.sum()
    if total == 0:
        return float("nan")
    p = c[c > 0] / total
    if np.isclose(q, 1.0):
        return float(np.exp(-(p * np.log(p)).sum()))
    return float((p**q).sum() ** (1.0 / (1.0 - q)))


def hill_profile(counts: pd.DataFrame, qs: Sequence[float] = (0, 1, 2)) -> pd.DataFrame:
    arr = counts.to_numpy(dtype=float)
    data = {f"q{q:g}": [hill_number(row, q) for row in arr] for q in qs}
    return pd.DataFrame(data, index=counts.index)
