"""Centered log-ratio with a pseudocount (Aitchison 1982); each sequenced domain is
centered on its own geometric mean (Tipton et al. 2018)."""

from __future__ import annotations

from typing import overload

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError, DataError


@overload
def clr(
    counts: pd.DataFrame, pseudocount: float = ..., domains: pd.Series | None = ...
) -> pd.DataFrame: ...
@overload
def clr(
    counts: np.ndarray, pseudocount: float = ..., domains: pd.Series | None = ...
) -> np.ndarray: ...


def clr(
    counts: pd.DataFrame | np.ndarray,
    pseudocount: float = 0.5,
    domains: pd.Series | None = None,
) -> pd.DataFrame | np.ndarray:
    if pseudocount < 0:
        raise ConfigError("C001", f"pseudocount cannot be negative: {pseudocount}")
    x = np.asarray(counts, dtype=float)
    if x.ndim != 2:
        raise DataError("E002", f"the matrix must have 2 dimensions, got {x.ndim}")
    shifted = x + pseudocount
    if (shifted <= 0).any():
        raise DataError(
            "E002",
            "there are zeros or negatives that the pseudocount does not cover",
            "use pseudocount > 0 when the table has zeros.",
        )
    logx = np.log(shifted)
    if domains is not None and isinstance(counts, pd.DataFrame):
        labels = domains.reindex(counts.columns).to_numpy()
        if pd.isna(labels).any():
            raise DataError("E002", "every taxon needs a domain when domains are given")
        z = np.empty_like(logx)
        for d in pd.unique(labels):
            cols = labels == d
            z[:, cols] = logx[:, cols] - logx[:, cols].mean(axis=1, keepdims=True)
    else:
        z = logx - logx.mean(axis=1, keepdims=True)
    if isinstance(counts, pd.DataFrame):
        return pd.DataFrame(z, index=counts.index, columns=counts.columns)
    return z
