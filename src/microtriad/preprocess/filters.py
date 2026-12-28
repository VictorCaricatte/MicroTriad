"""Prevalence and depth filters. Prevalence applies to the network only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError


def filter_prevalence(
    counts: pd.DataFrame, min_prevalence: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 <= min_prevalence <= 1.0:
        raise ConfigError("C001", f"min_prevalence must be between 0 and 1: {min_prevalence}")
    prevalence = (counts > 0).mean(axis=0)
    keep = prevalence >= min_prevalence
    removed = pd.DataFrame(
        {
            "taxon_id": prevalence.index[~keep],
            "prevalence": prevalence[~keep].to_numpy(),
            "reason": f"prevalence below {min_prevalence:.0%}",
        }
    )
    return counts.loc[:, keep], removed


def filter_depth(counts: pd.DataFrame, min_depth: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if min_depth < 0:
        raise ConfigError("C001", f"min_depth cannot be negative: {min_depth}")
    depth = counts.sum(axis=1)
    keep = (depth >= min_depth) & (depth > 0)
    removed = pd.DataFrame(
        {
            "sample_id": depth.index[~keep],
            "depth": depth[~keep].to_numpy(),
            "reason": np.where(depth[~keep] > 0, f"depth below {min_depth} reads", "no reads"),
        }
    )
    return counts.loc[keep], removed
