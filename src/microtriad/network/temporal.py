"""Conditioning on the past for repeated samples of the same subjects.

Each taxon's CLR value is replaced by its innovation, the part not predicted by
its own value at the previous time point of the same subject (an AR(1) fit with
one slope per taxon, pooled over subjects). Shared trends and the persistence of
each taxon then stop producing co-occurrence; the network describes how
fluctuations covary. A sample without an earlier sample of its subject only
serves as a lag."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError, DataError

MIN_PAIRS = 10


@dataclass
class Lags:
    current: pd.Index
    previous: pd.Index
    gap: np.ndarray


def _as_time(values: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return (values - values.min()).dt.total_seconds() / 86400.0
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    raise ConfigError(
        "C003",
        f"time variable '{name}' must be a date (DD-MM-YYYY) or a number",
        "declare it in the dictionary with type date or continuous.",
    )


def lag_pairs(metadata: pd.DataFrame, time: str, subject: str | None = None) -> Lags:
    for name in (time, subject):
        if name is not None and name not in metadata.columns:
            raise ConfigError("C002", f"variable not found in the metadata: {name}")
    when = _as_time(metadata[time], time)
    if when.isna().any():
        raise DataError("E002", f"time variable '{time}' has missing values")
    who = (
        metadata[subject].astype(str)
        if subject is not None
        else pd.Series("all", index=metadata.index)
    )
    frame = pd.DataFrame({"who": who, "when": when}).sort_values(["who", "when"], kind="stable")
    current, previous, gap = [], [], []
    for _, part in frame.groupby("who", sort=False):
        if part["when"].duplicated().any():
            raise DataError(
                "E001",
                f"two samples of the same subject share a time point in '{time}'",
                "give each subject one sample per time point, or set network.subject.",
            )
        ids = part.index.to_list()
        steps = part["when"].to_numpy()
        current += ids[1:]
        previous += ids[:-1]
        gap += list(np.diff(steps))
    if len(current) < MIN_PAIRS:
        raise DataError(
            "E004",
            f"only {len(current)} sample(s) have an earlier sample of the same subject",
            f"conditioning on the past needs at least {MIN_PAIRS}.",
        )
    return Lags(pd.Index(current), pd.Index(previous), np.asarray(gap, dtype=float))


def innovations(z: pd.DataFrame, lags: Lags) -> tuple[pd.DataFrame, pd.Series]:
    y = z.loc[lags.current].to_numpy(dtype=float)
    x = z.loc[lags.previous].to_numpy(dtype=float)
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    denom = (xc**2).sum(axis=0)
    phi = np.divide((xc * yc).sum(axis=0), denom, out=np.zeros(z.shape[1]), where=denom > 0)
    resid = yc - xc * phi
    out = pd.DataFrame(resid, index=lags.current, columns=z.columns)
    return out, pd.Series(phi, index=z.columns, name="ar1")
