"""LinDA: linear models on the log2 centered log-ratio, with the compositional bias of each
coefficient estimated by the mode of its distribution across taxa and subtracted (Zhou H., He K.,
Chen J., Zhang X. 2022, Genome Biology 23:95). Follows MicrobiomeStat::linda 1.4: winsorization
of proportions at the 97th percentile, pseudocount 0.5, mode by mean shift with a Gaussian kernel
started at the shorth on sqrt(n)·coefficient (modeest), t test with n-p degrees of freedom and
Benjamini-Hochberg adjustment. Mixed models are not implemented; with blocks the standard errors
are cluster-robust with G-1 degrees of freedom."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from microtriad.differential.design import Design, bh, ols
from microtriad.errors import ConfigError

ZERO_HANDLING = ("pseudocount", "adaptive")
CORR_CUT = 0.1
MEANSHIFT_ITER = 1000
MEANSHIFT_TOL = float(np.sqrt(np.finfo(float).eps))


def winsorize(counts: np.ndarray, quantile: float) -> np.ndarray:
    depth = counts.sum(axis=1, keepdims=True)
    prop = counts / depth
    cut = np.quantile(prop, quantile, axis=0)
    return np.round(np.minimum(prop, cut) * depth)


def bw_nrd0(x: np.ndarray) -> float:
    hi = float(np.std(x, ddof=1))
    q75, q25 = np.quantile(x, [0.75, 0.25])
    lo = min(hi, float(q75 - q25) / 1.34)
    if lo == 0:
        lo = hi or abs(float(x[0])) or 1.0
    return 0.9 * lo * len(x) ** (-0.2)


def shorth(x: np.ndarray) -> float:
    y = np.sort(x)
    n = len(y)
    k = int(np.ceil(n / 2)) - 1
    diffs = y[k:] - y[: n - k]
    hits = np.flatnonzero(diffs == diffs.min())
    start = int(np.floor(np.mean(hits + 1))) - 1
    return float(np.mean(y[start : start + k + 1]))


def mode_meanshift(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float(x[0]) if len(x) else 0.0
    bw = bw_nrd0(x)
    par = shorth(x)
    for _ in range(MEANSHIFT_ITER):
        k = stats.norm.pdf((x - par) / bw)
        total = k.sum()
        if total == 0:
            break
        m = float(x @ k / total)
        with np.errstate(divide="ignore", invalid="ignore"):
            th = abs(m / par - 1) if par != 0 else np.inf
        if th < MEANSHIFT_TOL:
            break
        par = m
    return par


def _impute_zeros(counts: np.ndarray, design: Design, clusters: np.ndarray | None) -> np.ndarray:
    depth = counts.sum(axis=1)
    beta, se, _, df = ols(design.matrix, np.log(depth)[:, None], clusters)
    t = beta[1:, 0] / se[1:, 0]
    pvals = 2 * stats.t.sf(np.abs(t), df)
    if not (pvals <= CORR_CUT).any():
        return counts + 0.5
    zero = counts == 0
    out = counts.astype(float).copy()
    for j in np.flatnonzero(zero.any(axis=0)):
        rows = zero[:, j]
        out[rows, j] = depth[rows] / depth[rows].max()
    return out


def linda(
    counts: pd.DataFrame,
    design: Design,
    *,
    clusters: np.ndarray | None = None,
    winsor: bool = True,
    outlier_pct: float = 0.03,
    pseudocount: float = 0.5,
    zero_handling: str = "pseudocount",
) -> pd.DataFrame:
    if zero_handling not in ZERO_HANDLING:
        raise ConfigError("C001", f"zero_handling must be one of {ZERO_HANDLING}")
    if not 0 <= outlier_pct < 0.5:
        raise ConfigError("C001", f"outlier_pct must be in [0, 0.5): {outlier_pct}")
    if pseudocount <= 0:
        raise ConfigError("C001", f"pseudocount must be positive: {pseudocount}")
    y = counts.loc[design.samples].to_numpy(dtype=float)
    n = y.shape[0]
    if winsor:
        y = winsorize(y, 1 - outlier_pct)
    if (y == 0).any():
        y = _impute_zeros(y, design, clusters) if zero_handling == "adaptive" else y + pseudocount
    logy = np.log2(y)
    w = logy - logy.mean(axis=1, keepdims=True)
    beta, se, _, df = ols(design.matrix, w, clusters)
    frames = []
    for j in design.tested_index:
        lfc = beta[j]
        bias = mode_meanshift(np.sqrt(n) * lfc) / np.sqrt(n)
        lfc = lfc - bias
        stat = lfc / se[j]
        p = 2 * stats.t.sf(np.abs(stat), df)
        frames.append(
            pd.DataFrame(
                {
                    "taxon": counts.columns.astype(str),
                    "term": design.columns[j],
                    "effect": lfc,
                    "se": se[j],
                    "df": df,
                    "p_value": p,
                    "q_value": bh(p),
                    "bias": bias,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
