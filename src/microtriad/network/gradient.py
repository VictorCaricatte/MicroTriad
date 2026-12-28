"""Kernel-weighted local networks along a variable (Zhou, Lafferty & Wasserman 2010;
Kolar et al. 2010) with equal effective sample size per point, λ scaled by
√(n / n_eff) and a permutation null of the frequency range."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import spearmanr

from microtriad.errors import ConfigError
from microtriad.network.neighborhood import neighborhood_selection
from microtriad.network.stability import Latent, condition

GRADIENT_COLUMNS = [
    "taxon_a",
    "taxon_b",
    "variable",
    "switching",
    "trend",
    "change",
    "null_threshold",
    "freq_min",
    "freq_max",
    "point_min",
    "point_max",
]


def effective_size(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w**2).sum())


def kernel_weights(x: np.ndarray, point: float, h: float) -> np.ndarray:
    d = (x - point) ** 2
    return np.exp(-(d - d.min()) / (2 * h * h))


def bandwidth(x: np.ndarray, point: float, target: float) -> float:
    spread = float(np.ptp(x)) or 1.0

    def gap(h: float) -> float:
        return effective_size(kernel_weights(x, point, h)) - target

    lo, hi = spread * 1e-3, spread * 100
    if gap(lo) >= 0:
        return lo
    return float(brentq(gap, lo, hi)) if gap(hi) > 0 else hi


def _weighted_selection(r: np.ndarray, w: np.ndarray, path: np.ndarray) -> np.ndarray:
    rc = r - (w[:, None] * r).sum(axis=0) / w.sum()
    return neighborhood_selection(np.sqrt(w)[:, None] * rc, path)[-1]


def gradient_frequencies(
    z: np.ndarray,
    env: np.ndarray,
    x: np.ndarray,
    points: Sequence[float],
    *,
    lambda_: float,
    lambdas: np.ndarray,
    subsamples: Sequence[np.ndarray],
    n_latent: Latent = 0,
    share: float = 0.5,
    scale_lambda: bool = True,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    factor = np.sqrt(share) if scale_lambda else 1.0
    lambda_ = lambda_ / factor
    grid = np.asarray(lambdas, float) / factor
    path = np.sort(grid[grid >= lambda_])[::-1]
    if path.size == 0 or path[-1] != lambda_:
        path = np.append(path, lambda_)
    tasks = []
    widths = np.empty((len(points), len(subsamples)))
    for k, g in enumerate(points):
        for b, s in enumerate(subsamples):
            widths[k, b] = bandwidth(x[s], g, share * len(s))
            tasks.append((k, s, widths[k, b]))

    def one(s: np.ndarray, g: float, h: float) -> np.ndarray:
        r = condition(z[s], env[s], None, n_latent)
        w = kernel_weights(x[s], g, h)
        return _weighted_selection(r, w, path)

    if n_jobs == 1:
        results = (one(s, points[k], h) for k, s, h in tasks)
    else:
        results = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(one)(s, points[k], h) for k, s, h in tasks
        )
    p = z.shape[1]
    total = np.zeros((len(points), p, p), dtype=np.int32)
    for (k, _, _), sel in zip(tasks, results, strict=True):
        total[k] += sel
    return total / len(subsamples), widths.mean(axis=1)


NULL_BINS = 5


def _null_threshold(
    null_range: np.ndarray, null_mean: np.ndarray, mean: np.ndarray, quantile: float
) -> np.ndarray:
    bins = np.clip((mean * NULL_BINS).astype(int), 0, NULL_BINS - 1)
    null_bins = np.clip((null_mean * NULL_BINS).astype(int), 0, NULL_BINS - 1)
    pooled = np.quantile(null_range, quantile) if null_range.size else 1.0
    out = np.full(mean.shape, pooled)
    for b in range(NULL_BINS):
        values = null_range[null_bins == b]
        if values.size >= 20:
            out[bins == b] = np.quantile(values, quantile)
    return out


def gradient_analysis(
    z: np.ndarray,
    env: np.ndarray,
    x: np.ndarray,
    taxa: Sequence[str],
    variable: str,
    *,
    lambda_: float,
    lambdas: np.ndarray,
    subsamples: Sequence[np.ndarray],
    high: float,
    n_points: int = 3,
    share: float = 0.5,
    n_null: int = 3,
    quantile: float = 0.99,
    n_latent: Latent = 0,
    groups: np.ndarray | None = None,
    seed: int = 42,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    points = gradient_points(x, n_points)
    kw = {
        "lambda_": lambda_,
        "lambdas": lambdas,
        "subsamples": subsamples,
        "n_latent": n_latent,
        "share": share,
        "n_jobs": n_jobs,
    }
    freq, _ = gradient_frequencies(z, env, x, points, **kw)  # type: ignore[arg-type]
    p = len(taxa)
    i, j = np.triu_indices(p, 1)
    rng = np.random.default_rng([seed, 31337])
    null_range, null_mean = [], []
    for _ in range(n_null):
        if groups is None:
            xp = rng.permutation(x)
        else:
            xp = x.copy()
            for g in np.unique(groups):
                idx = np.flatnonzero(groups == g)
                xp[idx] = x[rng.permutation(idx)]
        fn, _ = gradient_frequencies(z, env, xp, points, **kw)  # type: ignore[arg-type]
        f0 = fn[:, i, j]
        keep = f0.max(axis=0) >= high
        null_range.append(np.ptp(f0, axis=0)[keep])
        null_mean.append(f0.mean(axis=0)[keep])
    f = freq[:, i, j]
    keep = f.max(axis=0) >= high
    i, j, f = i[keep], j[keep], f[:, keep]
    threshold = _null_threshold(
        np.concatenate(null_range) if null_range else np.array([]),
        np.concatenate(null_mean) if null_mean else np.array([]),
        f.mean(axis=0),
        quantile,
    )
    names = np.asarray(taxa, dtype=object)
    a, b = names[i], names[j]
    swap = a > b
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    trend = np.array(
        [0.0 if np.ptp(col) == 0 else float(spearmanr(points, col).statistic) for col in f.T]
    )
    change = np.ptp(f, axis=0)
    summary = pd.DataFrame(
        {
            "taxon_a": a,
            "taxon_b": b,
            "variable": variable,
            "switching": change > threshold,
            "trend": trend,
            "change": change,
            "null_threshold": threshold,
            "freq_min": f.min(axis=0),
            "freq_max": f.max(axis=0),
            "point_min": points[f.argmin(axis=0)],
            "point_max": points[f.argmax(axis=0)],
        },
        columns=GRADIENT_COLUMNS,
    ).sort_values(["taxon_a", "taxon_b"])
    long = pd.DataFrame(
        {
            "taxon_a": np.repeat(a, len(points)),
            "taxon_b": np.repeat(b, len(points)),
            "variable": variable,
            "point": np.tile(points, len(a)),
            "frequency": f.T.ravel(),
        }
    ).sort_values(["taxon_a", "taxon_b", "point"])
    return summary.reset_index(drop=True), long.reset_index(drop=True)


def gradient_points(x: np.ndarray, n_points: int) -> np.ndarray:
    if n_points < 2:
        raise ConfigError("C001", f"gradient_points must be ≥ 2: {n_points}")
    return np.quantile(x, np.linspace(0.1, 0.9, n_points))
