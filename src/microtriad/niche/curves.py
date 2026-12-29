"""Niche curves along environmental gradients: a penalized regression spline (P-spline: cubic
B-splines on equally spaced knots with a second-difference penalty; Eilers & Marx 1996) of each
taxon's CLR abundance on one variable, the additive model of Hastie & Tibshirani (1990) and Wood
(2017), with optional linear conditioning terms. The smoothing parameter is chosen per taxon by
REML (Wood 2011) or GCV (Craven & Wahba 1979). The curve is tested against the constant model by
an F test on the effective degrees of freedom or by a permutation test (Freedman & Lane 1983)
within blocks, whole blocks being exchanged when the variable is constant within blocks; the
Benjamini & Hochberg (1995) FDR is controlled per variable. The optimum is the variable value at
the curve maximum; the breadth is the tolerance of ter Braak & Looman (1986), the half-width of
the region where the curve lies within 0.5 log units of its maximum (exactly the standard
deviation of a Gaussian response). Both carry percentile bootstrap intervals over samples or
whole blocks. Shapes follow the HOF hierarchy (Huisman, Olff & Fresco 1993; Jansen & Oksanen
2013); a maximum that does not fall back towards an edge is reported as outside the sampled
range, never as an optimum.

Compositional reference. On the CLR scale every taxon is measured against the geometric mean of
the sample; when many taxa respond to a gradient that mean moves along it, and a taxon whose
absolute abundance is flat gets a non-flat curve. With `reference="mode"` (decision D68) the shift
is estimated in each sample as the mode, across taxa, of the fitted curves centred over samples
(the mean-shift mode used by LinDA, Zhou et al. 2022, for the same compositional bias in
regression coefficients), and removed before the curves are fitted and tested. This assumes that
the taxa whose absolute abundance does not follow the variable are the largest group with a
common behaviour; with fewer than MIN_REFERENCE_TAXA taxa the CLR scale is kept (W316)."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.preprocessing import SplineTransformer

from microtriad.differential.linda import mode_meanshift
from microtriad.errors import ConfigError, DataError, Notice

FLAT = "flat"
INCREASING = "increasing"
DECREASING = "decreasing"
UNIMODAL = "unimodal"
BIMODAL = "bimodal"
OTHER = "other"
INSIDE = "inside"
OUTSIDE = "outside the sampled range"
NOT_SIGNIFICANT = "not significant"
MIN_DISTINCT = 10
MIN_SAMPLES = 20
N_LAMBDAS = 41
REFERENCE_DF_SLACK = 1e-3
MIN_REFERENCE_DF = 2.0
N_CHUNKS = 16
NICHE_COLUMNS = [
    "taxon",
    "variable",
    "n",
    "edf",
    "curve_range",
    "p_value",
    "q_value",
    "shape",
    "optimum_status",
    "optimum",
    "optimum_low",
    "optimum_high",
    "edge_share",
    "breadth",
    "breadth_low",
    "breadth_high",
]
CURVE_COLUMNS = ["variable", "taxon", "x", "fitted", "fitted_low", "fitted_high"]

Smoothing = Literal["reml", "gcv"]
Test = Literal["auto", "f", "permutation"]
Reference = Literal["clr", "mode"]
MIN_REFERENCE_TAXA = 20


@dataclass
class NicheResult:
    table: pd.DataFrame
    curves: pd.DataFrame
    notices: list[Notice] = field(default_factory=list)
    params: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class _Design:
    x: np.ndarray
    covariates: np.ndarray
    transformer: SplineTransformer
    penalty: np.ndarray
    rank: int
    lo: float
    hi: float

    def matrix(self, x: np.ndarray, covariates: np.ndarray) -> np.ndarray:
        scaled = ((x - self.lo) / (self.hi - self.lo))[:, None]
        return np.hstack([self.transformer.transform(scaled), covariates])

    def grid_matrix(self, grid: np.ndarray) -> np.ndarray:
        return self.matrix(grid, np.zeros((grid.size, self.covariates.shape[1])))


@dataclass(frozen=True)
class _Fit:
    beta: np.ndarray
    edf: np.ndarray
    rss: np.ndarray


def _make_design(x: np.ndarray, covariates: np.ndarray, n_knots: int) -> _Design:
    lo, hi = float(x.min()), float(x.max())
    knots = min(n_knots, max(4, len(np.unique(x)) // 2))
    transformer = SplineTransformer(
        n_knots=knots, degree=3, knots="uniform", extrapolation="linear", include_bias=True
    ).fit(np.array([[0.0], [1.0]]))
    k = transformer.n_features_out_
    diff = np.diff(np.eye(k), n=2, axis=0)
    q = covariates.shape[1]
    penalty = np.zeros((k + q, k + q))
    penalty[:k, :k] = diff.T @ diff
    return _Design(x, covariates, transformer, penalty, k - 2, lo, hi)


def _lambdas(xtx: np.ndarray, penalty: np.ndarray) -> np.ndarray:
    scale = np.trace(xtx) / max(np.trace(penalty), 1e-12)
    return np.geomspace(1e-4, 1e6, N_LAMBDAS) * scale


def _fit(
    x: np.ndarray, y: np.ndarray, penalty: np.ndarray, rank: int, smoothing: Smoothing
) -> _Fit:
    n, m = x.shape
    xtx, xty = x.T @ x, x.T @ y
    ridge = 1e-9 * np.trace(xtx) / m * np.eye(m)
    null_dim = m - rank
    lambdas = _lambdas(xtx, penalty)
    scores = np.empty((lambdas.size, y.shape[1]))
    betas = np.empty((lambdas.size, m, y.shape[1]))
    edfs = np.empty(lambdas.size)
    rsss = np.empty((lambdas.size, y.shape[1]))
    floor = 1e-12 * max(float((y**2).sum()), 1.0)
    for i, lam in enumerate(lambdas):
        a = xtx + lam * penalty + ridge
        beta = np.linalg.solve(a, xty)
        rss = ((y - x @ beta) ** 2).sum(axis=0)
        edf = float(np.trace(np.linalg.solve(a, xtx)))
        if smoothing == "gcv":
            scores[i] = n * rss / max(n - edf, 1e-9) ** 2
        else:
            pen = lam * (beta * (penalty @ beta)).sum(axis=0)
            logdet = np.linalg.slogdet(a)[1]
            scores[i] = (
                (n - null_dim) * np.log((rss + pen + floor) / (n - null_dim))
                + logdet
                - rank * np.log(lam)
            )
        betas[i], edfs[i], rsss[i] = beta, edf, rss
    best = np.argmin(scores, axis=0)
    cols = np.arange(y.shape[1])
    return _Fit(betas[best, :, cols], edfs[best], rsss[best, cols])


def _null_fit(covariates: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    design = np.hstack([np.ones((len(y), 1)), covariates])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return design @ coef, int(np.linalg.matrix_rank(design))


def _f_statistic(rss0: np.ndarray, fit: _Fit, df0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    df1 = np.maximum(np.ceil(fit.edf - df0 - REFERENCE_DF_SLACK), MIN_REFERENCE_DF)
    df2 = np.maximum(n - df0 - df1, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = ((rss0 - fit.rss) / df1) / (fit.rss / df2)
    f = np.where(np.isfinite(f), np.maximum(f, 0.0), 0.0)
    return f, stats.f.sf(f, df1, df2)


def _crossing(curve: np.ndarray, grid: np.ndarray, j: np.ndarray, level: np.ndarray) -> np.ndarray:
    cols = np.arange(curve.shape[1])
    j = np.clip(j, 0, grid.size - 2)
    f0, f1 = curve[j, cols], curve[j + 1, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.clip((level - f0) / (f1 - f0), 0.0, 1.0)
    t = np.where(np.isfinite(t), t, 0.5)
    return grid[j] + t * (grid[j + 1] - grid[j])


def optimum_and_breadth(
    curve: np.ndarray, grid: np.ndarray, drop: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    size = grid.size
    top = np.argmax(curve, axis=0)
    cols = np.arange(curve.shape[1])
    level = curve[top, cols] - drop
    idx = np.arange(size)[:, None]
    below = curve < level
    left = np.where(below & (idx < top), idx, -1).max(axis=0)
    right = np.where(below & (idx > top), idx, size).min(axis=0)
    optimum = grid[top]
    x_left = _crossing(curve, grid, left, level)
    x_right = _crossing(curve, grid, right - 1, level)
    half_left = np.where(left >= 0, optimum - x_left, np.nan)
    half_right = np.where(right < size, x_right - optimum, np.nan)
    halves = np.vstack([half_left, half_right])
    known = np.isfinite(halves).sum(axis=0)
    breadth = np.where(known > 0, np.nansum(halves, axis=0) / np.maximum(known, 1), np.nan)
    return optimum, breadth


def _zigzag(curve: np.ndarray, tolerance: float) -> list[int]:
    moves: list[int] = []
    low = high = float(curve[0])
    for value in curve[1:]:
        v = float(value)
        if not moves:
            if v - low >= tolerance:
                moves.append(1)
                high = v
            elif high - v >= tolerance:
                moves.append(-1)
                low = v
            low, high = min(low, v), max(high, v)
        elif moves[-1] == 1:
            if v > high:
                high = v
            elif high - v >= tolerance:
                moves.append(-1)
                low = v
        else:
            if v < low:
                low = v
            elif v - low >= tolerance:
                moves.append(1)
                high = v
    return moves


def classify_shape(curve: np.ndarray, tolerance: float = 0.1) -> tuple[str, bool]:
    span = float(curve.max() - curve.min())
    if span <= 0:
        return FLAT, False
    delta = tolerance * span
    moves = _zigzag(curve, delta)
    top = int(np.argmax(curve))
    inside = (
        curve[top] - curve[: top + 1].min() >= delta and curve[top] - curve[top:].min() >= delta
    )
    peaks = sum(1 for a, b in pairwise(moves) if a == 1 and b == -1)
    shapes = {(1,): INCREASING, (-1,): DECREASING, (1, -1): UNIMODAL}
    shape = shapes.get(tuple(moves), BIMODAL if peaks == 2 else OTHER)
    return shape, bool(inside)


def _bh(p: np.ndarray) -> np.ndarray:
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = stats.false_discovery_control(p[ok], method="bh")
    return q


def _block_codes(blocks: np.ndarray | None, n: int) -> np.ndarray:
    if blocks is None:
        return np.arange(n)
    return pd.factorize(pd.Series(blocks))[0]


def _resample(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    unique = np.unique(codes)
    chosen = rng.choice(unique, size=unique.size, replace=True)
    members = [np.flatnonzero(codes == c) for c in unique]
    return np.concatenate([members[c] for c in np.searchsorted(unique, chosen)])


def _permute_within(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    order = np.arange(codes.size)
    for c in np.unique(codes):
        members = np.flatnonzero(codes == c)
        order[members] = rng.permutation(members)
    return order


def _permute_blocks(x: np.ndarray, codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    unique = np.unique(codes)
    values = np.array([x[codes == c][0] for c in unique])
    shuffled = values[rng.permutation(unique.size)]
    return shuffled[np.searchsorted(unique, codes)]


def _permutation_chunk(
    design: _Design,
    y: np.ndarray,
    fitted0: np.ndarray,
    resid0: np.ndarray,
    codes: np.ndarray,
    block_level: bool,
    observed: np.ndarray,
    df0: int,
    smoothing: Smoothing,
    seed: int,
    count: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    exceed = np.zeros(y.shape[1])
    rss0 = (resid0**2).sum(axis=0)
    for _ in range(count):
        if block_level:
            xm = design.matrix(_permute_blocks(design.x, codes, rng), design.covariates)
            ym = y
        else:
            xm = design.matrix(design.x, design.covariates)
            ym = fitted0 + resid0[_permute_within(codes, rng)]
        fit = _fit(xm, ym, design.penalty, design.rank, smoothing)
        f, _ = _f_statistic(rss0, fit, df0, n)
        exceed += f >= observed - 1e-10
    return exceed


def _bootstrap_chunk(
    design: _Design,
    y: np.ndarray,
    codes: np.ndarray,
    grid: np.ndarray,
    coarse: np.ndarray,
    smoothing: Smoothing,
    drop: float,
    seed: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    full = design.matrix(design.x, design.covariates)
    g = design.grid_matrix(grid)
    optima = np.empty((count, y.shape[1]))
    breadths = np.empty((count, y.shape[1]))
    bands = np.empty((count, coarse.size, y.shape[1]))
    for b in range(count):
        idx = _resample(codes, rng)
        fit = _fit(full[idx], y[idx], design.penalty, design.rank, smoothing)
        curve = g @ fit.beta.T
        optima[b], breadths[b] = optimum_and_breadth(curve, grid, drop)
        bands[b] = curve[coarse]
    return optima, breadths, bands


def _chunks(total: int) -> list[int]:
    parts = max(1, min(total, N_CHUNKS))
    base, extra = divmod(total, parts)
    return [base + (i < extra) for i in range(parts) if base + (i < extra) > 0]


def _covariate_matrix(metadata: pd.DataFrame, covariates: Sequence[str]) -> pd.DataFrame:
    if not covariates:
        return pd.DataFrame(index=metadata.index)
    frame = pd.get_dummies(metadata[list(covariates)], drop_first=True, dtype=float)
    return frame.astype(float)


def _check_inputs(
    z: pd.DataFrame, metadata: pd.DataFrame, variables: Sequence[str], covariates: Sequence[str]
) -> None:
    missing = [v for v in [*variables, *covariates] if v not in metadata.columns]
    if missing:
        raise ConfigError(
            "C002",
            f"variable(s) missing from the metadata: {', '.join(missing)}",
            "check the column names in the metadata file.",
        )
    for v in variables:
        if not pd.api.types.is_numeric_dtype(metadata[v]) or pd.api.types.is_bool_dtype(
            metadata[v]
        ):
            raise ConfigError(
                "C003",
                f"'{v}' is not continuous; niche curves need a numeric gradient",
                "choose a numeric variable or declare it as continuous in the dictionary.",
            )
    values = z.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DataError("E002", "the CLR table has missing or infinite values")


@dataclass(frozen=True)
class _Prepared:
    design: _Design
    y: np.ndarray
    taxa: list[str]
    codes: np.ndarray
    block_level: bool
    blocked: bool


def _prepare(
    z: pd.DataFrame,
    metadata: pd.DataFrame,
    variable: str,
    covariates: Sequence[str],
    blocks: pd.Series | None,
    n_knots: int,
) -> _Prepared | Notice:
    common = z.index.intersection(metadata.index)
    cov = _covariate_matrix(metadata.loc[common], covariates)
    frame = pd.concat([metadata.loc[common, [variable]], cov], axis=1)
    if blocks is not None:
        frame["__block__"] = blocks.reindex(common)
    frame = frame.dropna()
    n = len(frame)
    distinct = frame[variable].nunique()
    if distinct < MIN_DISTINCT or n < max(MIN_SAMPLES, n_knots + 2 + cov.shape[1] + 5):
        return Notice(
            "W304",
            f"'{variable}' skipped: {distinct} distinct value(s) and {n} sample(s); niche curves "
            f"need at least {MIN_DISTINCT} distinct values and {MIN_SAMPLES} samples",
        )
    x = frame[variable].to_numpy(dtype=float)
    c = frame[cov.columns].to_numpy(dtype=float)
    c = c - c.mean(axis=0) if c.size else c.reshape(n, 0)
    design = _make_design(x, c, n_knots)
    codes = _block_codes(frame["__block__"].to_numpy() if blocks is not None else None, n)
    block_level = blocks is not None and bool((pd.Series(x).groupby(codes).nunique() == 1).all())
    y = z.loc[frame.index].to_numpy(dtype=float)
    return _Prepared(design, y, list(z.columns), codes, block_level, blocks is not None)


def compositional_shift(prep: _Prepared, smoothing: Smoothing) -> np.ndarray:
    """Per-sample shift of the CLR reference along the variable: the mode, across taxa, of the
    fitted curves (covariates included) centred over samples."""
    design = prep.design
    xm = design.matrix(design.x, design.covariates)
    fit = _fit(xm, prep.y, design.penalty, design.rank, smoothing)
    fitted = xm @ fit.beta.T
    centred = fitted - fitted.mean(axis=0)
    return np.array([mode_meanshift(row) for row in centred])


def _variable_table(
    prep: _Prepared,
    variable: str,
    smoothing: Smoothing,
    test: Literal["f", "permutation"],
    n_permutations: int,
    n_bootstrap: int,
    alpha: float,
    ci: float,
    drop: float,
    tolerance: float,
    grid_size: int,
    curve_points: int,
    seed: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    design, y = prep.design, prep.y
    n, p = y.shape
    xm = design.matrix(design.x, design.covariates)
    fit = _fit(xm, y, design.penalty, design.rank, smoothing)
    fitted0, df0 = _null_fit(design.covariates, y)
    resid0 = y - fitted0
    rss0 = (resid0**2).sum(axis=0)
    f_obs, p_value = _f_statistic(rss0, fit, df0, n)
    constant = rss0 <= 1e-12 * n
    rng = np.random.default_rng(seed)
    if test == "permutation" and n_permutations > 0:
        sizes = _chunks(n_permutations)
        seeds = rng.integers(0, 2**31 - 1, size=len(sizes))
        parts = Parallel(n_jobs=n_jobs)(
            delayed(_permutation_chunk)(
                design,
                y,
                fitted0,
                resid0,
                prep.codes if prep.blocked else np.zeros(n, dtype=int),
                prep.block_level,
                f_obs,
                df0,
                smoothing,
                int(s),
                c,
            )
            for s, c in zip(seeds, sizes, strict=True)
        )
        p_value = (1.0 + np.sum(parts, axis=0)) / (n_permutations + 1.0)
    p_value = np.where(constant, 1.0, p_value)
    q_value = _bh(p_value)
    grid = np.linspace(design.lo, design.hi, grid_size)
    coarse = np.unique(np.linspace(0, grid_size - 1, curve_points).round().astype(int))
    curve = design.grid_matrix(grid) @ fit.beta.T
    optimum, breadth = optimum_and_breadth(curve, grid, drop)
    lo_q, hi_q = 50 * (1 - ci), 50 * (1 + ci)
    opt_ci = np.full((2, p), np.nan)
    edge_share = np.full(p, np.nan)
    br_ci = np.full((2, p), np.nan)
    band = np.full((2, coarse.size, p), np.nan)
    if n_bootstrap > 0:
        sizes = _chunks(n_bootstrap)
        seeds = rng.integers(0, 2**31 - 1, size=len(sizes))
        parts_b = Parallel(n_jobs=n_jobs)(
            delayed(_bootstrap_chunk)(
                design, y, prep.codes, grid, coarse, smoothing, drop, int(s), c
            )
            for s, c in zip(seeds, sizes, strict=True)
        )
        optima = np.concatenate([b[0] for b in parts_b])
        breadths = np.concatenate([b[1] for b in parts_b])
        bands = np.concatenate([b[2] for b in parts_b])
        opt_ci = np.percentile(optima, [lo_q, hi_q], axis=0)
        edge_share = ((optima <= grid[0]) | (optima >= grid[-1])).mean(axis=0)
        enough = np.isfinite(breadths).mean(axis=0) >= 0.5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            br_ci = np.where(enough, np.nanpercentile(breadths, [lo_q, hi_q], axis=0), np.nan)
        band = np.percentile(bands, [lo_q, hi_q], axis=0)
    rows = []
    for j, taxon in enumerate(prep.taxa):
        significant = bool(q_value[j] <= alpha)
        shape, inside = classify_shape(curve[:, j], tolerance) if significant else (FLAT, False)
        status = INSIDE if significant and inside else OUTSIDE if significant else NOT_SIGNIFICANT
        show = status == INSIDE
        rows.append(
            {
                "taxon": taxon,
                "variable": variable,
                "n": n,
                "edf": float(fit.edf[j] - design.covariates.shape[1] - 1),
                "curve_range": float(curve[:, j].max() - curve[:, j].min()),
                "p_value": float(p_value[j]),
                "q_value": float(q_value[j]),
                "shape": shape,
                "optimum_status": status,
                "optimum": float(optimum[j]) if show else np.nan,
                "optimum_low": float(opt_ci[0, j]) if show else np.nan,
                "optimum_high": float(opt_ci[1, j]) if show else np.nan,
                "edge_share": float(edge_share[j]) if significant else np.nan,
                "breadth": float(breadth[j]) if show else np.nan,
                "breadth_low": float(br_ci[0, j]) if show else np.nan,
                "breadth_high": float(br_ci[1, j]) if show else np.nan,
            }
        )
    table = pd.DataFrame(rows, columns=NICHE_COLUMNS)
    xs = grid[coarse]
    curves = pd.DataFrame(
        {
            "variable": variable,
            "taxon": np.repeat(np.array(prep.taxa, dtype=object), xs.size),
            "x": np.tile(xs, p),
            "fitted": curve[coarse].T.ravel(),
            "fitted_low": band[0].T.ravel(),
            "fitted_high": band[1].T.ravel(),
        },
        columns=CURVE_COLUMNS,
    )
    return table, curves


def _validate_params(
    n_knots: int,
    n_permutations: int,
    n_bootstrap: int,
    alpha: float,
    ci: float,
    drop: float,
    tolerance: float,
    grid_size: int,
    smoothing: str,
    test: str,
) -> None:
    checks = [
        (n_knots >= 4, f"n_knots must be >= 4: {n_knots}"),
        (n_permutations >= 0, f"n_permutations cannot be negative: {n_permutations}"),
        (n_bootstrap >= 0, f"n_bootstrap cannot be negative: {n_bootstrap}"),
        (0 < alpha < 1, f"alpha must be between 0 and 1: {alpha}"),
        (0 < ci < 1, f"ci must be between 0 and 1: {ci}"),
        (drop > 0, f"breadth_drop must be positive: {drop}"),
        (0 < tolerance < 1, f"shape_tolerance must be between 0 and 1: {tolerance}"),
        (grid_size >= 20, f"grid_size must be >= 20: {grid_size}"),
        (smoothing in ("reml", "gcv"), f"smoothing must be 'reml' or 'gcv': {smoothing}"),
        (test in ("auto", "f", "permutation"), f"test must be auto, f or permutation: {test}"),
    ]
    for ok, message in checks:
        if not ok:
            raise ConfigError("C001", message)


def niche_curves(
    z: pd.DataFrame,
    metadata: pd.DataFrame,
    variables: Sequence[str],
    *,
    covariates: Sequence[str] = (),
    blocks: pd.Series | Sequence[object] | np.ndarray | None = None,
    smoothing: Smoothing = "reml",
    test: Test = "auto",
    n_permutations: int = 499,
    n_bootstrap: int = 200,
    n_knots: int = 8,
    alpha: float = 0.05,
    ci: float = 0.95,
    breadth_drop: float = 0.5,
    shape_tolerance: float = 0.1,
    grid_size: int = 200,
    curve_points: int = 50,
    reference: Reference = "mode",
    seed: int = 42,
    n_jobs: int = 1,
) -> NicheResult:
    _validate_params(
        n_knots,
        n_permutations,
        n_bootstrap,
        alpha,
        ci,
        breadth_drop,
        shape_tolerance,
        grid_size,
        smoothing,
        test,
    )
    if reference not in ("clr", "mode"):
        raise ConfigError("C001", f"reference must be 'clr' or 'mode': {reference}")
    _check_inputs(z, metadata, variables, covariates)
    block_series = _as_series(blocks, z.index)
    chosen: Literal["f", "permutation"] = (
        "f"
        if test == "f" or (test == "auto" and blocks is None and smoothing == "reml")
        else "permutation"
    )
    notices: list[Notice] = []
    used: Reference = reference
    if reference == "mode" and z.shape[1] < MIN_REFERENCE_TAXA:
        used = "clr"
        notices.append(
            Notice(
                "W316",
                f"niche curves stay on the CLR scale: {z.shape[1]} taxa, fewer than the "
                f"{MIN_REFERENCE_TAXA} needed to estimate the compositional shift",
            )
        )
    tables, curves = [], []
    for i, variable in enumerate(variables):
        others = [c for c in covariates if c != variable]
        prep = _prepare(z, metadata, variable, others, block_series, n_knots)
        if isinstance(prep, Notice):
            notices.append(prep)
            continue
        if used == "mode":
            shift = compositional_shift(prep, smoothing)
            prep = replace(prep, y=prep.y - shift[:, None])
        t, c = _variable_table(
            prep,
            variable,
            smoothing,
            chosen,
            n_permutations,
            n_bootstrap,
            alpha,
            ci,
            breadth_drop,
            shape_tolerance,
            grid_size,
            curve_points,
            seed + i,
            n_jobs,
        )
        tables.append(t)
        curves.append(c)
    table = (
        pd.concat(tables, ignore_index=True)
        .sort_values(["variable", "q_value", "taxon"], kind="mergesort")
        .reset_index(drop=True)
        if tables
        else pd.DataFrame(columns=NICHE_COLUMNS)
    )
    curve_table = (
        pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=CURVE_COLUMNS)
    )
    params: dict[str, object] = {
        "smoothing": smoothing,
        "test": chosen,
        "n_permutations": n_permutations if chosen == "permutation" else 0,
        "n_bootstrap": n_bootstrap,
        "bootstrap_unit": "block" if blocks is not None else "sample",
        "breadth_drop": breadth_drop,
        "shape_tolerance": shape_tolerance,
        "alpha": alpha,
        "reference": used,
    }
    return NicheResult(table, curve_table, notices, params)


def fitted_curves(
    z: pd.DataFrame,
    metadata: pd.DataFrame,
    variable: str,
    *,
    covariates: Sequence[str] = (),
    smoothing: Smoothing = "reml",
    n_knots: int = 8,
    grid_size: int = 100,
    reference: Reference = "mode",
) -> pd.DataFrame:
    _validate_params(n_knots, 0, 0, 0.05, 0.95, 0.5, 0.1, max(grid_size, 20), smoothing, "f")
    if reference not in ("clr", "mode"):
        raise ConfigError("C001", f"reference must be 'clr' or 'mode': {reference}")
    _check_inputs(z, metadata, [variable], covariates)
    prep = _prepare(z, metadata, variable, [c for c in covariates if c != variable], None, n_knots)
    if isinstance(prep, Notice):
        raise DataError("E004", prep.message)
    if reference == "mode" and z.shape[1] >= MIN_REFERENCE_TAXA:
        prep = replace(prep, y=prep.y - compositional_shift(prep, smoothing)[:, None])
    design = prep.design
    fit = _fit(
        design.matrix(design.x, design.covariates), prep.y, design.penalty, design.rank, smoothing
    )
    grid = np.linspace(design.lo, design.hi, grid_size)
    curve = design.grid_matrix(grid) @ fit.beta.T
    return pd.DataFrame(
        {
            "variable": variable,
            "taxon": np.repeat(np.array(prep.taxa, dtype=object), grid.size),
            "x": np.tile(grid, len(prep.taxa)),
            "fitted": curve.T.ravel(),
        }
    )


def _as_series(
    blocks: pd.Series | Sequence[object] | np.ndarray | None, index: pd.Index
) -> pd.Series | None:
    if blocks is None:
        return None
    if isinstance(blocks, pd.Series) and blocks.index.isin(index).any():
        return blocks
    values = np.asarray(blocks, dtype=object)
    if values.shape[0] != len(index):
        raise DataError(
            "E002",
            f"blocks has {values.shape[0]} labels for {len(index)} samples",
            "give one block label per sample, in the order of the CLR table.",
        )
    return pd.Series(values, index=index)
