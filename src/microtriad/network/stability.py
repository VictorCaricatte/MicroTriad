"""Stability selection with StARS (Liu, Roeder & Wasserman 2010): subsamples of size
min(0.8n, 10√n), monotone instability D(λ), smallest λ with D ≤ β.
Environment removed by regression inside each subsample; measurement error by the
moment correction of the conditional covariance (Carroll et al. 2006), projected to
the PSD cone. Latent factors: parallel analysis with a 1.5× margin over the 99% null
and a bias-corrected population eigenvalue ≥ 4 (Baik & Silverstein 2006)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import SplineTransformer

from microtriad.errors import ConfigError, DataError
from microtriad.network.neighborhood import (
    State,
    neighborhood_path,
    neighborhood_selection,
    standardize,
)

DEFAULT_LAMBDAS = np.geomspace(0.6, 0.05, 25)
MIN_BLOCKS = 10


@dataclass(frozen=True)
class StabilityResult:
    frequencies: np.ndarray
    lambda_: float
    lambdas: np.ndarray
    instability: np.ndarray
    stable: bool


SCHEMES = ("stars", "complementary")


def subsample_size(n: int, scheme: str = "stars") -> int:
    if scheme == "complementary":
        return n // 2
    return int(min(0.8 * n, 10 * np.sqrt(n)))


def _halves(units: list[np.ndarray], rng: np.random.Generator, count: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    while len(out) < count:
        order = rng.permutation(len(units))
        half = len(units) // 2
        for part in (order[:half], order[half : 2 * half]):
            out.append(np.sort(np.concatenate([units[u] for u in part])))
    return out[:count]


def draw_subsamples(
    n: int,
    n_subsamples: int = 100,
    *,
    seed: int = 42,
    groups: Sequence[object] | np.ndarray | None = None,
    scheme: str = "stars",
) -> list[np.ndarray]:
    if n_subsamples < 1:
        raise ConfigError("C001", f"n_subsamples must be >= 1: {n_subsamples}")
    if scheme not in SCHEMES:
        raise ConfigError("C001", f"unknown subsampling scheme: {scheme}")
    rng = np.random.default_rng(seed)
    m = subsample_size(n, scheme)
    if groups is None:
        if scheme == "complementary":
            return _halves([np.array([i]) for i in range(n)], rng, n_subsamples)
        return [rng.choice(n, m, replace=False) for _ in range(n_subsamples)]

    labels = np.asarray(groups)
    if len(labels) != n:
        raise DataError("E002", f"{len(labels)} block labels for {n} samples")
    blocks = [np.flatnonzero(labels == g) for g in dict.fromkeys(labels.tolist())]
    if len(blocks) < MIN_BLOCKS:
        raise ConfigError(
            "C001",
            f"block subsampling needs at least {MIN_BLOCKS} blocks; found {len(blocks)}",
            "use block subsampling only for repeated measures (e.g. animal or plot); "
            "for a few sites, include the site as an environmental covariate instead.",
        )
    if scheme == "complementary":
        return _halves(blocks, rng, n_subsamples)
    out = []
    for _ in range(n_subsamples):
        chosen: list[np.ndarray] = []
        size = 0
        for b in rng.permutation(len(blocks)):
            if size >= m:
                break
            chosen.append(blocks[b])
            size += len(blocks[b])
        out.append(np.sort(np.concatenate(chosen)))
    return out


SPLINE_DF = 4


def spline_basis(
    env: np.ndarray, df: int = SPLINE_DF, names: Sequence[str] | None = None
) -> np.ndarray:
    env = np.asarray(env, dtype=float).reshape(len(env), -1)
    if df < 3:
        raise ConfigError("C001", f"spline_df must be at least 3: {df}")
    labels = list(names) if names is not None else [f"column {k}" for k in range(env.shape[1])]
    for label, column in zip(labels, env.T, strict=True):
        distinct = np.unique(column).size
        if distinct <= df:
            raise ConfigError(
                "C001",
                f"'{label}' has {distinct} distinct values, too few for a spline with {df} "
                "degrees of freedom",
                "use response: linear, lower spline_df or leave the variable out.",
            )
    transformer = SplineTransformer(n_knots=df - 1, degree=3, knots="quantile", include_bias=False)
    return transformer.fit_transform(env)


def residualize(z: np.ndarray, env: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(env)), env])
    coef, *_ = np.linalg.lstsq(design, z, rcond=None)
    return z - design @ coef


MAX_LATENT = 10
_RELIABILITY_FLOOR = 0.05


def true_covariance(s_ww: np.ndarray, error_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Covariance of the error-free variables, S_ww - diag(error_var), with its eigenvalues
    floored at a share of the smallest eigenvalue of S_ww; returns it and its inverse."""
    vals, vecs = np.linalg.eigh(s_ww - np.diag(error_var))
    vals = np.maximum(vals, _RELIABILITY_FLOOR * np.linalg.eigvalsh(s_ww).min())
    return (vecs * vals) @ vecs.T, (vecs / vals) @ vecs.T


def corrected_pseudodata(z: np.ndarray, env: np.ndarray, error_var: np.ndarray) -> np.ndarray:
    m = len(z)
    zc, wc = z - z.mean(axis=0), env - env.mean(axis=0)
    varying = wc.std(axis=0) > 0
    wc, error_var = wc[:, varying], np.asarray(error_var, dtype=float)[varying]
    s_zz, s_zw, s_ww = zc.T @ zc / m, zc.T @ wc / m, wc.T @ wc / m
    _, s_xx_inv = true_covariance(s_ww, error_var)
    s_cond = s_zz - s_zw @ s_xx_inv @ s_zw.T
    vals, vecs = np.linalg.eigh((s_cond + s_cond.T) / 2)
    keep = vals > 1e-10 * max(vals.max(), 1e-300)
    rank = int(keep.sum())
    rows = rank + 1
    basis = np.zeros((rows, rows))
    basis[:, 0] = 1.0
    basis[1:, 1:] = np.eye(rank)
    helmert = np.linalg.qr(basis)[0][:, 1:]
    return np.sqrt(rows) * helmert @ (vecs[:, keep] * np.sqrt(vals[keep])).T


Latent = int | np.ndarray


def remove_factors(r: np.ndarray, k: Latent) -> np.ndarray:
    if isinstance(k, np.ndarray):
        return (r - r.mean(axis=0)) @ k
    if k <= 0:
        return r
    rc = r - r.mean(axis=0)
    u, _, _ = np.linalg.svd(rc, full_matrices=False)
    uk = u[:, :k]
    return rc - uk @ (uk.T @ rc)


MIN_FACTOR_STRENGTH = 1.5
MIN_FACTOR_EIGENVALUE = 4.0


def population_eigenvalue(sample: np.ndarray, gamma: float) -> np.ndarray:
    lam = np.asarray(sample, dtype=float)
    b = lam + 1 - gamma
    disc = b**2 - 4 * lam
    with np.errstate(invalid="ignore"):
        ell = (b + np.sqrt(disc)) / 2
    return np.where((lam > (1 + np.sqrt(gamma)) ** 2) & (disc >= 0), ell, np.nan)


def count_latent_factors(
    r: np.ndarray,
    *,
    n_permutations: int = 100,
    quantile: float = 0.99,
    max_factors: int = MAX_LATENT,
    min_strength: float = MIN_FACTOR_STRENGTH,
    min_eigenvalue: float = MIN_FACTOR_EIGENVALUE,
    seed: int = 42,
) -> int:
    rs = standardize(np.asarray(r, dtype=float))
    n, p = rs.shape
    observed = np.linalg.svd(rs, compute_uv=False) ** 2
    rng = np.random.default_rng(seed)
    null = np.empty((n_permutations, len(observed)))
    for b in range(n_permutations):
        shuffled = np.column_stack([rng.permutation(col) for col in rs.T])
        null[b] = np.linalg.svd(shuffled, compute_uv=False) ** 2
    strong = observed >= min_strength * np.quantile(null, quantile, axis=0)
    with np.errstate(invalid="ignore"):
        strong &= population_eigenvalue(observed / n, p / n) >= min_eigenvalue
    k = len(strong) if strong.all() else int(np.argmin(strong))
    return min(k, max_factors)


def condition(
    z: np.ndarray,
    env: np.ndarray | None,
    error_var: np.ndarray | None = None,
    n_latent: Latent = 0,
) -> np.ndarray:
    if env is None:
        r = z
    elif error_var is None:
        r = residualize(z, env)
    else:
        r = corrected_pseudodata(z, env, error_var)
    return remove_factors(r, n_latent)


def select_edges(
    z: np.ndarray,
    env: np.ndarray | None,
    lambdas: np.ndarray,
    error_var: np.ndarray | None = None,
    n_latent: Latent = 0,
) -> np.ndarray:
    return neighborhood_selection(condition(z, env, error_var, n_latent), lambdas)


def _select_resume(
    z: np.ndarray,
    env: np.ndarray | None,
    lambdas: np.ndarray,
    error_var: np.ndarray | None,
    n_latent: Latent,
    state: State | None,
) -> tuple[np.ndarray, State]:
    return neighborhood_path(condition(z, env, error_var, n_latent), lambdas, state)


FIRST_CHUNK = 12
CHUNK = 3


def check_inputs(z: np.ndarray, env: np.ndarray | None) -> None:
    if z.ndim != 2 or z.shape[1] < 2:
        raise DataError("E002", f"the CLR matrix must have shape (samples, taxa ≥ 2): {z.shape}")
    if not np.isfinite(z).all():
        raise DataError("E002", "the CLR matrix has missing or infinite values")
    if env is not None:
        if env.shape[0] != z.shape[0]:
            raise DataError(
                "E002",
                f"the environment has {env.shape[0]} samples and the abundance {z.shape[0]}",
            )
        if not np.isfinite(env).all():
            raise DataError(
                "E002",
                "environmental variables have missing values",
                "remove the samples without measurements or drop the variable.",
            )


def selection_frequencies(
    z: np.ndarray,
    env: np.ndarray | None = None,
    *,
    lambdas: np.ndarray | None = None,
    subsamples: Sequence[np.ndarray] | None = None,
    n_subsamples: int = 100,
    beta: float = 0.05,
    seed: int = 42,
    error_var: np.ndarray | None = None,
    n_latent: Latent = 0,
    n_jobs: int = 1,
    full_path: bool = False,
) -> StabilityResult:
    z = np.asarray(z, dtype=float)
    env = None if env is None else np.asarray(env, dtype=float).reshape(len(env), -1)
    check_inputs(z, env)
    if not 0 < beta < 0.5:
        raise ConfigError("C001", f"StARS beta must be between 0 and 0.5: {beta}")
    lam = np.sort(np.asarray(DEFAULT_LAMBDAS if lambdas is None else lambdas, float))[::-1]
    if subsamples is None:
        subsamples = draw_subsamples(len(z), n_subsamples, seed=seed)

    p = z.shape[1]
    n_sub = len(subsamples)
    iu = np.triu_indices(p, 1)
    total = np.zeros((len(lam), p, p), dtype=np.uint16 if n_sub < 2**16 else np.int32)
    raw_instability = np.full(len(lam), np.nan)
    states: list[State | None] = [None] * n_sub
    start = 0
    while start < len(lam):
        stop = len(lam) if full_path else min(start + (CHUNK if start else FIRST_CHUNK), len(lam))
        chunk = lam[start:stop]
        args = [
            (z[s], None if env is None else env[s], chunk, error_var, n_latent, states[b])
            for b, s in enumerate(subsamples)
        ]
        if n_jobs == 1:
            results = (_select_resume(*a) for a in args)
        else:
            results = Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_select_resume)(*a) for a in args
            )
        for b, (sel, state) in enumerate(results):
            total[start:stop] += sel
            states[b] = state
        for k in range(start, stop):
            f = total[k][iu] / n_sub
            raw_instability[k] = float((2 * f * (1 - f)).mean())
        start = stop
        if raw_instability[:stop].max() > beta:
            break
    instability = np.fmax.accumulate(raw_instability)
    instability[np.isnan(raw_instability)] = np.nan
    n_stable = int((instability <= beta).sum())
    k = max(n_stable - 1, 0)
    return StabilityResult(
        frequencies=total[k] / n_sub,
        lambda_=float(lam[k]),
        lambdas=lam,
        instability=instability,
        stable=n_stable > 0,
    )
