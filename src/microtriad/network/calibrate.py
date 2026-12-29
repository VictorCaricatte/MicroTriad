"""Empirical FDR: null data = fitted part + residuals permuted per taxon within blocks,
solved at the observed λ on the same subsamples. Measures sampling noise only.

With measurement error (decision D69) the fitted part is built on error-free variables drawn to
match the error model, X* = E[X | W] + V with Cov(X*) = Cov(X*, W) = S_xx (regression calibration
plus the variance it removes), times the corrected coefficients S_xx⁻¹ S_xz. The corrected
conditioning then removes it exactly, as it removes the environment from the observed data; a
fitted part linear in W would be over-corrected and leave spurious edges in the null."""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np
from joblib import Parallel, delayed

from microtriad.network.stability import (
    Latent,
    remove_factors,
    residualize,
    select_edges,
    true_covariance,
)


def _permute_within(
    r: np.ndarray, groups: np.ndarray | None, streams: Sequence[np.random.Generator]
) -> np.ndarray:
    out = np.empty_like(r)
    blocks = (
        [np.arange(len(r))]
        if groups is None
        else [np.flatnonzero(groups == g) for g in np.unique(groups)]
    )
    for j, rng in enumerate(streams):
        for rows in blocks:
            out[rows, j] = r[rows[rng.permutation(len(rows))], j]
    return out


def _error_free_fit(
    z: np.ndarray, env: np.ndarray, error_var: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Fitted environmental part of z on error-free variables drawn to match the error model."""
    m = len(z)
    zc, wc = z - z.mean(axis=0), env - env.mean(axis=0)
    varying = wc.std(axis=0) > 0
    wc, ev = wc[:, varying], np.asarray(error_var, dtype=float)[varying]
    s_ww, s_wz = wc.T @ wc / m, wc.T @ zc / m
    s_xx, s_xx_inv = true_covariance(s_ww, ev)
    calibrated = wc @ np.linalg.solve(s_ww, s_xx)
    rest = s_xx - s_xx @ np.linalg.solve(s_ww, s_xx)
    vals, vecs = np.linalg.eigh((rest + rest.T) / 2)
    draw = rng.standard_normal((m, len(vals))) * np.sqrt(np.maximum(vals, 0.0)) @ vecs.T
    return z.mean(axis=0) + (calibrated + draw) @ (s_xx_inv @ s_wz)


def null_data(
    z: np.ndarray,
    env: np.ndarray,
    n_latent: Latent,
    seed: Sequence[int],
    keys: Sequence[str],
    groups: np.ndarray | None = None,
    error_var: np.ndarray | None = None,
) -> np.ndarray:
    plain = residualize(z, env)
    residual = remove_factors(plain, n_latent)
    fitted = z - residual
    if error_var is not None and np.any(np.asarray(error_var) > 0):
        factors = plain - residual
        rng = np.random.default_rng([*seed, zlib.crc32(b"error-free")])
        fitted = _error_free_fit(z, env, error_var, rng) + factors
    streams = [np.random.default_rng([*seed, zlib.crc32(k.encode())]) for k in keys]
    return fitted + _permute_within(residual, groups, streams)


def _final_selection(
    z: np.ndarray,
    env: np.ndarray,
    path: np.ndarray,
    error_var: np.ndarray | None,
    n_latent: Latent,
) -> np.ndarray:
    return select_edges(z, env, path, error_var, n_latent)[-1]


def null_frequencies(
    z: np.ndarray,
    env: np.ndarray,
    *,
    lambda_: float,
    subsamples: Sequence[np.ndarray],
    n_sets: int,
    lambdas: np.ndarray | None = None,
    error_var: np.ndarray | None = None,
    n_latent: Latent = 0,
    groups: Sequence[object] | np.ndarray | None = None,
    seed: int = 42,
    keys: Sequence[str] | None = None,
    n_jobs: int = 1,
) -> np.ndarray:
    grid = np.asarray([lambda_] if lambdas is None else lambdas, dtype=float)
    path = np.sort(grid[grid >= lambda_])[::-1]
    if path.size == 0 or path[-1] != lambda_:
        path = np.append(path, lambda_)
    labels = None if groups is None else np.asarray(groups)
    names = [str(k) for k in (keys if keys is not None else range(z.shape[1]))]
    nulls = [
        null_data(z, env, n_latent, (seed, 7919, b), names, labels, error_var)
        for b in range(n_sets)
    ]
    jobs = [(b, s) for b in range(n_sets) for s in subsamples]
    if n_jobs == 1:
        results = (
            _final_selection(nulls[b][s], env[s], path, error_var, n_latent) for b, s in jobs
        )
    else:
        results = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_final_selection)(nulls[b][s], env[s], path, error_var, n_latent)
            for b, s in jobs
        )
    p = z.shape[1]
    totals = np.zeros((n_sets, p, p), dtype=np.int32)
    for (b, _), sel in zip(jobs, results, strict=True):
        totals[b] += sel
    iu = np.triu_indices(p, 1)
    return totals[:, iu[0], iu[1]] / len(subsamples)


def fdr_curve(observed: np.ndarray, null: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    obs = np.array([(observed >= t).sum() for t in thresholds], dtype=float)
    exp = np.array([(null >= t).sum(axis=1).mean() for t in thresholds], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        fdr = np.where(obs > 0, exp / obs, 0.0)
    return np.minimum(fdr, 1.0)


def q_values(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    grid = np.unique(np.concatenate([observed, null.ravel()]))
    grid = grid[grid > 0]
    if grid.size == 0:
        return np.ones_like(observed, dtype=float)
    fdr = fdr_curve(observed, null, grid)
    q_grid = np.minimum.accumulate(fdr)
    idx = np.searchsorted(grid, observed, side="right") - 1
    return np.where(idx >= 0, q_grid[np.clip(idx, 0, None)], 1.0)
