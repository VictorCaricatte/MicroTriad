"""Unpenalized Gaussian MLE on the selected support (covariance selection; Dempster 1972).
Partial correlation = −θij / √(θii θjj)."""

from __future__ import annotations

import numpy as np

RIDGE = 1e-4


def refit_on_support(cov: np.ndarray, support: np.ndarray, *, iters: int = 100) -> np.ndarray:
    p = len(cov)
    w = cov.copy()
    neighbors = [np.flatnonzero(support[j] & (np.arange(p) != j)) for j in range(p)]
    for _ in range(iters):
        change = 0.0
        for j in range(p):
            nb = neighbors[j]
            if nb.size:
                sol = np.linalg.solve(w[np.ix_(nb, nb)], cov[nb, j])
                w12 = w[:, nb] @ sol
            else:
                w12 = np.zeros(p)
            w12[j] = w[j, j]
            change = max(change, float(np.abs(w12 - w[:, j]).max()))
            w[:, j] = w12
            w[j, :] = w12
        if change < 1e-6:
            break
    theta = np.linalg.inv(w)
    theta[~(support | np.eye(p, dtype=bool))] = 0.0
    return (theta + theta.T) / 2


def partial_correlations(r: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    p = r.shape[1]
    out = np.full(len(i), np.nan)
    if not len(i):
        return out
    rc = r - r.mean(axis=0)
    sd = rc.std(axis=0)
    sd[sd == 0] = 1.0
    rs = rc / sd
    corr = rs.T @ rs / len(rs) + RIDGE * np.eye(p)
    support = np.zeros((p, p), dtype=bool)
    support[i, j] = support[j, i] = True
    theta = refit_on_support(corr, support)
    d = np.sqrt(np.diag(theta))
    return -theta[i, j] / (d[i] * d[j])
