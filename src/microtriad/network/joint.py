"""Sparse + low-rank precision (Chandrasekaran, Parrilo & Willsky 2012) fitted by ADMM
(Ma, Xue & Zou 2013); rank set by parallel analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOINT_MAX_TAXA = 600


@dataclass(frozen=True)
class JointFit:
    sparse: np.ndarray
    low_rank: np.ndarray
    rank: int
    alpha: float
    beta: float
    bic: float
    iterations: int


def _soft(x: np.ndarray, t: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def lvggm(
    sigma: np.ndarray,
    alpha: float,
    beta: float,
    *,
    mu: float = 1.0,
    tau: float = 0.5,
    max_iter: int = 2000,
    tol: float = 1e-5,
    start: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    p = len(sigma)
    off = ~np.eye(p, dtype=bool)
    if start is None:
        s_mat = np.diag(1.0 / np.maximum(np.diag(sigma), 1e-8))
        l_mat = np.zeros((p, p))
        lam = np.zeros((p, p))
    else:
        s_mat, l_mat, lam = (m.copy() for m in start)
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (returned below)
        a = s_mat - l_mat + mu * lam - mu * sigma
        d, u = np.linalg.eigh((a + a.T) / 2)
        r_mat = (u * ((d + np.sqrt(d**2 + 4 * mu)) / 2)) @ u.T
        g = r_mat - mu * lam
        q = s_mat - l_mat - g
        s_new = s_mat - tau * q
        s_new[off] = _soft(s_new[off], tau * mu * alpha)
        e, v = np.linalg.eigh(l_mat + tau * q)
        e = np.maximum(e - tau * mu * beta, 0.0)
        l_new = (v * e) @ v.T
        lam = lam - (r_mat - s_new + l_new) / mu
        change = max(np.abs(s_new - s_mat).max(), np.abs(l_new - l_mat).max())
        s_mat, l_mat = s_new, (l_new + l_new.T) / 2
        primal = np.abs(r_mat - s_mat + l_mat).max()
        if change < tol and primal < tol * 10:
            break
    return s_mat, l_mat, lam, it


def _rank(l_mat: np.ndarray) -> int:
    e = np.linalg.eigvalsh(l_mat)
    return int((e > 1e-4 * max(e.max(), 1e-12)).sum()) if e.max() > 1e-8 else 0


def _bic(sigma: np.ndarray, s_mat: np.ndarray, l_mat: np.ndarray, n: int) -> tuple[float, int]:
    k = _rank(l_mat)
    precision = s_mat - l_mat
    sign, logdet = np.linalg.slogdet(precision)
    if sign <= 0:
        return np.inf, k
    loglik = n / 2 * (logdet - np.trace(sigma @ precision))
    p = len(sigma)
    iu = np.triu_indices(p, 1)
    df = int((np.abs(s_mat[iu]) > 1e-8).sum()) + p + k * p - k * (k - 1) // 2
    return float(-2 * loglik + np.log(n) * df), k


def _standardized(r: np.ndarray) -> np.ndarray:
    rc = r - r.mean(axis=0)
    sd = rc.std(axis=0)
    sd[sd == 0] = 1.0
    return rc / sd


def fit_joint(r: np.ndarray, *, rank: int, max_steps: int = 30) -> JointFit:
    x = _standardized(r)
    n, p = x.shape
    sigma = x.T @ x / n
    alpha = float(np.sqrt(np.log(p) / n))
    lo, hi = np.log(1e-4), np.log(50.0)
    best: JointFit | None = None
    start = None
    for _ in range(max_steps):
        beta = float(np.exp((lo + hi) / 2))
        s_mat, l_mat, lam, it = lvggm(sigma, alpha, beta, start=start)
        start = (s_mat, l_mat, lam)
        bic, k = _bic(sigma, s_mat, l_mat, n)
        fit = JointFit(s_mat, l_mat, k, alpha, beta, bic, it)
        if best is None or abs(k - rank) < abs(best.rank - rank):
            best = fit
        if k == rank:
            return fit
        if k > rank:
            lo = np.log(beta)
        else:
            hi = np.log(beta)
    assert best is not None
    return best


def removal_map(fit: JointFit, r: np.ndarray) -> np.ndarray:
    p = r.shape[1]
    sd = (r - r.mean(axis=0)).std(axis=0)
    sd[sd == 0] = 1.0
    if fit.rank == 0:
        return np.eye(p)
    b = loadings(fit)
    s_mat = fit.sparse
    proj = np.eye(p) - b @ np.linalg.solve(b.T @ s_mat @ b, b.T @ s_mat)
    return (proj.T / sd[:, None]) * sd[None, :]


def loadings(fit: JointFit) -> np.ndarray:
    hidden = np.linalg.inv(fit.sparse - fit.low_rank) - np.linalg.inv(fit.sparse)
    e, v = np.linalg.eigh((hidden + hidden.T) / 2)
    order = np.argsort(e)[::-1][: fit.rank]
    return v[:, order] * np.sqrt(np.maximum(e[order], 0.0))


def joint_scores(fit: JointFit, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = _standardized(r)
    b = loadings(fit)
    s_mat = fit.sparse
    h = x @ s_mat @ b @ np.linalg.inv(b.T @ s_mat @ b)
    share = (b**2).sum(axis=0) / x.shape[1]
    return h, share
