"""ANCOM-BC: analysis of compositions of microbiomes with bias correction (Lin H. & Peddada S.D.
2020, Nature Communications 11:3514). Follows ANCOMBC::ancombc 2.16: y = log(counts + 1); sample-
specific sampling fractions and taxon coefficients estimated by iterative least squares; HC0
sandwich variance; the bias of each coefficient estimated by the E-M algorithm on a three-component
Gaussian mixture (null, increased, decreased taxa) and subtracted; Wald test with the normal
distribution. Structural-zero detection is not implemented. With blocks the variance is cluster-
robust (CR1) and the test uses a t distribution with G-1 degrees of freedom."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

from microtriad.differential.design import Design, bh
from microtriad.errors import ConfigError, DataError


def iterative_mle(
    x: np.ndarray, y: np.ndarray, tol: float = 1e-5, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pinv = np.linalg.pinv(x)
    theta = np.zeros(y.shape[0])
    beta = pinv @ y
    fitted = x @ beta
    epsilon, it = 100.0, 0
    while epsilon > tol and it < max_iter:
        beta_new = pinv @ (y - theta[:, None])
        fitted = x @ beta_new
        theta_new = (y - fitted).mean(axis=1)
        epsilon = float(np.sqrt(((beta_new - beta) ** 2).sum() + ((theta_new - theta) ** 2).sum()))
        beta, theta, it = beta_new, theta_new, it + 1
    resid = y - fitted - theta[:, None]
    return beta, theta, resid


def sandwich_var(x: np.ndarray, resid: np.ndarray, clusters: np.ndarray | None) -> np.ndarray:
    n, p = x.shape
    u = np.linalg.pinv(x.T @ x) @ x.T
    if clusters is None:
        return (u**2) @ (resid**2)
    groups = np.unique(clusters)
    g = len(groups)
    var = np.zeros((p, resid.shape[1]))
    for label in groups:
        idx = clusters == label
        var += (u[:, idx] @ resid[idx]) ** 2
    return var * g / (g - 1) * (n - 1) / (n - p)


def _kappa_objective(k: float, sq: np.ndarray, nu0: np.ndarray, r: np.ndarray) -> float:
    v = nu0 + k
    return float((r * (0.5 * np.log(2 * np.pi * v) + sq / (2 * v))).sum())


def _kappa(beta: np.ndarray, nu0: np.ndarray, r: np.ndarray, center: float, x0: float) -> float:
    sq = (beta - center) ** 2
    if r.sum() <= 0:
        return x0
    upper = max(float(sq.max()), x0) * 10 + 1.0
    res = optimize.minimize_scalar(
        _kappa_objective,
        bounds=(0.0, upper),
        args=(sq, nu0, r),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(res.x)


def bias_em(
    beta: np.ndarray, var: np.ndarray, tol: float = 1e-5, max_iter: int = 100
) -> tuple[float, float, float]:
    ok = np.isfinite(beta) & np.isfinite(var)
    beta, nu0 = beta[ok], var[ok]
    if (nu0 == 0).any():
        raise DataError(
            "E002",
            "zero variances in ANCOM-BC (a taxon fitted exactly)",
            "remove constant taxa or use a more parsimonious model.",
        )
    q = np.quantile
    mid = beta[(beta >= q(beta, 0.25)) & (beta <= q(beta, 0.75))]
    delta = float(mid.mean()) if mid.size else float(beta.mean())
    low, high = beta[beta < q(beta, 0.125)], beta[beta > q(beta, 0.875)]
    l1 = float(low.mean()) if low.size else float(beta.min())
    l2 = float(high.mean()) if high.size else float(beta.max())
    k1 = float(np.var(low, ddof=1)) if low.size > 1 else 0.0
    k2 = float(np.var(high, ddof=1)) if high.size > 1 else 0.0
    k1, k2 = k1 or 1.0, k2 or 1.0
    pi0, pi1, pi2 = 0.75, 0.125, 0.125
    epsilon, it = 100.0, 0
    while epsilon > tol and it < max_iter:
        f0 = pi0 * stats.norm.pdf(beta, delta, np.sqrt(nu0))
        f1 = pi1 * stats.norm.pdf(beta, delta + l1, np.sqrt(nu0 + k1))
        f2 = pi2 * stats.norm.pdf(beta, delta + l2, np.sqrt(nu0 + k2))
        total = f0 + f1 + f2
        with np.errstate(divide="ignore", invalid="ignore"):
            r0, r1, r2 = (np.nan_to_num(f / total) for f in (f0, f1, f2))
        pi0_n, pi1_n, pi2_n = float(r0.mean()), float(r1.mean()), float(r2.mean())
        a1, a2 = nu0 + k1, nu0 + k2
        delta_n = float(
            (r0 * beta / nu0 + r1 * (beta - l1) / a1 + r2 * (beta - l2) / a2).sum()
            / (r0 / nu0 + r1 / a1 + r2 / a2).sum()
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            l1_n = min(float((r1 * (beta - delta) / a1).sum() / (r1 / a1).sum()), 0.0)
            l2_n = max(float((r2 * (beta - delta) / a2).sum() / (r2 / a2).sum()), 0.0)
        l1_n = 0.0 if np.isnan(l1_n) else l1_n
        l2_n = 0.0 if np.isnan(l2_n) else l2_n

        k1_n = _kappa(beta, nu0, r1, delta + l1, k1)
        k2_n = _kappa(beta, nu0, r2, delta + l2, k2)
        old = np.array([pi0, pi1, pi2, delta, l1, l2, k1, k2])
        new = np.array([pi0_n, pi1_n, pi2_n, delta_n, l1_n, l2_n, k1_n, k2_n])
        epsilon = float(np.sqrt(((new - old) ** 2).sum()))
        pi0, pi1, pi2, delta, l1, l2, k1, k2 = new.tolist()
        it += 1
    c1 = beta < q(beta, pi1)
    c2 = beta >= q(beta, 1 - pi2)
    c0 = ~c1 & ~c2
    nu = nu0.copy()
    nu[c1] += k1
    nu[c2] += k2
    num = np.where(c0, beta, np.where(c1, beta - l1, beta - l2)) / nu
    deno = float((1 / nu).sum())
    delta_wls = float(num.sum()) / deno
    var_delta = 1 / deno if np.isfinite(deno) and deno > 0 else 0.0
    return delta, delta_wls, var_delta


def ancombc(
    counts: pd.DataFrame,
    design: Design,
    *,
    clusters: np.ndarray | None = None,
    pseudocount: float = 1.0,
    conserve: bool = False,
    tol: float = 1e-5,
    max_iter: int = 100,
) -> pd.DataFrame:
    if pseudocount <= 0:
        raise ConfigError("C001", f"pseudocount must be positive: {pseudocount}")
    y = np.log(counts.loc[design.samples].to_numpy(dtype=float) + pseudocount)
    x = design.matrix
    beta, _, resid = iterative_mle(x, y, tol, max_iter)
    var = sandwich_var(x, resid, clusters)
    frames = []
    for j in design.tested_index:
        delta, _, var_delta = bias_em(beta[j], var[j], tol, max_iter)
        est = beta[j] - delta
        v = var[j] + var_delta + 2 * np.sqrt(var[j] * var_delta) if conserve else var[j]
        se = np.sqrt(v)
        w = est / se
        if clusters is None:
            df = np.inf
            p = 2 * stats.norm.sf(np.abs(w))
        else:
            df = float(len(np.unique(clusters)) - 1)
            p = 2 * stats.t.sf(np.abs(w), df)
        frames.append(
            pd.DataFrame(
                {
                    "taxon": counts.columns.astype(str),
                    "term": design.columns[j],
                    "effect": est / np.log(2),
                    "se": se / np.log(2),
                    "df": df,
                    "p_value": p,
                    "q_value": bh(p),
                    "bias": delta / np.log(2),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
