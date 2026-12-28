"""Poisson log-normal transform (Aitchison & Ho 1989, Biometrika): Y_ij ~ Poisson(exp(o_ij + Z_ij)),
Z_i ~ N(X_i B, Σ), with offsets o_ij = log(sequencing depth). Variational inference with
q(Z_i) = N(M_i, diag(S²_i)) (Chiquet, Mariadassou & Robin 2018, Ann. Appl. Stat.; PLNmodels):
B and Σ have closed forms given (M, S) and are profiled out, and the evidence lower bound
J = Σ[Y∘(O+M) − exp(O+M+S²/2) − log Y!] + ½Σ log S² − (n/2) log|Σ̂| is maximised over
(M, log S²) with L-BFGS, M rescaled by √(exp(O+M+S²/2) + ω_jj) (the diagonal curvature) and
the scaling refreshed every 500 iterations. The posterior means, centred per sample (per
domain), replace the centred log-ratio: depth enters as an offset and zeros need no
pseudocount. The transform fits a diagonal Σ by default: with a full Σ̂ each posterior mean
borrows from the taxa it is correlated with, which feeds the estimated associations back into
the data the network is selected from (simulations: twice the edges, lower precision)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import OptimizeResult, minimize
from scipy.special import gammaln
from threadpoolctl import threadpool_limits

from microtriad.errors import ConfigError, DataError, Notice

OFFSETS = ("log_depth", "none")
COVARIANCES = ("full", "diagonal")
INTEGER_TOLERANCE = 1e-6
MAX_EXPONENT = 300.0
INITIAL_VARIANCE = 0.1
DEFAULT_MAX_ITER = 5000
DEFAULT_TOL = 1e-7
ROUND_ITER = 500
INNER_TOL_FACTOR = 0.01

OffsetSpec = Literal["log_depth", "none"] | np.ndarray | pd.Series | pd.DataFrame


@dataclass
class PLNFit:
    latent_means: pd.DataFrame
    latent_variances: pd.DataFrame
    coefficients: pd.DataFrame
    covariance: pd.DataFrame
    offsets: pd.DataFrame
    elbo: float
    elbo_trace: np.ndarray
    converged: bool
    iterations: int
    notices: list[Notice] = field(default_factory=list)

    @property
    def precision(self) -> pd.DataFrame:
        omega = np.linalg.inv(self.covariance.to_numpy())
        return pd.DataFrame(omega, index=self.covariance.index, columns=self.covariance.columns)

    def coordinates(self, center: bool = True, domains: pd.Series | None = None) -> pd.DataFrame:
        return latent_coordinates(self, center=center, domains=domains)


def _as_counts(counts: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    if isinstance(counts, pd.DataFrame):
        frame = counts
    else:
        arr = np.asarray(counts)
        if arr.ndim != 2:
            raise DataError("E002", f"the matrix must have 2 dimensions, got {arr.ndim}")
        frame = pd.DataFrame(
            arr,
            index=[f"sample{i + 1}" for i in range(arr.shape[0])],
            columns=[f"taxon{j + 1}" for j in range(arr.shape[1])],
        )
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise DataError("E001", "duplicate sample or taxon IDs in the count table")
    values = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if values.size == 0:
        raise DataError("E002", "the count table is empty")
    if (~np.isfinite(values) | (values < 0)).any():
        raise DataError(
            "E002",
            "negative, missing, non-numeric or infinite counts",
            "use 0 for no reads.",
        )
    if (np.abs(values - np.round(values)) > INTEGER_TOLERANCE).any():
        raise DataError(
            "E003",
            "the Poisson log-normal transform needs integer counts",
            "provide raw counts, without rarefaction or normalization, or use transform: clr.",
        )
    out = pd.DataFrame(np.round(values), index=frame.index, columns=frame.columns)
    empty_taxa = out.columns[out.sum(axis=0) == 0]
    if len(empty_taxa):
        raise DataError(
            "E002",
            f"{len(empty_taxa)} taxa have no reads in any sample: "
            + ", ".join(map(str, empty_taxa[:5])),
            "filter taxa by prevalence before the transform.",
        )
    return out


def _design(covariates: pd.DataFrame | np.ndarray | None, index: pd.Index) -> pd.DataFrame:
    n = len(index)
    intercept = pd.DataFrame({"intercept": np.ones(n)}, index=index)
    if n < 2:
        raise ConfigError(
            "C001",
            f"the Poisson log-normal model needs at least 2 samples; got {n}",
            "use transform: clr for a single sample.",
        )
    if covariates is None:
        return intercept
    if isinstance(covariates, pd.DataFrame):
        missing = index.difference(covariates.index)
        if len(missing):
            raise DataError(
                "E002",
                f"{len(missing)} samples have no covariate row: "
                + ", ".join(map(str, missing[:5])),
            )
        frame = pd.get_dummies(covariates.loc[index], drop_first=True, dtype=float)
    else:
        arr = np.asarray(covariates, dtype=float).reshape(len(covariates), -1)
        if arr.shape[0] != n:
            raise DataError("E002", f"{arr.shape[0]} covariate rows for {n} samples")
        frame = pd.DataFrame(
            arr, index=index, columns=[f"covariate{k + 1}" for k in range(arr.shape[1])]
        )
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DataError("E002", "missing or infinite covariate values")
    keep = [c for c in frame.columns if np.ptp(frame[c].to_numpy(dtype=float)) > 0]
    design = pd.concat([intercept, frame[keep].astype(float)], axis=1)
    if np.linalg.matrix_rank(design.to_numpy()) < design.shape[1]:
        raise ConfigError(
            "C001",
            "the covariates are collinear (the design matrix is not of full rank)",
            "drop redundant covariates.",
        )
    if design.shape[1] >= n:
        raise ConfigError(
            "C001",
            f"{design.shape[1]} covariate columns for {n} samples",
            "use fewer covariates or more samples.",
        )
    return design


def _domain_labels(domains: pd.Series | None, columns: pd.Index) -> np.ndarray | None:
    if domains is None:
        return None
    labels = domains.reindex(columns).to_numpy()
    if pd.isna(labels).any():
        raise DataError("E002", "every taxon needs a domain when domains are given")
    return labels


def _offsets(counts: pd.DataFrame, offsets: OffsetSpec, labels: np.ndarray | None) -> pd.DataFrame:
    y = counts.to_numpy()
    n, p = y.shape
    if isinstance(offsets, str):
        if offsets not in OFFSETS:
            raise ConfigError("C001", f"unknown offsets '{offsets}'", f"use one of {OFFSETS}.")
        if offsets == "none":
            o = np.zeros((n, p))
        else:
            groups = (
                [np.ones(p, dtype=bool)]
                if labels is None
                else [labels == d for d in pd.unique(labels)]
            )
            o = np.empty((n, p))
            for cols in groups:
                depth = y[:, cols].sum(axis=1)
                if (depth <= 0).any():
                    bad = counts.index[depth <= 0]
                    raise DataError(
                        "E002",
                        f"{len(bad)} samples have no reads"
                        + ("" if labels is None else " in a domain")
                        + ": "
                        + ", ".join(map(str, bad[:5])),
                        "filter samples by depth before the transform.",
                    )
                o[:, cols] = np.log(depth)[:, None]
    else:
        if isinstance(offsets, pd.DataFrame):
            arr = offsets.reindex(index=counts.index, columns=counts.columns).to_numpy(float)
        elif isinstance(offsets, pd.Series):
            arr = offsets.reindex(counts.index).to_numpy(float)
        else:
            arr = np.asarray(offsets, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape not in ((n, 1), (n, p)):
            raise DataError("E002", f"offsets of shape {arr.shape} for {n} samples × {p} taxa")
        if not np.isfinite(arr).all():
            raise DataError("E002", "missing or infinite offsets")
        o = np.broadcast_to(arr, (n, p)).copy()
    return pd.DataFrame(o, index=counts.index, columns=counts.columns)


class _Objective:
    def __init__(self, y: np.ndarray, o: np.ndarray, x: np.ndarray, diagonal: bool = False) -> None:
        self.y = y
        self.diagonal = diagonal
        self.o = o
        self.n, self.p = y.shape
        self.q = np.linalg.qr(x)[0]
        self.scale = float(self.n * self.p)
        self.constant = float((y * o).sum() - gammaln(y + 1).sum())

    def split(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = self.n * self.p
        return theta[:size].reshape(self.n, self.p), theta[size:].reshape(self.n, self.p)

    def covariance(self, m: np.ndarray, s2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = m - self.q @ (self.q.T @ m)
        if self.diagonal:
            return r, np.diag((r * r).mean(axis=0) + s2.mean(axis=0))
        sigma = (r.T @ r) / self.n
        sigma[np.diag_indices(self.p)] += s2.mean(axis=0)
        return r, sigma

    def inverse(self, sigma: np.ndarray) -> tuple[float, np.ndarray]:
        if self.diagonal:
            variances = np.diag(sigma)
            if (variances <= 0).any():
                raise np.linalg.LinAlgError("non-positive variance")
            return float(np.log(variances).sum()), np.diag(1.0 / variances)
        factor = cho_factor(sigma, lower=True, check_finite=False)
        logdet = 2.0 * float(np.log(np.diag(factor[0])).sum())
        return logdet, cho_solve(factor, np.eye(self.p), check_finite=False)

    def elbo(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        m, t = self.split(theta)
        s2 = np.exp(t)
        a = np.exp(np.minimum(self.o + m + s2 / 2, MAX_EXPONENT))
        r, sigma = self.covariance(m, s2)
        logdet, omega = self.inverse(sigma)
        omega_diag = np.diag(omega)
        value = (
            self.constant
            + float((self.y * m).sum() - a.sum())
            + 0.5 * float(t.sum())
            - 0.5 * self.n * logdet
        )
        grad_m = self.y - a - (r * omega_diag if self.diagonal else r @ omega)
        grad_t = 0.5 - 0.5 * s2 * (a + omega_diag)
        return value, np.concatenate([grad_m.ravel(), grad_t.ravel()])

    def weights(self, m: np.ndarray, t: np.ndarray) -> np.ndarray:
        s2 = np.exp(t)
        a = np.exp(np.minimum(self.o + m + s2 / 2, MAX_EXPONENT))
        omega = self.inverse(self.covariance(m, s2)[1])[1]
        return np.sqrt(a + np.diag(omega))

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            value, grad = self.elbo(theta)
        except (np.linalg.LinAlgError, ValueError):
            return np.inf, np.zeros_like(theta)
        return -value / self.scale, -grad / self.scale


def _scaled(
    theta: np.ndarray, objective: _Objective, anchor: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray]:
    size = anchor.size
    u = theta[:size].reshape(anchor.shape)
    value, grad = objective(np.concatenate([(anchor + u / w).ravel(), theta[size:]]))
    grad[:size] = (grad[:size].reshape(anchor.shape) / w).ravel()
    return value, grad


def _maximise(
    objective: _Objective, m: np.ndarray, t: np.ndarray, max_iter: int, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    size = m.size
    trace = [objective.elbo(np.concatenate([m.ravel(), t.ravel()]))[0]]
    used = 0
    converged = False
    while used < max_iter and not converged:
        w = objective.weights(m, t)
        anchor = m.copy()
        start = trace[-1]

        def record(intermediate_result: OptimizeResult) -> None:
            trace.append(-float(intermediate_result.fun) * objective.scale)

        budget = min(ROUND_ITER, max_iter - used)
        result = minimize(
            _scaled,
            np.concatenate([np.zeros(size), t.ravel()]),
            args=(objective, anchor, w),
            jac=True,
            method="L-BFGS-B",
            callback=record,
            options={
                "maxiter": budget,
                "maxfun": 2 * budget,
                "ftol": tol * INNER_TOL_FACTOR,
                "gtol": 0.0,
                "maxcor": 20,
            },
        )
        used += max(int(result.nit), 1)
        m = anchor + result.x[:size].reshape(anchor.shape) / w
        t = result.x[size:].reshape(anchor.shape)
        trace.append(-float(result.fun) * objective.scale)
        converged = abs(trace[-1] - start) / max(abs(trace[-1]), 1.0) <= tol
    return m, t, np.asarray(trace, dtype=float), used, converged


def pln_fit(
    counts: pd.DataFrame | np.ndarray,
    covariates: pd.DataFrame | np.ndarray | None = None,
    offsets: OffsetSpec = "log_depth",
    *,
    domains: pd.Series | None = None,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
    n_jobs: int = 1,
    covariance: Literal["full", "diagonal"] = "full",
) -> PLNFit:
    if max_iter < 1:
        raise ConfigError("C001", f"max_iter must be >= 1: {max_iter}")
    if not 0 < tol < 1:
        raise ConfigError("C001", f"tol must be between 0 and 1: {tol}")
    if covariance not in COVARIANCES:
        raise ConfigError(
            "C001", f"unknown covariance '{covariance}'", f"use one of {COVARIANCES}."
        )
    if n_jobs == 0 or n_jobs < -1:
        raise ConfigError("C001", f"n_jobs must be -1 or >= 1: {n_jobs}")
    frame = _as_counts(counts)
    labels = _domain_labels(domains, frame.columns)
    design = _design(covariates, frame.index)
    offset = _offsets(frame, offsets, labels)
    y = frame.to_numpy()
    o = offset.to_numpy()
    x = design.to_numpy()
    n, p = y.shape
    objective = _Objective(y, o, x, diagonal=covariance == "diagonal")

    with threadpool_limits(limits=None if n_jobs == -1 else n_jobs, user_api="blas"):
        m, t, history, iterations, converged = _maximise(
            objective, np.log1p(y) - o, np.full((n, p), np.log(INITIAL_VARIANCE)), max_iter, tol
        )
        s2 = np.exp(t)
        value = objective.elbo(np.concatenate([m.ravel(), t.ravel()]))[0]
    notices: list[Notice] = []
    if not converged:
        recent = history[-min(len(history), 11)]
        gain = abs(history[-1] - recent) / max(abs(history[-1]), 1.0)
        notices.append(
            Notice(
                "W308",
                f"the Poisson log-normal fit did not converge within {max_iter} iterations "
                f"(relative ELBO change over the last 10 iterations {gain:.2e}); results come "
                "from the last iterate",
            )
        )
    sigma = objective.covariance(m, s2)[1]
    b = np.linalg.lstsq(x, m, rcond=None)[0]
    taxa = frame.columns
    return PLNFit(
        latent_means=pd.DataFrame(m, index=frame.index, columns=taxa),
        latent_variances=pd.DataFrame(s2, index=frame.index, columns=taxa),
        coefficients=pd.DataFrame(b, index=design.columns, columns=taxa),
        covariance=pd.DataFrame(sigma, index=taxa, columns=taxa),
        offsets=offset,
        elbo=float(value),
        elbo_trace=history,
        converged=converged,
        iterations=iterations,
        notices=notices,
    )


def latent_coordinates(
    fit: PLNFit, center: bool = True, domains: pd.Series | None = None
) -> pd.DataFrame:
    m = fit.latent_means
    if not center:
        return m.copy()
    values = m.to_numpy()
    labels = _domain_labels(domains, m.columns)
    out = np.empty_like(values)
    groups = (
        [np.ones(values.shape[1], dtype=bool)]
        if labels is None
        else [labels == d for d in pd.unique(labels)]
    )
    for cols in groups:
        out[:, cols] = values[:, cols] - values[:, cols].mean(axis=1, keepdims=True)
    return pd.DataFrame(out, index=m.index, columns=m.columns)


def pln_transform(
    counts: pd.DataFrame | np.ndarray,
    covariates: pd.DataFrame | np.ndarray | None = None,
    offsets: OffsetSpec = "log_depth",
    *,
    domains: pd.Series | None = None,
    center: bool = True,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
    n_jobs: int = 1,
    covariance: Literal["full", "diagonal"] = "diagonal",
) -> pd.DataFrame:
    fit = pln_fit(
        counts,
        covariates,
        offsets,
        domains=domains,
        max_iter=max_iter,
        tol=tol,
        n_jobs=n_jobs,
        covariance=covariance,
    )
    return latent_coordinates(fit, center=center, domains=domains)
