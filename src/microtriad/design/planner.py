"""Plasmode sample size planning: a simulator fitted to the pilot (environment effects,
latent factors, glasso support refitted without penalty) is run at each n. With blocks,
larger studies are drawn as more whole pilot blocks; with a known measurement error, the
simulated environment is observed with that error and the analysis corrects it."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import graphical_lasso
from sklearn.exceptions import ConvergenceWarning

from microtriad.io import Dataset
from microtriad.network import CONDITIONAL, NetworkResult, classify_edges, infer
from microtriad.network.infer import conditioning_design
from microtriad.network.partial import refit_on_support
from microtriad.network.stability import residualize
from microtriad.preprocess import clr, filter_prevalence

PLAN_COLUMNS = [
    "n",
    "depth_factor",
    "gradient",
    "rep",
    "true_edges",
    "called",
    "precision",
    "sensitivity",
    "latent_factors",
]


@dataclass(frozen=True)
class PilotModel:
    taxa: list[str]
    intercept: np.ndarray
    effects: np.ndarray
    design: np.ndarray
    continuous_names: list[str]
    n_continuous: int
    covariance: np.ndarray
    truth: frozenset[tuple[str, str]]
    depths: np.ndarray
    n_latent: int
    pseudocount: float = 0.5
    domains: tuple[str, ...] | None = None
    blocks: tuple[str, ...] | None = None
    error_sd: tuple[float, ...] | None = None


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _glasso_support(cov: np.ndarray, target_edges: int) -> np.ndarray:
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    p = len(corr)
    iu = np.triu_indices(p, 1)
    best, best_gap = None, np.inf
    for alpha in np.geomspace(0.9, 0.01, 30):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                _, prec = graphical_lasso(corr, alpha=alpha, max_iter=200, tol=1e-4)
        except FloatingPointError:  # pragma: no cover - ill-conditioned at small alpha
            continue
        size = int((np.abs(prec[iu]) > 1e-6).sum())
        gap = abs(size - target_edges)
        if gap < best_gap:
            best, best_gap = prec, gap
        if size > target_edges:
            break
    assert best is not None
    support = np.abs(best) > 1e-6
    np.fill_diagonal(support, False)
    return refit_on_support(cov, support)


def fit_pilot(
    data: Dataset,
    condition_on: Sequence[str],
    pilot: NetworkResult,
    *,
    min_prevalence: float = 0.2,
    pseudocount: float = 0.5,
    references: Mapping[str, str | None] | None = None,
    blocks: Sequence[object] | None = None,
    error_sd: Sequence[float] | None = None,
) -> PilotModel:
    counts, _ = filter_prevalence(data.counts, min_prevalence)
    labels = None if data.domains is None else data.domains.reindex(counts.columns)
    z = clr(counts, pseudocount, labels).to_numpy()
    design = conditioning_design(data.metadata, condition_on, references)
    x = np.column_stack([design.continuous.to_numpy(float), design.categorical.to_numpy(float)])
    full = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(full, z, rcond=None)
    residual = residualize(z, x)
    k = int(pilot.params["latent_factors"])  # type: ignore[call-overload]
    rc = residual - residual.mean(axis=0)
    u, s, vt = np.linalg.svd(rc, full_matrices=False)
    low_rank = (vt[:k].T * (s[:k] ** 2)) @ vt[:k] / len(rc) if k else np.zeros((z.shape[1],) * 2)
    remainder = rc - (u[:, :k] * s[:k]) @ vt[:k]
    cov = remainder.T @ remainder / len(rc) + 1e-6 * np.eye(z.shape[1])
    n_edges = int((pilot.edges["edge_class"] == CONDITIONAL).sum())
    theta = _glasso_support(cov, max(n_edges, 1))
    covariance = np.linalg.inv(theta) + low_rank
    taxa = [str(t) for t in counts.columns]
    iu = np.triu_indices(len(taxa), 1)
    truth = frozenset(_pair(taxa[a], taxa[b]) for a, b in zip(*iu, strict=True) if theta[a, b] != 0)
    return PilotModel(
        taxa=taxa,
        intercept=coef[0],
        effects=coef[1:],
        design=x,
        continuous_names=list(design.continuous.columns),
        n_continuous=design.continuous.shape[1],
        covariance=(covariance + covariance.T) / 2,
        truth=truth,
        depths=_depths(counts, labels),
        n_latent=k,
        pseudocount=pseudocount,
        domains=None if labels is None else tuple(str(v) for v in labels),
        blocks=None if blocks is None else tuple(str(v) for v in blocks),
        error_sd=None if error_sd is None else tuple(float(v) for v in error_sd),
    )


def _depths(counts: pd.DataFrame, labels: pd.Series | None) -> np.ndarray:
    if labels is None:
        return counts.sum(axis=1).to_numpy()[:, None]
    return np.column_stack(
        [counts.loc[:, (labels == d).to_numpy()].sum(axis=1) for d in pd.unique(labels)]
    )


def domain_labels(model: PilotModel) -> pd.Series | None:
    if model.domains is None:
        return None
    return pd.Series(model.domains, index=model.taxa, name="domain")


def simulate_from(
    model: PilotModel,
    n: int,
    *,
    depth_factor: float = 1.0,
    gradient: float = 1.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    counts, x, _ = simulate_study(model, n, depth_factor=depth_factor, gradient=gradient, seed=seed)
    return counts, x


def _draw_rows(
    model: PilotModel, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if model.blocks is None:
        rows = rng.integers(len(model.design), size=n)
        return rows, np.arange(n)
    labels = np.asarray(model.blocks)
    members = [np.flatnonzero(labels == b) for b in pd.unique(labels)]
    rows_out: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    total = 0
    while total < n:
        block = members[int(rng.integers(len(members)))]
        take = block[: n - total]
        rows_out.append(take)
        groups.append(np.full(len(take), len(groups)))
        total += len(take)
    return np.concatenate(rows_out), np.concatenate(groups)


def simulate_study(
    model: PilotModel,
    n: int,
    *,
    depth_factor: float = 1.0,
    gradient: float = 1.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows, block_ids = _draw_rows(model, n, rng)
    x = model.design[rows]
    mean = model.intercept + gradient * (x @ model.effects)
    chol = np.linalg.cholesky(model.covariance + 1e-10 * np.eye(len(model.taxa)))
    noise = rng.standard_normal((n, len(model.taxa))) @ chol.T
    log_abund = mean + noise
    groups = (
        [np.ones(len(model.taxa), dtype=bool)]
        if model.domains is None
        else [np.asarray(model.domains) == d for d in pd.unique(np.asarray(model.domains))]
    )
    depth = np.maximum(model.depths[rng.integers(len(model.depths), size=n)] * depth_factor, 1)
    counts = np.zeros((n, len(model.taxa)), dtype=np.int64)
    for g, cols in enumerate(groups):
        block = log_abund[:, cols]
        prob = np.exp(block - block.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        counts[:, cols] = [
            rng.multinomial(int(d), q) for d, q in zip(depth[:, g], prob, strict=True)
        ]
    ids = pd.Index([f"sim{i:04d}" for i in range(n)], name="sample_id")
    observed = x.copy()
    if model.error_sd is not None:
        sd = np.asarray(model.error_sd, dtype=float)
        observed[:, : len(sd)] += rng.standard_normal((n, len(sd))) * sd
    return pd.DataFrame(counts, index=ids, columns=model.taxa), observed, block_ids


def _stream(seed: int, n: int, depth_factor: float, gradient: float, rep: int) -> int:
    key = [seed, int(n), round(depth_factor * 1000), round(gradient * 1000), rep]
    seq = np.random.SeedSequence(key)
    return int(seq.generate_state(1)[0])


def plan(
    model: PilotModel,
    sizes: Sequence[int],
    *,
    reps: int = 3,
    depth_factors: Sequence[float] = (1.0,),
    gradients: Sequence[float] = (1.0,),
    n_subsamples: int = 50,
    latent_factors: int | str = "auto",
    seed: int = 42,
    n_jobs: int = 1,
    options: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    extra = dict(options or {})
    rows = []
    for n in sizes:
        for depth_factor in depth_factors:
            for gradient in gradients:
                for rep in range(reps):
                    counts, x, block_ids = simulate_study(
                        model,
                        int(n),
                        depth_factor=depth_factor,
                        gradient=gradient,
                        seed=_stream(seed, n, depth_factor, gradient, rep),
                    )
                    q = model.n_continuous
                    res = classify_edges(
                        clr(counts, model.pseudocount, domain_labels(model)),
                        x[:, :q],
                        covariates=x[:, q:] if x.shape[1] > q else None,
                        n_subsamples=n_subsamples,
                        latent_factors=latent_factors,  # type: ignore[arg-type]
                        fdr_null_sets=0,
                        attribution=False,
                        seed=seed,
                        n_jobs=n_jobs,
                        groups=None if model.blocks is None else block_ids,
                        error_sd=None if model.error_sd is None else list(model.error_sd),
                        **extra,  # type: ignore[arg-type]
                    )
                    e = res.edges[res.edges["edge_class"] == CONDITIONAL]
                    ends = zip(e["taxon_a"], e["taxon_b"], strict=True)
                    called = {_pair(str(a), str(b)) for a, b in ends}
                    hits = len(called & model.truth)
                    rows.append(
                        {
                            "n": int(n),
                            "depth_factor": depth_factor,
                            "gradient": gradient,
                            "rep": rep,
                            "true_edges": len(model.truth),
                            "called": len(called),
                            "precision": hits / len(called) if called else np.nan,
                            "sensitivity": hits / len(model.truth) if model.truth else np.nan,
                            "latent_factors": res.params["latent_factors"],
                        }
                    )
    return pd.DataFrame(rows, columns=PLAN_COLUMNS)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["n", "depth_factor", "gradient"]
    g = table.groupby(keys)
    out = g[["precision", "sensitivity"]].mean().add_suffix("_mean")
    for col in ("precision", "sensitivity"):
        out[f"{col}_q05"] = g[col].quantile(0.05)
        out[f"{col}_q95"] = g[col].quantile(0.95)
    out["reps"] = g.size()
    return out.reset_index()


def pilot_run(
    data: Dataset,
    condition_on: Sequence[str],
    *,
    min_prevalence: float = 0.2,
    pseudocount: float = 0.5,
    n_subsamples: int = 50,
    seed: int = 42,
    n_jobs: int = 1,
    references: Mapping[str, str | None] | None = None,
    options: Mapping[str, object] | None = None,
) -> NetworkResult:
    result, _ = infer(
        data,
        condition_on,
        min_prevalence=min_prevalence,
        pseudocount=pseudocount,
        n_subsamples=n_subsamples,
        seed=seed,
        n_jobs=n_jobs,
        fdr_null_sets=0,
        attribution=False,
        references=references,
        **dict(options or {}),  # type: ignore[arg-type]
    )
    return result
