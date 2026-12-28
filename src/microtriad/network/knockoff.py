"""GGM knockoff filter (Li & Maathuis 2021, J. R. Stat. Soc. B 83:534–558): per taxon,
equicorrelated fixed-X knockoffs of the other taxa (Barber & Candès 2015, Ann. Stat.
43:2055–2085), signed maximum-λ lasso statistics and the graph-wide thresholds of their
Algorithm 2 with offset a and constant c_a (a = 1: c_a = 1.93, Katsevich & Sabatti 2019;
a = 0.01: c_a = 102). Row augmentation (Barber & Candès §2.1.2) when the residual degrees of
freedom are below 2(p − 1); below p − 1 + 10, Gaussian model-X knockoffs (Candès et al. 2018,
J. R. Stat. Soc. B 80:551–577) from a Ledoit–Wolf (2004) covariance, without the guarantee.
Knockoff draws are combined by averaged e-values and e-BH (Ren & Barber 2024, J. R. Stat.
Soc. B 86:122–154; Wang & Ramdas 2022, J. R. Stat. Soc. B 84:822–852). Exact linear
constraints (CLR sum to zero, constant taxa) are filled with independent Gaussian noise."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import lars_path
from threadpoolctl import threadpool_limits

from microtriad.errors import ConfigError, DataError, Notice
from microtriad.network.stability import Latent, check_inputs, condition, count_latent_factors

Rule = Literal["AND", "OR"]
RULES = ("AND", "OR")
OFFSET_CONSTANTS = {1.0: 1.93, 0.01: 102.0}
MIN_RESIDUAL_DF = 10
EQUI_SHRINK = 0.999
FILL_SHARE = 0.25
RANK_TOLERANCE = 1e-9
MAX_EXTRA_STEPS = 10
KNOCKOFF_COLUMNS = [
    "taxon_a",
    "taxon_b",
    "w_ab",
    "w_ba",
    "threshold_a",
    "threshold_b",
    "e_value",
    "draw_frequency",
    "selected",
    "target_fdr",
    "rule",
]


@dataclass
class KnockoffResult:
    edges: pd.DataFrame
    thresholds: pd.Series
    notices: list[Notice] = field(default_factory=list)
    params: dict[str, object] = field(default_factory=dict)


def _orth(a: np.ndarray) -> np.ndarray:
    if a.shape[1] == 0:
        return a
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    keep = s > RANK_TOLERANCE * max(float(s.max()), 1e-300) * max(a.shape)
    return u[:, keep]


def _sym_sqrt(a: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh((a + a.T) / 2)
    return (vecs * np.sqrt(np.clip(vals, 0.0, None))) @ vecs.T


def _equicorrelated(gram: np.ndarray) -> tuple[float, np.ndarray]:
    vals, vecs = np.linalg.eigh(gram)
    s = min(1.0, 2.0 * float(vals.min())) * EQUI_SHRINK
    return s, (vecs / vals) @ vecs.T


def _random_orthonormal(
    base: np.ndarray, rows: int, k: int, rng: np.random.Generator
) -> np.ndarray:
    g = rng.standard_normal((rows, k))
    g -= base @ (base.T @ g)
    q, _ = np.linalg.qr(g)
    return q


def _fixed_x(
    x: np.ndarray, y: np.ndarray, h: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = x.shape
    n_eff = n - h.shape[1]
    x = x / np.linalg.norm(x, axis=0)
    extra = max(0, 2 * k - n_eff)
    if extra:
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        sigma = float(np.linalg.norm(y - x @ coef)) / math.sqrt(n_eff - k)
        x = np.vstack([x, np.zeros((extra, k))])
        y = np.concatenate([y, sigma * rng.standard_normal(extra)])
        h = np.vstack([h, np.zeros((extra, h.shape[1]))])
    s, inv = _equicorrelated(x.T @ x)
    c = _sym_sqrt(2 * s * np.eye(k) - s * s * inv)
    u = _random_orthonormal(_orth(np.hstack([h, x])), len(x), k, rng)
    return x, x - s * x @ inv + u @ c, y


def _model_x(
    x: np.ndarray, corr: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    k = x.shape[1]
    s, inv = _equicorrelated(corr)
    root = _sym_sqrt(2 * s * np.eye(k) - s * s * inv)
    return x, x - s * x @ inv + rng.standard_normal(x.shape) @ root


def signed_max_statistics(x: np.ndarray, knockoffs: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = x.shape[1]
    design = np.hstack([x, knockoffs])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alphas, _, coefs = lars_path(design, y, method="lasso", max_iter=k + MAX_EXTRA_STEPS)
    nonzero = np.abs(coefs) > 0
    first = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), 0)
    entry = np.where(first > 0, alphas[np.maximum(first - 1, 0)], 0.0)
    z, zk = entry[:k], entry[k:]
    return np.maximum(z, zk) * np.sign(z - zk)


def _node_row(
    i: int,
    data: np.ndarray,
    h: np.ndarray,
    corr: np.ndarray | None,
    stream: tuple[int, ...],
) -> np.ndarray:
    rng = np.random.default_rng(stream)
    p = data.shape[1]
    others = np.delete(np.arange(p), i)
    x, y = data[:, others], data[:, i]
    row = np.zeros(p)
    with threadpool_limits(limits=1):
        if corr is None:
            x, xk, y = _fixed_x(x, y, h, rng)
        else:
            x, xk = _model_x(x, corr[np.ix_(others, others)], rng)
        row[others] = signed_max_statistics(x, xk, y)
    return row


def _node_threshold(w: np.ndarray, m: int) -> float:
    candidates = np.unique(np.abs(w[w != 0]))
    negatives = np.sort(-w[w < 0])[::-1]
    if negatives.size <= m:
        return float(candidates[0]) if candidates.size else math.inf
    above = candidates[candidates > negatives[m]]
    return float(above[0]) if above.size else math.inf


def _edge_matrix(w: np.ndarray, thresholds: np.ndarray, rule: str) -> np.ndarray:
    picked = w >= thresholds[:, None]
    np.fill_diagonal(picked, False)
    return picked & picked.T if rule == "AND" else picked | picked.T


def _check_rule(target_fdr: float, rule: str, offset: float) -> float:
    if not 0.0 < target_fdr < 1.0:
        raise ConfigError("C001", f"target_fdr must be between 0 and 1: {target_fdr}")
    if rule not in RULES:
        raise ConfigError("C001", f"rule must be AND or OR: {rule}")
    if offset not in OFFSET_CONSTANTS:
        raise ConfigError(
            "C001",
            f"offset must be one of {sorted(OFFSET_CONSTANTS)}: {offset}",
            "c_a is known only for a = 1 (1.93) and a = 0.01 (102).",
        )
    return OFFSET_CONSTANTS[offset]


def ggm_thresholds(
    w: np.ndarray,
    target_fdr: float = 0.1,
    rule: Rule = "AND",
    offset: float = 0.01,
    *,
    fallback: bool = False,
) -> np.ndarray:
    c_a = _check_rule(target_fdr, rule, offset)
    w = np.asarray(w, dtype=float)
    p = len(w)
    off = ~np.eye(p, dtype=bool)
    factor = 2.0 if rule == "AND" else 1.0
    level = factor * target_fdr / (c_a * p)
    m_max = math.floor(factor * target_fdr * (p - 1) / (2.0 * c_a) - offset + 1e-12)
    for m in range(m_max, -1, -1):
        thresholds = np.array([_node_threshold(w[i][off[i]], m) for i in range(p)])
        n_edges = int(np.triu(_edge_matrix(w, thresholds, rule), 1).sum())
        negatives = np.array([(w[i][off[i]] <= -thresholds[i]).sum() for i in range(p)])
        if np.all((offset + negatives) / max(n_edges, 1) <= level):
            return thresholds
    if fallback:
        return np.array([_node_threshold(w[i][off[i]], 0) for i in range(p)])
    return np.full(p, math.inf)


def ggm_e_values(
    w: np.ndarray, thresholds: np.ndarray, rule: Rule = "AND", offset: float = 0.01
) -> np.ndarray:
    c_a = OFFSET_CONSTANTS[offset]
    w = np.asarray(w, dtype=float)
    p = len(w)
    n_pairs = p * (p - 1) / 2
    off = ~np.eye(p, dtype=bool)
    negatives = np.array([(w[i][off[i]] <= -thresholds[i]).sum() for i in range(p)])
    picked = (w >= thresholds[:, None]) & off
    share = np.where(picked, 1.0 / (offset + negatives)[:, None], 0.0)
    if rule == "AND":
        e = 2 * n_pairs / (c_a * p) * np.minimum(share, share.T)
    else:
        e = n_pairs / (c_a * p) * (share + share.T)
    np.fill_diagonal(e, 0.0)
    return e


def e_bh(e: np.ndarray, target_fdr: float) -> np.ndarray:
    e = np.asarray(e, dtype=float)
    m = e.size
    order = np.argsort(-e, kind="stable")
    ranks = np.arange(1, m + 1)
    passed = np.flatnonzero(e[order] >= m / (target_fdr * ranks))
    out = np.zeros(m, dtype=bool)
    if passed.size:
        out[order[: passed[-1] + 1]] = True
    return out


def _null_directions(r: np.ndarray, n_eff: int) -> np.ndarray:
    n, p = r.shape
    scale = max(float(np.abs(r).max()), 1e-300)
    if n_eff > p:
        vals, vecs = np.linalg.eigh(r.T @ r)
        return vecs[:, vals <= RANK_TOLERANCE * max(float(vals.max()), 1e-300) * p]
    constant = np.linalg.norm(r, axis=0) <= RANK_TOLERANCE * scale * math.sqrt(n)
    parts = [np.eye(p)[:, constant]]
    if np.abs(r.sum(axis=1)).max() <= 1e-8 * scale * p:
        parts.append(np.ones((p, 1)) / math.sqrt(p))
    return _orth(np.hstack(parts))


def _design_basis(design: np.ndarray | None, n: int) -> np.ndarray:
    columns = np.ones((n, 1)) if design is None else np.column_stack([np.ones(n), design])
    return _orth(columns)


def _draw(
    r: np.ndarray,
    h: np.ndarray,
    null: np.ndarray,
    model_x: bool,
    seed: int,
    draw: int,
    n_jobs: int,
) -> np.ndarray:
    data = r
    if null.shape[1]:
        rng = np.random.default_rng([seed, draw, 104729])
        tau = math.sqrt(FILL_SHARE * float((r**2).sum()) / max(len(r) - h.shape[1], 1))
        g = rng.standard_normal((len(r), null.shape[1]))
        g -= h @ (h.T @ g)
        data = r + tau * g @ null.T
    corr = None
    if model_x:
        sd = data.std(axis=0)
        data = (data - data.mean(axis=0)) / sd
        cov = LedoitWolf(assume_centered=True).fit(data).covariance_
        d = np.sqrt(np.diag(cov))
        corr = cov / np.outer(d, d)
    p = r.shape[1]
    args = [(i, data, h, corr, (seed, draw, i)) for i in range(p)]
    if n_jobs == 1:
        rows = [_node_row(*a) for a in args]
    else:
        rows = Parallel(n_jobs=n_jobs)(delayed(_node_row)(*a) for a in args)
    return np.vstack(rows)


@dataclass(frozen=True)
class KnockoffStatistics:
    draws: list[np.ndarray]
    method: str
    augmented: bool
    residual_df: int
    filled_directions: int


def knockoff_statistics(
    r: np.ndarray,
    *,
    design: np.ndarray | None = None,
    n_draws: int = 1,
    seed: int = 42,
    n_jobs: int = 1,
) -> KnockoffStatistics:
    if n_draws < 1:
        raise ConfigError("C001", f"n_draws must be >= 1: {n_draws}")
    arr = np.asarray(r, dtype=float)
    dmat = None if design is None else np.asarray(design, dtype=float).reshape(len(design), -1)
    check_inputs(arr, dmat)
    n, p = arr.shape
    h = _design_basis(dmat, n)
    n_eff = n - h.shape[1]
    if n_eff < 3:
        raise DataError(
            "E004",
            f"{n_eff} residual degrees of freedom; knockoffs need at least 3",
            "add samples or condition on fewer variables.",
        )
    arr = arr - h @ (h.T @ arr)
    null = _null_directions(arr, n_eff)
    model_x = n_eff - (p - 1) < MIN_RESIDUAL_DF
    return KnockoffStatistics(
        draws=[_draw(arr, h, null, model_x, seed, d, n_jobs) for d in range(n_draws)],
        method="model_x_ledoit_wolf" if model_x else "fixed_x_equicorrelated",
        augmented=not model_x and n_eff < 2 * (p - 1),
        residual_df=n_eff,
        filled_directions=int(null.shape[1]),
    )


def select_from_statistics(
    draws: Sequence[np.ndarray],
    target_fdr: float = 0.1,
    rule: Rule = "AND",
    offset: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    _check_rule(target_fdr, rule, offset)
    thresholds = [ggm_thresholds(w, target_fdr, rule, offset) for w in draws]
    frequency = np.mean(
        [_edge_matrix(w, t, rule) for w, t in zip(draws, thresholds, strict=True)], axis=0
    )
    e = np.mean(
        [
            ggm_e_values(
                w, ggm_thresholds(w, target_fdr, rule, offset, fallback=True), rule, offset
            )
            for w in draws
        ],
        axis=0,
    )
    p = len(e)
    i, j = np.triu_indices(p, 1)
    selected = np.zeros((p, p), dtype=bool)
    selected[i, j] = e_bh(e[i, j], target_fdr)
    return selected | selected.T, e, frequency, thresholds


def knockoff_filter(
    r: pd.DataFrame | np.ndarray,
    taxa: Sequence[str] | None = None,
    *,
    design: np.ndarray | None = None,
    target_fdr: float = 0.1,
    rule: Rule = "AND",
    offset: float = 0.01,
    n_draws: int = 1,
    seed: int = 42,
    n_jobs: int = 1,
) -> KnockoffResult:
    c_a = _check_rule(target_fdr, rule, offset)
    if taxa is None:
        taxa = (
            [str(c) for c in r.columns]
            if isinstance(r, pd.DataFrame)
            else [f"x{k + 1}" for k in range(np.shape(r)[1])]
        )
    p = np.shape(r)[1]
    if len(taxa) != p:
        raise DataError("E002", f"{len(taxa)} taxon names for {p} columns")
    stats = knockoff_statistics(
        np.asarray(r, dtype=float), design=design, n_draws=n_draws, seed=seed, n_jobs=n_jobs
    )
    chosen, e, frequency, thresholds = select_from_statistics(stats.draws, target_fdr, rule, offset)
    i, j = np.triu_indices(p, 1)
    names = np.asarray(taxa, dtype=object)
    w0, t0 = stats.draws[0], thresholds[0]
    swap = names[i] > names[j]
    ia, ib = np.where(swap, j, i), np.where(swap, i, j)
    edges = (
        pd.DataFrame(
            {
                "taxon_a": names[ia],
                "taxon_b": names[ib],
                "w_ab": w0[ia, ib],
                "w_ba": w0[ib, ia],
                "threshold_a": t0[ia],
                "threshold_b": t0[ib],
                "e_value": e[i, j],
                "draw_frequency": frequency[i, j],
                "selected": chosen[i, j],
                "target_fdr": target_fdr,
                "rule": rule,
            },
            columns=KNOCKOFF_COLUMNS,
        )
        .sort_values(["taxon_a", "taxon_b"])
        .reset_index(drop=True)
    )
    per_draw = [
        int(np.triu(_edge_matrix(w, t, rule), 1).sum())
        for w, t in zip(stats.draws, thresholds, strict=True)
    ]
    n_selected = int(edges["selected"].sum())
    notices: list[Notice] = []
    if stats.method != "fixed_x_equicorrelated":
        notices.append(
            Notice(
                "W208",
                f"{stats.residual_df} residual degrees of freedom for {p} taxa "
                f"(fewer than p − 1 + {MIN_RESIDUAL_DF}): model-X knockoffs from a Ledoit–Wolf "
                "covariance; FDR control is approximate",
            )
        )
    elif stats.augmented:
        notices.append(
            Notice(
                "W208",
                f"{stats.residual_df} residual degrees of freedom for {p} taxa (fewer than "
                "2(p − 1)): knockoff rows augmented with a noise estimate (Barber & Candès 2015)",
            )
        )
    if not n_selected:
        factor = 2.0 if rule == "AND" else 1.0
        notices.append(
            Notice(
                "W208",
                f"no edge selected at FDR {target_fdr:g} ({rule} rule); the filter reports edges "
                f"only when about {math.ceil(offset * c_a * p / (factor * target_fdr))} or more "
                "pass their node thresholds",
            )
        )
    params: dict[str, object] = {
        "method": stats.method,
        "augmented": stats.augmented,
        "residual_df": stats.residual_df,
        "target_fdr": target_fdr,
        "rule": rule,
        "offset": offset,
        "c_a": c_a,
        "n_draws": n_draws,
        "edges_per_draw": per_draw,
        "filled_directions": stats.filled_directions,
        "n_selected": n_selected,
        "seed": seed,
    }
    return KnockoffResult(edges, pd.Series(t0, index=list(taxa), name="threshold"), notices, params)


def knockoff_network(
    z: pd.DataFrame | np.ndarray,
    env: pd.DataFrame | np.ndarray | None = None,
    taxa: Sequence[str] | None = None,
    *,
    n_latent: int | Literal["auto"] = 0,
    target_fdr: float = 0.1,
    rule: Rule = "AND",
    offset: float = 0.01,
    n_draws: int = 1,
    seed: int = 42,
    n_jobs: int = 1,
) -> KnockoffResult:
    if taxa is None and isinstance(z, pd.DataFrame):
        taxa = [str(c) for c in z.columns]
    zarr = np.asarray(z, dtype=float)
    earr = None if env is None else np.asarray(env, dtype=float).reshape(len(env), -1)
    check_inputs(zarr, earr)
    base = condition(zarr, earr)
    k: Latent = count_latent_factors(base, seed=seed) if n_latent == "auto" else int(n_latent)
    if isinstance(k, int) and k < 0:
        raise ConfigError("C001", f"n_latent must be >= 0 or 'auto': {n_latent}")
    parts = [] if earr is None else [earr]
    if k:
        u, _, _ = np.linalg.svd(base - base.mean(axis=0), full_matrices=False)
        parts.append(u[:, :k])
    design = np.column_stack(parts) if parts else None
    result = knockoff_filter(
        condition(zarr, earr, None, k),
        taxa,
        design=design,
        target_fdr=target_fdr,
        rule=rule,
        offset=offset,
        n_draws=n_draws,
        seed=seed,
        n_jobs=n_jobs,
    )
    result.params["n_latent"] = k
    return result


def target_fdr_edges(edges: pd.DataFrame, target: float = 0.1) -> pd.Series:
    if "fdr" not in edges.columns:
        raise DataError("E002", "the edge table has no 'fdr' column")
    if not 0.0 < target <= 1.0:
        raise ConfigError("C001", f"target must be between 0 and 1: {target}")
    return (edges["fdr"].astype(float) <= target).fillna(False).astype(bool)
