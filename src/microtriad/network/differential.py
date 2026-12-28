"""Differential networks between two groups: neighbourhood selection (Meinshausen & Bühlmann
2006) on data centred and regressed on the environment within each group (so mean and
response differences do not leak into permuted groups), at one λ chosen by StARS (Liu, Roeder
& Wasserman 2010) on the pooled residuals and held fixed across permutations; selection
frequencies on equal-size within-group subsamples; d = f1 − f2; null from permuting labels within
blocks, or whole blocks when the group is constant within them (Gill, Datta & Datta 2010, BMC
Bioinformatics 11:95). Per-edge permutation p-values (Phipson & Smyth 2010). FDR: pooled
permutation estimate (Tusher, Tibshirani & Chu 2001, PNAS 98:5116) in which only edges with
p > 0.5 contribute null exceedances, scaled by 2 (Storey 2002, J. R. Stat. Soc. B 64:479), or
Benjamini–Hochberg (1995). Signs from support-restricted Gaussian MLE partial correlations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.errors import ConfigError, DataError, Notice
from microtriad.network.partial import partial_correlations
from microtriad.network.stability import (
    MIN_BLOCKS,
    check_inputs,
    condition,
    count_latent_factors,
    residualize,
    select_edges,
    selection_frequencies,
    subsample_size,
)

GAINED = "gained"
LOST = "lost"
CONSERVED = "conserved"
SIGN_CHANGE = "sign_change"
INDETERMINATE = "indeterminate"
CHANGE_CLASSES = (GAINED, LOST, CONSERVED, SIGN_CHANGE, INDETERMINATE)
FDR_METHODS = ("pooled", "bh")
MIN_GROUP_SIZE = 8
NULL_P_CUTOFF = 0.5
TIE = 1e-12
SMALL_GROUP = 20
DIFFERENTIAL_COLUMNS = [
    "taxon_a",
    "taxon_b",
    "freq_group_1",
    "freq_group_2",
    "difference",
    "p_value",
    "q_value",
    "change",
    "group_1",
    "group_2",
    "partial_corr_group_1",
    "partial_corr_group_2",
]


@dataclass
class DifferentialNetworkResult:
    edges: pd.DataFrame
    lambda_: float
    notices: list[Notice] = field(default_factory=list)
    params: dict[str, object] = field(default_factory=dict)


def permute_groups(
    labels: np.ndarray, blocks: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    if blocks is None:
        return labels[rng.permutation(len(labels))]
    out = labels.copy()
    units = [np.flatnonzero(blocks == b) for b in pd.unique(blocks)]
    if all(np.unique(labels[u]).size == 1 for u in units):
        order = rng.permutation(len(units))
        for u, source in zip(units, order, strict=True):
            out[u] = labels[units[source][0]]
        return out
    for u in units:
        out[u] = labels[u[rng.permutation(len(u))]]
    return out


def group_subsamples(
    members: np.ndarray,
    blocks: np.ndarray | None,
    size: int,
    count: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    size = min(size, len(members))
    if blocks is None:
        return [np.sort(rng.choice(members, size, replace=False)) for _ in range(count)]
    labels = blocks[members]
    units = [members[labels == b] for b in pd.unique(labels)]
    out = []
    for _ in range(count):
        chosen: list[np.ndarray] = []
        total = 0
        for u in rng.permutation(len(units)):
            if total >= size:
                break
            chosen.append(units[u])
            total += len(units[u])
        out.append(np.sort(np.concatenate(chosen)))
    return out


def _upper_selection(
    z: np.ndarray,
    path: np.ndarray,
    n_latent: int,
    iu: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    return select_edges(z, None, path, None, n_latent)[-1][iu]


def pooled_q_values(observed: np.ndarray, null: np.ndarray, p_value: np.ndarray) -> np.ndarray:
    looks_null = p_value > NULL_P_CUTOFF
    pool = np.sort(null[:, looks_null].ravel())
    scale = 1.0 / (null.shape[0] * (1.0 - NULL_P_CUTOFF))
    grid = np.unique(observed[observed > 0])
    if grid.size == 0:
        return np.ones_like(observed, dtype=float)
    expected = scale * (pool.size - np.searchsorted(pool, grid - TIE, side="left"))
    ranked = np.sort(observed)
    called = ranked.size - np.searchsorted(ranked, grid - TIE, side="left")
    fdr = np.minimum(expected / called, 1.0)
    q_grid = np.minimum.accumulate(fdr)
    idx = np.searchsorted(grid, observed + TIE, side="right") - 1
    return np.where(observed > 0, q_grid[np.clip(idx, 0, None)], 1.0)


def bh_q_values(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def _signed_partial(
    z: np.ndarray,
    n_latent: int,
    keep: np.ndarray,
    iu: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    out = np.full(len(keep), np.nan)
    if keep.any():
        adjusted = condition(z, None, None, n_latent)
        out[keep] = partial_correlations(adjusted, iu[0][keep], iu[1][keep])
    return out


def differential_network(
    z: pd.DataFrame | np.ndarray,
    env: pd.DataFrame | np.ndarray | None,
    groups: Sequence[object] | np.ndarray | pd.Series,
    *,
    taxa: Sequence[str] | None = None,
    blocks: Sequence[object] | np.ndarray | pd.Series | None = None,
    n_latent: int | Literal["auto"] = 0,
    n_subsamples: int = 50,
    n_permutations: int = 100,
    lambdas: np.ndarray | None = None,
    beta: float = 0.05,
    threshold: float = 0.8,
    target_fdr: float = 0.1,
    fdr_method: Literal["pooled", "bh"] = "pooled",
    levels: Sequence[object] | None = None,
    all_pairs: bool = False,
    seed: int = 42,
    n_jobs: int = 1,
) -> DifferentialNetworkResult:
    if n_subsamples < 1 or n_permutations < 1:
        raise ConfigError(
            "C001",
            f"n_subsamples and n_permutations must be >= 1: {n_subsamples}, {n_permutations}",
        )
    if fdr_method not in FDR_METHODS:
        raise ConfigError("C001", f"fdr_method must be one of {FDR_METHODS}: {fdr_method}")
    if not 0.0 < threshold <= 1.0:
        raise ConfigError("C001", f"threshold must be in (0, 1]: {threshold}")
    if not 0.0 < target_fdr < 1.0:
        raise ConfigError("C001", f"target_fdr must be between 0 and 1: {target_fdr}")
    if taxa is None:
        if not isinstance(z, pd.DataFrame):
            raise ConfigError("C001", "pass `taxa` when `z` is not a DataFrame")
        taxa = [str(t) for t in z.columns]
    zarr = np.asarray(z, dtype=float)
    earr = None if env is None else np.asarray(env, dtype=float).reshape(len(env), -1)
    if earr is not None and earr.shape[1] == 0:
        earr = None
    check_inputs(zarr, earr)
    n, p = zarr.shape
    if len(taxa) != p:
        raise DataError("E002", f"{len(taxa)} taxon names for {p} columns")
    raw = np.asarray(groups, dtype=object)
    if raw.shape != (n,):
        raise DataError("E002", f"{raw.size} group labels for {n} samples")
    if pd.isna(raw).any():
        raise DataError("E002", "group labels have missing values", "drop those samples first.")
    found = list(pd.unique(raw))
    order = list(levels) if levels is not None else sorted(found, key=str)
    if len(order) != 2 or set(order) != set(found):
        raise ConfigError(
            "C003",
            f"the group variable needs exactly two levels; found {len(found)}: {found[:5]}",
            "compare two levels at a time.",
        )
    labels = np.where(raw == order[0], 0, 1)
    block_arr = None
    if blocks is not None:
        block_arr = np.asarray(blocks, dtype=object)
        if block_arr.shape != (n,):
            raise DataError("E002", f"{block_arr.size} block labels for {n} samples")
        if pd.isna(block_arr).any():
            raise DataError("E002", "block labels have missing values")
    sizes = [int((labels == g).sum()) for g in (0, 1)]
    if min(sizes) < MIN_GROUP_SIZE:
        raise DataError(
            "E004",
            f"group sizes {sizes}; each group needs at least {MIN_GROUP_SIZE} samples",
        )

    notices: list[Notice] = []
    for g, name in enumerate(order):
        n_blocks = None if block_arr is None else len(pd.unique(block_arr[labels == g]))
        if sizes[g] < SMALL_GROUP or (n_blocks is not None and n_blocks < MIN_BLOCKS):
            detail = "" if n_blocks is None else f" in {n_blocks} blocks"
            notices.append(
                Notice(
                    "W209",
                    f"group '{name}' has {sizes[g]} samples{detail}; selection frequencies and "
                    "permutation p-values are coarse",
                )
            )

    resid = np.empty_like(zarr)
    for g in (0, 1):
        rows = labels == g
        resid[rows] = residualize(
            zarr[rows], np.zeros((int(rows.sum()), 0)) if earr is None else earr[rows]
        )
    if n_latent == "auto":
        k = count_latent_factors(resid, seed=seed)
    else:
        k = int(n_latent)
        if k < 0:
            raise ConfigError("C001", f"n_latent must be >= 0 or 'auto': {n_latent}")
    m = subsample_size(min(sizes))
    terms = (0 if earr is None else earr.shape[1]) + k + 1
    if 2 * terms > m:
        raise ConfigError(
            "C001",
            f"{terms} conditioning terms for within-group subsamples of {m} samples",
            "condition on fewer variables or lower n_latent.",
        )

    rng = np.random.default_rng([seed, 0])
    pooled = group_subsamples(np.arange(n), block_arr, m, n_subsamples, rng)
    stars = selection_frequencies(
        resid, None, lambdas=lambdas, subsamples=pooled, beta=beta, n_latent=k, n_jobs=n_jobs
    )
    grid = stars.lambdas
    path = grid[grid >= stars.lambda_]
    if path.size == 0 or path[-1] != stars.lambda_:
        path = np.append(path, stars.lambda_)

    iu = np.triu_indices(p, 1)
    assignments = [labels] + [
        permute_groups(labels, block_arr, np.random.default_rng([seed, 1, b]))
        for b in range(n_permutations)
    ]
    jobs = []
    for b, assign in enumerate(assignments):
        for g in (0, 1):
            draw = np.random.default_rng([seed, 2, b, g])
            members = np.flatnonzero(assign == g)
            for s in group_subsamples(members, block_arr, m, n_subsamples, draw):
                jobs.append((b, g, s))
    if n_jobs == 1:
        results = (_upper_selection(resid[s], path, k, iu) for _, _, s in jobs)
    else:
        results = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_upper_selection)(resid[s], path, k, iu) for _, _, s in jobs
        )
    totals = np.zeros((len(assignments), 2, len(iu[0])))
    for (b, g, _), sel in zip(jobs, results, strict=True):
        totals[b, g] += sel
    freq = totals / n_subsamples
    diff = np.round(freq[:, 0] - freq[:, 1], 12)
    observed, null = np.abs(diff[0]), np.abs(diff[1:])
    p_value = (1 + (null >= observed - TIE).sum(axis=0)) / (n_permutations + 1)
    q_value = (
        pooled_q_values(observed, null, p_value) if fdr_method == "pooled" else bh_q_values(p_value)
    )

    f1, f2, d = freq[0, 0], freq[0, 1], diff[0]
    stable1, stable2 = f1 >= threshold, f2 >= threshold
    pc = [
        _signed_partial(resid[labels == g], k, stable, iu)
        for g, stable in ((0, stable1), (1, stable2))
    ]
    significant = q_value <= target_fdr
    opposite = np.sign(pc[0]) * np.sign(pc[1]) < 0
    change = np.select(
        [
            significant & (d < 0),
            significant & (d > 0),
            stable1 & stable2 & opposite,
            stable1 & stable2,
        ],
        [GAINED, LOST, SIGN_CHANGE, CONSERVED],
        default=INDETERMINATE,
    ).astype(object)
    keep = stable1 | stable2 | significant | all_pairs
    names = np.asarray(taxa, dtype=object)
    a, b_ = names[iu[0]], names[iu[1]]
    swap = a > b_
    edges = (
        pd.DataFrame(
            {
                "taxon_a": np.where(swap, b_, a),
                "taxon_b": np.where(swap, a, b_),
                "freq_group_1": f1,
                "freq_group_2": f2,
                "difference": d,
                "p_value": p_value,
                "q_value": q_value,
                "change": change,
                "group_1": order[0],
                "group_2": order[1],
                "partial_corr_group_1": pc[0],
                "partial_corr_group_2": pc[1],
            },
            columns=DIFFERENTIAL_COLUMNS,
        )[keep]
        .sort_values(["taxon_a", "taxon_b"])
        .reset_index(drop=True)
    )
    params: dict[str, object] = {
        "lambda": stars.lambda_,
        "stars_stable": stars.stable,
        "stars_beta": beta,
        "subsample_size": m,
        "n_subsamples": n_subsamples,
        "n_permutations": n_permutations,
        "permutation": "free"
        if block_arr is None
        else (
            "whole_blocks"
            if all(np.unique(labels[block_arr == u]).size == 1 for u in pd.unique(block_arr))
            else "within_blocks"
        ),
        "fdr_method": fdr_method,
        "target_fdr": target_fdr,
        "threshold": threshold,
        "n_latent": k,
        "group_sizes": dict(zip([str(x) for x in order], sizes, strict=True)),
        "seed": seed,
    }
    return DifferentialNetworkResult(edges, stars.lambda_, notices, params)
