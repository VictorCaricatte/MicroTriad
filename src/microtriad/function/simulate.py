"""Simulator of a community with a stratified function table and known truth: pure carriers
(a taxon holds the gene, no ecological link), true associations (the function rises in the
rest of the community when the taxon rises), both, and nulls; reads are Poisson per
taxon, function and sample, and part of each taxon's reads falls in the unclassified
stratum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError
from microtriad.function.humann import UNCLASSIFIED, StratifiedTable, stratified_from_long

KINDS = ("carrier", "associated", "both", "null")


@dataclass(frozen=True)
class SimulatedFunction:
    counts: pd.DataFrame
    table: StratifiedTable
    environment: pd.DataFrame
    truth: pd.DataFrame
    focal: dict[str, str]
    hidden_taxa: tuple[str, ...]


def _zscore(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / (sd if sd > 0 else 1.0)


def simulate_function(
    n: int = 100,
    n_taxa: int = 40,
    n_functions: int = 80,
    n_carrier: int = 15,
    n_associated: int = 15,
    n_both: int = 5,
    effect: float = 0.6,
    env_effect: float = 1.0,
    focal_weight: float = 5.0,
    leak: float = 0.05,
    hidden_taxa: int = 0,
    hidden_focal: bool = True,
    depth: int = 50_000,
    seed: int = 42,
) -> SimulatedFunction:
    if n_carrier + n_associated + n_both > n_functions:
        raise ConfigError("C001", "more focal functions than functions")
    if n < 4 or n_taxa < 8:
        raise ConfigError("C001", "at least 4 samples and 8 taxa are needed")
    if not 0.0 <= leak <= 1.0 or not 0 <= hidden_taxa <= n_taxa:
        raise ConfigError("C001", "leak must be in [0, 1] and hidden_taxa in [0, n_taxa]")
    rng = np.random.default_rng(seed)
    samples = [f"S{i + 1:03d}" for i in range(n)]
    taxa = [f"taxon_{j + 1:03d}" for j in range(n_taxa)]
    functions = [f"F{k + 1:03d}" for k in range(n_functions)]
    env = rng.normal(size=n)
    mu = rng.normal(0.0, 1.0, n_taxa)
    gamma = np.zeros(n_taxa)
    responders = rng.choice(n_taxa, n_taxa // 3, replace=False)
    gamma[responders] = env_effect * rng.choice([-1.0, 1.0], responders.size)
    a = mu + np.outer(env, gamma) + rng.normal(size=(n, n_taxa))
    rel = np.exp(a - a.max(axis=1, keepdims=True))
    rel /= rel.sum(axis=1, keepdims=True)
    depths = (depth * rng.uniform(0.5, 1.5, n)).astype(np.int64)
    counts = np.vstack([rng.multinomial(depths[i], rel[i]) for i in range(n)])
    kinds = (
        ["carrier"] * n_carrier
        + ["associated"] * n_associated
        + ["both"] * n_both
        + ["null"] * (n_functions - n_carrier - n_associated - n_both)
    )
    weights = np.zeros((n_taxa, n_functions))
    modulation = np.ones((n, n_functions))
    focal: dict[str, str] = {}
    focal_idx = np.full(n_functions, -1)
    for k, kind in enumerate(kinds):
        if kind != "null":
            focal_idx[k] = int(rng.integers(n_taxa))
            focal[functions[k]] = taxa[focal_idx[k]]
        pool = np.setdiff1d(np.arange(n_taxa), [focal_idx[k]])
        background = rng.choice(pool, int(rng.integers(3, 7)), replace=False)
        weights[background, k] = rng.uniform(0.5, 1.5, background.size)
        if kind in ("carrier", "both"):
            weights[focal_idx[k], k] = focal_weight
        if kind in ("associated", "both"):
            modulation[:, k] = np.exp(effect * _zscore(a[:, focal_idx[k]]))
        elif kind == "null" and k % 2 == 0:
            modulation[:, k] = np.exp(env_effect * _zscore(env))
    hidden = np.zeros(n_taxa, dtype=bool)
    if hidden_taxa:
        order = (
            list(
                dict.fromkeys(
                    int(focal_idx[k]) for k, kind in enumerate(kinds) if kind == "carrier"
                )
            )
            if hidden_focal
            else []
        )
        rest = [int(j) for j in rng.permutation(n_taxa) if j not in order]
        hidden[(order + rest)[:hidden_taxa]] = True
    length = rng.uniform(0.5, 3.0, n_functions)
    scale = 0.02
    rows_f: list[str] = []
    rows_t: list[str] = []
    rows_s: list[str] = []
    rows_v: list[float] = []
    for j in range(n_taxa):
        cols = np.flatnonzero(weights[j])
        if cols.size == 0:
            continue
        lam = scale * depths[:, None] * rel[:, [j]] * weights[j, cols] * modulation[:, cols]
        reads = rng.poisson(lam)
        lost = reads if hidden[j] else rng.binomial(reads, leak)
        for target, values in ((taxa[j], reads - lost), (UNCLASSIFIED, lost)):
            rpk = values / length[cols]
            si, fi = np.nonzero(rpk > 0)
            rows_f.extend(functions[cols[c]] for c in fi)
            rows_t.extend([target] * si.size)
            rows_s.extend(samples[s] for s in si)
            rows_v.extend(rpk[si, fi].tolist())
    long = pd.DataFrame({"function": rows_f, "taxon": rows_t, "sample": rows_s, "value": rows_v})
    long = long.groupby(["function", "taxon", "sample"], as_index=False)["value"].sum()
    table = stratified_from_long(long, units="rpk", source="simulation")
    totals = table.totals.reindex(index=samples, columns=functions, fill_value=0.0)
    table = StratifiedTable(totals, table.strata, "rpk", {}, [])
    truth = pd.DataFrame(
        {
            "taxon": np.repeat(taxa, n_functions),
            "function": np.tile(functions, n_taxa),
            "kind": np.tile(kinds, n_taxa),
            "carrier": (weights > 0).ravel(),
            "associated": [
                kinds[k] in ("associated", "both") and focal_idx[k] == j
                for j in range(n_taxa)
                for k in range(n_functions)
            ],
            "focal": [focal_idx[k] == j for j in range(n_taxa) for k in range(n_functions)],
            "hidden": np.repeat(hidden, n_functions),
        }
    )
    return SimulatedFunction(
        pd.DataFrame(counts, index=samples, columns=taxa),
        table,
        pd.DataFrame({"ph": env}, index=samples),
        truth,
        focal,
        tuple(t for t, h in zip(taxa, hidden, strict=True) if h),
    )
