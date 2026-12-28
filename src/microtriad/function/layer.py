"""Function layer without circularity: the abundance of function f is recomputed without
the stratum of taxon t, F(f | without t) = total(f) - contribution(t, f), and CLR(t) is
correlated with the CLR of the function table without t after removing the environment
(partial correlation; t-test, or residual permutation within blocks, ter Braak 1992);
q-values by Benjamini & Hochberg (1995). The unclassified stratum and the non-additive
community part of pathways may hold t itself, so the test is repeated on the classified
strata only and an association needs both (intersection-union test, Berger 1982).
Redundancy: Hill numbers of order 1 and 2 of the contribution profile
(Hill 1973; Tian et al. 2020, Nat Ecol Evol)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from microtriad.errors import ConfigError, DataError, Notice
from microtriad.function.humann import UNCLASSIFIED, StratifiedTable
from microtriad.preprocess import clr
from microtriad.validate.tables import preview

CARRIER = "carrier"
ASSOCIATED = "associated"
BOTH = "both"
NONE = "none"
OUTCOMES = (BOTH, ASSOCIATED, CARRIER, NONE)
TAXON_FUNCTION_COLUMNS = [
    "taxon",
    "function",
    "carrier",
    "contribution_share",
    "rho",
    "p_value",
    "q_value",
    "rho_without_unclassified",
    "p_value_without_unclassified",
    "q_value_without_unclassified",
    "unclassified_share",
    "outcome",
    "n_samples",
]
REDUNDANCY_COLUMNS = [
    "function",
    "n_contributors",
    "effective_q1",
    "effective_q2",
    "top_taxon",
    "top_share",
    "single_taxon",
    "unclassified_share",
]
NAIVE_COLUMNS = ["taxon", "function", "rho", "p_value", "q_value", "n_samples"]
MIN_RESIDUAL_DF = 3
FLAT = 1e-10
REST_TOLERANCE = 1e-9
Test = Literal["auto", "t", "permutation"]


@dataclass
class FunctionResult:
    taxon_function: pd.DataFrame
    redundancy: pd.DataFrame
    notices: list[Notice] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Prepared:
    samples: list[str]
    functions: list[str]
    taxa: list[str]
    x: np.ndarray
    q: np.ndarray
    total: np.ndarray
    classified: np.ndarray
    unclassified_share: np.ndarray
    blocks: np.ndarray | None
    contributions: dict[str, tuple[np.ndarray, np.ndarray]]
    df: int
    min_present: int
    notices: list[Notice]


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    q[ok] = out
    return q


def _design(environment: pd.DataFrame | None, samples: list[str]) -> np.ndarray:
    n = len(samples)
    if environment is None or environment.shape[1] == 0:
        return np.full((n, 1), 1.0 / np.sqrt(n))
    env = environment.reindex(samples)
    numeric = env.select_dtypes(include=["number", "bool"]).astype(float)
    other = env.drop(columns=numeric.columns)
    parts = [numeric]
    if other.shape[1]:
        if other.isna().any().any():
            missing = [str(s) for s in other.index[other.isna().any(axis=1)]]
            raise DataError(
                "E002",
                f"missing environmental values for samples {preview(missing)}",
                "fill the metadata or drop those samples.",
            )
        parts.append(pd.get_dummies(other.astype(str), drop_first=True, dtype=float))
    full = pd.concat(parts, axis=1)
    if full.isna().any().any() or not np.isfinite(full.to_numpy(dtype=float)).all():
        missing = [str(s) for s in full.index[full.isna().any(axis=1)]]
        raise DataError(
            "E002",
            f"missing or non-finite environmental values for samples {preview(missing)}",
            "fill the metadata or drop those samples.",
        )
    design = np.column_stack([np.ones(n), full.to_numpy(dtype=float)])
    q, r = np.linalg.qr(design)
    keep = np.abs(np.diag(r)) > 1e-10 * max(1.0, float(np.abs(np.diag(r)).max()))
    return np.asarray(q[:, keep])


def _residual(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return v - q @ (q.T @ v)


def _permutations(blocks: np.ndarray | None, n: int, n_permutations: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perms = np.empty((n_permutations, n), dtype=np.int64)
    groups = (
        [np.arange(n)]
        if blocks is None
        else [np.flatnonzero(blocks == b) for b in pd.unique(blocks)]
    )
    for b in range(n_permutations):
        idx = np.arange(n)
        for g in groups:
            idx[g] = g[rng.permutation(g.size)]
        perms[b] = idx
    return perms


def _align(
    counts: pd.DataFrame,
    table: StratifiedTable,
    environment: pd.DataFrame | None,
    blocks: Sequence[Any] | np.ndarray | pd.Series | None,
) -> tuple[list[str], np.ndarray | None, list[Notice]]:
    count_ids = [str(s) for s in counts.index]
    table_ids = set(table.samples)
    samples = [s for s in count_ids if s in table_ids]
    notices: list[Notice] = []
    unmatched = sorted((set(count_ids) | table_ids) - set(samples))
    if unmatched:
        notices.append(
            Notice(
                "W310",
                f"{len(unmatched)} samples of the function table and the taxon table do not "
                f"match and were dropped: {preview(unmatched)}",
            )
        )
    block_arr: np.ndarray | None = None
    if blocks is not None:
        series = (
            blocks.copy()
            if isinstance(blocks, pd.Series)
            else pd.Series(np.asarray(blocks), index=counts.index)
        )
        series.index = series.index.astype(str)
        aligned = series.reindex(samples)
        if aligned.isna().any():
            raise DataError("E002", "blocks are missing for some samples")
        block_arr = aligned.astype(str).to_numpy()
    if environment is not None:
        env_index = {str(s) for s in environment.index}
        lacking = [s for s in samples if s not in env_index]
        if lacking:
            raise DataError(
                "E002",
                f"environmental values missing for samples {preview(lacking)}",
                "the metadata must have a row for every sample of the tables.",
            )
    return samples, block_arr, notices


def _check(
    min_prevalence: float,
    carrier_min_share: float,
    carrier_min_fraction: float,
    alpha: float,
    max_unclassified: float,
    n_permutations: int,
) -> None:
    for name, value in (
        ("min_prevalence", min_prevalence),
        ("carrier_min_share", carrier_min_share),
        ("carrier_min_fraction", carrier_min_fraction),
        ("alpha", alpha),
        ("max_unclassified", max_unclassified),
    ):
        if not 0.0 <= value <= 1.0:
            raise ConfigError("C001", f"{name} must be between 0 and 1, got {value}")
    if n_permutations < 1:
        raise ConfigError("C001", f"n_permutations must be positive, got {n_permutations}")


def _prepare(
    counts: pd.DataFrame,
    table: StratifiedTable,
    environment: pd.DataFrame | None,
    blocks: Sequence[Any] | np.ndarray | pd.Series | None,
    pseudocount: float,
    min_prevalence: float,
    domains: pd.Series | None,
) -> _Prepared:
    counts = counts.copy()
    counts.index = counts.index.astype(str)
    counts.columns = counts.columns.astype(str)
    samples, block_arr, notices = _align(counts, table, environment, blocks)
    env = None
    if environment is not None:
        env = environment.copy()
        env.index = env.index.astype(str)
    q = _design(env, samples)
    n = len(samples)
    df = n - q.shape[1] - 1
    if df < MIN_RESIDUAL_DF:
        raise DataError(
            "E004",
            f"{n} samples in common for {q.shape[1] - 1} environmental terms leave "
            f"{df} residual degrees of freedom; at least {MIN_RESIDUAL_DF} are needed",
            "add samples or condition on fewer variables.",
        )
    sub = counts.loc[samples]
    z = clr(sub, pseudocount=pseudocount, domains=domains)
    min_present = min_prevalence * n
    floor = max(min_present, MIN_RESIDUAL_DF)
    taxa = [t for t in sub.columns if (sub[t].to_numpy() > 0).sum() >= floor]
    totals = table.totals.copy()
    totals.index = totals.index.astype(str)
    raw_total = totals.reindex(samples).fillna(0.0)
    strata = table.strata[table.strata["sample"].astype(str).isin(samples)]
    s_all = strata.pivot_table(
        index="sample", columns="function", values="value", aggfunc="sum", fill_value=0.0
    ).reindex(index=samples, columns=raw_total.columns, fill_value=0.0)
    unc = (
        strata[strata["taxon"] == UNCLASSIFIED]
        .pivot_table(
            index="sample", columns="function", values="value", aggfunc="sum", fill_value=0.0
        )
        .reindex(index=samples, columns=raw_total.columns, fill_value=0.0)
    )
    total_all = np.maximum(raw_total.to_numpy(float), s_all.to_numpy(float))
    keep = (total_all > 0).sum(axis=0) >= floor
    functions = [str(f) for f in raw_total.columns[keep]]
    total = total_all[:, keep]
    classified = (s_all.to_numpy(float) - unc.to_numpy(float))[:, keep]
    classified = np.clip(classified, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_share = np.where(total > 0, 1.0 - classified / total, np.nan)
    unclassified_share = np.nan_to_num(np.nanmean(u_share, axis=0), nan=0.0)
    fpos = {f: i for i, f in enumerate(functions)}
    spos = {s: i for i, s in enumerate(samples)}
    taxon_set = set(taxa)
    mine = strata[strata["taxon"].isin(taxon_set) & strata["function"].isin(fpos)]
    named = set(strata["taxon"].unique()) - {UNCLASSIFIED}
    if named and not named & set(sub.columns):
        raise DataError(
            "E007",
            "no taxon of the stratified function table matches a taxon of the count table",
            "map the function table taxa to the count table IDs (taxon_map).",
        )
    contributions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for taxon, grp in mine.groupby("taxon", sort=True):
        ordered = sorted({fpos[f] for f in grp["function"]})
        cols = np.asarray(ordered, dtype=np.int64)
        local = {c: i for i, c in enumerate(ordered)}
        block = np.zeros((n, cols.size))
        rows = grp["sample"].astype(str).map(spos).to_numpy()
        ci = np.asarray([local[fpos[f]] for f in grp["function"]])
        np.add.at(block, (rows, ci), grp["value"].to_numpy(float))
        contributions[str(taxon)] = (cols, block)
    x = z[taxa].to_numpy(float) if taxa else np.zeros((n, 0))
    return _Prepared(
        samples,
        functions,
        taxa,
        x,
        q,
        total,
        classified,
        unclassified_share,
        block_arr,
        contributions,
        df,
        int(max(np.ceil(min_present), MIN_RESIDUAL_DF)),
        notices,
    )


def _function_pseudocount(total: np.ndarray, given: float | None) -> float:
    if given is not None:
        if given <= 0:
            raise ConfigError("C001", f"function_pseudocount must be positive, got {given}")
        return float(given)
    pos = total[total > 0]
    return 0.5 * float(pos.min()) if pos.size else 0.5


def _correlate(
    rx: np.ndarray,
    base: np.ndarray,
    log_base: np.ndarray,
    contribution: tuple[np.ndarray, np.ndarray] | None,
    c: float,
    q: np.ndarray,
    df: int,
    perms: np.ndarray | None,
    min_present: int,
) -> tuple[np.ndarray, np.ndarray]:
    y = log_base.copy()
    positive = (base > 0).sum(axis=0)
    if contribution is not None:
        cols, block = contribution
        rest = base[:, cols] - block
        rest = np.where(rest > REST_TOLERANCE * base[:, cols], rest, 0.0)
        y[:, cols] = np.log(rest + c)
        positive[cols] = (rest > 0).sum(axis=0)
    y -= y.mean(axis=1, keepdims=True)
    ry = _residual(q, y)
    norms = np.linalg.norm(ry, axis=0)
    flat = (norms <= FLAT * np.sqrt(ry.shape[0])) | (positive < min_present)
    ry_n = ry / np.where(flat, 1.0, norms)
    xn = np.linalg.norm(rx)
    if xn <= FLAT:
        nan = np.full(y.shape[1], np.nan)
        return nan, nan.copy()
    rxn = rx / xn
    rho = np.clip(rxn @ ry_n, -1.0, 1.0)
    rho[flat] = np.nan
    if perms is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = rho * np.sqrt(df / np.clip(1.0 - rho**2, 1e-300, None))
        p = 2.0 * stats.t.sf(np.abs(tstat), df)
    else:
        null = rxn[perms] @ ry_n
        exceed = (np.abs(null) >= np.abs(rho)[None, :] - 1e-12).sum(axis=0)
        p = (1.0 + exceed) / (perms.shape[0] + 1.0)
        p[flat] = np.nan
    return rho, p


def _taxon_rows(
    j: int,
    prep: _Prepared,
    log_total: np.ndarray,
    log_classified: np.ndarray,
    c: float,
    perms: np.ndarray | None,
    remove_taxon: bool,
    carrier_min_share: float,
    carrier_min_fraction: float,
) -> dict[str, np.ndarray]:
    taxon = prep.taxa[j]
    rx = _residual(prep.q, prep.x[:, j])
    contribution = prep.contributions.get(taxon) if remove_taxon else None
    rho, p = _correlate(
        rx, prep.total, log_total, contribution, c, prep.q, prep.df, perms, prep.min_present
    )
    g = len(prep.functions)
    out = {"rho": rho, "p": p}
    if not remove_taxon:
        return out
    rho_u, p_u = _correlate(
        rx,
        prep.classified,
        log_classified,
        contribution,
        c,
        prep.q,
        prep.df,
        perms,
        prep.min_present,
    )
    share = np.zeros(g)
    carrier = np.zeros(g, dtype=bool)
    if contribution is not None:
        cols, block = contribution
        tot = prep.total[:, cols]
        present = tot > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(present, block / np.where(present, tot, 1.0), 0.0)
        n_present = np.maximum(present.sum(axis=0), 1)
        share[cols] = ratio.sum(axis=0) / n_present
        carrier[cols] = (ratio > carrier_min_share).sum(axis=0) / n_present >= carrier_min_fraction
        carrier[cols] &= block.sum(axis=0) > 0
    out.update({"rho_u": rho_u, "p_u": p_u, "share": share, "carrier": carrier})
    return out


def _run(
    prep: _Prepared,
    remove_taxon: bool,
    function_pseudocount: float | None,
    test: Test,
    n_permutations: int,
    carrier_min_share: float,
    carrier_min_fraction: float,
    seed: int,
    n_jobs: int,
) -> tuple[list[dict[str, np.ndarray]], float, bool]:
    c = _function_pseudocount(prep.total, function_pseudocount)
    use_perm = test == "permutation" or (test == "auto" and prep.blocks is not None)
    perms = (
        _permutations(prep.blocks, len(prep.samples), n_permutations, seed) if use_perm else None
    )
    log_total = np.log(prep.total + c)
    log_classified = np.log(prep.classified + c)
    args = (
        prep,
        log_total,
        log_classified,
        c,
        perms,
        remove_taxon,
        carrier_min_share,
        carrier_min_fraction,
    )
    if n_jobs == 1 or len(prep.taxa) < 2:
        rows = [_taxon_rows(j, *args) for j in range(len(prep.taxa))]
    else:
        rows = Parallel(n_jobs=n_jobs)(
            delayed(_taxon_rows)(j, *args) for j in range(len(prep.taxa))
        )
    return list(rows), c, use_perm


def _stack(rows: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
    if not rows:
        return np.zeros(0)
    return np.concatenate([r[key] for r in rows])


def redundancy(
    table: StratifiedTable,
    samples: Sequence[str] | None = None,
    *,
    single_share: float = 0.9,
    functions: Sequence[str] | None = None,
) -> pd.DataFrame:
    if not 0.0 < single_share <= 1.0:
        raise ConfigError("C001", f"single_share must be in (0, 1], got {single_share}")
    totals = table.totals.copy()
    totals.index = totals.index.astype(str)
    use = [str(s) for s in (samples if samples is not None else totals.index)]
    funcs = [str(f) for f in (functions if functions is not None else totals.columns)]
    strata = table.strata[
        table.strata["sample"].astype(str).isin(use) & table.strata["function"].isin(funcs)
    ]
    strata = strata[strata["value"] > 0]
    all_sum = strata.groupby(["function", "sample"])["value"].sum()
    raw = (
        totals.reindex(index=use, columns=funcs)
        .fillna(0.0)
        .rename_axis(index="sample", columns="function")
        .reset_index()
        .melt(id_vars="sample", var_name="function", value_name="value")
        .set_index(["function", "sample"])["value"]
    )
    full = pd.concat([raw, all_sum], axis=1).fillna(0.0).max(axis=1)
    cl = strata[strata["taxon"] != UNCLASSIFIED].copy()
    cl_sum = cl.groupby(["function", "sample"])["value"].sum()
    present = full[full > 0]
    u = 1.0 - cl_sum.reindex(present.index).fillna(0.0) / present
    u_share = u.clip(lower=0.0).groupby(level="function").mean()
    cl["p"] = cl["value"] / cl.groupby(["function", "sample"])["value"].transform("sum")
    cl["h"] = -cl["p"] * np.log(cl["p"])
    cl["d"] = cl["p"] ** 2
    per_sample = cl.groupby(["function", "sample"]).agg(h=("h", "sum"), d=("d", "sum"))
    per_sample["q1"] = np.exp(per_sample["h"])
    per_sample["q2"] = 1.0 / per_sample["d"]
    out = pd.DataFrame({"function": sorted(funcs)}).set_index("function")
    eff = per_sample.groupby(level="function")[["q1", "q2"]].mean()
    n_samp = per_sample.groupby(level="function").size()
    sums = cl.groupby(["function", "taxon"])["p"].sum()
    mean_share = sums / n_samp.reindex(sums.index.get_level_values("function")).to_numpy()
    top = mean_share.groupby(level="function").idxmax()
    out["n_contributors"] = cl.groupby("function")["taxon"].nunique().reindex(out.index)
    out["n_contributors"] = out["n_contributors"].fillna(0).astype(int)
    out["effective_q1"] = eff["q1"].reindex(out.index)
    out["effective_q2"] = eff["q2"].reindex(out.index)
    out["top_taxon"] = top.map(lambda k: str(k[1])).reindex(out.index).fillna("")
    out["top_share"] = mean_share.groupby(level="function").max().reindex(out.index)
    out["single_taxon"] = (out["top_share"] >= single_share).fillna(False).astype(bool)
    out["unclassified_share"] = u_share.reindex(out.index).fillna(0.0)
    return out.reset_index()[REDUNDANCY_COLUMNS]


def function_layer(
    counts: pd.DataFrame,
    table: StratifiedTable,
    environment: pd.DataFrame | None = None,
    *,
    blocks: Sequence[Any] | np.ndarray | pd.Series | None = None,
    pseudocount: float = 0.5,
    function_pseudocount: float | None = None,
    domains: pd.Series | None = None,
    min_prevalence: float = 0.2,
    carrier_min_share: float = 0.01,
    carrier_min_fraction: float = 0.1,
    alpha: float = 0.05,
    max_unclassified: float = 0.3,
    single_share: float = 0.9,
    test: Test = "auto",
    n_permutations: int = 999,
    keep_all: bool = False,
    seed: int = 42,
    n_jobs: int = 1,
) -> FunctionResult:
    _check(
        min_prevalence,
        carrier_min_share,
        carrier_min_fraction,
        alpha,
        max_unclassified,
        n_permutations,
    )
    if test not in ("auto", "t", "permutation"):
        raise ConfigError("C001", f"test must be auto, t or permutation, got {test!r}")
    prep = _prepare(counts, table, environment, blocks, pseudocount, min_prevalence, domains)
    notices = list(table.notices) + prep.notices
    rows, c, use_perm = _run(
        prep,
        True,
        function_pseudocount,
        test,
        n_permutations,
        carrier_min_share,
        carrier_min_fraction,
        seed,
        n_jobs,
    )
    g = len(prep.functions)
    t_count = len(prep.taxa)
    rho, p = _stack(rows, "rho"), _stack(rows, "p")
    rho_u, p_u = _stack(rows, "rho_u"), _stack(rows, "p_u")
    carrier = _stack(rows, "carrier").astype(bool)
    q_val, q_u = bh(p), bh(p_u)
    u_share = np.tile(prep.unclassified_share, t_count)
    sig = np.nan_to_num(q_val, nan=1.0) < alpha
    sig_u = np.nan_to_num(q_u, nan=1.0) < alpha
    associated = sig & sig_u
    outcome = np.where(
        carrier & associated,
        BOTH,
        np.where(associated, ASSOCIATED, np.where(carrier, CARRIER, NONE)),
    )
    frame = pd.DataFrame(
        {
            "taxon": np.repeat(np.asarray(prep.taxa, dtype=object), g),
            "function": np.tile(np.asarray(prep.functions, dtype=object), t_count),
            "carrier": carrier,
            "contribution_share": _stack(rows, "share"),
            "rho": rho,
            "p_value": p,
            "q_value": q_val,
            "rho_without_unclassified": rho_u,
            "p_value_without_unclassified": p_u,
            "q_value_without_unclassified": q_u,
            "unclassified_share": u_share,
            "outcome": outcome,
            "n_samples": len(prep.samples),
        },
        columns=TAXON_FUNCTION_COLUMNS,
    )
    if not keep_all:
        frame = frame[(frame["outcome"] != NONE) | sig | sig_u]
    frame = frame.sort_values(
        ["q_value", "taxon", "function"], kind="mergesort", na_position="last"
    ).reset_index(drop=True)
    high_functions = [
        f
        for f, s in zip(prep.functions, prep.unclassified_share, strict=True)
        if s > max_unclassified
    ]
    if high_functions:
        notices.append(
            Notice(
                "W309",
                f"{len(high_functions)} functions have more than {max_unclassified:.0%} of their "
                f"abundance outside the classified strata ({preview(high_functions)}); results "
                "without the unclassified stratum are reported",
            )
        )
    red = redundancy(table, prep.samples, single_share=single_share, functions=prep.functions)
    params = {
        "n_samples": len(prep.samples),
        "n_taxa_tested": t_count,
        "n_functions_tested": g,
        "function_pseudocount": c,
        "units": table.units,
        "test": "permutation" if use_perm else "t",
        "n_permutations": n_permutations if use_perm else 0,
        "alpha": alpha,
        "max_unclassified": max_unclassified,
        "carrier_min_share": carrier_min_share,
        "carrier_min_fraction": carrier_min_fraction,
        "min_prevalence": min_prevalence,
        "n_environment_terms": prep.q.shape[1] - 1,
        "seed": seed,
    }
    return FunctionResult(frame, red, notices, params)


def naive_association(
    counts: pd.DataFrame,
    table: StratifiedTable,
    environment: pd.DataFrame | None = None,
    *,
    blocks: Sequence[Any] | np.ndarray | pd.Series | None = None,
    pseudocount: float = 0.5,
    function_pseudocount: float | None = None,
    domains: pd.Series | None = None,
    min_prevalence: float = 0.2,
    test: Test = "auto",
    n_permutations: int = 999,
    seed: int = 42,
    n_jobs: int = 1,
) -> pd.DataFrame:
    _check(min_prevalence, 0.0, 0.0, 0.05, 0.0, n_permutations)
    prep = _prepare(counts, table, environment, blocks, pseudocount, min_prevalence, domains)
    rows, _, _ = _run(
        prep, False, function_pseudocount, test, n_permutations, 0.0, 0.0, seed, n_jobs
    )
    g = len(prep.functions)
    p = _stack(rows, "p")
    frame = pd.DataFrame(
        {
            "taxon": np.repeat(np.asarray(prep.taxa, dtype=object), g),
            "function": np.tile(np.asarray(prep.functions, dtype=object), len(prep.taxa)),
            "rho": _stack(rows, "rho"),
            "p_value": p,
            "q_value": bh(p),
            "n_samples": len(prep.samples),
        },
        columns=NAIVE_COLUMNS,
    )
    return frame.sort_values(["taxon", "function"], kind="mergesort").reset_index(drop=True)
