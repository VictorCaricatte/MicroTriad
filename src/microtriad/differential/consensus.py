"""Differential abundance by consensus: several methods are run on the same table and their
agreement is shown, taxon by taxon, without combining their p-values (they come from the same data
and are not independent). Methods disagree widely across data sets; ALDEx2 and ANCOM-II were the
most consistent (Nearing J.T. et al. 2022, Nature Communications 13:342). A taxon is a consensus
call when at least `min_agree` methods find it at q <= alpha with the same direction. Effects are
log2 fold changes (per unit for continuous variables); intervals are 95% Wald intervals. ANCOM-BC
runs here with its conservative variance (conserve = TRUE in ANCOMBC), which adds the variance of
the bias estimate; the plain variance inflated the FDR in simulations with 20-40 samples."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from microtriad.differential.aldex import TESTS, aldex2
from microtriad.differential.ancombc import ancombc
from microtriad.differential.design import (
    REMOVED_COLUMNS,
    Design,
    build_design,
    cluster_codes,
    empty_removed,
)
from microtriad.differential.linda import linda
from microtriad.differential.r_methods import (
    ANCOMBC2_SKIP_REASON,
    R_METHODS,
    ancombc2_untestable,
    run_r_methods,
)
from microtriad.errors import ConfigError, DataError, Notice

NATIVE_METHODS = ("linda", "ancombc", "aldex2")
FAMILY = {"linda_r": "linda"}
RESULT_COLUMNS = [
    "taxon",
    "contrast",
    "method",
    "effect",
    "se",
    "ci_low",
    "ci_high",
    "p_value",
    "q_value",
    "significant",
]
CONSENSUS_COLUMNS = [
    "taxon",
    "contrast",
    "n_methods",
    "n_significant",
    "direction_agreement",
    "median_effect",
    "methods_significant",
    "consensus",
    "direction",
]
DISAGREEMENT_SHARE = 0.5


@dataclass
class DifferentialResult:
    results: pd.DataFrame
    consensus: pd.DataFrame
    removed: pd.DataFrame = field(default_factory=empty_removed)
    notices: list[Notice] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)


def _check_counts(counts: pd.DataFrame) -> pd.DataFrame:
    try:
        values = counts.apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise DataError("E002", "the count table has non-numeric values") from exc
    x = values.to_numpy()
    if not np.isfinite(x).all() or (x < 0).any():
        raise DataError("E002", "the count table has negative, missing or infinite values")
    if not np.allclose(x, np.round(x)):
        raise DataError(
            "E003",
            "the count table has non-integer values",
            "give raw counts, not relative abundances or rarefied averages.",
        )
    if counts.index.duplicated().any() or counts.columns.duplicated().any():
        raise DataError("E001", "duplicate sample or taxon IDs in the count table")
    return values.round()


def _removed(ids: Sequence[str], kind: str, reason: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"id": [str(i) for i in ids], "kind": kind, "reason": reason}, columns=REMOVED_COLUMNS
    )


def _blocks_for(
    blocks: np.ndarray | pd.Series | Sequence[object] | None, counts: pd.DataFrame
) -> pd.Series | None:
    if blocks is None:
        return None
    if isinstance(blocks, pd.Series):
        return blocks.reindex(counts.index)
    arr = np.asarray(blocks, dtype=object)
    if arr.ndim != 1 or len(arr) != len(counts):
        raise ConfigError("C001", "blocks must be 1-D and aligned with the samples of the table")
    return pd.Series(arr, index=counts.index)


def _with_intervals(
    frame: pd.DataFrame, design: Design, alpha: float, flag: pd.Series | None = None
) -> pd.DataFrame:
    crit = stats.t.ppf(0.975, frame["df"].to_numpy(dtype=float))
    out = pd.DataFrame(
        {
            "taxon": frame["taxon"].astype(str),
            "contrast": frame["term"].map(design.tested),
            "method": frame["method"],
            "effect": frame["effect"],
            "se": frame["se"],
            "ci_low": frame["effect"] - crit * frame["se"],
            "ci_high": frame["effect"] + crit * frame["se"],
            "p_value": frame["p_value"],
            "q_value": frame["q_value"],
        }
    )
    ok = flag if flag is not None else True
    out["significant"] = (out["q_value"] <= alpha) & ok & out["q_value"].notna()
    return out


def consensus_table(results: pd.DataFrame, min_agree: int = 2) -> tuple[pd.DataFrame, list[Notice]]:
    if results.empty:
        return pd.DataFrame(columns=CONSENSUS_COLUMNS), []
    present = set(results["method"])
    drop = {native for ref, native in FAMILY.items() if ref in present and native in present}
    use = results[~results["method"].isin(drop)].copy()
    use = use[use["p_value"].notna() & use["effect"].notna()]
    rows = []
    for (contrast, taxon), sub in use.groupby(["contrast", "taxon"], sort=True):
        sig = sub[sub["significant"]]
        median = float(sub["effect"].median())
        agreement = float((np.sign(sub["effect"]) == np.sign(median)).mean())
        signs = set(np.sign(sig["effect"]))
        is_consensus = len(sig) >= min_agree and len(signs) == 1
        direction = ""
        if is_consensus:
            direction = "increased" if signs == {1.0} else "decreased"
        rows.append(
            {
                "taxon": taxon,
                "contrast": contrast,
                "n_methods": len(sub),
                "n_significant": len(sig),
                "direction_agreement": agreement,
                "median_effect": median,
                "methods_significant": ",".join(sorted(sig["method"])),
                "consensus": is_consensus,
                "direction": direction,
            }
        )
    table = pd.DataFrame(rows, columns=CONSENSUS_COLUMNS)
    notices = []
    n_used = use["method"].nunique()
    for contrast, sub in table.groupby("contrast", sort=True):
        found = int((sub["n_significant"] >= 1).sum())
        shared = int((sub["n_significant"] >= 2).sum())
        if n_used >= 2 and found and shared / found < DISAGREEMENT_SHARE:
            notices.append(
                Notice(
                    "W307",
                    f"methods disagree for '{contrast}': only {shared} of {found} significant "
                    "taxa were found by two or more methods",
                )
            )
    table = table.sort_values(
        ["contrast", "n_significant", "taxon"], ascending=[True, False, True], kind="mergesort"
    )
    return table.reset_index(drop=True), notices


def differential_abundance(
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    group: str | None = None,
    reference: str | None = None,
    continuous: Sequence[str] = (),
    adjust: Sequence[str] = (),
    blocks: np.ndarray | pd.Series | Sequence[object] | None = None,
    methods: Sequence[str] = NATIVE_METHODS,
    r_methods: Sequence[str] = (),
    alpha: float = 0.05,
    min_agree: int = 2,
    mc_samples: int = 128,
    aldex_test: str = "t",
    linda_winsor: bool = True,
    ancombc_conserve: bool = True,
    seed: int = 42,
    n_jobs: int = 1,
    rscript: str | None = None,
    r_libs: str | None = None,
) -> DifferentialResult:
    if not 0 < alpha < 1:
        raise ConfigError("C001", f"alpha must be between 0 and 1: {alpha}")
    if min_agree < 1:
        raise ConfigError("C001", f"min_agree must be at least 1: {min_agree}")
    bad = [m for m in methods if m not in NATIVE_METHODS]
    if bad:
        raise ConfigError("C001", f"unknown methods {bad}; choose from {list(NATIVE_METHODS)}")
    bad = [m for m in r_methods if m not in R_METHODS]
    if bad:
        raise ConfigError("C001", f"unknown R methods {bad}; choose from {list(R_METHODS)}")
    if not methods and not r_methods:
        raise ConfigError("C001", "no differential abundance method selected")
    if aldex_test not in TESTS:
        raise ConfigError("C001", f"aldex_test must be one of {TESTS}: {aldex_test}")
    counts = _check_counts(counts)
    counts.index = counts.index.astype(str)
    counts.columns = counts.columns.astype(str)
    meta = metadata.copy()
    meta.index = meta.index.astype(str)
    block_labels = _blocks_for(blocks, counts)
    removed = [empty_removed()]
    no_meta = counts.index[~counts.index.isin(meta.index)]
    removed.append(_removed(no_meta, "sample", "no metadata"))
    keep = counts.index[counts.index.isin(meta.index)]
    depth = counts.loc[keep].sum(axis=1)
    removed.append(_removed(depth.index[depth == 0], "sample", "no reads"))
    keep = depth.index[depth > 0]
    if block_labels is not None:
        missing_block = block_labels.loc[keep].isna()
        removed.append(_removed(keep[missing_block.to_numpy()], "sample", "missing block"))
        keep = keep[~missing_block.to_numpy()]
    design = build_design(
        meta, keep, group=group, reference=reference, continuous=continuous, adjust=adjust
    )
    removed.append(design.removed)
    table = counts.loc[design.samples]
    absent = table.columns[table.sum(axis=0) == 0]
    removed.append(_removed(absent, "taxon", "no reads in the analysed samples"))
    table = table.loc[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        raise DataError("E002", "differential abundance needs at least 2 taxa with reads")
    clusters = None
    if block_labels is not None:
        clusters = cluster_codes(block_labels.loc[design.samples])
    notices: list[Notice] = []
    frames: list[pd.DataFrame] = []
    flags: list[pd.Series] = []
    runners = {
        "linda": lambda: linda(table, design, clusters=clusters, winsor=linda_winsor),
        "ancombc": lambda: ancombc(table, design, clusters=clusters, conserve=ancombc_conserve),
        "aldex2": lambda: aldex2(
            table,
            design,
            clusters=clusters,
            mc_samples=mc_samples,
            test=aldex_test,
            seed=seed,
            n_jobs=n_jobs,
        ),
    }
    for name in methods:
        try:
            raw = runners[name]()
        except ConfigError:
            raise
        except (DataError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            notices.append(Notice("W306", f"method {name} failed and was skipped: {exc}"))
            continue
        raw.insert(0, "method", name)
        frames.append(raw)
        flags.append(pd.Series(True, index=raw.index))
    if r_methods:
        if "ancombc2" in r_methods:
            left_out = ancombc2_untestable(table, design, clusters)
            if len(left_out) < table.shape[1]:
                removed.append(_removed(left_out, "taxon", ANCOMBC2_SKIP_REASON))
        raw_r, r_notices = run_r_methods(
            table,
            design,
            list(r_methods),
            clusters=clusters,
            rscript=rscript,
            r_libs=r_libs,
            seed=seed,
        )
        notices.extend(r_notices)
        if not raw_r.empty:
            frames.append(raw_r.drop(columns="flag"))
            flags.append(raw_r["flag"].astype(bool))
    if frames:
        allraw = pd.concat(frames, ignore_index=True)
        flag = pd.concat(flags, ignore_index=True)
        results = _with_intervals(allraw, design, alpha, flag)
        results = results.sort_values(["contrast", "taxon", "method"], kind="mergesort")
        results = results.reset_index(drop=True)[RESULT_COLUMNS]
    else:
        results = pd.DataFrame(columns=RESULT_COLUMNS)
    cons, cons_notices = consensus_table(results, min_agree)
    notices.extend(cons_notices)
    removed_all = pd.concat([r for r in removed if not r.empty] or [empty_removed()])
    return DifferentialResult(
        results=results,
        consensus=cons,
        removed=removed_all.reset_index(drop=True),
        notices=notices,
        methods=sorted(set(results["method"])) if not results.empty else [],
    )
