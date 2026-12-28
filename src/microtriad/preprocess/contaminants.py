"""Contaminant identification from DNA concentration and negative controls, reproducing
decontam isContaminant (Davis NM et al. 2018, Microbiome 6:226): the frequency score is the
F-distribution CDF of the residual sum-of-squares ratio of log f = a - log C against log f = b
on the samples where the taxon is present; the prevalence score is the one-sided
continuity-corrected two-proportion test (Fisher mid-p when an expected count is below 5) of
presence in controls against samples; scores combine by Fisher's method. Practice follows
Salter SJ et al. 2014 (BMC Biol 12:87) and Eisenhofer R et al. 2019 (Trends Microbiol 27:105)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from microtriad.errors import ConfigError, DataError, Notice

METHODS = ("auto", "frequency", "prevalence", "combined", "minimum", "either", "both")
BATCH_COMBINE = ("minimum", "product", "fisher")
PREVALENCE_TESTS = ("auto", "chisq", "fisher")
ACTIONS = ("flag", "remove")
DEFAULT_THRESHOLD = 0.1
MIN_CONTROLS = 5
COLUMNS = [
    "taxon",
    "freq",
    "prevalence",
    "prevalence_controls",
    "score_frequency",
    "score_prevalence",
    "score",
    "contaminant",
    "method",
]

ArrayLike = pd.Series | np.ndarray | Sequence[object]


def score_frequency(freq: np.ndarray, conc: np.ndarray) -> np.ndarray:
    f = np.asarray(freq, dtype=float)
    c = np.asarray(conc, dtype=float)
    if f.ndim == 1:
        f = f[:, None]
    present = f > 0
    n = present.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logf = np.where(present, np.log(np.where(present, f, 1.0)), 0.0)
        logc = np.where(present, np.log(c)[:, None], 0.0)
        mean0 = logf.sum(axis=0) / n
        ss0 = (np.where(present, logf - mean0, 0.0) ** 2).sum(axis=0)
        shifted = logf + logc
        mean1 = shifted.sum(axis=0) / n
        ss1 = (np.where(present, shifted - mean1, 0.0) ** 2).sum(axis=0)
        ratio = ss1 / ss0
    dof = np.maximum(n - 1, 1)
    score = np.where(n > 1, stats.f.cdf(ratio, dof, dof), np.nan)
    return np.where(np.isnan(ratio), np.nan, score)


def _fisher_mid_p(a: np.ndarray, present: np.ndarray, n_controls: int, total: int) -> np.ndarray:
    dist = stats.hypergeom(total, present, n_controls)
    return np.asarray(dist.sf(a - 1) - dist.pmf(a) / 2.0, dtype=float)


def _prop_test_greater(
    a: np.ndarray, b: np.ndarray, n1: int, n2: int
) -> tuple[np.ndarray, np.ndarray]:
    p = (a + b) / (n1 + n2)
    observed = np.stack([a, n1 - a, b, n2 - b])
    expected = np.stack([n1 * p, n1 * (1 - p), n2 * p, n2 * (1 - p)])
    delta = a / n1 - b / n2
    yates = np.minimum(0.5, np.abs(delta) / (1.0 / n1 + 1.0 / n2))
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = ((np.abs(observed - expected) - yates) ** 2 / expected).sum(axis=0)
    z = np.sign(delta) * np.sqrt(statistic)
    small = (expected < 5).any(axis=0)
    return np.asarray(stats.norm.sf(z), dtype=float), small


def score_prevalence(present: np.ndarray, controls: np.ndarray, test: str = "auto") -> np.ndarray:
    if test not in PREVALENCE_TESTS:
        raise ConfigError("C001", f"prevalence test must be one of {PREVALENCE_TESTS}: {test!r}")
    x = np.asarray(present, dtype=bool)
    if x.ndim == 1:
        x = x[:, None]
    neg = np.asarray(controls, dtype=bool)
    n1 = int(neg.sum())
    n2 = int((~neg).sum())
    a = x[neg].sum(axis=0).astype(float)
    b = x[~neg].sum(axis=0).astype(float)
    total_present = a + b
    out = np.full(x.shape[1], np.nan)
    if n1 == 0 or n2 == 0:
        return out
    valid = total_present > 1
    everywhere = valid & (total_present == n1 + n2)
    rest = valid & ~everywhere
    chi, small = _prop_test_greater(a, b, n1, n2)
    mid = _fisher_mid_p(a, total_present, n1, n1 + n2)
    if test == "chisq":
        chosen = chi
    elif test == "fisher":
        chosen = mid
    else:
        chosen = np.where(small, mid, chi)
    out[rest] = chosen[rest]
    out[everywhere] = 0.5
    return out


def fisher_combine(pvalues: Iterable[float], na_replace: float = np.nan) -> float:
    vec = np.asarray(list(pvalues), dtype=float)
    vec = np.where(np.isnan(vec), na_replace, vec)
    vec = vec[~np.isnan(vec)]
    if np.any((vec < 0) | (vec > 1)):
        raise ConfigError("C001", "scores to combine must lie between 0 and 1")
    with np.errstate(divide="ignore"):
        statistic = -2.0 * np.log(np.prod(vec))
    return float(stats.chi2.sf(statistic, 2 * vec.size))


def _combine_batches(scores: np.ndarray, how: str) -> np.ndarray:
    if how == "minimum":
        out = np.min(np.where(np.isnan(scores), np.inf, scores), axis=0)
        return np.where(np.isinf(out), np.nan, out)
    if how == "product":
        return np.asarray(np.nanprod(scores, axis=0), dtype=float)
    return np.array([fisher_combine(col, na_replace=0.5) for col in scores.T])


def _align(values: ArrayLike | None, index: pd.Index, name: str) -> pd.Series | None:
    if values is None:
        return None
    if isinstance(values, pd.Series):
        aligned = values.reindex(index)
    else:
        arr = np.asarray(values, dtype=object)
        if arr.shape != (len(index),):
            raise DataError(
                "E002",
                f"{name} has {arr.size} values for {len(index)} samples",
                f"give one {name} value per sample, or a Series indexed by sample ID",
            )
        aligned = pd.Series(arr, index=index)
    return aligned.rename(name)


def _controls(values: ArrayLike | None, index: pd.Index) -> pd.Series | None:
    aligned = _align(values, index, "negative_controls")
    if aligned is None:
        return None
    if aligned.isna().any():
        raise DataError(
            "E002",
            f"{int(aligned.isna().sum())} samples have no negative-control label",
            "mark every sample as control (True) or not (False)",
        )
    text = aligned.astype(str).str.strip().str.lower()
    truthy = {"true", "1", "yes", "y", "t", "1.0"}
    falsy = {"false", "0", "no", "n", "f", "0.0"}
    unknown = sorted(set(text) - truthy - falsy)
    if unknown:
        raise DataError(
            "E002",
            f"negative_controls has non-boolean values: {unknown[:5]}",
            "use True/False (or yes/no, 1/0) to mark negative controls",
        )
    return text.isin(truthy)


def _concentration(values: ArrayLike | None, index: pd.Index) -> pd.Series | None:
    aligned = _align(values, index, "dna_concentration")
    if aligned is None:
        return None
    numeric = pd.to_numeric(aligned, errors="coerce")
    bad_text = numeric.isna() & aligned.notna()
    if bad_text.any():
        raise DataError(
            "E002",
            f"dna_concentration has non-numeric values in {int(bad_text.sum())} samples",
            "give DNA concentration as numbers (missing values are allowed)",
        )
    if (numeric <= 0).any() or np.isinf(numeric.to_numpy(dtype=float)).any():
        raise DataError(
            "E002",
            f"dna_concentration must be positive and finite; {int((numeric <= 0).sum())} "
            "samples are zero or negative",
            "replace values below the detection limit by the detection limit, or leave them empty",
        )
    return numeric.astype(float)


def _check_counts(counts: pd.DataFrame) -> pd.DataFrame:
    values = counts.apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or np.isinf(values.to_numpy(dtype=float)).any():
        raise DataError("E002", "count table has missing, non-numeric or infinite values")
    if (values < 0).any().any():
        raise DataError("E002", "count table has negative values")
    return values.astype(float)


def _resolve_method(method: str, has_conc: bool, has_neg: bool) -> str:
    if method not in METHODS:
        raise ConfigError("C001", f"contaminant method must be one of {METHODS}: {method!r}")
    if method != "auto":
        return method
    if has_conc and has_neg:
        return "combined"
    if has_conc:
        return "frequency"
    if has_neg:
        return "prevalence"
    return "none"


def _thresholds(threshold: float | Sequence[float], method: str) -> tuple[float, float]:
    try:
        values = [float(t) for t in np.atleast_1d(np.asarray(threshold, dtype=float)).ravel()]
    except (TypeError, ValueError):
        values = []
    if not values or len(values) > 2 or any(not 0.0 <= t <= 1.0 for t in values):
        raise ConfigError(
            "C001",
            f"contaminant threshold must be one or two values in [0, 1]: {threshold!r}",
        )
    if len(values) == 2 and method not in ("either", "both"):
        raise ConfigError("C001", "two thresholds are only allowed with method 'either' or 'both'")
    return values[0], values[-1]


def identify_contaminants(
    counts: pd.DataFrame,
    *,
    negative_controls: ArrayLike | None = None,
    dna_concentration: ArrayLike | None = None,
    batches: ArrayLike | None = None,
    method: str = "auto",
    threshold: float | Sequence[float] = DEFAULT_THRESHOLD,
    batch_combine: str = "minimum",
    prevalence_test: str = "auto",
    action: str = "flag",
) -> tuple[pd.DataFrame, list[Notice]]:
    if batch_combine not in BATCH_COMBINE:
        raise ConfigError("C001", f"batch_combine must be one of {BATCH_COMBINE}")
    if prevalence_test not in PREVALENCE_TESTS:
        raise ConfigError("C001", f"prevalence_test must be one of {PREVALENCE_TESTS}")
    if action not in ACTIONS:
        raise ConfigError("C001", f"action must be one of {ACTIONS}: {action!r}")
    values = _check_counts(counts)
    neg = _controls(negative_controls, values.index)
    conc = _concentration(dna_concentration, values.index)
    batch = _align(batches, values.index, "batches")
    if batch is not None and batch.isna().any():
        raise DataError("E002", f"{int(batch.isna().sum())} samples have no batch label")
    has_neg = neg is not None and bool(neg.any())
    has_conc = conc is not None and bool(conc.notna().any())
    resolved = _resolve_method(method, has_conc, has_neg)
    t_freq, t_prev = _thresholds(threshold, resolved)
    notices: list[Notice] = []
    depth = values.sum(axis=1)
    keep = depth > 0
    values, depth = values.loc[keep], depth[keep]
    is_neg = neg.loc[values.index].to_numpy() if neg is not None else np.zeros(len(values), bool)
    rel = values.div(depth, axis=0)
    taxa = list(values.columns)
    present = (values > 0).to_numpy()
    n_samples = int((~is_neg).sum())
    n_controls = int(is_neg.sum())
    table = pd.DataFrame(
        {
            "taxon": taxa,
            "freq": rel.mean(axis=0).to_numpy() if len(rel) else np.nan,
            "prevalence": present[~is_neg].mean(axis=0) if n_samples else np.nan,
            "prevalence_controls": present[is_neg].mean(axis=0) if n_controls else np.nan,
            "score_frequency": np.nan,
            "score_prevalence": np.nan,
            "score": np.nan,
            "contaminant": False,
            "method": resolved,
        }
    )
    if resolved == "none":
        notices.append(
            Notice(
                "W112",
                "contaminant check requested but no negative controls or DNA concentration "
                "available; no taxa were flagged",
            )
        )
        return table[COLUMNS], notices
    do_freq = resolved in ("frequency", "combined", "minimum", "either", "both")
    do_prev = resolved in ("prevalence", "combined", "minimum", "either", "both")
    if do_freq and not has_conc:
        raise ConfigError(
            "C002",
            f"contaminant method {resolved!r} needs DNA concentration, which is missing",
            "give the DNA concentration column, or use method 'prevalence'",
        )
    if do_prev and not has_neg:
        raise ConfigError(
            "C002",
            f"contaminant method {resolved!r} needs negative controls, none were found",
            "mark negative controls, or use method 'frequency'",
        )
    if do_prev and n_controls < MIN_CONTROLS:
        notices.append(
            Notice(
                "W112",
                f"fewer than {MIN_CONTROLS} negative controls ({n_controls}): prevalence "
                "method has little power",
            )
        )
    labels = (
        batch.loc[values.index].astype(str).to_numpy()
        if batch is not None
        else np.zeros(len(values), dtype=object)
    )
    sizes = pd.Series(labels).value_counts()
    levels = sorted(str(v) for v in sizes.index[sizes >= 2]) if batch is not None else [0]
    if batch is not None:
        small = sorted(str(v) for v in sizes.index[sizes < 2])
        if not levels:
            raise DataError(
                "E004",
                "every batch contains zero or one samples with reads",
                "merge small batches or leave batches out",
            )
        if small:
            notices.append(
                Notice(
                    "W116",
                    f"{len(small)} batch(es) with a single sample with reads left out of the "
                    f"batch-wise contaminant test: {', '.join(small)}",
                )
            )
    conc_arr = conc.loc[values.index].to_numpy() if conc is not None else None
    rel_arr = rel.to_numpy()
    freq_scores = np.full((len(levels), len(taxa)), np.nan)
    prev_scores = np.full((len(levels), len(taxa)), np.nan)
    for i, level in enumerate(levels):
        in_batch = labels == level
        if do_freq and conc_arr is not None:
            rows = in_batch & ~is_neg & ~np.isnan(conc_arr)
            if rows.any():
                freq_scores[i] = score_frequency(rel_arr[rows], conc_arr[rows])
        if do_prev:
            prev_scores[i] = score_prevalence(
                present[in_batch], is_neg[in_batch], test=prevalence_test
            )
    p_freq = _combine_batches(freq_scores, batch_combine) if do_freq else table["score_frequency"]
    p_prev = _combine_batches(prev_scores, batch_combine) if do_prev else table["score_prevalence"]
    p_freq = np.asarray(p_freq, dtype=float)
    p_prev = np.asarray(p_prev, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if resolved == "frequency":
            score = p_freq
            flagged = score < t_freq
        elif resolved == "prevalence":
            score = p_prev
            flagged = score < t_prev
        elif resolved == "minimum":
            score = np.minimum(p_freq, p_prev)
            flagged = score < t_freq
        elif resolved == "combined":
            score = stats.chi2.sf(-2.0 * np.log(p_freq * p_prev), 4)
            flagged = score < t_freq
        elif resolved == "either":
            score = np.fmin(p_freq, p_prev)
            flagged = (p_freq < t_freq) | (p_prev < t_prev)
        else:
            score = np.maximum(p_freq, p_prev)
            flagged = (p_freq < t_freq) & (p_prev < t_prev)
    table["score_frequency"] = p_freq
    table["score_prevalence"] = p_prev
    table["score"] = np.asarray(score, dtype=float)
    table["contaminant"] = np.asarray(flagged, dtype=bool)
    n_flagged = int(table["contaminant"].sum())
    if n_flagged:
        verb = "flagged" if action == "flag" else "removed"
        notices.append(
            Notice(
                "W111",
                f"{n_flagged} taxa flagged as contaminants (method {resolved}, threshold "
                f"{_fmt(t_freq, t_prev, resolved)}); {verb}",
            )
        )
    return table[COLUMNS], notices


def _fmt(t_freq: float, t_prev: float, method: str) -> str:
    if method in ("either", "both") and t_freq != t_prev:
        return f"{t_freq:g} frequency, {t_prev:g} prevalence"
    return f"{t_prev if method == 'prevalence' else t_freq:g}"


def _contaminant_ids(contaminants: pd.DataFrame | Iterable[object]) -> set[str]:
    if isinstance(contaminants, pd.DataFrame):
        if not {"taxon", "contaminant"} <= set(contaminants.columns):
            raise ConfigError("C001", "contaminant table needs 'taxon' and 'contaminant' columns")
        flagged = contaminants.loc[contaminants["contaminant"].astype(bool), "taxon"]
        return {str(t) for t in flagged}
    return {str(t) for t in contaminants}


def remove_contaminants(
    counts: pd.DataFrame,
    contaminants: pd.DataFrame | Iterable[object],
    negative_controls: ArrayLike | None = None,
    *,
    drop_controls: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    flagged = _contaminant_ids(contaminants)
    neg = _controls(negative_controls, counts.index)
    removed: list[dict[str, str]] = []
    out = counts
    if drop_controls and neg is not None and neg.any():
        out = out.loc[~neg.to_numpy()]
        removed += [
            {"item_type": "sample", "item_id": str(s), "reason": "negative control"}
            for s in neg.index[neg.to_numpy()]
        ]
    taxa = [str(c) for c in out.columns]
    is_flagged = np.array([t in flagged for t in taxa], dtype=bool)
    removed += [
        {"item_type": "taxon", "item_id": t, "reason": "contaminant"}
        for t, f in zip(taxa, is_flagged, strict=True)
        if f
    ]
    only_controls = np.zeros(len(taxa), dtype=bool)
    if drop_controls and neg is not None and neg.any():
        only_controls = (out.sum(axis=0).to_numpy() == 0) & ~is_flagged
        removed += [
            {"item_type": "taxon", "item_id": t, "reason": "present only in negative controls"}
            for t, f in zip(taxa, only_controls, strict=True)
            if f
        ]
    out = out.loc[:, ~(is_flagged | only_controls)]
    report = pd.DataFrame(removed, columns=["item_type", "item_id", "reason"])
    return out, report


def mark_contaminant_edges(
    edges: pd.DataFrame,
    contaminants: pd.DataFrame | Iterable[object],
    *,
    columns: tuple[str, str] = ("taxon_a", "taxon_b"),
) -> pd.DataFrame:
    missing = [c for c in columns if c not in edges.columns]
    if missing:
        raise ConfigError("C001", f"edge table lacks columns {missing}")
    flagged = _contaminant_ids(contaminants)
    out = edges.copy()
    end_a = out[columns[0]].astype(str).isin(flagged)
    end_b = out[columns[1]].astype(str).isin(flagged)
    out["contaminant"] = (end_a | end_b).to_numpy(dtype=bool)
    return out
