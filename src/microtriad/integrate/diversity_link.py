"""Diversity–network link. Each module is summarised per sample by its eigengene, the
first principal component of the standardised CLR of its taxa with the sign of the mean
(Langfelder & Horvath 2007). Shannon entropy and the Simpson concentration are additive
over taxa, so each module's share of them is exact. A module is related to Hill numbers
(Hill 1973; Jost 2006) computed without its own taxa, so the module cannot correlate with
diversity through its own abundances, and to the environment, by Spearman correlation
and partial Spearman correlation on ranks residualised on the covariates; categorical
variables by the Kruskal–Wallis test with ε² (Tomczak & Tomczak 2014). q-values by
Benjamini & Hochberg (1995) within each table and covariate set."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from microtriad.diversity import hill_profile
from microtriad.errors import ConfigError, DataError
from microtriad.preprocess import clr

OUTSIDE = 0
NONE = "none"
CONTRIBUTION_COLUMNS = [
    "sample",
    "module",
    "relative_abundance",
    "shannon_contribution",
    "shannon_share",
    "simpson_contribution",
    "simpson_share",
]
DIVERSITY_COLUMNS = [
    "module",
    "diversity_order",
    "rho",
    "p_value",
    "q_value",
    "controlling_for",
    "n",
]
ENVIRONMENT_COLUMNS = [
    "module",
    "variable",
    "test",
    "effect",
    "p_value",
    "q_value",
    "controlling_for",
    "n",
]


@dataclass(frozen=True)
class DiversityLink:
    module_scores: pd.DataFrame
    variance_explained: pd.Series
    contribution: pd.DataFrame
    module_diversity: pd.DataFrame
    module_environment: pd.DataFrame


def _membership(modules: pd.DataFrame, counts: pd.DataFrame) -> dict[int, list[str]]:
    if not {"taxon", "module"} <= set(modules.columns):
        raise DataError("E002", "the modules table needs the columns 'taxon' and 'module'")
    columns = {str(c) for c in counts.columns}
    missing = sorted({str(t) for t in modules["taxon"]} - columns)
    if missing:
        raise DataError(
            "E002",
            f"{len(missing)} module taxa are absent from the abundance table, e.g. {missing[0]}",
            "use the same abundance table (after filtering) that built the network.",
        )
    groups: dict[int, list[str]] = {}
    for taxon, mod in zip(modules["taxon"], modules["module"], strict=True):
        groups.setdefault(int(mod), []).append(str(taxon))
    return {k: sorted(v) for k, v in sorted(groups.items())}


def _check_counts(counts: pd.DataFrame) -> None:
    values = counts.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise DataError("E002", "counts must be finite and non-negative")
    if len(counts) < 3:
        raise DataError("E002", f"at least 3 samples are needed: {len(counts)}")


def eigengene(z: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(z, dtype=float)
    centered = x - x.mean(axis=0)
    sd = centered.std(axis=0)
    varying = sd > 0
    if not varying.any():
        return np.zeros(len(x)), float("nan")
    scaled = centered[:, varying] / sd[varying]
    u, s, _ = np.linalg.svd(scaled, full_matrices=False)
    score = u[:, 0] * s[0]
    if score @ scaled.mean(axis=1) < 0:
        score = -score
    sd_score = score.std()
    score = score / sd_score if sd_score > 0 else score
    return score, float(s[0] ** 2 / (s**2).sum())


def module_scores(
    counts: pd.DataFrame,
    modules: pd.DataFrame,
    *,
    pseudocount: float = 0.5,
    domains: pd.Series | None = None,
    min_size: int = 2,
) -> tuple[pd.DataFrame, pd.Series]:
    _check_counts(counts)
    groups = _membership(modules, counts)
    z = clr(counts, pseudocount=pseudocount, domains=domains)
    z.columns = [str(c) for c in z.columns]
    scores: dict[int, np.ndarray] = {}
    explained: dict[int, float] = {}
    for mod, taxa in groups.items():
        if len(taxa) < min_size:
            continue
        scores[mod], explained[mod] = eigengene(z[taxa].to_numpy())
    frame = pd.DataFrame(scores, index=counts.index)
    frame.columns = pd.Index(list(scores), name="module")
    return frame, pd.Series(explained, name="variance_explained", dtype=float)


def contributions(counts: pd.DataFrame, modules: pd.DataFrame) -> pd.DataFrame:
    _check_counts(counts)
    groups = _membership(modules, counts)
    values = counts.to_numpy(dtype=float)
    total = values.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(total > 0, values / total, np.nan)
        terms = np.where(p > 0, -p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    squares = p**2
    columns = [str(c) for c in counts.columns]
    assigned = {t for taxa in groups.values() for t in taxa}
    labelled = dict(groups)
    rest = [c for c in columns if c not in assigned]
    if rest:
        labelled[OUTSIDE] = rest
    position = {c: k for k, c in enumerate(columns)}
    shannon = terms.sum(axis=1)
    simpson = squares.sum(axis=1)
    frames = []
    for mod, taxa in sorted(labelled.items()):
        idx = [position[t] for t in taxa]
        h = terms[:, idx].sum(axis=1)
        s2 = squares[:, idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            frames.append(
                pd.DataFrame(
                    {
                        "sample": counts.index.astype(str),
                        "module": mod,
                        "relative_abundance": p[:, idx].sum(axis=1),
                        "shannon_contribution": h,
                        "shannon_share": np.where(shannon > 0, h / shannon, np.nan),
                        "simpson_contribution": s2,
                        "simpson_share": np.where(simpson > 0, s2 / simpson, np.nan),
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["sample", "module"]).reset_index(drop=True)[CONTRIBUTION_COLUMNS]


def _design(env: pd.DataFrame) -> np.ndarray:
    parts = []
    for name in env.columns:
        col = env[name]
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            parts.append(stats.rankdata(col.to_numpy(dtype=float))[:, None])
        else:
            dummies = pd.get_dummies(col.astype(str), drop_first=True, dtype=float)
            if dummies.shape[1]:
                parts.append(dummies.to_numpy())
    return np.hstack(parts) if parts else np.empty((len(env), 0))


def partial_spearman(
    x: np.ndarray, y: np.ndarray, covariates: pd.DataFrame | None = None
) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    cov = None
    if covariates is not None and covariates.shape[1]:
        ok &= covariates.notna().all(axis=1).to_numpy()
        cov = covariates.loc[ok]
    n = int(ok.sum())
    rx, ry = stats.rankdata(x[ok]), stats.rankdata(y[ok])
    k = 0
    if cov is not None:
        design = np.column_stack([np.ones(n), _design(cov)])
        k = np.linalg.matrix_rank(design) - 1
        rx = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
        ry = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    df = n - 2 - k
    if df < 1 or np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan"), float("nan"), n
    rho = float(np.clip(np.corrcoef(rx, ry)[0, 1], -1.0, 1.0))
    t = rho * np.sqrt(df / max(1.0 - rho**2, 1e-300))
    return rho, float(2 * stats.t.sf(abs(t), df)), n


def _bh(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["q_value"] = np.nan
    for _, idx in frame.groupby(by, sort=False).groups.items():
        p = frame.loc[idx, "p_value"].to_numpy(dtype=float)
        ok = np.isfinite(p)
        if ok.any():
            q = np.full(len(p), np.nan)
            q[ok] = stats.false_discovery_control(p[ok], method="bh")
            frame.loc[idx, "q_value"] = q
    return frame


def _numeric(col: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col))


def module_diversity(
    counts: pd.DataFrame,
    modules: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    environment: pd.DataFrame | None = None,
    orders: Sequence[float] = (0, 1, 2),
) -> pd.DataFrame:
    groups = _membership(modules, counts)
    env = None if environment is None else environment.reindex(counts.index)
    controls = [NONE] + (
        [";".join(map(str, env.columns))] if env is not None and env.shape[1] else []
    )
    rows = []
    for mod in scores.columns:
        rest = counts.drop(columns=[c for c in counts.columns if str(c) in set(groups[int(mod)])])
        hill = hill_profile(rest, orders)
        for q, column in zip(orders, hill.columns, strict=True):
            for control in controls:
                cov = None if control == NONE else env
                rho, p, n = partial_spearman(scores[mod].to_numpy(), hill[column].to_numpy(), cov)
                rows.append(
                    {
                        "module": int(mod),
                        "diversity_order": float(q),
                        "rho": rho,
                        "p_value": p,
                        "controlling_for": control,
                        "n": n,
                    }
                )
    frame = pd.DataFrame(rows, columns=[c for c in DIVERSITY_COLUMNS if c != "q_value"])
    frame = _bh(frame, "controlling_for") if len(frame) else frame.assign(q_value=[])
    frame["partial"] = frame["controlling_for"] != NONE
    frame = frame.sort_values(["partial", "module", "diversity_order"], kind="stable")
    return frame.reset_index(drop=True)[DIVERSITY_COLUMNS]


def _kruskal(score: np.ndarray, groups: pd.Series) -> tuple[float, float, int]:
    ok = groups.notna().to_numpy() & np.isfinite(score)
    labels = groups[ok].astype(str).to_numpy()
    values = score[ok]
    levels = [values[labels == g] for g in np.unique(labels)]
    n = int(ok.sum())
    if len(levels) < 2 or n <= len(levels):
        return float("nan"), float("nan"), n
    try:
        h, p = stats.kruskal(*levels)
    except ValueError:
        return float("nan"), float("nan"), n
    return float(max(h - len(levels) + 1, 0.0) / (n - len(levels))), float(p), n


def module_environment(scores: pd.DataFrame, environment: pd.DataFrame) -> pd.DataFrame:
    env = environment.reindex(scores.index)
    rows = []
    for mod in scores.columns:
        score = scores[mod].to_numpy(dtype=float)
        for var in env.columns:
            others = env.drop(columns=[var])
            if not _numeric(env[var]):
                eps, p, n = _kruskal(score, env[var])
                rows.append(
                    {
                        "module": int(mod),
                        "variable": str(var),
                        "test": "kruskal_epsilon2",
                        "effect": eps,
                        "p_value": p,
                        "controlling_for": NONE,
                        "n": n,
                    }
                )
                continue
            x = env[var].to_numpy(dtype=float)
            sets = [(NONE, None)]
            if others.shape[1]:
                sets.append((";".join(map(str, others.columns)), others))
            for control, cov in sets:
                rho, p, n = partial_spearman(score, x, cov)
                rows.append(
                    {
                        "module": int(mod),
                        "variable": str(var),
                        "test": "spearman" if cov is None else "partial_spearman",
                        "effect": rho,
                        "p_value": p,
                        "controlling_for": control,
                        "n": n,
                    }
                )
    frame = pd.DataFrame(rows, columns=[c for c in ENVIRONMENT_COLUMNS if c != "q_value"])
    if not len(frame):
        return frame.assign(q_value=[])[ENVIRONMENT_COLUMNS]
    frame["family"] = np.where(frame["controlling_for"] == NONE, "marginal", "partial")
    frame = _bh(frame, "family").drop(columns="family")
    frame = frame.sort_values(["module", "variable", "test"]).reset_index(drop=True)
    return frame[ENVIRONMENT_COLUMNS]


def diversity_link(
    counts: pd.DataFrame,
    modules: pd.DataFrame,
    *,
    environment: pd.DataFrame | None = None,
    orders: Sequence[float] = (0, 1, 2),
    pseudocount: float = 0.5,
    domains: pd.Series | None = None,
    min_size: int = 2,
) -> DiversityLink:
    if min_size < 1:
        raise ConfigError("C001", f"min_size must be >= 1: {min_size}")
    if environment is not None:
        missing = counts.index.difference(environment.index)
        if len(missing):
            raise DataError(
                "E002",
                f"{len(missing)} samples have no environmental row, e.g. {missing[0]}",
            )
    scores, explained = module_scores(
        counts, modules, pseudocount=pseudocount, domains=domains, min_size=min_size
    )
    contribution = contributions(counts, modules)
    diversity = module_diversity(counts, modules, scores, environment=environment, orders=orders)
    env_frame = (
        module_environment(scores, environment)
        if environment is not None and environment.shape[1]
        else pd.DataFrame({c: [] for c in ENVIRONMENT_COLUMNS})
    )
    return DiversityLink(scores, explained, contribution, diversity, env_frame)
