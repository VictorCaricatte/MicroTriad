from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError, DataError, Notice
from microtriad.io.tables import Dataset
from microtriad.network.attribution import explain_factors
from microtriad.network.classify import NetworkResult, classify_edges
from microtriad.network.evidence import evidence_table
from microtriad.network.gradient import gradient_analysis
from microtriad.network.sensitivity import (
    Frequencies,
    sensitivity_table,
    threshold_scenarios,
    thresholds,
)
from microtriad.network.stability import SPLINE_DF, draw_subsamples
from microtriad.network.temporal import innovations, lag_pairs
from microtriad.preprocess import clr, filter_prevalence
from microtriad.preprocess.pln import latent_coordinates, pln_fit
from microtriad.validate import preview


@dataclass(frozen=True)
class Design:
    continuous: pd.DataFrame
    categorical: pd.DataFrame
    terms: dict[str, list[str]]
    references: dict[str, str]


def _indicators(values: pd.Series, name: str, reference: str | None) -> tuple[pd.DataFrame, str]:
    text = values.astype(str)
    counts = text.value_counts()
    levels = sorted(counts.index.tolist())
    if len(levels) < 2:
        raise ConfigError(
            "C003",
            f"categorical variable '{name}' has a single level ({levels[0]}); nothing to adjust",
            "remove it from network.condition_on.",
        )
    ref = (
        reference
        if reference is not None
        else max(levels, key=lambda v: (counts[v], -levels.index(v)))
    )
    cols = {f"{name}={lev}": (text == lev).astype(float) for lev in levels if lev != ref}
    return pd.DataFrame(cols, index=values.index), ref


def conditioning_design(
    metadata: pd.DataFrame,
    condition_on: Sequence[str],
    references: Mapping[str, str | None] | None = None,
) -> Design:
    if not condition_on:
        raise ConfigError("C001", "give at least one environmental variable to condition on")
    missing = [v for v in condition_on if v not in metadata.columns]
    if missing:
        raise ConfigError(
            "C002",
            f"environmental variable(s) not found in the metadata: {', '.join(missing)}",
            f"available columns: {', '.join(map(str, metadata.columns))}",
        )
    sub = metadata[list(condition_on)]
    absent = sub.index[sub.isna().any(axis=1)].tolist()
    if absent:
        raise DataError(
            "E002",
            f"{len(absent)} sample(s) without environmental measurements: "
            + preview([str(a) for a in absent]),
            "remove these samples or the variable (the `run` command does this and records it).",
        )
    numeric = [v for v in condition_on if pd.api.types.is_numeric_dtype(metadata[v])]
    terms: dict[str, list[str]] = {v: [v] for v in numeric}
    blocks, refs = [], {}
    for v in condition_on:
        if v in numeric:
            continue
        coded, refs[v] = _indicators(metadata[v], v, (references or {}).get(v))
        terms[v] = list(coded.columns)
        blocks.append(coded)
    categorical = pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=metadata.index)
    return Design(
        continuous=metadata[numeric].astype(float),
        categorical=categorical,
        terms={v: terms[v] for v in condition_on},
        references=refs,
    )


def infer(
    data: Dataset,
    condition_on: Sequence[str],
    *,
    min_prevalence: float = 0.2,
    pseudocount: float = 0.5,
    high: float = 0.8,
    low: float = 0.3,
    n_subsamples: int = 100,
    beta: float = 0.05,
    seed: int = 42,
    block: str | None = None,
    response: Literal["linear", "spline"] = "linear",
    spline_df: int = SPLINE_DF,
    error_sd: Sequence[float] | None = None,
    latent_factors: int | Literal["auto"] = "auto",
    n_jobs: int = 1,
    references: Mapping[str, str | None] | None = None,
    fdr_null_sets: int = 5,
    attribution: bool = True,
    sensitivity: bool = False,
    latent_method: Literal["pca", "joint"] = "pca",
    gradient: str | None = None,
    gradient_points: int = 3,
    subsampling: Literal["stars", "complementary"] = "stars",
    time: str | None = None,
    subject: str | None = None,
    composition: Literal["clr", "pln"] = "clr",
) -> tuple[NetworkResult, pd.DataFrame]:
    all_counts = data.counts
    lags = None
    if time is not None:
        lags = lag_pairs(data.metadata, time, subject)
        data = Dataset(
            data.counts.loc[lags.current], data.metadata.loc[lags.current], domains=data.domains
        )
    design = conditioning_design(data.metadata, condition_on, references)
    groups = None
    if block is not None:
        if block not in data.metadata.columns:
            raise ConfigError("C002", f"block variable not found in the metadata: {block}")
        if data.metadata[block].isna().any():
            raise DataError("E002", f"block variable '{block}' has missing values")
        groups = data.metadata[block].astype(str).to_numpy()
    counts, removed_taxa = filter_prevalence(data.counts, min_prevalence)
    if counts.shape[1] < 2:
        raise DataError(
            "E002",
            f"only {counts.shape[1]} taxon/taxa passed the {min_prevalence:.0%} prevalence filter",
            "lower min_prevalence or check the abundance table.",
        )
    covariates = design.categorical if design.categorical.shape[1] else None

    def fit(
        z_in: pd.DataFrame,
        latent: int | Literal["auto"],
        *,
        null_sets: int = 0,
        attribute: bool = False,
        error: Sequence[float] | None = error_sd,
    ) -> NetworkResult:
        return classify_edges(
            z_in,
            design.continuous,
            covariates=covariates,
            high=high,
            low=low,
            n_subsamples=n_subsamples,
            beta=beta,
            seed=seed,
            groups=groups,
            response=response,
            spline_df=spline_df,
            error_sd=error,
            latent_factors=latent,
            n_jobs=n_jobs,
            fdr_null_sets=null_sets,
            attribution=attribute,
            latent_method=latent_method,
            subsampling=subsampling,
        )

    domains = None if data.domains is None else data.domains.reindex(counts.columns)
    persistence: pd.Series | None = None
    pln_notices: list[Notice] = []

    def depth_offsets(table: pd.DataFrame) -> pd.DataFrame:
        full = all_counts.loc[table.index]
        if data.domains is None:
            log_depth = np.log(full.sum(axis=1).to_numpy(float))
            return pd.DataFrame(
                np.repeat(log_depth[:, None], table.shape[1], axis=1),
                index=table.index,
                columns=table.columns,
            )
        labels = data.domains.reindex(full.columns).astype(str)
        by_domain = full.T.groupby(labels.to_numpy()).sum().T
        own = data.domains.reindex(table.columns).astype(str).to_numpy()
        return pd.DataFrame(
            np.log(by_domain[own].to_numpy(float)), index=table.index, columns=table.columns
        )

    def coordinates(table: pd.DataFrame, pc: float) -> pd.DataFrame:
        if composition == "clr":
            return clr(table, pc, domains)
        fitted = pln_fit(
            table,
            offsets=depth_offsets(table),
            domains=domains,
            n_jobs=n_jobs,
            covariance="diagonal",
        )
        if not pln_notices:
            pln_notices.extend(fitted.notices)
        return latent_coordinates(fitted, center=True, domains=domains)

    def transform(pc: float) -> pd.DataFrame:
        nonlocal persistence
        if lags is None:
            return coordinates(counts, pc)
        z_all = coordinates(all_counts[counts.columns], pc)
        out, phi = innovations(z_all, lags)
        if persistence is None:
            persistence = phi
        return out

    z = transform(pseudocount)
    result = fit(z, latent_factors, null_sets=fdr_null_sets, attribute=attribution)
    if sensitivity:
        result.sensitivity = _sensitivity(
            result, fit, transform, z, pseudocount if composition == "clr" else None, error_sd
        )
    result.notices.extend(pln_notices)
    result.params["transform"] = composition
    if result.factor_scores is not None and result.factor_variance_share is not None:
        unused = data.metadata.drop(columns=list(condition_on))
        if unused.shape[1]:
            result.factors = explain_factors(
                result.factor_scores, result.factor_variance_share, unused, seed=seed
            )
    if gradient is not None:
        result.gradient, result.gradient_frequencies = _gradient(
            result,
            data,
            design,
            z,
            gradient,
            gradient_points,
            groups,
            n_subsamples,
            seed,
            n_jobs,
            subsampling,
        )
    result.evidence = evidence_table(
        result.edges, high=high, low=low, sensitivity=result.sensitivity
    )
    if response == "spline":
        result.params["spline_df"] = spline_df
    if lags is not None and persistence is not None:
        result.params.update(
            temporal="ar1",
            time=time,
            subject=subject,
            ar1_median=float(persistence.median()),
            n_lag_pairs=len(lags.current),
            median_time_step=float(np.median(lags.gap)),
        )
        dropped = len(all_counts) - len(lags.current)
        result.notices.append(
            Notice(
                "W212",
                f"conditioning on the past (AR(1) per taxon, median slope "
                f"{float(persistence.median()):.2f}): {dropped} sample(s) without an earlier "
                f"sample of the same subject served only as lags",
            )
        )
    result.params.update(
        condition_on=list(condition_on),
        categorical_references=design.references,
        block=block,
        min_prevalence=min_prevalence,
        pseudocount=pseudocount,
        n_taxa_in_network=int(counts.shape[1]),
    )
    return result, removed_taxa


def _sensitivity(
    base: NetworkResult,
    fit: Callable[..., NetworkResult],
    transform: Callable[[float], pd.DataFrame],
    z: pd.DataFrame,
    pseudocount: float | None,
    error_sd: Sequence[float] | None,
) -> pd.DataFrame:
    k = base.params["latent_factors"]
    assert isinstance(k, int)
    high, low = thresholds(base)
    scenarios = threshold_scenarios(base)
    refits: list[tuple[str, pd.DataFrame, int, Sequence[float] | None]] = []
    for pc in (0.1, 1.0):
        if pseudocount is not None and pc != pseudocount:
            refits.append((f"pseudocount={pc:g}", transform(pc), k, error_sd))
    for kk in (k - 1, k + 1):
        if kk >= 0:
            refits.append((f"latent_factors={kk}", z, kk, error_sd))
    if error_sd is not None:
        for f in (0.5, 1.5):
            refits.append((f"error_sd*{f:g}", z, k, [float(v) * f for v in error_sd]))
    skipped = []
    for name, data, latent, error in refits:
        try:
            refit = fit(data, latent, error=error)
        except ConfigError as err:
            skipped.append(f"{name} ({err.message})")
            continue
        scenarios[name] = Frequencies.of(refit, high, low)
    if skipped:
        base.notices.append(Notice("W204", "sensitivity scenarios skipped: " + "; ".join(skipped)))
    return sensitivity_table(base, [str(t) for t in z.columns], scenarios)


def _gradient(
    result: NetworkResult,
    data: Dataset,
    design: Design,
    z: pd.DataFrame,
    variable: str,
    n_points: int,
    groups: np.ndarray | None,
    n_subsamples: int,
    seed: int,
    n_jobs: int,
    subsampling: str = "stars",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if variable not in data.metadata.columns:
        raise ConfigError("C002", f"gradient variable not found in the metadata: {variable}")
    values = pd.to_numeric(data.metadata[variable], errors="coerce")
    if values.isna().any() or values.nunique() < 5:
        raise ConfigError(
            "C003",
            f"the gradient '{variable}' must be continuous, complete and take at least 5 values",
        )
    env = result.conditioning
    if env is None:
        env = np.column_stack(
            [design.continuous.to_numpy(float), design.categorical.to_numpy(float)]
        )
    if result.params.get("measurement_error_corrected"):
        result.notices.append(
            Notice(
                "W210",
                "networks along the gradient condition on the environment without the "
                "measurement-error correction (it has no per-sample residuals)",
            )
        )
    final = result.latent if result.latent is not None else result.conditional
    subsamples = draw_subsamples(len(z), n_subsamples, seed=seed, groups=groups, scheme=subsampling)
    return gradient_analysis(
        z.to_numpy(),
        env,
        values.to_numpy(float),
        [str(t) for t in z.columns],
        variable,
        lambda_=final.lambda_,
        lambdas=final.lambdas,
        subsamples=subsamples,
        high=float(result.params["high_threshold"]),  # type: ignore[arg-type]
        n_points=n_points,
        n_latent=result.latent_map,
        groups=groups,
        seed=seed,
        n_jobs=n_jobs,
    )
