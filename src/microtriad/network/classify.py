"""Marginal, conditional and latent networks on the same subsamples. Classes from the
selection frequencies with thresholds high (0.8) and low (0.3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError, DataError, Notice
from microtriad.network.attribution import explain, factor_scores, term_frequencies
from microtriad.network.calibrate import fdr_curve, null_frequencies, q_values
from microtriad.network.joint import JOINT_MAX_TAXA, fit_joint, joint_scores, removal_map
from microtriad.network.partial import partial_correlations
from microtriad.network.stability import (
    SPLINE_DF,
    Latent,
    StabilityResult,
    check_inputs,
    condition,
    count_latent_factors,
    draw_subsamples,
    selection_frequencies,
    spline_basis,
)

CONDITIONAL = "conditional"
ENV_MEDIATED = "environment_mediated"
INDETERMINATE = "indeterminate"
LATENT_MEDIATED = "latent_mediated"
EDGE_CLASSES = (CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED, INDETERMINATE)
RESPONSES = ("linear", "spline")
EDGE_COLUMNS = [
    "taxon_a",
    "taxon_b",
    "sign",
    "weight",
    "freq_marginal",
    "freq_conditional",
    "freq_latent",
    "edge_class",
    "masked",
    "fdr",
    "explained_by",
]


# below this reliability the moment correction leaves a measurable leak (D69)
MIN_RELIABILITY = 0.7


def edge_classes(
    freq_marginal: np.ndarray,
    freq_conditional: np.ndarray,
    freq_latent: np.ndarray | None,
    high: float,
    low: float,
) -> np.ndarray:
    stack = [freq_marginal, freq_conditional] + ([freq_latent] if freq_latent is not None else [])
    is_edge = np.max(stack, axis=0) >= high
    final = freq_latent if freq_latent is not None else freq_conditional
    cls = np.select(
        [final >= high, freq_conditional <= low, final <= low],
        [CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED],
        default=INDETERMINATE,
    ).astype(object)
    return np.where(is_edge, cls, None)


@dataclass
class NetworkResult:
    edges: pd.DataFrame
    marginal: StabilityResult
    conditional: StabilityResult
    params: dict[str, object]
    notices: list[Notice] = field(default_factory=list)
    latent: StabilityResult | None = None
    attribution: pd.DataFrame | None = None
    factor_scores: np.ndarray | None = None
    factor_variance_share: np.ndarray | None = None
    factors: pd.DataFrame | None = None
    sensitivity: pd.DataFrame | None = None
    evidence: pd.DataFrame | None = None
    gradient: pd.DataFrame | None = None
    gradient_frequencies: pd.DataFrame | None = None
    conditioning: np.ndarray | None = None
    latent_map: Latent = 0


def classify_edges(
    z: pd.DataFrame | np.ndarray,
    env: pd.DataFrame | np.ndarray,
    taxa: Sequence[str] | None = None,
    *,
    high: float = 0.8,
    low: float = 0.3,
    lambdas: np.ndarray | None = None,
    n_subsamples: int = 100,
    beta: float = 0.05,
    seed: int = 42,
    groups: Sequence[object] | np.ndarray | None = None,
    response: Literal["linear", "spline"] = "linear",
    spline_df: int = SPLINE_DF,
    error_sd: Sequence[float] | np.ndarray | None = None,
    latent_factors: int | Literal["auto"] = "auto",
    n_jobs: int = 1,
    covariates: pd.DataFrame | np.ndarray | None = None,
    fdr_null_sets: int = 5,
    attribution: bool = True,
    latent_method: Literal["pca", "joint"] = "pca",
    subsampling: Literal["stars", "complementary"] = "stars",
) -> NetworkResult:
    if response not in RESPONSES:
        raise ConfigError("C001", f"unknown response '{response}'", f"use one of {RESPONSES}.")
    if not 0.0 <= low < high <= 1.0:
        raise ConfigError("C001", f"thresholds must satisfy 0 ≤ low < high ≤ 1: {low}, {high}")
    if taxa is None:
        if not isinstance(z, pd.DataFrame):
            raise ConfigError("C001", "pass `taxa` when `z` is not a DataFrame")
        taxa = [str(t) for t in z.columns]
    zarr = np.asarray(z, dtype=float)
    earr = np.asarray(env, dtype=float)
    earr = earr.reshape(len(earr), -1)
    n_continuous = earr.shape[1]
    carr = None
    if covariates is not None:
        carr = np.asarray(covariates, dtype=float).reshape(len(covariates), -1)
        if carr.shape[0] != zarr.shape[0]:
            raise DataError(
                "E002",
                f"the covariates have {carr.shape[0]} samples and the abundance {zarr.shape[0]}",
            )
    if n_continuous + (0 if carr is None else carr.shape[1]) == 0:
        raise ConfigError("C001", "give at least one environmental variable to condition on")
    if len(taxa) != zarr.shape[1]:
        raise DataError("E002", f"{len(taxa)} taxon names for {zarr.shape[1]} columns")
    check_inputs(zarr, earr)
    if carr is not None:
        check_inputs(zarr, carr)
    names = (
        [str(c) for c in env.columns]
        if isinstance(env, pd.DataFrame)
        else [f"x{k + 1}" for k in range(n_continuous)]
    )
    width = spline_df if response == "spline" else 1
    terms: dict[str, list[int]] = {
        name: list(range(k * width, (k + 1) * width)) for k, name in enumerate(names)
    }
    if response == "spline" and n_continuous:
        earr = spline_basis(earr, spline_df, names if isinstance(env, pd.DataFrame) else None)
    if carr is not None:
        start = earr.shape[1]
        labels = (
            [str(c).split("=")[0] for c in covariates.columns]
            if isinstance(covariates, pd.DataFrame)
            else [f"covariate{k + 1}" for k in range(carr.shape[1])]
        )
        for k, label in enumerate(labels):
            terms.setdefault(label, []).append(start + k)
        earr = np.column_stack([earr, carr])

    subsamples = draw_subsamples(
        len(zarr), n_subsamples, seed=seed, groups=groups, scheme=subsampling
    )
    smallest = min(len(s) for s in subsamples)
    if 2 * (earr.shape[1] + 1) > smallest:
        raise ConfigError(
            "C001",
            f"{earr.shape[1] + 1} environmental terms for subsamples of {smallest} samples; "
            "the conditional network would be fitted on almost no residual information",
            "condition on fewer variables, lower spline_df or use response: linear.",
        )
    error_var = None
    if error_sd is not None:
        sd = np.asarray(error_sd, dtype=float).reshape(-1)
        if response != "linear":
            raise ConfigError(
                "C001",
                "measurement-error correction works with response: linear only",
                "remove error_sd from the dictionary or use response: linear.",
            )
        if sd.shape[0] != n_continuous or (sd < 0).any() or not np.isfinite(sd).all():
            raise ConfigError("C001", f"error_sd needs one value ≥ 0 per continuous variable: {sd}")
        if (sd > 0).any():
            error_var = np.concatenate([sd**2, np.zeros(earr.shape[1] - n_continuous)])

    def frequencies(e: np.ndarray | None, n_latent: Latent = 0) -> StabilityResult:
        return selection_frequencies(
            zarr,
            e,
            lambdas=lambdas,
            subsamples=subsamples,
            beta=beta,
            error_var=None if e is None else error_var,
            n_latent=n_latent,
            n_jobs=n_jobs,
        )

    notices: list[Notice] = []
    if error_var is not None:
        spread = earr[:, :n_continuous].var(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            reliability = np.where(spread > 0, 1 - error_var[:n_continuous] / spread, np.nan)
        for name, rel in zip(names, reliability, strict=True):
            if rel < MIN_RELIABILITY:
                notices.append(
                    Notice(
                        "W215",
                        f"reliability of '{name}' is {max(rel, 0.0):.2f} (error sd against its "
                        "spread): the correction leaves part of its effect, which the empirical "
                        "FDR does not count; conditional edges between taxa that respond to it "
                        "may be environmental",
                    )
                )
    if latent_factors == "auto":
        # with measurement error, counted on the corrected residual covariance (D69)
        n_latent = count_latent_factors(condition(zarr, earr, error_var), seed=seed)
        notices.append(
            Notice(
                "W202",
                f"{n_latent} latent factor(s) estimated by parallel analysis"
                + ("; edges they alone explain are classed latent_mediated" if n_latent else ""),
            )
        )
    else:
        n_latent = int(latent_factors)
        if n_latent < 0:
            raise ConfigError("C001", f"latent_factors must be ≥ 0 or 'auto': {latent_factors}")
    if 2 * (earr.shape[1] + n_latent + 1) > smallest:
        raise ConfigError(
            "C001",
            f"{n_latent} latent factors on top of {earr.shape[1]} environmental terms are too "
            f"many for subsamples of {smallest} samples",
            "lower latent_factors or condition on fewer variables.",
        )
    removal: Latent = n_latent
    joint = None
    if latent_method not in ("pca", "joint"):
        raise ConfigError("C001", f"latent_method must be pca or joint: {latent_method}")
    if latent_method == "joint" and n_latent:
        if zarr.shape[1] > JOINT_MAX_TAXA:
            notices.append(
                Notice(
                    "W206",
                    f"latent_method joint is limited to {JOINT_MAX_TAXA} taxa "
                    f"({zarr.shape[1]} here); principal components were used",
                )
            )
        else:
            residual = condition(zarr, earr)
            joint = fit_joint(residual, rank=n_latent)
            if joint.rank != n_latent:
                notices.append(
                    Notice(
                        "W202",
                        f"the joint latent model kept {joint.rank} factor(s) instead of "
                        f"{n_latent}; the network uses {joint.rank}",
                    )
                )
            n_latent = joint.rank
            removal = removal_map(joint, residual) if n_latent else 0
    marginal, conditional = frequencies(None), frequencies(earr)
    latent = frequencies(earr, removal) if n_latent else None
    fm, fc = marginal.frequencies, conditional.frequencies
    fl = latent.frequencies if latent is not None else None

    i, j = np.triu_indices(len(taxa), 1)
    final_net = latent if latent is not None else conditional
    q_all = np.full(len(i), np.nan)
    fdr_conditional = None
    if fdr_null_sets > 0:
        null = null_frequencies(
            zarr,
            earr,
            lambda_=final_net.lambda_,
            lambdas=final_net.lambdas,
            subsamples=subsamples,
            n_sets=fdr_null_sets,
            error_var=error_var,
            n_latent=removal,
            groups=groups,
            seed=seed,
            keys=list(taxa),
            n_jobs=n_jobs,
        )
        observed = final_net.frequencies[i, j]
        q_all = q_values(observed, null)
        fdr_conditional = float(fdr_curve(observed, null, np.array([high]))[0])
        notices.append(
            Notice(
                "W203",
                f"estimated false discovery rate of conditional edges: {fdr_conditional:.2f} "
                f"({fdr_null_sets} null data sets; noise only, not unmeasured confounding)",
            )
        )
    all_classes = edge_classes(fm[i, j], fc[i, j], None if fl is None else fl[i, j], high, low)
    keep = all_classes != None  # noqa: E711 (elementwise)
    i, j, q_edges, edge_class = i[keep], j[keep], q_all[keep], all_classes[keep].astype(str)

    scores = share = None
    if n_latent and joint is not None:
        scores, share = joint_scores(joint, condition(zarr, earr))
    elif n_latent:
        scores, share = factor_scores(zarr, earr, n_latent)
    single: dict[str, np.ndarray] = {}
    if attribution and len(i):
        single = term_frequencies(
            zarr,
            earr,
            terms,
            subsamples=subsamples,
            lambdas=conditional.lambdas,
            lambda_conditional=conditional.lambda_,
            scores=scores,
            lambda_latent=None if latent is None else latent.lambda_,
            error_var=error_var,
            n_jobs=n_jobs,
        )
    freq_m, freq_c = fm[i, j], fc[i, j]
    freq_l = fl[i, j] if fl is not None else np.full(len(i), np.nan)
    explained_by = np.full(len(i), None, dtype=object)
    attribution_table = None
    if single:
        env_terms = {k: v[i, j] for k, v in single.items() if k in terms}
        lat_terms = {k: v[i, j] for k, v in single.items() if k not in terms}
        env_label, _ = explain(freq_m, env_terms, freq_c)
        env_drop = freq_m - freq_c
        if lat_terms:
            lat_label, _ = explain(freq_c, lat_terms, freq_l)
            lat_drop = freq_c - freq_l
            chosen = np.where(lat_drop > env_drop, lat_label, env_label)
        else:
            chosen = env_label
        explained_by = np.where(edge_class == CONDITIONAL, None, chosen).astype(object)
        attribution_table = pd.DataFrame({f"freq_{k}": v[i, j] for k, v in single.items()})
    weight = np.full(len(i), np.nan)
    is_cond = edge_class == CONDITIONAL
    if is_cond.any():
        adjusted = condition(zarr, earr, error_var, removal)
        weight[is_cond] = partial_correlations(adjusted, i[is_cond], j[is_cond])
    sign = pd.array([pd.NA if np.isnan(w) else int(np.sign(w)) for w in weight], dtype="Int64")
    names_arr = np.asarray(taxa, dtype=object)
    a, b = names_arr[i], names_arr[j]
    swap = a > b
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    order_frame = pd.DataFrame(
        {
            "taxon_a": a,
            "taxon_b": b,
            "sign": sign,
            "weight": weight,
            "freq_marginal": freq_m,
            "freq_conditional": freq_c,
            "freq_latent": freq_l,
            "edge_class": edge_class,
            "masked": freq_m < high,
            "fdr": q_edges,
            "explained_by": explained_by,
        },
        columns=EDGE_COLUMNS,
    ).sort_values(["taxon_a", "taxon_b"])
    edges = order_frame.reset_index(drop=True)
    if attribution_table is not None:
        attribution_table = pd.concat(
            [
                edges[["taxon_a", "taxon_b", "edge_class", "explained_by"]],
                attribution_table.loc[order_frame.index].reset_index(drop=True),
            ],
            axis=1,
        )

    networks = [("marginal", marginal), ("conditional", conditional)]
    if latent is not None:
        networks.append(("latent", latent))
    notices += [
        Notice("W201", f"{name} network: no λ reached D(λ) ≤ {beta}; the sparsest one was used")
        for name, res in networks
        if not res.stable
    ]
    params: dict[str, object] = {
        "high_threshold": high,
        "low_threshold": low,
        "stars_beta": beta,
        "n_subsamples": len(subsamples),
        "subsampling": subsampling,
        "mean_subsample_size": float(np.mean([len(s) for s in subsamples])),
        "block_subsampling": groups is not None,
        "seed": seed,
        "response": response,
        "environment_terms": int(earr.shape[1]),
        "covariate_terms": 0 if carr is None else int(carr.shape[1]),
        "measurement_error_corrected": error_var is not None,
        "latent_factors": n_latent,
        "latent_method": "joint" if joint is not None else "pca",
        "latent_factors_requested": latent_factors,
        "lambda_marginal": marginal.lambda_,
        "lambda_conditional": conditional.lambda_,
        "lambda_latent": latent.lambda_ if latent is not None else None,
        "fdr_null_sets": fdr_null_sets,
        "fdr_conditional": fdr_conditional,
    }
    params["attribution_terms"] = list(single)
    return NetworkResult(
        edges,
        marginal,
        conditional,
        params,
        notices,
        latent,
        attribution_table,
        scores,
        share,
        conditioning=earr,
        latent_map=removal if n_latent else 0,
    )
