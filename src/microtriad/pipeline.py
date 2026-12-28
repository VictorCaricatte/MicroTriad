from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import pandas as pd

from microtriad import analyses
from microtriad.checkpoint import Checkpoints
from microtriad.config import Config, Dictionary, load_dictionary
from microtriad.design.planner import PilotModel, fit_pilot, plan, summarize
from microtriad.diversity import hill_profile
from microtriad.diversity.coverage import coverage_standardized
from microtriad.errors import ConfigError, Notice
from microtriad.io import (
    Dataset,
    ancestor_features,
    check_min_samples,
    combine_domains,
    lineage_of,
    nested_pairs,
    read_tables,
    read_taxonomy,
)
from microtriad.io.tables import DOMAIN_SEPARATOR
from microtriad.network import NetworkResult, infer
from microtriad.network.infer import conditioning_design
from microtriad.network.stability import spline_basis, subsample_size
from microtriad.preprocess import clr, filter_depth
from microtriad.validate import preview
from microtriad.validate.dictionary import TypedMetadata, apply_dictionary

Stage = Literal["diversity", "network"]
CONDITIONING_ROLES = ("environment", "technical")
T = TypeVar("T")


@dataclass
class Validation:
    data: Dataset
    dictionary: Dictionary
    typed: TypedMetadata
    n_samples_read: int
    n_taxa_read: int


@dataclass
class RunResult:
    config: Config
    validation: Validation
    data: Dataset
    qc_samples: pd.DataFrame
    qc_taxa: pd.DataFrame
    alpha: pd.DataFrame | None = None
    network: NetworkResult | None = None
    taxonomy: pd.Series | None = None
    notices: list[Notice] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


def _timed(log: list[str], label: str, action: Callable[[], T]) -> T:
    start = time.perf_counter()
    out = action()
    log.append(f"{label}: {time.perf_counter() - start:.2f} s")
    return out


def validate_inputs(cfg: Config) -> Validation:
    dictionary = load_dictionary(cfg.inputs.dictionary)

    def read(path: Path) -> Dataset:
        return read_tables(
            path,
            cfg.inputs.metadata,
            min_samples=cfg.checks.min_samples,
            depth_ratio_warning=cfg.checks.depth_ratio_warning,
            infer_types=False,
        )

    abundance = cfg.inputs.abundance
    if isinstance(abundance, dict):
        data = combine_domains(
            {name: read(path) for name, path in abundance.items()}, cfg.checks.min_samples
        )
    else:
        data = read(abundance)
    typed = apply_dictionary(
        data.metadata,
        dictionary,
        max_missing_fraction=cfg.checks.max_missing_fraction,
        max_env_correlation=cfg.checks.max_env_correlation,
        focus=cfg.network.condition_on,
    )
    n_read = data.counts.shape[0] + data.removed_samples["sample_id"].nunique()
    p_read = data.counts.shape[1]
    aligned = Dataset(
        counts=data.counts,
        metadata=typed.metadata,
        removed_samples=data.removed_samples,
        notices=[*data.notices, *typed.notices],
        domains=data.domains,
    )
    return Validation(aligned, dictionary, typed, n_read, p_read)


def _alpha(counts: pd.DataFrame, domains: pd.Series | None, q: Sequence[float]) -> pd.DataFrame:
    if domains is None:
        return hill_profile(counts, q)
    parts = []
    for name in pd.unique(domains.to_numpy()):
        cols = domains.index[domains == name]
        part = hill_profile(counts[cols], q)
        part.columns = [f"{name}{DOMAIN_SEPARATOR}{c}" for c in part.columns]
        parts.append(part)
    return pd.concat(parts, axis=1)


def _alpha_coverage(
    cfg: Config, counts: pd.DataFrame, domains: pd.Series | None
) -> tuple[pd.DataFrame, list[Notice]]:
    d = cfg.diversity
    level = None if d.coverage == "auto" else float(d.coverage)  # type: ignore[arg-type]
    groups = (
        [("", counts)]
        if domains is None
        else [
            (str(name), counts[domains.index[domains == name]])
            for name in pd.unique(domains.to_numpy())
        ]
    )
    parts: list[pd.DataFrame] = []
    notices: list[Notice] = []
    for name, part in groups:
        res = coverage_standardized(
            part,
            d.hill_q,
            coverage=level,
            n_bootstrap=d.n_bootstrap,
            conf=d.conf,
            seed=cfg.seed,
            n_jobs=cfg.resources.n_jobs,
        )
        table = res.table
        if name:
            table.insert(1, "domain", name)
            notices.extend(Notice(n.code, f"{name}: {n.message}") for n in res.notices)
        else:
            notices.extend(res.notices)
        parts.append(table)
    return pd.concat(parts, ignore_index=True), notices


def _conditioning(cfg: Config, validation: Validation) -> tuple[list[str], list[Notice]]:
    specs = validation.dictionary.variables
    unknown = [v for v in cfg.network.condition_on if v not in specs]
    if unknown:
        raise ConfigError(
            "C002",
            f"network.condition_on has variable(s) not in the dictionary: {preview(unknown)}",
        )
    wrong = [
        v
        for v in cfg.network.condition_on
        if specs[v].role not in CONDITIONING_ROLES or specs[v].type == "date"
    ]
    if wrong:
        raise ConfigError(
            "C003",
            f"network.condition_on accepts continuous or categorical environment or technical "
            f"variables; not valid: {preview(wrong)}",
            "dates cannot be conditioned on directly; derive a continuous variable (e.g. "
            "day of year) or a categorical one (e.g. season).",
        )
    excluded = validation.typed.excluded
    kept = [v for v in cfg.network.condition_on if v not in excluded]
    notices: list[Notice] = []
    if not kept:
        raise ConfigError(
            "C002",
            "every network.condition_on variable was excluded for missing values (W103)",
            "measure the environment in more samples or raise checks.max_missing_fraction.",
        )
    return kept, notices


def preflight(cfg: Config, validation: Validation) -> list[Notice]:
    data = validation.data
    notices: list[Notice] = []
    if data.domains is None:
        depth = data.counts.sum(axis=1)
    else:
        depth = data.counts.T.groupby(data.domains.to_numpy()).sum().T.min(axis=1)
    kept = depth.index[(depth >= cfg.preprocessing.min_depth) & (depth > 0)]
    check_min_samples(len(kept), cfg.checks.min_samples, "after the depth filter")
    if cfg.inputs.taxonomy is not None:
        taxonomy = read_taxonomy(cfg.inputs.taxonomy)
        named = sum(bool(v) for v in lineage_of(data.counts.columns, taxonomy))
        if named < data.counts.shape[1]:
            notices.append(
                Notice(
                    "W110",
                    f"{data.counts.shape[1] - named} taxon/taxa without a lineage in the taxonomy",
                )
            )
    condition_on, _ = _conditioning(cfg, validation)
    meta = data.metadata.loc[kept]
    block, gradient = cfg.network.subsample_by, cfg.network.gradient
    needed = [v for v in (block, gradient, cfg.network.time, cfg.network.subject) if v]
    missing = [v for v in needed if v not in meta.columns]
    if missing:
        raise ConfigError("C002", f"variable(s) not in the metadata: {preview(missing)}")
    specs = validation.dictionary.variables
    if block and specs[block].role != "block":
        notices.append(
            Notice(
                "W113",
                f"network.subsample_by '{block}' has role '{specs[block].role}' in the "
                "dictionary; it is used as a block (samples of one level are never split)",
            )
        )
    time = cfg.network.time
    if time and time in specs and specs[time].type == "categorical":
        raise ConfigError(
            "C003",
            f"network.time '{time}' must be a date or a number, not categorical",
            "declare it in the dictionary with type date or continuous.",
        )
    if gradient:
        values = pd.to_numeric(meta[gradient], errors="coerce")
        if specs[gradient].type != "continuous" or values.nunique() < 5:
            raise ConfigError(
                "C003",
                f"the gradient '{gradient}' must be continuous and take at least 5 values",
            )
    complete = meta.index[meta[condition_on + needed].notna().all(axis=1)]
    check_min_samples(len(complete), cfg.checks.min_samples, "with complete environment")
    references = {v: specs[v].reference for v in condition_on}
    design = conditioning_design(meta.loc[complete], condition_on, references)
    n_cont = design.continuous.shape[1]
    if cfg.network.response == "spline" and n_cont:
        n_cont = spline_basis(design.continuous.to_numpy(float), cfg.network.spline_df).shape[1]
    terms = n_cont + design.categorical.shape[1]
    size = subsample_size(len(complete), cfg.network.subsampling)
    if 2 * (terms + 1) > size:
        raise ConfigError(
            "C001",
            f"{terms + 1} environmental terms for subsamples of about {size} samples; "
            "the conditional network would be fitted on almost no residual information",
            "condition on fewer variables, lower spline_df or use response: linear.",
        )
    return notices


def run(
    cfg: Config,
    *,
    only: Stage | None = None,
    progress: Callable[[str], None] | None = None,
    checkpoints: Checkpoints | None = None,
) -> RunResult:
    log: list[str] = []
    saved = (
        checkpoints if checkpoints is not None else Checkpoints(cfg, resume=False, enabled=False)
    )

    def timed(label: str, action: Callable[[], T]) -> T:
        if progress is not None:
            progress(label)
        before = len(saved.reused)
        value = _timed(log, label, action)
        if len(saved.reused) > before:
            log[-1] += " (reused from checkpoint)"
        return value

    validation = timed("validation", lambda: validate_inputs(cfg))
    data = validation.data
    notices = list(data.notices)
    tables: dict[str, pd.DataFrame] = {}
    contaminant_table = None
    if cfg.contaminants.enabled:
        contaminant_table, controls, found = timed(
            "contaminants", lambda: analyses.contaminants(cfg, data.counts, data.metadata)
        )
        notices.extend(found)
        tables["02_qc/contaminants.tsv"] = contaminant_table
        drop_taxa: list[str] = []
        if cfg.contaminants.action == "remove":
            drop_taxa = (
                contaminant_table.loc[contaminant_table["contaminant"].astype(bool), "taxon"]
                .astype(str)
                .tolist()
            )
        kept = data.counts.drop(index=controls, columns=drop_taxa)
        data = Dataset(
            kept,
            data.metadata,
            pd.concat(
                [
                    data.removed_samples,
                    pd.DataFrame(
                        {"sample_id": controls, "stage": "qc", "reason": "negative control"}
                    ),
                ],
                ignore_index=True,
            ),
            data.notices,
            data.domains if data.domains is None else data.domains.drop(drop_taxa),
        )

    domains = data.domains
    depth = data.counts.sum(axis=1)
    qc_samples = pd.DataFrame({"depth": depth, "observed_taxa": (data.counts > 0).sum(axis=1)})
    if domains is None:
        counts, removed_depth = filter_depth(data.counts, cfg.preprocessing.min_depth)
        qc_samples["kept"] = qc_samples.index.isin(counts.index)
    else:
        by_domain = data.counts.T.groupby(domains.to_numpy()).sum().T
        for name in by_domain.columns:
            qc_samples[f"depth_{name}"] = by_domain[name]
        low = by_domain.min(axis=1)
        keep = (low >= cfg.preprocessing.min_depth) & (low > 0)
        qc_samples["kept"] = keep
        counts = data.counts.loc[keep]
        removed_depth = pd.DataFrame(
            {
                "sample_id": low.index[~keep],
                "depth": low[~keep].to_numpy(),
                "reason": np.where(
                    low[~keep] > 0,
                    f"depth below {cfg.preprocessing.min_depth} reads in a domain",
                    "no reads in a domain",
                ),
            }
        )
    removed = pd.concat(
        [
            data.removed_samples,
            removed_depth.assign(stage="qc")[["sample_id", "stage", "reason"]],
        ],
        ignore_index=True,
    )
    check_min_samples(len(counts), cfg.checks.min_samples, "after the depth filter")
    meta = data.metadata.loc[counts.index]
    qc_taxa = pd.DataFrame(
        {"prevalence": (counts > 0).mean(axis=0), "total_reads": counts.sum(axis=0)}
    )
    filtered = Dataset(counts, meta, removed, notices, domains)
    result = RunResult(cfg, validation, filtered, qc_samples, qc_taxa, notices=notices, log=log)
    if cfg.inputs.taxonomy is not None:
        result.taxonomy = read_taxonomy(cfg.inputs.taxonomy)
        named = sum(bool(v) for v in lineage_of(counts.columns, result.taxonomy))
        if named < counts.shape[1]:
            notices.append(
                Notice(
                    "W110",
                    f"{counts.shape[1] - named} taxon/taxa without a lineage in the taxonomy",
                )
            )

    if only in (None, "diversity"):
        result.alpha = timed(
            "alpha diversity", lambda: _alpha(counts, domains, cfg.diversity.hill_q)
        )
        if cfg.diversity.coverage is not None:
            standardized, found = timed(
                "coverage-standardized diversity",
                lambda: saved.stage(
                    "alpha_coverage", lambda: _alpha_coverage(cfg, counts, domains)
                ),
            )
            tables["03_diversity/alpha_coverage.tsv"] = standardized
            notices.extend(found)

    if only in (None, "network"):
        condition_on, cond_notices = _conditioning(cfg, validation)
        notices.extend(cond_notices)
        needed = list(
            dict.fromkeys(
                [
                    *condition_on,
                    *([cfg.network.subsample_by] if cfg.network.subsample_by else []),
                    *([cfg.network.gradient] if cfg.network.gradient else []),
                    *([cfg.network.time] if cfg.network.time else []),
                    *([cfg.network.subject] if cfg.network.subject else []),
                ]
            )
        )
        missing_block = [v for v in needed if v not in meta.columns]
        if missing_block:
            raise ConfigError("C002", f"variable(s) not in the metadata: {preview(missing_block)}")
        incomplete = meta.index[meta[needed].isna().any(axis=1)]
        if len(incomplete):
            notices.append(
                Notice(
                    "W107",
                    f"{len(incomplete)} sample(s) without values for {', '.join(needed)} "
                    "were left out of the network",
                )
            )
            result.data.removed_samples = pd.concat(
                [
                    result.data.removed_samples,
                    pd.DataFrame(
                        {
                            "sample_id": incomplete,
                            "stage": "network",
                            "reason": f"missing value in {', '.join(needed)}",
                        }
                    ),
                ],
                ignore_index=True,
            )
        complete = meta.index.difference(incomplete, sort=False)
        check_min_samples(len(complete), cfg.checks.min_samples, "with complete environment")
        net_counts = counts.loc[complete]
        ancestors: dict[str, str] = {}
        if cfg.preprocessing.nested_lineages == "drop_ancestors":
            ancestors = ancestor_features(net_counts.columns, result.taxonomy)
            if ancestors:
                net_counts = net_counts.drop(columns=list(ancestors))
                a, b = next(iter(ancestors.items()))
                notices.append(
                    Notice(
                        "W211",
                        f"{len(ancestors)} taxon/taxa whose lineage is the ancestor of another "
                        f"taxon's were left out of the network (e.g. {a}, ancestor of {b})",
                    )
                )
        net_data = Dataset(net_counts, meta.loc[complete], domains=domains)
        specs = validation.dictionary.variables
        continuous = [v for v in condition_on if specs[v].type == "continuous"]
        sds = [specs[v].error_sd or 0.0 for v in continuous]
        error_sd = sds if any(sds) else None
        references = {v: specs[v].reference for v in condition_on if v not in continuous}
        network, removed_taxa = timed(
            "network",
            lambda: saved.stage(
                "network",
                lambda: infer(
                    net_data,
                    condition_on,
                    min_prevalence=cfg.preprocessing.min_prevalence,
                    pseudocount=cfg.preprocessing.pseudocount,
                    high=cfg.network.high_threshold,
                    low=cfg.network.low_threshold,
                    n_subsamples=cfg.network.n_subsamples,
                    beta=cfg.network.stars_beta,
                    seed=cfg.seed,
                    block=cfg.network.subsample_by,
                    response=cfg.network.response,
                    spline_df=cfg.network.spline_df,
                    error_sd=error_sd,
                    latent_factors=cfg.network.latent_factors,
                    n_jobs=cfg.resources.n_jobs,
                    references=references,
                    fdr_null_sets=cfg.network.fdr_null_sets,
                    attribution=cfg.network.attribution,
                    sensitivity=cfg.network.sensitivity,
                    latent_method=cfg.network.latent_method,
                    gradient=cfg.network.gradient,
                    gradient_points=cfg.network.gradient_points,
                    subsampling=cfg.network.subsampling,
                    time=cfg.network.time,
                    subject=cfg.network.subject,
                    composition=cfg.preprocessing.transform,
                ),
            ),
        )
        network.params["n_samples_in_network"] = len(complete)
        network.params["error_sd"] = error_sd
        reasons = removed_taxa.set_index("taxon_id")["reason"]
        if ancestors:
            reasons = pd.concat(
                [
                    reasons,
                    pd.Series(
                        {a: f"ancestor lineage of {b}" for a, b in ancestors.items()},
                        name="reason",
                    ),
                ]
            )
        qc_taxa["in_network"] = ~qc_taxa.index.isin(reasons.index)
        qc_taxa["reason"] = reasons.reindex(qc_taxa.index).fillna("")
        if domains is not None:
            qc_taxa["domain"] = domains.reindex(qc_taxa.index)
        notices.extend(network.notices)
        cond = network.edges[network.edges["edge_class"] == "conditional"]
        nested = nested_pairs(zip(cond["taxon_a"], cond["taxon_b"], strict=True), result.taxonomy)
        if nested:
            a, b = nested[0]
            notices.append(
                Notice(
                    "W207",
                    f"{len(nested)} conditional edge(s) link a taxon to its own ancestor "
                    f"lineage (e.g. {a} and {b}); reads of one clade split across ranks "
                    "co-occur by construction",
                )
            )
        result.network = network
        if contaminant_table is not None and cfg.contaminants.action == "flag":
            analyses.flag_contaminant_edges(network, contaminant_table)
        if cfg.modules.enabled and len(network.edges):
            found_tables, found_notices, found_params = analyses.modules_stage(
                cfg,
                network,
                net_counts,
                meta,
                result.taxonomy,
                domains,
                timed,
                saved.stage,
            )
            tables.update(found_tables)
            notices.extend(found_notices)
            result.params.update(found_params)
        notices.extend(analyses.target_fdr_stage(cfg, network))
        in_network = qc_taxa.index[qc_taxa["in_network"].astype(bool)]
        z = clr(
            counts.loc[:, in_network],
            cfg.preprocessing.pseudocount,
            None if domains is None else domains.reindex(in_network),
        )
        if only is None and (cfg.knockoff.enabled or cfg.differential_network.enabled):
            design = conditioning_design(meta.loc[complete], condition_on, references)
            env = pd.concat([design.continuous, design.categorical], axis=1)
            z_net = z.loc[complete]
            latent = int(network.params.get("latent_factors") or 0)  # type: ignore[call-overload]
            if cfg.knockoff.enabled:
                found_tables, found_notices, found_params = analyses.knockoff_stage(
                    cfg, network, z_net, env, timed, saved.stage
                )
                tables.update(found_tables)
                notices.extend(found_notices)
                result.params.update(found_params)
            if cfg.differential_network.enabled:
                group = str(cfg.differential_network.group)
                found_tables, found_notices, found_params = analyses.differential_network_stage(
                    cfg,
                    z_net,
                    env,
                    meta,
                    design.terms.get(group, []),
                    latent,
                    timed,
                    saved.stage,
                )
                tables.update(found_tables)
                notices.extend(found_notices)
                result.params.update(found_params)
        if only is None and (cfg.niche.enabled or cfg.prediction.enabled):
            if cfg.niche.enabled:
                found_tables, found_notices, found_params = analyses.niche_stage(
                    cfg, z, meta, continuous, timed, saved.stage
                )
                tables.update(found_tables)
                notices.extend(found_notices)
                result.params.update(found_params)
            if cfg.prediction.enabled:
                found_tables, found_notices, found_params = analyses.prediction_stage(
                    cfg, z, meta, timed, saved.stage
                )
                tables.update(found_tables)
                notices.extend(found_notices)
                result.params.update(found_params)

    if only in (None, "diversity") and cfg.beta.enabled:
        found_tables, found_notices, found_params = analyses.beta_stage(
            cfg, counts, meta, domains, timed, saved.stage
        )
        tables.update(found_tables)
        notices.extend(found_notices)
        result.params.update(found_params)

    if only is None and cfg.differential.enabled:
        found_tables, found_notices, found_params, _ = analyses.differential_stage(
            cfg, counts, meta, validation.typed.blocked_contrasts, timed
        )
        tables.update(found_tables)
        notices.extend(found_notices)
        result.params.update(found_params)

    if only is None and cfg.inputs.functions is not None:
        found_tables, found_notices, found_params = analyses.function_stage(
            cfg, counts, meta, domains, timed, saved.stage
        )
        tables.update(found_tables)
        notices.extend(found_notices)
        result.params.update(found_params)
    result.tables = tables
    unique = {(n.code, n.message): n for n in notices}
    notices[:] = list(unique.values())
    return result


@dataclass
class PlanResult:
    config: Config
    pilot: RunResult
    model: PilotModel
    table: pd.DataFrame
    summary: pd.DataFrame
    notices: list[Notice] = field(default_factory=list)
    log: list[str] = field(default_factory=list)


def plan_sample_size(
    cfg: Config,
    sizes: Sequence[int],
    *,
    reps: int = 3,
    depth_factors: Sequence[float] = (1.0,),
    gradients: Sequence[float] = (1.0,),
) -> PlanResult:
    if not sizes or min(sizes) < cfg.checks.min_samples:
        raise ConfigError(
            "C002",
            f"design sizes must be at least checks.min_samples ({cfg.checks.min_samples})",
        )
    pilot_cfg = cfg.model_copy(
        update={
            "network": cfg.network.model_copy(
                update={
                    "fdr_null_sets": 0,
                    "target_fdr": None,
                    "attribution": False,
                    "sensitivity": False,
                }
            )
        }
    )
    pilot = run(pilot_cfg, only="network")
    assert pilot.network is not None
    log = list(pilot.log)
    params = pilot.network.params
    condition_on = [str(v) for v in params["condition_on"]]  # type: ignore[attr-defined]
    references = dict(params["categorical_references"])  # type: ignore[call-overload]
    meta = pilot.data.metadata
    complete = meta.index[meta[condition_on].notna().all(axis=1)]
    data = Dataset(pilot.data.counts.loc[complete], meta.loc[complete], domains=pilot.data.domains)
    options = {
        "high": cfg.network.high_threshold,
        "low": cfg.network.low_threshold,
        "beta": cfg.network.stars_beta,
        "response": cfg.network.response,
        "spline_df": cfg.network.spline_df,
        "subsampling": cfg.network.subsampling,
        "latent_method": cfg.network.latent_method,
    }
    block = cfg.network.subsample_by
    blocks = None if block is None else meta.loc[complete, block].astype(str).tolist()
    model = _timed(
        log,
        "pilot simulator",
        lambda: fit_pilot(
            data,
            condition_on,
            pilot.network,  # type: ignore[arg-type]
            min_prevalence=cfg.preprocessing.min_prevalence,
            pseudocount=cfg.preprocessing.pseudocount,
            references=references,
            blocks=blocks,
            error_sd=params.get("error_sd"),  # type: ignore[arg-type]
        ),
    )
    table = _timed(
        log,
        "simulations",
        lambda: plan(
            model,
            sizes,
            reps=reps,
            depth_factors=depth_factors,
            gradients=gradients,
            n_subsamples=cfg.network.n_subsamples,
            latent_factors=cfg.network.latent_factors,
            seed=cfg.seed,
            n_jobs=cfg.resources.n_jobs,
            options=options,
        ),
    )
    notices = list(pilot.notices)
    if len(complete) < 50:
        notices.append(
            Notice(
                "W205",
                f"pilot of {len(complete)} samples: the simulated network is a rough guess; "
                "read the trend with n, not the exact values",
            )
        )
    return PlanResult(cfg, pilot, model, table, summarize(table), notices, log)
