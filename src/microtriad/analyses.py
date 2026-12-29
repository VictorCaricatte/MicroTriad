from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from microtriad.config import Config
from microtriad.differential import differential_abundance
from microtriad.diversity.beta import beta_distance
from microtriad.diversity.ordination import dbrda, environment_vectors, pcoa
from microtriad.diversity.permanova import permanova, variance_partition
from microtriad.errors import DataError, Notice
from microtriad.function import function_layer, humann_taxon_label, read_stratified
from microtriad.integrate.diversity_link import diversity_link
from microtriad.io.tree import read_newick
from microtriad.network.classify import NetworkResult
from microtriad.network.differential import differential_network
from microtriad.network.fragility import fragility
from microtriad.network.knockoff import knockoff_network, target_fdr_edges
from microtriad.network.modules import find_modules
from microtriad.niche import niche_curves
from microtriad.predict import predict_environment
from microtriad.preprocess import clr
from microtriad.preprocess.contaminants import identify_contaminants, mark_contaminant_edges
from microtriad.preprocess.filters import filter_prevalence

T = TypeVar("T")
Timed = Callable[[str, Callable[[], T]], T]

CONTROL_VALUES = {"true", "1", "yes", "y", "control", "negative", "blank", "neg", "ntc"}


def control_mask(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)
    text = values.astype(str).str.strip().str.lower()
    return text.isin(CONTROL_VALUES) & values.notna()


def contaminants(
    cfg: Config, counts: pd.DataFrame, metadata: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Index, list[Notice]]:
    c = cfg.contaminants
    for column in (c.control_column, c.concentration_column, c.batch_column):
        if column is not None and column not in metadata.columns:
            raise DataError("E002", f"contaminants: column '{column}' not in the metadata")
    meta = metadata.loc[counts.index]
    controls = (
        control_mask(meta[c.control_column])
        if c.control_column
        else pd.Series(False, index=meta.index)
    )
    concentration = None
    if c.concentration_column:
        concentration = pd.to_numeric(meta[c.concentration_column], errors="coerce")
        concentration = concentration.where(~controls)
    table, notices = identify_contaminants(
        counts,
        negative_controls=controls if c.control_column else None,
        dna_concentration=concentration,
        batches=meta[c.batch_column].astype(str) if c.batch_column else None,
        method=c.method,
        threshold=c.threshold,
        batch_combine=c.batch_combine,
        action=c.action,
    )
    if concentration is not None:
        notices += _concentration_follows_environment(cfg, meta.loc[~controls], concentration)
    return table, controls.index[controls.to_numpy()], notices


def _concentration_follows_environment(
    cfg: Config, meta: pd.DataFrame, concentration: pd.Series
) -> list[Notice]:
    log_conc = np.log(concentration.loc[meta.index].where(concentration > 0))
    strong = []
    for name in cfg.network.condition_on:
        if name not in meta.columns or not pd.api.types.is_numeric_dtype(meta[name]):
            continue
        pair = pd.concat([log_conc, meta[name]], axis=1).dropna()
        if len(pair) >= 10:
            rho = pair.corr(method="spearman").iloc[0, 1]
            if abs(rho) > 0.5:
                strong.append(f"{name} (ρ = {rho:.2f})")
    if not strong:
        return []
    return [
        Notice(
            "W114",
            "DNA concentration follows the environment: " + ", ".join(strong) + "; the "
            "frequency method assumes it does not, so its calls may be typical taxa of low-"
            "biomass samples rather than contaminants. Prefer negative controls (prevalence).",
        )
    ]


def flag_contaminant_edges(net: NetworkResult, table: pd.DataFrame) -> None:
    flagged = table.loc[table["contaminant"].astype(bool), "taxon"].astype(str).tolist()
    net.edges = mark_contaminant_edges(net.edges, flagged)
    if net.evidence is not None:
        net.evidence = mark_contaminant_edges(net.evidence, flagged)


def modules_stage(
    cfg: Config,
    net: NetworkResult,
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    taxonomy: pd.Series | None,
    domains: pd.Series | None,
    timed: Any,
    stage: Any,
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any]]:
    m = cfg.modules
    edges = net.evidence if net.evidence is not None else net.edges
    taxa = sorted(set(edges["taxon_a"].astype(str)) | set(edges["taxon_b"].astype(str)))
    lineage = taxonomy if taxonomy is not None else pd.Series(taxa, index=taxa)
    found = timed(
        "modules",
        lambda: stage(
            "modules",
            lambda: find_modules(
                edges,
                edge_set=m.edge_set,
                weight=m.weight,
                n_partitions=m.n_partitions,
                consensus_threshold=m.consensus_threshold,
                resolution=m.resolution,
                n_random=m.n_random,
                lineage=lineage,
                seed=cfg.seed,
                n_jobs=cfg.resources.n_jobs,
            ),
        ),
    )
    tables = {
        "06_modules/modules.tsv": found.modules,
        "06_modules/centrality.tsv": found.centrality,
        "06_modules/module_summary.tsv": found.summary,
        "06_modules/modularity_test.tsv": found.modularity,
    }
    notices = list(found.notices)
    params: dict[str, Any] = {"modules": dict(found.params)}
    if m.fragility and len(edges):
        curves, summary = timed(
            "fragility",
            lambda: stage(
                "fragility",
                lambda: fragility(
                    edges,
                    edge_sets=("conditional", "all"),
                    n_repeats=m.fragility_repeats,
                    seed=cfg.seed,
                    n_jobs=cfg.resources.n_jobs,
                ),
            ),
        )
        tables["06_modules/fragility.tsv"] = curves
        tables["06_modules/fragility_summary.tsv"] = summary
    if m.diversity_link and len(found.modules):
        network_counts, _ = filter_prevalence(counts, cfg.preprocessing.min_prevalence)
        missing = sorted(set(found.modules["taxon"].astype(str)) - set(network_counts.columns))
        network_counts = pd.concat([network_counts, counts[missing]], axis=1)
        env = metadata.loc[counts.index, list(cfg.network.condition_on)]
        link = timed(
            "diversity link",
            lambda: diversity_link(
                network_counts,
                found.modules,
                environment=env,
                orders=cfg.diversity.hill_q,
                pseudocount=cfg.preprocessing.pseudocount,
                domains=None if domains is None else domains.reindex(network_counts.columns),
            ),
        )
        tables["07_integration/module_scores.tsv"] = link.module_scores
        tables["07_integration/module_contribution.tsv"] = link.contribution
        tables["07_integration/module_diversity.tsv"] = link.module_diversity
        tables["07_integration/module_environment.tsv"] = link.module_environment
        params["module_score_variance"] = link.variance_explained.round(4).to_dict()
    z = None
    if net.factor_scores is not None and len(counts) == net.factor_scores.shape[0]:
        kept, _ = filter_prevalence(counts, cfg.preprocessing.min_prevalence)
        z = clr(kept, cfg.preprocessing.pseudocount)
    notices += _factor_matches_module(net, found.modules, z)
    return tables, notices, params


def factor_loadings(net: NetworkResult, z: pd.DataFrame) -> pd.DataFrame | None:
    scores = net.factor_scores
    if scores is None or scores.shape[0] != len(z) or scores.shape[1] == 0:
        return None
    zc = (z - z.mean()) / z.std(ddof=0).replace(0, np.nan)
    sc = (scores - scores.mean(axis=0)) / scores.std(axis=0)
    corr = zc.to_numpy().T @ sc / len(z)
    return pd.DataFrame(
        corr, index=z.columns, columns=[f"F{k + 1}" for k in range(scores.shape[1])]
    )


def _factor_matches_module(
    net: NetworkResult, modules: pd.DataFrame, z: pd.DataFrame | None
) -> list[Notice]:
    loadings = None if z is None else factor_loadings(net, z)
    if loadings is None or not len(modules):
        return []
    sizes = modules.groupby("module")["taxon"].apply(lambda s: set(map(str, s)))
    out = []
    for factor in loadings.columns:
        weights = loadings[factor].abs().dropna()
        top = set(map(str, weights.nlargest(max(3, int(0.1 * len(weights)))).index))
        for module, members in sizes.items():
            if len(members) >= 3 and len(top & members) / len(top) >= 0.6:
                out.append(
                    Notice(
                        "W213",
                        f"latent factor {factor} loads mainly on the taxa of module {module}; a "
                        "dense module can look like a hidden driver. Check the latent-mediated "
                        "edges of this module with latent_factors: 0.",
                    )
                )
                break
    return out


def beta_stage(
    cfg: Config,
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    domains: pd.Series | None,
    timed: Any,
    stage: Any,
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any]]:
    b = cfg.beta
    terms = list(b.terms) or list(cfg.network.condition_on)
    needed = list(dict.fromkeys([*terms, *b.space, *([b.time] if b.time else [])]))
    missing = [v for v in needed if v not in metadata.columns]
    if missing:
        raise DataError("E002", f"beta: variable(s) not in the metadata: {', '.join(missing)}")
    meta = metadata.loc[counts.index]
    complete = meta.index[meta[needed].notna().all(axis=1)]
    block = cfg.network.subsample_by
    blocks = None
    if block is not None and meta.loc[complete, block].nunique() >= 2:
        blocks = meta.loc[complete, block].astype(str)
    tree = read_newick(cfg.inputs.tree) if cfg.inputs.tree is not None else None
    metrics = list(b.metrics)
    notices: list[Notice] = []
    if len(complete) < len(meta):
        notices.append(
            Notice(
                "W107",
                f"beta: {len(meta) - len(complete)} sample(s) without values for "
                f"{', '.join(needed)} were left out of PERMANOVA and dbRDA",
            )
        )
    tables: dict[str, pd.DataFrame] = {}
    summary: dict[str, Any] = {"terms": terms, "metrics": metrics, "n_samples": len(complete)}
    env = meta.loc[complete, terms]
    continuous = [t for t in terms if pd.api.types.is_numeric_dtype(env[t])]

    def one(metric: str) -> dict[str, Any]:
        dist = beta_distance(
            counts.loc[complete],
            metric,
            tree=tree,
            pseudocount=cfg.preprocessing.pseudocount,
            domains=domains,
        )
        if not (dist.to_numpy() > 0).any():
            return {"distance": dist, "constant": True}
        ordination = pcoa(dist, n_axes=min(10, len(complete) - 1), correction=b.pcoa_correction)
        test = permanova(
            dist,
            env,
            terms,
            blocks=blocks,
            n_permutations=b.permutations,
            by=b.by,
            seed=cfg.seed,
        )
        constrained = dbrda(
            dist, env, terms, blocks=blocks, n_permutations=b.permutations, seed=cfg.seed
        )
        out: dict[str, Any] = {
            "distance": dist,
            "pcoa": ordination,
            "permanova": test,
            "dbrda": constrained,
        }
        if continuous:
            out["vectors"] = environment_vectors(
                ordination.coordinates.iloc[:, :2],
                env[continuous],
                blocks=blocks,
                n_permutations=b.permutations,
                seed=cfg.seed,
            )
        if b.space or b.time:
            out["partition"] = variance_partition(
                dist,
                env,
                space=meta.loc[complete, b.space] if b.space else None,
                time=meta.loc[complete, b.time] if b.time else None,
                blocks=blocks,
                n_permutations=b.permutations,
                seed=cfg.seed,
            )
        return out

    for metric in metrics:
        found = timed(
            f"beta diversity ({metric})", lambda m=metric: stage(f"beta_{m}", lambda: one(m))
        )
        folder = "03_diversity/beta"
        tables[f"{folder}/distance_{metric}.tsv"] = found["distance"]
        if found.get("constant"):
            notices.append(
                Notice("W314", f"beta: every {metric.replace('_', '-')} distance is zero; skipped")
            )
            summary["metrics"] = [m for m in summary["metrics"] if m != metric]
            continue
        ordination = found["pcoa"]
        tables[f"{folder}/pcoa_{metric}.tsv"] = ordination.coordinates
        tables[f"{folder}/pcoa_{metric}_eigenvalues.tsv"] = pd.DataFrame(
            {
                "eigenvalue": ordination.eigenvalues,
                "proportion_explained": ordination.proportion_explained.reindex(
                    ordination.eigenvalues.index
                ),
            }
        )
        test = found["permanova"]
        tables[f"{folder}/permanova_{metric}.tsv"] = test.table
        tables[f"{folder}/dispersion_{metric}.tsv"] = test.dispersion
        tables[f"{folder}/dbrda_{metric}.tsv"] = found["dbrda"].table
        tables[f"{folder}/dbrda_{metric}_biplot.tsv"] = found["dbrda"].biplot
        if "vectors" in found:
            tables[f"{folder}/environment_vectors_{metric}.tsv"] = found["vectors"]
        if "partition" in found:
            tables[f"{folder}/variance_partition_{metric}.tsv"] = found["partition"]
        notices += [
            Notice(n.code, f"{metric.replace('_', '-')}: {n.message}")
            for n in ordination.notices + test.notices + found["dbrda"].notices
        ]
        summary[metric] = {
            "pcoa_axis_1_2": [float(v) for v in ordination.proportion_explained.iloc[:2]],
        }
    return tables, notices, {"beta": summary}


def _blocks(cfg: Config, metadata: pd.DataFrame) -> pd.Series | None:
    block = cfg.network.subsample_by
    if block is None or metadata[block].nunique() < 2:
        return None
    return metadata[block].astype(str)


def niche_stage(
    cfg: Config,
    z: pd.DataFrame,
    metadata: pd.DataFrame,
    continuous: list[str],
    timed: Any,
    stage: Any,
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any]]:
    n = cfg.niche
    variables = list(n.variables) or [v for v in continuous if v not in n.covariates]
    if not variables:
        return {}, [], {}
    meta = metadata.loc[z.index]
    found = timed(
        "niche curves",
        lambda: stage(
            "niche",
            lambda: niche_curves(
                z,
                meta,
                variables,
                covariates=n.covariates,
                blocks=_blocks(cfg, meta),
                smoothing=n.smoothing,
                test=n.test,
                n_permutations=n.n_permutations,
                n_bootstrap=n.n_bootstrap,
                alpha=n.alpha,
                reference=n.reference,
                seed=cfg.seed,
                n_jobs=cfg.resources.n_jobs,
            ),
        ),
    )
    table = found.table
    significant = table[table["q_value"] < n.alpha] if len(table) else table
    summary = {
        "variables": variables,
        "responding_taxa": {str(v): int((significant["variable"] == v).sum()) for v in variables},
        "shapes": {str(k): int(c) for k, c in significant["shape"].value_counts().items()},
    }
    return (
        {"09_niche/niche.tsv": table, "09_niche/niche_curves.tsv": found.curves},
        list(found.notices),
        {"niche": summary},
    )


def prediction_stage(
    cfg: Config, z: pd.DataFrame, metadata: pd.DataFrame, timed: Any, stage: Any
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any]]:
    p = cfg.prediction
    meta = metadata.loc[z.index]
    parts: dict[str, list[pd.DataFrame]] = {
        "summary": [],
        "folds": [],
        "predictions": [],
        "importance": [],
    }
    notices: list[Notice] = []
    for target in p.targets:
        found = timed(
            f"prediction ({target})",
            lambda t=target: stage(
                f"prediction_{t}",
                lambda: predict_environment(
                    z,
                    meta,
                    t,
                    covariates=[c for c in p.covariates if c != t],
                    blocks=_blocks(cfg, meta),
                    models=tuple(p.models),
                    n_outer=p.n_outer,
                    n_inner=p.n_inner,
                    n_repeats=p.n_repeats,
                    n_trees=p.n_trees,
                    n_bootstrap=p.n_bootstrap,
                    seed=cfg.seed,
                    n_jobs=cfg.resources.n_jobs,
                ),
            ),
        )
        parts["summary"].append(found.summary)
        parts["folds"].append(found.folds)
        parts["predictions"].append(found.predictions)
        parts["importance"].append(found.importance)
        notices += found.notices
    tables = {
        f"10_prediction/{'prediction' if k == 'summary' else 'prediction_' + k}.tsv": pd.concat(
            v, ignore_index=True
        )
        for k, v in parts.items()
        if v
    }
    summary = tables.get("10_prediction/prediction.tsv", pd.DataFrame())
    adds = []
    if len(summary):
        yes = summary[summary["community_adds_information"] == "yes"]
        adds = [f"{t} / {m}" for t, m in zip(yes["target"], yes["model"], strict=True)]
    return tables, notices, {"prediction": {"targets": list(p.targets), "adds_information": adds}}


def target_fdr_stage(cfg: Config, net: NetworkResult) -> list[Notice]:
    target = cfg.network.target_fdr
    if target is None or "fdr" not in net.edges:
        return []
    for table in (net.edges, net.evidence):
        if table is not None and "fdr" in table:
            table["within_target_fdr"] = target_fdr_edges(table, target).to_numpy()
    kept = int(net.edges["within_target_fdr"].sum())
    return [
        Notice(
            "W214",
            f"{kept} edge(s) have q <= {target}. On compositional (CLR) data these q-values "
            "did not control the FDR in simulation (realized 0.19-0.30 for a target of 0.1 in "
            "a dense network): read within_target_fdr as a ranking, not a guarantee",
        )
    ]


def knockoff_stage(
    cfg: Config,
    net: NetworkResult,
    z: pd.DataFrame,
    env: pd.DataFrame,
    timed: Any,
    stage: Any,
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any]]:
    k = cfg.knockoff
    latent = net.params.get("latent_factors") or 0
    found = timed(
        "knockoff filter",
        lambda: stage(
            "knockoff",
            lambda: knockoff_network(
                z,
                env,
                n_latent=int(latent),  # type: ignore[call-overload]
                target_fdr=k.target_fdr,
                rule=k.rule,
                offset=k.offset,
                n_draws=k.draws,
                seed=cfg.seed,
                n_jobs=cfg.resources.n_jobs,
            ),
        ),
    )
    edges = found.edges
    chosen = edges[edges["selected"].astype(bool)]
    pairs = {
        frozenset((str(a), str(b)))
        for a, b in zip(chosen["taxon_a"], chosen["taxon_b"], strict=True)
    }
    for table in (net.edges, net.evidence):
        if table is not None:
            table["knockoff"] = [
                frozenset((str(a), str(b))) in pairs
                for a, b in zip(table["taxon_a"], table["taxon_b"], strict=True)
            ]
    params = {
        "target_fdr": k.target_fdr,
        "rule": k.rule,
        "draws": k.draws,
        "selected": len(chosen),
        "also_stable": int(net.edges["knockoff"].sum()),
    }
    return {"05_network/knockoff_edges.tsv": edges}, list(found.notices), {"knockoff": params}


def differential_network_stage(
    cfg: Config,
    z: pd.DataFrame,
    env: pd.DataFrame,
    metadata: pd.DataFrame,
    group_columns: Sequence[str],
    latent: int,
    timed: Any,
    stage: Any,
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any]]:
    d = cfg.differential_network
    assert d.group is not None
    if d.group not in metadata.columns:
        raise DataError("E002", f"differential_network.group '{d.group}' is not in the metadata")
    groups = metadata.loc[z.index, d.group]
    keep = groups.notna()
    if d.levels:
        keep &= groups.astype(str).isin(d.levels)
    z, groups = z.loc[keep], groups.loc[keep].astype(str)
    env = env.loc[keep].drop(columns=list(group_columns), errors="ignore")
    block = cfg.network.subsample_by
    blocks = None if block is None else metadata.loc[z.index, block].astype(str)
    found = timed(
        "differential network",
        lambda: stage(
            "differential_network",
            lambda: differential_network(
                z,
                env if env.shape[1] else None,
                groups,
                blocks=blocks,
                n_latent=latent,
                n_subsamples=d.n_subsamples,
                n_permutations=d.n_permutations,
                beta=cfg.network.stars_beta,
                threshold=cfg.network.high_threshold,
                target_fdr=d.target_fdr,
                fdr_method=d.fdr_method,
                levels=d.levels or None,
                seed=cfg.seed,
                n_jobs=cfg.resources.n_jobs,
            ),
        ),
    )
    edges = found.edges
    counts = edges["change"].value_counts().to_dict() if len(edges) else {}
    params = {
        "group": d.group,
        "levels": [str(edges["group_1"].iloc[0]), str(edges["group_2"].iloc[0])]
        if len(edges)
        else list(d.levels),
        "changes": {str(k): int(v) for k, v in counts.items()},
    }
    return (
        {"05_network/differential_network.tsv": edges},
        list(found.notices),
        {"differential_network": params},
    )


def differential_stage(
    cfg: Config,
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    blocked: Sequence[str],
    timed: Any,
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any], pd.DataFrame]:
    d = cfg.differential
    if d.group is not None and d.group in blocked:
        return (
            {},
            [
                Notice(
                    "W105",
                    f"differential abundance skipped: '{d.group}' is confounded with a block",
                )
            ],
            {},
            pd.DataFrame(),
        )
    kept, _ = filter_prevalence(counts, cfg.preprocessing.min_prevalence)
    block = cfg.network.subsample_by
    blocks = None
    if block is not None and metadata.loc[kept.index, block].nunique() >= 3:
        blocks = metadata.loc[kept.index, block].astype(str)
    result = timed(
        "differential abundance",
        lambda: differential_abundance(
            kept,
            metadata.loc[kept.index],
            group=d.group,
            reference=d.reference,
            continuous=d.continuous,
            adjust=d.adjust,
            blocks=blocks,
            methods=d.methods,
            r_methods=d.r_methods,
            alpha=d.alpha,
            min_agree=d.min_agree,
            mc_samples=d.mc_samples,
            seed=cfg.seed,
            n_jobs=cfg.resources.n_jobs,
        ),
    )
    tables = {
        "04_differential/differential.tsv": result.results,
        "04_differential/differential_consensus.tsv": result.consensus,
        "04_differential/differential_removed.tsv": result.removed.reset_index(drop=True),
    }
    params = {
        "differential": {
            "methods": list(result.methods),
            "blocks": block if blocks is not None else None,
        }
    }
    return tables, list(result.notices), params, result.removed


def function_stage(
    cfg: Config,
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    domains: pd.Series | None,
    timed: Any,
    stage: Any,
) -> tuple[dict[str, pd.DataFrame], list[Notice], dict[str, Any]]:
    f = cfg.function
    assert cfg.inputs.functions is not None
    taxon_map = (
        None if f.taxon_map == "none" else (lambda name: humann_taxon_label(name, f.taxon_map))
    )
    table = read_stratified(cfg.inputs.functions, taxon_map=taxon_map)
    block = cfg.network.subsample_by
    shared = counts.index.intersection(table.samples)
    needed = list(dict.fromkeys([*cfg.network.condition_on, *([block] if block else [])]))
    complete = shared[metadata.loc[shared, needed].notna().all(axis=1).to_numpy()]
    left_out = len(shared) - len(complete)
    if left_out:
        table = table.subset([str(x) for x in complete])
    shared = complete
    env = metadata.loc[shared, list(cfg.network.condition_on)]
    result = timed(
        "function layer",
        lambda: stage(
            "function",
            lambda: function_layer(
                counts.loc[shared],
                table,
                env,
                blocks=None if block is None else metadata.loc[shared, block].astype(str),
                pseudocount=cfg.preprocessing.pseudocount,
                domains=domains,
                min_prevalence=f.min_prevalence,
                carrier_min_share=f.carrier_min_share,
                carrier_min_fraction=f.carrier_min_fraction,
                alpha=f.alpha,
                max_unclassified=f.max_unclassified,
                test=f.test,
                n_permutations=f.n_permutations,
                seed=cfg.seed,
                n_jobs=cfg.resources.n_jobs,
            ),
        ),
    )
    notices = list(table.notices) + list(result.notices)
    if left_out:
        notices.insert(
            0,
            Notice(
                "W107",
                f"function: {left_out} sample(s) without values for {', '.join(needed)} "
                "were left out of the taxon-function tests",
            ),
        )
    if cfg.inputs.function_source == "predicted":
        notices.append(
            Notice(
                "W106",
                "the function table was predicted from marker genes (e.g. PICRUSt2): "
                "functions are then a fixed sum over taxa, and taxon–function links "
                "restate the reference genomes, not measured function.",
            )
        )
    tables = {
        "08_function/taxon_function.tsv": result.taxon_function,
        "08_function/redundancy.tsv": result.redundancy,
    }
    return tables, notices, {"function": dict(result.params)}
