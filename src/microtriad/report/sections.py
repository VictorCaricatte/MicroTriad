from __future__ import annotations

from collections.abc import Mapping
from html import escape
from typing import Any

import pandas as pd

from microtriad.report.html import _table

TOP = 20
FRAGILITY_COLUMNS = [
    "edge_set",
    "strategy",
    "n_nodes",
    "n_edges",
    "robustness",
    "fraction_to_halve",
]
REDUNDANCY_COLUMNS = [
    "function",
    "n_contributors",
    "effective_q1",
    "effective_q2",
    "top_taxon",
    "top_share",
]


def _named(frame: pd.DataFrame, column: str, labels: Mapping[str, str] | None) -> pd.DataFrame:
    out = frame.copy()
    if labels and column in out:
        out[column] = [labels.get(str(t), str(t)) for t in out[column]]
    return out


def _significant(frame: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    if "q_value" not in frame:
        return frame.iloc[0:0]
    return frame[frame["q_value"] < alpha].sort_values("q_value")


def contaminants_html(tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None) -> str:
    table = tables.get("02_qc/contaminants.tsv")
    if table is None:
        return ""
    flagged = table[table["contaminant"].astype(bool)].sort_values("score")
    scored = int(table["score"].notna().sum())
    head = (
        f"<h3>Contaminants</h3><p>{len(flagged)} of {scored} scored taxa were flagged "
        f"(method: {escape(str(table['method'].iloc[0]) if len(table) else '')}). "
        "Flags are candidates: a taxon typical of low-biomass samples can be flagged when "
        "DNA concentration follows the environment (notice W114).</p>"
    )
    if not len(flagged):
        return head
    show = _named(flagged.head(TOP), "taxon", labels)[
        ["taxon", "score", "prevalence", "prevalence_controls", "freq"]
    ]
    return head + _table(
        show,
        numeric=("score", "prevalence", "prevalence_controls", "freq"),
        digits={"score": 3, "freq": 4},
    )


def modules_html(tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None) -> str:
    modules = tables.get("06_modules/modules.tsv")
    if modules is None:
        return ""
    test = tables["06_modules/modularity_test.tsv"]
    out = [
        "<h3>Modules</h3><p class='sub'>Groups of taxa more connected among themselves than "
        "with the rest (Leiden, consensus of many runs). The test compares the modularity "
        "with networks rewired at random with the same degrees: a module structure that "
        "random networks also reach is not evidence of modules.</p>"
    ]
    if len(test):
        out.append(
            _table(
                test[
                    [
                        "edge_set",
                        "n_nodes",
                        "n_edges",
                        "n_modules",
                        "modularity",
                        "null_mean",
                        "z_score",
                        "p_value",
                    ]
                ],
                numeric=("n_nodes", "n_edges", "n_modules", "modularity", "null_mean", "z_score"),
                digits={"p_value": 3},
            )
        )
    summary = tables["06_modules/module_summary.tsv"]
    if len(summary):
        cols = [
            c
            for c in (
                "module",
                "n_taxa",
                "internal_edges",
                "density",
                "mean_stability",
                "dominant_taxon",
                "dominant_share",
                "keystone_candidates",
            )
            if c in summary
        ]
        out.append(
            "<h3>Modules found</h3>"
            + _table(
                summary[cols].head(TOP),
                numeric=("n_taxa", "internal_edges", "density", "mean_stability", "dominant_share"),
            )
        )
    centrality = tables["06_modules/centrality.tsv"]
    hubs = centrality[centrality["role"] != "peripheral"] if len(centrality) else centrality
    if len(hubs):
        show = _named(hubs.sort_values("degree", ascending=False).head(TOP), "taxon", labels)
        out.append(
            "<h3>Hubs and connectors</h3><p class='sub'>Roles by within-module degree and "
            "participation (Guimerà and Amaral, 2005). They are candidates for keystone "
            "taxa, not proof: a hub of a statistical network may only be common.</p>"
            + _table(
                show[["taxon", "module", "role", "degree", "within_module_z", "participation"]],
                numeric=("degree", "within_module_z", "participation"),
            )
        )
    fragility = tables.get("06_modules/fragility_summary.tsv")
    if fragility is not None and len(fragility):
        out.append(
            "<h3>Fragility</h3><p class='sub'>Robustness R of the largest connected part when "
            "taxa are removed at random or by degree or betweenness (0 = falls apart at once, "
            "0.5 = falls apart linearly). A property of the estimated graph, not a prediction "
            "of what losing a microbe would do.</p>"
            + _table(
                fragility[
                    [
                        "edge_set",
                        "strategy",
                        "n_nodes",
                        "n_edges",
                        "robustness",
                        "fraction_to_halve",
                    ]
                ],
                numeric=("n_nodes", "n_edges", "robustness", "fraction_to_halve"),
                digits={"robustness": 3},
            )
        )
    diversity = tables.get("07_integration/module_diversity.tsv")
    if diversity is not None:
        sig = _significant(diversity)
        out.append(
            "<h3>Modules and diversity</h3><p class='sub'>Spearman correlation of each module "
            "score with Hill numbers computed without the module's own taxa (otherwise the "
            f"link is circular). {len(sig)} of {len(diversity)} tests with q &lt; 0.05.</p>"
        )
        if len(sig):
            out.append(
                _table(
                    sig.head(TOP),
                    numeric=("rho", "p_value", "q_value", "n"),
                    digits={"p_value": 4, "q_value": 4},
                )
            )
    environment = tables.get("07_integration/module_environment.tsv")
    if environment is not None:
        sig = _significant(environment)
        out.append(
            f"<h3>Modules and environment</h3><p class='sub'>{len(sig)} of {len(environment)} "
            "module–variable tests with q &lt; 0.05 (partial Spearman controls for the other "
            "conditioning variables).</p>"
        )
        if len(sig):
            out.append(
                _table(
                    sig.head(TOP),
                    numeric=("effect", "p_value", "q_value", "n"),
                    digits={"p_value": 4, "q_value": 4},
                )
            )
    return "".join(out)


def function_html(tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None) -> str:
    links = tables.get("08_function/taxon_function.tsv")
    if links is None:
        return ""
    counts = links["outcome"].value_counts()
    out = [
        "<h3>Taxa and functions</h3><p class='sub'>A taxon <b>carries</b> a function when it "
        "contributes to it; it is <b>associated</b> with a function when the rest of the "
        "community's function (without the taxon's own contribution) follows the taxon, "
        "with and without the unclassified share. Carrying alone is bookkeeping, not "
        "ecology.</p><p>"
        + ", ".join(f"<b>{int(v)}</b> {escape(str(k))}" for k, v in counts.items())
        + "</p>"
    ]
    assoc = links[links["outcome"].isin(["associated", "both"])].sort_values("q_value")
    if len(assoc):
        show = _named(assoc.head(TOP), "taxon", labels)
        out.append(
            _table(
                show[["taxon", "function", "outcome", "rho", "q_value", "contribution_share"]],
                numeric=("rho", "q_value", "contribution_share"),
                digits={"q_value": 4, "contribution_share": 3},
            )
        )
    redundancy = tables.get("08_function/redundancy.tsv")
    if redundancy is not None and len(redundancy):
        single = int(redundancy["single_taxon"].astype(bool).sum())
        out.append(
            "<h3>Functional redundancy</h3><p class='sub'>Effective number of taxa carrying "
            f"each function (Hill numbers of their shares). {single} of {len(redundancy)} "
            "functions rely on a single taxon (≥ 90% of the function).</p>"
            + _table(
                _named(redundancy.sort_values("effective_q1").head(TOP), "top_taxon", labels)[
                    [
                        "function",
                        "n_contributors",
                        "effective_q1",
                        "effective_q2",
                        "top_taxon",
                        "top_share",
                    ]
                ],
                numeric=("n_contributors", "effective_q1", "effective_q2", "top_share"),
            )
        )
    return "".join(out)


def differential_html(tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None) -> str:
    consensus = tables.get("04_differential/differential_consensus.tsv")
    if consensus is None:
        return ""
    agreed = consensus[consensus["consensus"].astype(bool)]
    out = [
        "<h3>Differential abundance (consensus)</h3><p class='sub'>Several compositional "
        "methods are run on the same data and a taxon is reported when at least two agree "
        "(q &lt; 0.05, same sign). p-values are never combined. Effects are log2 fold "
        "changes (per unit for continuous variables).</p>"
    ]
    for contrast, part in consensus.groupby("contrast", sort=False):
        hits = agreed[agreed["contrast"] == contrast]
        up = int((hits["direction"] == "increased").sum())
        out.append(
            f"<p><b>{escape(str(contrast))}</b>: {len(hits)} of {len(part)} taxa by consensus "
            f"({up} increased, {len(hits) - up} decreased).</p>"
        )
    if len(agreed):
        show = _named(
            agreed.reindex(agreed["median_effect"].abs().sort_values(ascending=False).index).head(
                TOP
            ),
            "taxon",
            labels,
        )
        out.append(
            _table(
                show[
                    [
                        "taxon",
                        "contrast",
                        "median_effect",
                        "n_significant",
                        "n_methods",
                        "methods_significant",
                    ]
                ],
                numeric=("median_effect", "n_significant", "n_methods"),
            )
        )
    return "".join(out)


def beta_html(tables: Mapping[str, pd.DataFrame]) -> str:
    prefix = "03_diversity/beta/permanova_"
    metrics = [k[len(prefix) : -4] for k in tables if k.startswith(prefix)]
    if not metrics:
        return ""
    out = [
        "<h3>Beta diversity</h3><p class='sub'>PERMANOVA (pseudo-F, permutations of "
        "residuals under the reduced model; restricted to blocks when there are blocks) is "
        "always read with the dispersion test: when groups differ in spread, a significant "
        "PERMANOVA may reflect dispersion rather than location (notice W302).</p>"
    ]
    for metric in metrics:
        folder = "03_diversity/beta"
        test = tables[f"{prefix}{metric}.tsv"]
        out.append(f"<p><b>{escape(metric.replace('_', '-'))}</b></p>")
        cols = [
            c
            for c in ("term", "df", "r2", "pseudo_f", "p_value", "permutation_scheme")
            if c in test
        ]
        out.append(
            _table(test[cols], numeric=("df", "r2", "pseudo_f", "p_value"), digits={"p_value": 3})
        )
        dispersion = tables.get(f"{folder}/dispersion_{metric}.tsv")
        if dispersion is not None and len(dispersion):
            out.append(
                "<p class='sub'>Dispersion test</p>"
                + _table(
                    dispersion[["term", "n_groups", "f", "p_value", "permutation_scheme"]],
                    numeric=("n_groups", "f", "p_value"),
                    digits={"p_value": 3},
                )
            )
        eig = tables.get(f"{folder}/pcoa_{metric}_eigenvalues.tsv")
        if eig is not None and len(eig) >= 2:
            share = eig["proportion_explained"].iloc[:2].fillna(0) * 100
            out.append(
                f"<p class='sub'>PCoA: axis 1 explains {share.iloc[0]:.1f}% and axis 2 "
                f"{share.iloc[1]:.1f}% of the variation.</p>"
            )
        vectors = tables.get(f"{folder}/environment_vectors_{metric}.tsv")
        if vectors is not None and len(vectors):
            out.append(
                "<p class='sub'>Environmental vectors fitted on the first two PCoA axes</p>"
                + _table(
                    vectors[["variable", "r2", "p_value"]],
                    numeric=("r2", "p_value"),
                    digits={"p_value": 3},
                )
            )
    return "".join(out)


def niche_html(tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None) -> str:
    niche = tables.get("09_niche/niche.tsv")
    if niche is None or not len(niche):
        return ""
    significant = niche[niche["q_value"] < 0.05]
    out = [
        "<h3>Niche curves</h3><p class='sub'>Smooth response (penalized spline, CLR scale) of "
        "each network taxon along each gradient. The optimum is reported only when the curve "
        "falls on both sides of it inside the sampled range; otherwise it is "
        "<i>outside the sampled range</i>. Breadth is the half-width where the curve stays "
        "within 0.5 log units of the maximum. On the CLR scale a taxon can look responsive "
        "because the others change (compositional effect).</p>"
    ]
    counts = (
        niche.assign(responds=niche["q_value"] < 0.05)
        .groupby("variable")
        .agg(taxa=("taxon", "size"), responding=("responds", "sum"))
        .reset_index()
    )
    out.append(_table(counts, numeric=("taxa", "responding")))
    if len(significant):
        top = _named(significant.sort_values("q_value").head(20), "taxon", labels)
        cols = ["taxon", "variable", "shape", "optimum_status", "optimum", "breadth", "q_value"]
        out.append(
            _table(top[cols], numeric=("optimum", "breadth", "q_value"), digits={"q_value": 3})
        )
    return "".join(out)


def prediction_html(tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None) -> str:
    summary = tables.get("10_prediction/prediction.tsv")
    if summary is None or not len(summary):
        return ""
    out = [
        "<h3>Prediction of the environment</h3><p class='sub'>Nested cross-validation whose "
        "folds never split a block, repeated over several assignments of blocks to folds. "
        "Each community model (CLR plus covariates) is compared with a model that uses only "
        "the covariates; the community adds information when the lower bound of the gain "
        "(block bootstrap over all assignments, 95%) is above 0. pooled_sd and gain_min to "
        "gain_max show how much the result moves between assignments.</p>"
    ]
    cols = [
        c
        for c in (
            "target",
            "model",
            "metric",
            "pooled",
            "pooled_sd",
            "gain",
            "gain_low",
            "gain_high",
            "gain_min",
            "gain_max",
        )
        if c in summary
    ]
    cols.append("community_adds_information")
    numeric = ("pooled", "pooled_sd", "gain", "gain_low", "gain_high", "gain_min", "gain_max")
    out.append(_table(summary[cols], numeric=numeric))
    importance = tables.get("10_prediction/prediction_importance.tsv")
    if importance is not None and len(importance):
        top = _named(importance[importance["rank"] <= 5], "taxon", labels)
        out.append(
            "<p class='sub'>Most important taxa (permutation importance, top 5 per model)</p>"
            + _table(
                top[["target", "model", "taxon", "importance_mean", "rank"]],
                numeric=("importance_mean", "rank"),
            )
        )
    return "".join(out)


def analyses_methods(result: Any) -> str:
    cfg = result.config
    params = result.params
    tables = result.tables
    parts: list[str] = []
    if "02_qc/contaminants.tsv" in tables:
        parts.append(
            "Contaminants were identified as in decontam (Davis et al., 2018) with the "
            f"{cfg.contaminants.method} method and a threshold of {cfg.contaminants.threshold}; "
            f"they were {'removed' if cfg.contaminants.action == 'remove' else 'flagged'}."
        )
    coverage = tables.get("03_diversity/alpha_coverage.tsv")
    if coverage is not None and not coverage.empty:
        level = float(coverage["target_coverage"].iloc[0])
        parts.append(
            "Hill numbers were compared at a common sample coverage of "
            f"{level:.3f} by rarefaction and extrapolation (Chao et al., 2014), with "
            f"{cfg.diversity.n_bootstrap} bootstrap replicates for the intervals; the formulas "
            "match the R package iNEXT (Hsieh, Ma and Chao, 2016)."
        )
    beta = params.get("beta")
    if beta:
        metrics = ", ".join(str(m).replace("_", "-") for m in beta["metrics"])
        parts.append(
            f"Beta diversity ({metrics}) was ordinated by principal coordinates and tested by "
            f"PERMANOVA (Anderson, 2001) on {', '.join(beta['terms']) or 'no term'} with "
            f"{cfg.beta.permutations} permutations of residuals under the reduced model, "
            "restricted to the blocks of the design, together with the test of multivariate "
            "dispersion (Anderson, 2006) and a distance-based redundancy analysis."
        )
    if "05_network/knockoff_edges.tsv" in tables:
        parts.append(
            "Edges were also selected by the Gaussian graphical model knockoff filter (Li and "
            f"Maathuis, 2021; {cfg.knockoff.rule} rule, target FDR {cfg.knockoff.target_fdr}) "
            "on the residuals after conditioning on the environment and the latent factors."
        )
    if "05_network/differential_network.tsv" in tables:
        parts.append(
            f"Networks were compared between the levels of {cfg.differential_network.group} "
            "by the difference in selection frequency on subsamples of equal size with a "
            f"shared regularization, tested with {cfg.differential_network.n_permutations} "
            "permutations of the group labels that respect the blocks (target FDR "
            f"{cfg.differential_network.target_fdr})."
        )
    if "04_differential/differential_consensus.tsv" in tables:
        parts.append(
            "Differential abundance was tested with "
            f"{', '.join(cfg.differential.methods + cfg.differential.r_methods)}; a taxon was "
            f"reported when at least {cfg.differential.min_agree} methods agreed (q < "
            f"{cfg.differential.alpha}, same sign); p-values were not combined."
        )
    if "06_modules/modules.tsv" in tables:
        parts.append(
            "Modules were found by consensus Leiden clustering (Traag, Waltman and van Eck, "
            f"2019) over {cfg.modules.n_partitions} runs on the {cfg.modules.edge_set} edges "
            f"and tested against {cfg.modules.n_random} degree-preserving rewired networks; "
            "hubs were classified by within-module degree and participation (Guimerà and "
            "Amaral, 2005)."
        )
    if "09_niche/niche.tsv" in tables:
        parts.append(
            "Niche curves were fitted per taxon by penalized splines (Eilers and Marx, 1996) "
            f"with smoothing chosen by {cfg.niche.smoothing.upper()}; the response was tested "
            "by permutation within blocks (or an F test without blocks) and the false "
            "discovery rate controlled by Benjamini-Hochberg."
        )
    if "10_prediction/prediction.tsv" in tables:
        parts.append(
            "The ability of the community to predict "
            f"{', '.join(cfg.prediction.targets)} was measured by nested cross-validation "
            f"({cfg.prediction.n_outer} outer folds that never split a block, repeated over "
            f"{cfg.prediction.n_repeats} assignments of blocks to folds) with "
            f"{' and '.join(m.replace('_', ' ') for m in cfg.prediction.models)}, against a "
            "model that uses only the covariates."
        )
    if "08_function/taxon_function.tsv" in tables:
        parts.append(
            "Taxon-function links were tested on the stratified function table between each "
            "taxon and the function of the rest of the community (the taxon's own contribution "
            "removed, so that carrying a gene is not mistaken for an association), with and "
            "without the unclassified stratum (intersection-union test); functional redundancy "
            "is the effective number of contributing taxa."
        )
    return " ".join(parts) + (" " if parts else "")


def knockoff_html(tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None) -> str:
    edges = tables.get("05_network/knockoff_edges.tsv")
    if edges is None:
        return ""
    chosen = edges[edges["selected"].astype(bool)]
    out = [
        "<h3>Knockoff filter</h3><p class='sub'>Edges selected by the GGM knockoff filter "
        "(Li and Maathuis 2021), which bounds the false discovery rate in finite samples. "
        "It needs many edges to pass its threshold: in sparse networks with few taxa it "
        f"selects nothing even when edges are real (notice W208). Selected: {len(chosen)} of "
        f"{len(edges)} pairs; the <code>knockoff</code> column of the edge table marks the "
        "stable edges that it also selected.</p>"
    ]
    if len(chosen):
        top = _named(_named(chosen, "taxon_a", labels), "taxon_b", labels)
        cols = [c for c in ("taxon_a", "taxon_b", "e_value", "draw_frequency") if c in top]
        out.append(_table(top[cols].head(TOP), numeric=("e_value", "draw_frequency")))
    return "".join(out)


def differential_network_html(
    tables: Mapping[str, pd.DataFrame], labels: Mapping[str, str] | None
) -> str:
    edges = tables.get("05_network/differential_network.tsv")
    if edges is None or not len(edges):
        return ""
    g1, g2 = str(edges["group_1"].iloc[0]), str(edges["group_2"].iloc[0])
    counts = edges["change"].value_counts().rename_axis("change").reset_index(name="edges")
    out = [
        f"<h3>Differential network: {escape(g1)} vs {escape(g2)}</h3><p class='sub'>Each "
        "group's network is estimated on subsamples of equal size with one shared "
        "regularization; the difference in selection frequency is tested against "
        "permutations of the group labels (whole blocks when the group is constant inside "
        "blocks). <i>gained</i> and <i>lost</i> pass the target FDR; <i>sign_change</i> is "
        "descriptive.</p>",
        _table(counts, numeric=("edges",)),
    ]
    changed = edges[edges["change"].isin(["gained", "lost", "sign_change"])]
    if len(changed):
        top = _named(_named(changed, "taxon_a", labels), "taxon_b", labels)
        cols = ["taxon_a", "taxon_b", "change", "freq_group_1", "freq_group_2", "q_value"]
        out.append(
            _table(
                top[cols].sort_values("q_value").head(TOP),
                numeric=("freq_group_1", "freq_group_2", "q_value"),
                digits={"q_value": 3},
            )
        )
    return "".join(out)
