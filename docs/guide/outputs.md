# Results folder

Each run writes `<output>/<DD-MM-YYYY>_<project>/` and never overwrites an
earlier folder. Folders and tables appear only when their analysis ran.

```text
report.html             read first: findings, notices, data, diversity, network,
                        function and modules, methods text, interactive network
manifest.json           input hashes, versions, seed, parameters, notices, analyses
config_used.yaml        the configuration actually used (paths relative); rerun it
01_validation/          validation.json, removed_samples.tsv
02_qc/                  qc_samples.tsv, qc_taxa.tsv, contaminants.tsv
03_diversity/           alpha.tsv, alpha_coverage.tsv
03_diversity/beta/      distance_<metric>.tsv, pcoa_<metric>.tsv (+ _eigenvalues),
                        permanova_<metric>.tsv, dispersion_<metric>.tsv,
                        dbrda_<metric>.tsv (+ _biplot), environment_vectors_<metric>.tsv,
                        variance_partition_<metric>.tsv
04_differential/        differential.tsv (every method), differential_consensus.tsv,
                        differential_removed.tsv
05_network/             edges.tsv, nodes.tsv, evidence.tsv, attribution.tsv,
                        latent_factors.tsv, sensitivity.tsv, stability_curve.tsv,
                        gradient_edges.tsv, gradient_frequencies.tsv, network.graphml,
                        knockoff_edges.tsv, differential_network.tsv
06_modules/             modules.tsv, module_summary.tsv, modularity_test.tsv,
                        centrality.tsv, fragility.tsv, fragility_summary.tsv
07_integration/         module_scores.tsv, module_diversity.tsv,
                        module_environment.tsv, module_contribution.tsv
08_function/            taxon_function.tsv, redundancy.tsv
09_niche/               niche.tsv, niche_curves.tsv
10_prediction/          prediction.tsv, prediction_folds.tsv,
                        prediction_predictions.tsv, prediction_importance.tsv
figures/                network (one panel per class above 120 edges),
                        frequency_scatter, stability_curve, edge_classes
                        (.svg and/or .png)
logs/run.log            stages with their duration
```

The checkpoints of `--resume` live in `<output>/.microtriad_checkpoints/`,
outside the dated folder.

## Main tables

| Table | One row per | Key columns |
|---|---|---|
| `05_network/edges.tsv` | edge | `taxon_a`, `taxon_b`, `label_a`, `label_b`, `edge_class`, `freq_marginal`, `freq_conditional`, `freq_latent`, `masked`, `sign`, `weight`, `fdr`, `explained_by`, `contaminant`; with their analyses, `within_target_fdr` and `knockoff` |
| `05_network/evidence.tsv` | edge | the columns of `edges.tsv` plus `evidence` (strong, moderate, weak) and `reason` |
| `05_network/nodes.tsv` | taxon | `taxon_id`, `prevalence`, `degree_conditional`, `degree_any_class`, `label`, `taxonomy`; `domain` with several tables |
| `05_network/knockoff_edges.tsv` | taxon pair | `w_ab`, `w_ba`, `threshold_a`, `threshold_b`, `draw_frequency`, `selected`, `target_fdr`, `rule` |
| `05_network/differential_network.tsv` | taxon pair | `freq_group_1`, `freq_group_2`, `difference`, `p_value`, `q_value`, `change`, partial correlation per group |
| `04_differential/differential.tsv` | taxon × contrast × method | effect, standard error, p-value and q-value of that method |
| `04_differential/differential_removed.tsv` | sample or taxon left out | `id`, `kind` (sample or taxon), `reason` (no metadata, no reads, missing block; or left out of ANCOM-BC2 only, W315) |
| `04_differential/differential_consensus.tsv` | taxon × contrast | `n_methods`, `n_significant`, `direction_agreement`, `median_effect`, `methods_significant`, `consensus`, `direction` |
| `03_diversity/alpha_coverage.tsv` | sample × q (× domain) | `n`, `singletons`, `doubletons`, `coverage_observed`, `target_coverage`, `m` (size at that coverage), `method` (rarefaction, observed, extrapolation), `estimate` with `ci_low`/`ci_high`, `observed`, `asymptotic` with its interval |
| `03_diversity/beta/permanova_<metric>.tsv` | term | `df`, `r2`, `pseudo_f`, `p_value`, `permutation_scheme` |
| `06_modules/centrality.tsv` | taxon | `module`, `degree`, `strength`, `within_module_z`, `participation`, `betweenness`, `closeness`, `role`, `keystone_candidate` |
| `09_niche/niche.tsv` | taxon × variable | `shape`, `optimum_status`, `optimum`, `breadth` (with intervals), `q_value`; curves on the scale set by `niche.reference` (`params.niche` in the manifest) |
| `10_prediction/prediction.tsv` | target × model × metric | `pooled` (mean over fold assignments) and `pooled_sd`, `gain` with its interval (`gain_low`, `gain_high`) and range over assignments (`gain_min`, `gain_max`), `community_adds_information` |
| `10_prediction/prediction_folds.tsv` | target × model × metric × repeat × fold | `value`, `n_test`, `blocks_test` |
| `08_function/taxon_function.tsv` | taxon × function | `carrier`, `contribution_share`, `rho` and `q_value` with and without the unclassified stratum, `unclassified_share`, `outcome` |
| `08_function/redundancy.tsv` | function | `n_contributors`, `effective_q1`, `effective_q2`, `top_taxon`, `top_share`, `single_taxon` |

### The `masked` column of `edges.tsv`

`masked` is `true` when the pair is selected in fewer than 80% of the
subsamples of the **marginal** network (`freq_marginal < 0.8`). It is filled
in for every edge, whatever its class:

| Class | What `masked = true` means |
|---|---|
| `conditional` | The association appears only once the environment is accounted for: the environment hid it (for example two taxa that co-vary but respond in opposite ways to pH). Read these with care: a partial correlation can also be created by conditioning. |
| `latent_mediated` | The pair reached 80% only once the environment was accounted for, and dropped to 30% or less once the latent factors were also removed: the environment hid a link that the unmeasured drivers explain. |
| `indeterminate` | The pair reached 80% only once the environment was accounted for, and ended between 30% and 80% in the final network. |
| `environment_mediated` | Never `true`: an edge enters the table only when some network reaches 80%, and for this class that can only be the marginal one. |

Every notice raised during the run is in `manifest.json` (`notices`) and in
section 2 of the report. See [messages](../codes.md).
