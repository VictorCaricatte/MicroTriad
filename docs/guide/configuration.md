# Configuration

`microtriad init` writes this template. Every key has a default; a
`config.yaml` needs only `project`, `inputs` and `network.condition_on`.
Unknown keys are refused (C004), so a typo never passes silently.

## Profiles

`profile` sets the effort of the slow steps. A value written in `config.yaml`
always wins over the profile.

| Setting | quick | standard | publication |
|---|---|---|---|
| `beta.permutations` | 199 | 999 | 4999 |
| `differential_network.n_permutations` | 50 | 100 | 500 |
| `differential_network.n_subsamples` | 20 | 50 | 100 |
| `diversity.n_bootstrap` | 0 | 50 | 200 |
| `modules.fragility_repeats` | 20 | 100 | 200 |
| `modules.n_partitions` | 10 | 50 | 100 |
| `modules.n_random` | 20 | 100 | 500 |
| `network.attribution` | False | True | True |
| `network.fdr_null_sets` | 0 | 5 | 20 |
| `network.n_subsamples` | 30 | 100 | 200 |
| `network.sensitivity` | False | False | True |
| `niche.n_bootstrap` | 50 | 200 | 500 |
| `niche.n_permutations` | 199 | 499 | 1999 |
| `prediction.n_bootstrap` | 200 | 1000 | 2000 |
| `prediction.n_repeats` | 2 | 5 | 10 |
| `prediction.n_trees` | 100 | 300 | 500 |

## Template

```yaml
# MicroTriad configuration. Relative paths are relative to this file.
project: my_project
profile: standard                    # quick (30 subsamples, no FDR/attribution) | standard |
                                     #   publication (200 subsamples, 20 null sets, sensitivity)
seed: 42

inputs:
  abundance: data/abundance.tsv      # taxa x samples raw counts: .tsv, .csv, .biom or .qza
                                     # several domains: {16S: data/16S.tsv, ITS: data/ITS.tsv}
  metadata: data/metadata.tsv        # one row per sample; empty cell = missing
  dictionary: data/dictionary.yaml   # role, type and unit of each metadata column
  taxonomy: null                     # optional: feature ID + Taxon (.tsv or .qza) to name taxa
  tree: null                         # optional: Newick tree of the taxa (UniFrac distances)
  functions: null                    # optional: stratified functions (HUMAnN or long table)
  function_source: measured          # measured | predicted (PICRUSt2 and the like)
  value_type: counts                 # counts (proportions: not implemented yet)

preprocessing:
  min_prevalence: 0.20               # network only; alpha diversity uses all taxa
  min_depth: 0                       # minimum reads per sample
  transform: clr                     # clr | pln (Poisson log-normal; better at low depth)
  pseudocount: 0.5                   # clr only
  nested_lineages: keep              # keep | drop_ancestors (taxa whose lineage is a
                                     #   prefix of another taxon's; see notice W207)

diversity:
  hill_q: [0, 1, 2]
  coverage: auto                     # samples compared at equal coverage (Chao et al. 2014, as
                                     #   iNEXT): auto (smallest coverage at twice each sample's
                                     #   size) | a value such as 0.95 | null (off)
  # n_bootstrap: 50                  # intervals: 0 / 50 / 200 by profile
  conf: 0.95

beta:                                # distances, PCoA, PERMANOVA + dispersion, dbRDA
  enabled: true
  metrics: [aitchison, bray_curtis]  # also jaccard; unweighted/weighted_unifrac need inputs.tree
  terms: []                          # PERMANOVA and dbRDA terms (default: network.condition_on)
  # permutations: 999                # 199 / 999 / 4999 by profile; blocks restrict them
  space: []                          # coordinates for variance partitioning (e.g. [lat, lon])
  time: null                         # time variable for variance partitioning

network:
  condition_on: [ph, temperature]    # environment/technical variables (continuous or categorical)
  response: linear                   # linear | spline (humps and thresholds; needs more samples)
  spline_df: 4                       # spline columns per variable (response: spline)
  latent_factors: auto               # unmeasured drivers: auto | 0 (off) | a number
  latent_method: pca                 # pca | joint (sparse + low-rank, up to 600 taxa)
  subsample_by: null                 # block variable for repeated measures (>= 10 blocks)
  subsampling: stars                 # stars | complementary (halves: fewer false edges, less power)
  # Set by the profile (quick / standard / publication); uncomment to override:
  # n_subsamples: 100                # 30 / 100 / 200
  # fdr_null_sets: 5                 # null data sets for the FDR: 0 / 5 / 20 (0 = off)
  # attribution: true                # name the variable that explains each edge: off / on / on
  # sensitivity: false               # class stability under other choices: off / off / on
  gradient: null                     # continuous variable for networks along it (exploratory)
  gradient_points: 3
  time: null                         # time variable: condition each taxon on its value at
                                     #   the previous time point (AR(1)); repeated samples
  subject: null                      # subject (e.g. patient, plot) whose samples form a series
  target_fdr: null                   # e.g. 0.1: mark edges with q <= target (within_target_fdr)
  stars_beta: 0.05
  high_threshold: 0.8
  low_threshold: 0.3

knockoff:                            # GGM knockoff filter (Li and Maathuis 2021): FDR control
  enabled: false                     #   with a finite-sample guarantee; needs dense networks
  target_fdr: 0.1                    #   or many samples (selects nothing in sparse small ones)
  rule: AND                          # AND | OR
  draws: 1                           # knockoff draws combined by e-values

differential_network:                # does an edge differ between two groups?
  group: null                        # categorical variable with two levels (or give levels)
  levels: []                         # the two levels to compare, if the group has more
  # n_subsamples: 50                 # 20 / 50 / 100 by profile
  # n_permutations: 100              # group-label permutations: 50 / 100 / 500
  target_fdr: 0.1

contaminants:                        # reagent contaminants (decontam method; Davis et al. 2018)
  enabled: false
  control_column: null               # metadata column marking negative controls (yes/no, true)
  concentration_column: null         # DNA concentration per sample (frequency method)
  batch_column: null                 # extraction or sequencing batch
  method: auto                       # auto | frequency | prevalence | combined | minimum | ...
                                     #   either | both
  threshold: 0.1
  action: flag                       # flag (column in edges.tsv) | remove (before the network)

differential:                        # differential abundance by consensus (never a combined p)
  group: null                        # group variable to compare (e.g. treatment)
  reference: null                    # reference level of the group
  continuous: []                     # continuous variables to test (log2 fold change per unit)
  adjust: []                         # covariates to adjust for
  methods: [linda, ancombc, aldex2]  # native methods (checked against the R packages)
  r_methods: []                      # optional, need R: ancombc2 | maaslin3 | linda_r
  min_agree: 2                       # methods that must agree (same sign, q < alpha)

niche:                               # response curve of each network taxon along gradients
  enabled: true
  variables: []                      # default: the continuous variables of condition_on
  covariates: []                     # adjusted for linearly
  smoothing: reml                    # reml | gcv
  test: auto                         # auto (F; permutation with blocks) | f | permutation
  reference: mode                    # mode (remove the compositional shift) | clr
  # n_permutations: 499              # 199 / 499 / 1999 by profile
  # n_bootstrap: 200                 # intervals of optimum and breadth: 50 / 200 / 500

prediction:                          # does the community predict a variable beyond covariates?
  targets: []                        # variables to predict (off when empty)
  covariates: []                     # the comparison model uses only these
  models: [elastic_net, random_forest]
  n_outer: 5                         # outer folds; folds never split a block
  # n_repeats: 5                     # fold assignments averaged: 2 / 5 / 10 by profile

modules:                             # modules, hubs and fragility of the network
  enabled: true
  edge_set: non_mediated             # conditional | non_mediated (+ indeterminate) | all
  weight: frequency                  # frequency | partial_correlation | none
  # n_partitions: 50                 # Leiden runs: 10 / 50 / 100 by profile
  # n_random: 100                    # rewired networks for the modularity test: 20 / 100 / 500
  fragility: true
  diversity_link: true               # module scores against Hill numbers and the environment

function:                            # taxon-function layer (needs inputs.functions)
  taxon_map: none                    # none | species | genus (HUMAnN names to taxon IDs)
  alpha: 0.05
  test: auto                         # auto (permutation within blocks when there are blocks) | t

checks:                              # limits of the data checks (section 5.6)
  min_samples: 20
  max_missing_fraction: 0.2
  max_env_correlation: 0.8
  depth_ratio_warning: 10

resources:
  n_jobs: 1                          # -1 uses every core

report:
  figure_formats: [svg, png]         # svg, png or both
  png_dpi: 200

output: results/
```
