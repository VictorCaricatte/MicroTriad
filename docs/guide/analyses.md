# Analyses

The order of a run: validation → contaminants → quality control → alpha
diversity → network (three versions, classes, evidence) → modules → target FDR →
knockoffs → differential network → niche curves → prediction → beta diversity →
differential abundance → function. The sections below follow the subject, not
this order. Every analysis
has a section in `config.yaml` and writes its tables to the results folder.
The numbers below come from the simulations and real data in
[Decisions](../decisions.md), which also explain each choice.

## Validation and quality control

Counts, metadata and dictionary are checked before anything runs, with coded
errors that point to the row and column (`E0xx`, `C0xx`). Samples below
`min_depth` and taxa below `min_prevalence` are removed, and the removal
tables say why. Taxa whose lineage is the ancestor of another taxon's can be
left out of the network (`nested_lineages: drop_ancestors`, W211): reads of
one clade split across ranks co-occur by construction.

## Contaminants

`contaminants:` follows decontam (Davis et al. 2018): taxa more prevalent in
negative controls (`control_column`) or whose frequency falls with DNA
concentration (`concentration_column`). They are flagged in the edges, or
removed before the network (`action: remove`). When concentration follows a
conditioning variable, the frequency method confuses environment with
contamination (W114). Matches decontam to 10⁻¹³ (D48).

## Compositional transform

CLR with a pseudocount (default), or the latent means of a Poisson log-normal
model (`transform: pln`), which helps most at low depth (D54). The PLN offset
is the log of each sample's full sequencing depth, before the prevalence
filter. With several domains, each is centered on its own. PLN applies to the
network only; knockoffs, the differential network, niche curves and prediction
always use CLR.

## Diversity

- **Alpha:** Hill numbers of order 0, 1 and 2 before any taxon filter
  (`alpha.tsv`, observed), and the same numbers compared at equal sample
  coverage (`alpha_coverage.tsv`; Chao and Jost 2012, Chao et al. 2014): each
  sample is rarefied or extrapolated to a common coverage (by default the
  smallest coverage at twice each sample's size, as iNEXT), with bootstrap
  intervals and the asymptotic estimates (Chao1, Shannon and Simpson
  diversity). The formulas match the R package iNEXT 3.0.2 to 10⁻⁸ (D61).
  Without singletons (denoised or estimated counts) coverage is 1 and q = 0
  cannot be extrapolated (W311).
- **Beta** (`beta:`): Aitchison and Bray-Curtis by default, Jaccard and
  UniFrac with `inputs.tree` (weighted UniFrac is normalized: QIIME 2's
  `weighted_normalized_unifrac`; both UniFrac distances match QIIME 2 to
  10⁻⁶ on the Atacama data). PCoA, PERMANOVA with the dispersion test, dbRDA,
  environmental vectors and, with `space` or `time`, variance partitioning.
  Permutations respect the blocks: within blocks, or whole blocks for terms
  constant inside blocks. Free permutations gave up to 99.6% false positives
  for a block-level variable; restricted ones about 5% (D53).

## Network

Neighbourhood selection (Meinshausen and Bühlmann 2006) with StARS chooses the
edges in subsamples that keep blocks whole. Three networks on the same
subsamples (marginal, conditioned on `condition_on`, and also on latent
factors) give each edge its class. Options:

| Option | What it does |
|---|---|
| `response: spline` | Curved responses to the environment |
| `latent_factors`, `latent_method` | Unmeasured drivers by PCA or a joint sparse + low-rank model |
| `error_sd` (dictionary) | Measurement-error correction of conditioning variables; below a reliability of 0.7 part of the effect remains (W215, D69) |
| `subsampling: complementary` | Conservative mode: far fewer false edges, less power |
| `fdr_null_sets` | Empirical false discovery rate (`fdr` column) |
| `attribution`, `sensitivity` | What explains each mediated edge; class stability under other choices |
| `gradient` | Local networks along one variable (exploratory) |
| `time`, `subject` | Conditioning on the previous sample of the same subject (AR(1)), for time series (D47) |

The evidence card (`evidence.tsv`) gives each edge a level (strong, moderate,
weak) and the reason.

**Target FDR and knockoffs (D58).** `network.target_fdr` marks the edges whose
empirical q-value is at most the target (`within_target_fdr`, notice W214). On
compositional data these q-values rank edges; they do not guarantee the FDR.
For a guarantee, `knockoff: {enabled: true}` runs the Gaussian graphical model
knockoff filter on the network's residuals (`knockoff_edges.tsv` and a
`knockoff` column). It controls the FDR when its assumptions hold, but it
selects edges only in dense networks or with many samples (W208).

**Differential networks (D59).** `differential_network: {group: …}` asks which
edges differ between two levels of a group. Each group is conditioned on the
environment separately, both are subsampled to the same size with one λ, and
the difference in selection frequency is tested by permuting group labels
within blocks (or whole blocks). Output: `differential_network.tsv`. It needs
about 200 samples per group for useful power; W209 warns below 20 samples or
10 blocks per group.

## Modules

`modules:` clusters the non-mediated network by consensus Leiden, tests the
modularity against degree-preserving rewired networks (W303 when it does not
beat them), classifies hubs by within-module degree and participation, measures
fragility (how the largest connected part shrinks as taxa are removed at random
or by degree; a property of the estimated graph, not of the community) and links modules to
diversity and environment (D49). A latent factor that loads on a single dense
module may be that module, not a hidden driver (W213).

## Niche curves

`niche:` fits a penalized spline for each network taxon along each gradient
and reports shape, optimum and breadth with bootstrap intervals. The optimum
is reported only when it lies inside the sampled range. On the CLR scale a
taxon can look responsive because the others change (D55); by default
(`reference: mode`) that shared shift is estimated as the mode across taxa and
removed, which brought the flat taxa called responsive in simulation from
54.5% to 5.5% (D68). With fewer than 20 taxa the CLR scale is kept (W316).

## Prediction of the environment

`prediction:` asks whether the community predicts a variable beyond the
covariates, with nested cross-validation whose folds never split a block and a
covariate-only model as comparator. Random cross-validation gave R² 0.80 where
block validation gave −0.37 (D56). The outer cross-validation is repeated over
`n_repeats` assignments of blocks to folds (5 by default): the tables report
the average, how much it moves between assignments (`pooled_sd`, `gain_min`,
`gain_max`), and a gain interval that covers both the blocks and the
assignments (D66).

## Differential abundance

`differential:` tests a group (or continuous variables) with LinDA, ANCOM-BC
and an ALDEx2-style test, optionally ANCOM-BC2, MaAsLin 3 and the R LinDA. A
taxon is reported when at least `min_agree` methods agree; p-values are never
combined. The consensus kept the FDR at or below 0.042 in every simulated
scenario (D52). A group nested in blocks is tested with the blocks as clusters
(W115, D57). ANCOM-BC2 cannot fit a taxon whose non-zero samples all sit in
one group (it fits only non-zero values); such taxa are left out of ANCOM-BC2
alone and listed in `differential_removed.tsv` (W315, D67).

## Function

With a HUMAnN table stratified by taxon (`inputs.functions`), each taxon is
tested against the function of the *rest* of the community, with and without
the unclassified stratum, so that carrying a gene is not mistaken for an
association. False discovery rate 0.04 against 0.89 for the naive test (D50).

## Sample-size planner

`microtriad design` fits a pilot model to the data and simulates designs of
other sizes, depths and gradients, with blocks and measurement error, to give
the expected precision and sensitivity of conditional edges.
