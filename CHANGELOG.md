# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- ANCOM-BC2 (`differential.r_methods`) no longer stops for a whole run when a
  taxon has reads in one group only: such taxa cannot be fitted on their
  non-zero samples and are left out of ANCOM-BC2 alone, listed in
  `differential_removed.tsv` and counted in the new notice W315 (D67). On the
  Atacama soils data ANCOM-BC2 had been skipped; it now runs on 28 of 39 taxa.
  R messages are in English whatever the language of the machine.
- With `error_sd`, the latent-factor count now reads the corrected residual
  covariance, and the empirical FDR null is built on error-free variables
  drawn to match the error model (D69). Before, the leftover of a noisy
  variable was counted as a latent factor, which removed a quarter of the
  true edges in simulation.

### Changed
- Niche curves remove the compositional shift along the gradient by default
  (`niche.reference: mode`; D68): in simulation the flat taxa called
  responsive fell from 54.5% to 5.5%, with no loss of power. `reference: clr`
  keeps the previous behaviour; with fewer than 20 taxa the CLR scale is kept
  (new notice W316).

### Added
- Notice W215: a measurement-error correction with a reliability below 0.7
  leaves part of the variable's effect, which the empirical FDR does not
  count (D69).
- Documentation: what `masked` means for each edge class
  (`docs/guide/outputs.md`); decision D70 on weak hidden drivers (the factor
  rule is kept: no threshold separates them from network structure).

## [0.1.0] - 28-12-2026

First public release (alpha): the method, the command line, the Python API and
the QIIME 2 plugin are complete and tested; the configuration keys and the
columns of the result tables may still change before 1.0.

### Release
- Documentation site published to GitHub Pages (`.github/workflows/docs.yml`).
- Releases published to PyPI by trusted publishing
  (`.github/workflows/release.yml`); steps in `RELEASING.md`. The site is
  deployed only when the repository variable `PAGES_ENABLED` is `true`.
- First runs on GitHub Actions fixed: type annotations for numpy 2.6; a test
  module that imported another (failed when pytest is not run as
  `python -m pytest`); command-line help tests read colour codes that Rich
  adds on CI; the simulator digest test accepts the random streams of numpy
  2.2 (Python 3.10) and of numpy 2.5–2.6; the test that the FDR estimate is
  high without a network now averages four data sets, because one data set
  with 1–4 false edges gives estimates from about 0.2 to 1. CI also installs
  the `biom` extra, so the HDF5 BIOM tests run.

### Added
- Repository layout following specification section 4.3.
- Input validation: TSV/CSV reading with codes E001–E004, W101 and W102; messages point to
  row and column.
- Input validation: `config.yaml` and variable dictionary validated with Pydantic; typing by
  the dictionary with E005 (with a template), E006, W103, W104, W105 and W108.
- Quality control: prevalence and depth filters with removal tables; QC tables.
- Compositional transform: CLR with pseudocount.
- Alpha diversity: observed Hill numbers.
- Stability network: neighborhood selection with StARS; parallel and block subsampling.
- Edge origin: edge classification (conditional, environment-mediated, indeterminate)
  and masked-edge flag.
- Report: result folder, `manifest.json` with input hashes and versions,
  `config_used.yaml` for reruns.
- Command line: `init`, `validate`, `run` (with `--only`).
- Simulator with known truth and a sweep over n and gradient strength.
- Continuous integration on Linux, macOS and Windows.
- Edge origin, refinement 2: `network.response: spline` (additive cubic B-spline,
  `spline_df` columns per variable) removes unimodal and threshold responses.
- Simulator stress scenarios (roadmap step 8): unimodal and threshold
  responses, measurement error, unmeasured driver; `benchmarks/stress_simulated.py`.
- Roadmap step 10: latent factors for unmeasured drivers
  (`network.latent_factors`, default `auto`), with a new edge class
  `latent_mediated` and column `freq_latent`. Measurement-error correction for
  conditioning variables (`error_sd` in the dictionary). Notice W202.
- Case study 1 on public data (Tara Oceans): hash-pinned download, preparation
  and sanity checks with a placebo-conditioning negative control; latent
  factors interpreted against unused metadata; figures in `Resultados/`.
- Roadmap step 7: comparison with FlashWeave, CAR-LASSO, SPIEC-EASI (MB and
  sparse + low-rank), EnDED and a Spearman baseline on shared simulated data
  sets and on Tara Oceans (`benchmarks/comparators/`), with one calls format
  and one scorer for all methods.
- Categorical conditioning variables (indicators against a reference level).
- Empirical false discovery rate of conditional edges (`fdr` column, W203,
  `network.fdr_null_sets`).
- Attribution of mediated edges (`explained_by`, `attribution.tsv`) and
  interpretation of latent factors against unused metadata
  (`latent_factors.tsv`).
- Sensitivity analysis (`network.sensitivity`, `sensitivity.tsv`) and evidence
  card per edge (`evidence.tsv`: strong, moderate, weak, with the reason).
- `sign` and `weight` of conditional edges (partial correlations refitted
  without penalty).
- Sample size planner: `microtriad design config.yaml --n 50,100,200,400`.
- Self-contained `report.html`, SVG figures and `network.graphml`.
- Joint sparse + low-rank latent adjustment (`network.latent_method: joint`).
- Networks along a gradient (`network.gradient`, exploratory;
  `gradient_edges.tsv`).
- Several domains in one network (`inputs.abundance` per domain, CLR per
  domain, W109).
- Bioconda recipe draft and QIIME 2 plugin (`qiime microtriad network`).
- Figures in PNG as well as SVG (`report.figure_formats`, `report.png_dpi`).
- Input tables as BIOM (HDF5 2.1 or JSON 1.0) and QIIME 2 `.qza`
  (`FeatureTable[Frequency]`); extra `biom` for HDF5. Code E007.
- Taxonomy input (`inputs.taxonomy`, TSV or `.qza`): `label` and `taxonomy`
  in nodes, `label_a`/`label_b` in edges, labels in figures. Notice W110.
- Complementary-pairs subsampling (`network.subsampling: complementary`),
  a conservative mode with far fewer false edges (D35).
- Sample size planner with several domains.
- QIIME 2 plugin: several tables (`--i-tables`, `--p-domains`), taxonomy,
  subsampling, sensitivity and FDR options; tested in QIIME 2 2026.1.
- Docker images: standalone and QIIME 2 + plugin (`packaging/docker/`).
- Reference of every code in `docs/codes.md`.
- Notice W207: conditional edges between a taxon and its own ancestor lineage.
- QIIME 2 metadata files (with the `#q2:types` line) are read directly;
  plugin option `--p-min-depth`.
- Real-data results: Atacama soils through QIIME 2 and the command line, Tara
  Oceans with complementary pairs (`Resultados/`).
- Run profiles (`profile: quick | standard | publication`, `--profile`) and
  checkpoints (`--resume`; `.microtriad_checkpoints/`); progress lines on
  standard error (`--quiet`).
- Contaminants from negative controls and/or DNA concentration, decontam-like
  (`contaminants:`; `02_qc/contaminants.tsv`; W114).
- Beta diversity: Aitchison, Bray-Curtis, Jaccard and UniFrac (`inputs.tree`),
  PCoA, PERMANOVA with permutations restricted to blocks, dispersion test,
  dbRDA, environmental vectors and variance partitioning (`beta:`; W301, W302).
- Differential abundance by consensus of LinDA, ANCOM-BC and an ALDEx2-style
  test, optionally ANCOM-BC2, MaAsLin 3 and the R LinDA (`differential:`;
  W306, W307).
- Modules (consensus Leiden), hubs, modularity test against rewired networks,
  fragility and the diversity–network link (`modules:`; W303, W213).
- Function layer for stratified HUMAnN tables without circularity
  (`inputs.functions`, `function:`; W309, W310).
- Niche curves (P-splines, optimum and breadth, permutation within blocks;
  `niche:`; W304) and prediction of the environment with block
  cross-validation against a covariate-only model (`prediction:`; W305).
- Poisson log-normal coordinates (`preprocessing.transform: pln`; W308).
- Time series: conditioning on the previous sample of the same subject, AR(1)
  (`network.time`, `network.subject`; W212).
- Nested lineages left out of the network (`preprocessing.nested_lineages:
  drop_ancestors`; W211).
- Interactive network explorer in `report.html`.
- Notice W115: a group nested in blocks, with the blocks as its replication.
- Case study 3 on public data: IBDMDB / HMP2 gut metagenomes over time
  (`benchmarks/public/ibdmdb/`).
- Documentation site (MkDocs, `mkdocs.yml`, extra `docs`).

- Command line: `--version` / `-V`, `-h`, help with a typical session and
  examples for every command, `microtriad explain <code>` (meaning and what to
  do for every E, C and W code), `microtriad info` (optional packages and the
  R methods available) and `python -m microtriad`.
- `microtriad.codes`: the catalogue of codes; `docs/codes.md` is generated
  from it (`docs/scripts/codes_page.py`) and gains a "What to do" column.
- Coverage-standardized Hill numbers (Chao et al. 2014): rarefaction and
  extrapolation to a common sample coverage, asymptotic estimators and
  bootstrap intervals, in `03_diversity/alpha_coverage.tsv`; formulas checked
  against the R package iNEXT 3.0.2 (`tests/reference/inext/`, D61). Notices
  W311–W313.
- QIIME 2 plugin: `--i-phylogeny` and the parameters of beta diversity,
  coverage, target FDR, knockoffs, differential network, differential
  abundance, niche and prediction (D62).
- Independent benchmark: the NorTA generator of SPIEC-EASI
  (`benchmarks/comparators/r/make_norta.R`, `make_independent_datasets.py`),
  with the environment and a hidden driver as nodes of the graph; every
  competitor scored on 30 data sets of 100 taxa (`Resultados/comparison_independent/`,
  D63). `figures.py` takes any set of scenarios and a `--title`.
- Second independent generator: gLV community dynamics with
  environment-dependent growth, simulated with miaSim
  (`benchmarks/comparators/r/make_glv.R`, `--generator glv`), and mLDM as a
  further competitor (`run_r_methods.R mldm`); results in
  `Resultados/comparison_independent/glv/` (D64).
- The case studies (Tara Oceans, Atacama, IBDMDB) were rerun with the current
  code and are back in `Resultados/`, compared table by table with the first
  runs (D63).
- Prediction repeats the outer block cross-validation over several assignments
  of blocks to folds (`prediction.n_repeats`: 2 / 5 / 10 by profile). The
  summary reports the mean over assignments with its standard deviation
  (`pooled_sd`) and the range of the gain (`gain_min`, `gain_max`); the
  bootstrap interval of the gain covers blocks and assignments; folds and
  predictions carry a `repeat` column (D66).

### Changed
- Figures redrawn (D65): edge classes in blue, orange and aqua with
  `indeterminate` in neutral grey (also in the interactive network); networks
  with more than 120 edges drawn as one panel per class; shortened, non-
  overlapping taxon labels that never cover a node and keep the taxon
  identifier when a name is shortened; subtitles, counts and shares on every
  figure; the chosen λ of each network in the stability-curve legend; legend
  keys long enough to show each dash pattern.
- `Resultados/`, `Documentos/` and the original specification are kept out of
  the repository (`.gitignore`); the README no longer links to them.
- Python 3.10 is supported (QIIME 2 2026.1 runs 3.10).
- matplotlib is a dependency (PNG figures).
- `microtriad init --example` and the bundled example were removed; `init`
  creates the template and the `data/` folder.
- Code comments and docstrings removed; modules with a method keep a short
  methodology note.
- Modules are named instead of numbered (docs/decisions.md, D21).
- Latent factor count: a factor also needs a bias-corrected eigenvalue ≥ 4, so
  no spurious factors appear as n grows.
- The λ path stops once D(λ) exceeds β (identical results, faster); FDR null
  sets use every core.
- Python API defaults match the command line (100 subsamples, latent factors
  `auto`).
- Dates in the metadata are read strictly as `DD-MM-YYYY`; any other format
  fails with E006 and the exact cell. Result folders are named
  `<DD-MM-YYYY>_<project>`.
- Examples and tests use neutral labels (`site`, `station`,
  `control`/`treated`).
- Everything outside the two Portuguese documents (ABNT methodology, user
  guide) is in English: results summary `Resultados/README.md`, folders
  `Resultados/comparison` and `Resultados/tara_full`, and the document
  generators in `Documentos/generator`.
- The template no longer writes values that depend on the profile; they are
  shown as comments.
- `n_jobs` must be −1 or a positive number (C004).
- Manifest and `config_used.yaml` record input paths relative to the
  configuration folder (no local absolute paths in shared results).
- Report section 6 is "Function and modules", as in the specification.

### Fixed
- A beta-diversity distance that is zero for every pair of samples no longer
  divides by zero in PERMANOVA; the metric is skipped with W314.
- Samples with no reads are always removed, also with `min_depth: 0` (they
  stopped beta diversity).
- Prediction folds no longer depend on the scikit-learn version (MicroTriad
  assigns the blocks itself).
- `Dockerfile.qiime2` adds igraph, which the QIIME 2 image lacks (modules).
- The R methods run with the project seed (`set.seed`): MaAsLin 3 p-values
  changed in the third decimal from run to run.
- The QIIME 2 plugin failed at registration and with list and optional inputs.
- The tree file was missing from the checkpoint key and the manifest: a changed
  tree at the same path reused stale UniFrac distances on `--resume`.
- Differential abundance computed the list of samples and taxa it left out but
  never wrote it; it is now `04_differential/differential_removed.tsv`.
- The quick profile with `network.target_fdr` failed with a message that did not
  say the profile had turned the null sets off.
- E004 and the W3xx series described only part of their uses.
- The function layer stopped with E002 when a conditioning variable had missing
  values (found on the ACVD case study, BMI missing in 19% of samples); it now
  uses the samples with complete values and reports the others (W107).
- The planner's pilot printed an empty W214 when `network.target_fdr` was set.
- Gradient networks crashed when a gradient point lay far from every sample of
  a subsample (kernel weights underflowed).
- Latent factors were "explained" by identifier-like columns (one level per
  sample); such columns are skipped.
- Species labels now include the genus; a species field that is already a
  binomial (MetaPhlAn, SILVA: `s__Bacteroides_vulgatus`) is not prefixed
  again, and a feature ID that is already the name gets no ID suffix.
- W104 only flags pairs that involve a conditioning variable.
- `inputs.taxonomy` was accepted in the template but rejected at load (C005).
- W107 listed a variable twice when it was both conditioned on and used as
  the gradient.
- W105 blocked groups that are only nested in blocks; it now needs a level
  that occurs in a single block (D57).
- Metadata cells are stripped of surrounding spaces (`E` and `E ` were two
  batches), as in QIIME 2 (D60).
- Contaminants: a batch with fewer than 2 samples with reads is left out of
  the batch-wise test with W116 instead of stopping the run (D60).
- Empty dispersion tables keep their header (the R reader failed on them);
  repeated notices are written once, prefixed with their distance.
- PLN transform: the offset is the full sequencing depth of the sample, not
  the reads of the network taxa (a sample with no reads among them stopped
  the run with E002; D54).
- Joint latent model: the removal map used the wrong scale.
- Gradient networks reuse the conditioning design and the joint map.
- Planner: blocks and measurement error reach the simulated designs; every
  depth × gradient combination is drawn.
- Class colours in the figures are fixed across runs; the legend shows only
  the classes present.
- QIIME 2 adapter: proportions fail with E003, ISO dates become `DD-MM-YYYY`,
  technical and date columns get their roles.
