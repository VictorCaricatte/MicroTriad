# Implementation decisions

What was decided while implementing the specification, and why. Each item says
where the code departs from the specification text or from its section 9 code.

## D1. Everything in English

Identifiers, messages, output names, configuration keys and documentation are
in English, for a package aimed at PyPI/Bioconda and an international journal.
The specification itself stays in Portuguese. Terms map as follows:

| Specification | Code and outputs |
|---|---|
| `arestas.tsv`, `nos.tsv` | `edges.tsv`, `nodes.tsv` |
| `freq_condicional`, `classe` | `freq_conditional`, `edge_class` |
| `condicional`, `mediada_ambiente`, `indeterminada` | `conditional`, `environment_mediated`, `indeterminate` |
| `manifesto.json`, `config_usada.yaml` | `manifest.json`, `config_used.yaml` |
| roles `ambiente`, `grupo`, `bloco`, `tecnico`, `tempo` | `environment`, `group`, `block`, `technical`, `time` |
| types `continua`, `categorica`, `data` | `continuous`, `categorical`, `date` |

`edge_class` (not `class`) because `class` is a Python keyword and could not be
used as `edges.class` or inside `DataFrame.query`.

## D2. Provisional `Dataset` instead of MuData

Section 4.4 proposes MuData. While there is only the taxa layer, a dataclass
(`microtriad.io.Dataset`) with `counts`, `metadata`, `removed_samples` and
`notices` is simpler and testable, and does not bring anndata/mudata/h5py as
dependencies. The switch happens when the function layer arrives.

## D3. Dependencies arrive with the code that uses them

The section 3.3 `pyproject.toml` lists 16 dependencies; the code uses 8.
Installing unused packages increases install time, conflict risk and
maintenance surface. Exact versions of the environment where the tests passed
are in `requirements.lock`.

## D4. Both networks use the same subsamples

Subsamples are drawn once and reused in the marginal and the conditional
network, so the comparison is paired: the frequency difference reflects the
conditioning, not different draws. (The section 9 code already got this by
using the same seed in both calls; now it is explicit.) Drawing first also
makes the result identical with 1 or N processes (`n_jobs`), which is tested.

## D5. Fixes to the starting code (section 9)

| Problem | Consequence | Fix |
|---|---|---|
| pandas renames repeated columns (`S001` → `S001.1`) | E001 never caught a duplicated sample | The reader checks the raw header |
| `np.allclose` uses a relative tolerance | `1520.01` passed as an integer count | Absolute tolerance of 1e-8 |
| IDs read as numbers | `0001` became `1` | IDs always read as text |
| E002 without location | Section 5.6 asks for row and column | The message lists the cells |
| Pair in column order | Section 10.2 asks for alphabetical order | Pairs and rows sorted |
| Column with zero spread | Division by zero when standardizing | Constant column becomes zero (no edges) |

## D6. Simulator with Cholesky

`rng.multivariate_normal` uses SVD by default, and SVD depends on each system's
LAPACK: the same seed gives different data on Linux, macOS and Windows (CI runs
on all three). The simulator now uses `method="cholesky"`, which is unique for
a positive definite covariance. Hence the example output of section 9.5 does not
repeat line by line (the drawn structure, i.e. true pairs and responding taxa,
is the same), but the section 9.6 table reproduces (below).

## D7. New codes

- `C0xx`, configuration (exit code 2): C001 value outside its domain, C002
  variable not found, C003 variable of the wrong role or type for conditioning,
  C004 invalid YAML or schema, C005 option defined by the specification but not
  implemented yet (proportions mode, taxonomy, functions).
- `W107`: samples without values for the conditioning (or block) variables are
  left out of the network only, and listed in `removed_samples.tsv`.
- `W108`: the dictionary declares a variable absent from the metadata.
- `W201`: no λ reached D(λ) ≤ β in StARS; the sparsest network is returned.
- `W106` (predicted function used as measured) waits for the function layer:
  today `inputs.functions` is rejected with C005.

> **Update (D36, D50).** The taxonomy file (D36) and the function table (D50) are
> read now; C005 covers only proportions mode. A predicted function
> table raises W106.

## D8. `masked` column (edge origin, refinement 3)

Flags edges stable only in the conditional network (`freq_marginal <
high_threshold`). They are classified as `conditional`; the column lets them be
separated. The flag is computed for every edge of the table, whatever its class
(`freq_marginal < high_threshold`); it matters for conditional edges, where it
marks a link that the environment hid, and is informative only for the others
(an indeterminate or latent-mediated edge can also be weak marginally).

## D9. `NetworkResult`

`classify_edges` returns an object with `.edges` (the section 10.2 table),
`.marginal` and `.conditional` (frequencies, chosen λ and D(λ) curve for the
section 10.4 figure), `.params` and `.notices`, instead of a DataFrame with
`attrs`, which pandas does not keep through many operations.

## D10. Tooling

- Ruff 0.17 formats code blocks inside Markdown and once rewrote the
  specification. `pyproject.toml` excludes `*.md`.
- The `microtriad` command forces UTF-8 output: on Windows, when redirected to
  a file or pipe, Python would use cp1252.
- mypy runs with the Pydantic plugin, so configuration models are type-checked.

## D11. Configuration and dictionary

- **Unknown keys are errors** (`extra="forbid"`): a typo like `conditon_on`
  fails with C004 instead of being silently ignored.
- **Paths are relative to the file** that contains them, so a project folder
  can be moved or shared.
- **Data-check limits live in `checks:`** (`min_samples`,
  `max_missing_fraction`, `max_env_correlation`, `depth_ratio_warning`), as
  section 5.6 asks, to be calibrated in the benchmark.
- **The dictionary decides the types.** Metadata are read as text and cast by
  the dictionary, so a station code `01` stays the category `"01"`.
- **Dates only as `DD-MM-YYYY`** (e.g. `02-03-2026` = 2 March 2026), the project's
  chosen format. Parsing is strict: `02/03/2026` (2 March or 3 February?),
  `2026-03-02`, `2-3-2026` and impossible dates (`31-02-2026`) fail with E006 and
  the exact cell, instead of a silent guess or a column mixing two conventions.
- **The E005 template is a separate file** (`dictionary.template.yaml`, next to
  the dictionary); the user's dictionary is never overwritten.
- **Conditioning accepts `technical` variables** besides `environment`, because
  section 5.4 says technical variables are adjusted for, never interpreted.
- **W103 exclusion reaches the network:** an environmental variable with too
  many missing values is dropped from `condition_on`, with a notice.

## D12. Block subsampling

With `network.subsample_by`, whole blocks are drawn until the subsample reaches
the usual size, so rows of the same block never fall on both sides of a
subsample (stability network, "subsampling draws blocks, not rows"). It requires at least 10
blocks: with 3 sites only a handful of distinct subsamples exist and the
stability estimate would be meaningless. For a few sites the advice is to
condition on the site instead (not yet possible for categorical variables).

> **Update (D22).** Categorical variables such as site can now be conditioned on.

## D13. Result folder

- `results/<DD-MM-YYYY>_<project>/`, **never overwritten**: a second run on the
  same day goes to `..._2`. Machine timestamps inside `manifest.json` and
  `run.log` stay ISO 8601 (with time zone), which is what tools parse; the
  `date-released` field of `CITATION.cff` is ISO because its schema requires it.
- `removed_samples.tsv` has a `stage` column (`alignment`, `qc`, `network`), so
  every sample dropped anywhere is in one table.
- `qc_taxa.tsv` reports `in_network` from the taxa actually used by the network,
  since prevalence is recomputed after W107 removals.
- `config_used.yaml` has absolute paths; `microtriad run config_used.yaml`
  reproduces the tables (report done criterion, tested).

## D14. Public data for real-data tests

Tests on real data use public data only, starting with Tara Oceans (case study
1, section 5.8); see `benchmarks/public/tara_oceans/`.

- **Download pinned by SHA-256**, into a folder that is not versioned (`data/`).
  A changed upstream file stops `fetch.py` instead of silently changing results.
- **Conversion choices live in `prepare.py`** and in `provenance.json`, not in
  the package: genus level, `log10_depth`, NO2+NO3, the `unclassified` row
  dropped. MicroTriad itself stays agnostic to the data set.
- **No clipping or imputation** while preparing: what the dictionary refuses
  must surface as a MicroTriad error. The Tara data passed with only W104 and
  W107.
- **Placebo conditioning as a negative control.** With no ground truth, the
  conditioning rows are permuted together and the network is inferred again on
  the same samples. Conditioning on noise must not create environment-mediated
  edges. Tara: 0 under placebo versus 27 under real conditioning. This check is
  cheap and fits any data set; it is a candidate for the report (sample size planner).
- `openpyxl` is a `bench` extra only, so the package does not depend on it.

## D15. Stress scenarios in the simulator (roadmap step 8)

`simulate()` gained the section 13 scenarios where the method should break:
`response="unimodal"` (a hump per taxon), `"threshold"` (a step at a
taxon-specific ph), `measurement_error` (the analyst sees ph plus noise) and
`hidden_effect` (an unmeasured driver on its own set of taxa).

- **Each factor draws from its own random stream** (`SeedSequence([seed, k])`).
  The default scenario stays bit-for-bit identical, so table 9.6 still
  reproduces (tested by hash). Changing one factor does not change the draws
  of another, which a one-factor-at-a-time design needs.
- **Nonlinear shapes are standardized** to sd 1 over the samples, so `effect`
  means the same as in the linear case (ph ~ N(0, 1)).
- **Leaks are counted:** conditional edges that are really environmental, from
  ph (`leak_ph`) or from the hidden driver (`leak_hidden`).
  `benchmarks/stress_simulated.py`.

## D16. Spline response (edge origin, refinement 2)

`network.response: spline` replaces the straight line by an additive cubic
B-spline per variable (`spline_df` columns, default 4; knots at quantiles;
scikit-learn `SplineTransformer`). With the intercept, the basis contains the
straight line, so the linear case is a special case.

- **The basis is built once, from the environment only**; the regression on it
  is still fitted inside each subsample, as in the linear case.
- **Guards:** a variable with ≤ `spline_df` distinct values, or more terms than
  half the smallest subsample, fails with C001 and a hint.
- **The default stays `linear`** (specification). The evidence below suggests
  `spline` from n ≈ 100. Choosing the default is a question for the step 10
  meeting.

## Roadmap step 8 results

Means of 5 repetitions; 40 taxa, 30 true associations, 12 ph responders, 50
subsamples, ph effect 2. A step-8 factor that helps is an improvement; one that
does not marks a limit to declare.

| Scenario | Method | Precision cond. | Sensitivity cond. | Leak from ph | Leak from hidden | Mediated edges |
|---|---|---|---|---|---|---|
| Base (linear) | linear | 0.93 | 0.86 | 0.6 | – | 31.6 |
| Base (linear) | spline | 0.91 | 0.89 | 0.4 | – | 32.4 |
| Unimodal | linear | 0.44 | 0.62 | 22.8 | – | 5.2 |
| Unimodal | spline | **0.90** | 0.89 | 0.6 | – | 21.0 |
| Threshold | linear | 0.53 | 0.59 | 13.8 | – | 4.0 |
| Threshold | spline | 0.71 | 0.70 | 6.8 | – | 10.4 |
| ph error sd 0.5 (reliability 0.8) | linear | 0.45 | 0.65 | 23.2 | – | 0.8 |
| ph error sd 1.0 (reliability 0.5) | linear | 0.35 | 0.57 | 30.6 | – | 0.0 |
| Hidden driver, strength 1 | linear | 0.47 | 0.73 | 2.0 | 21.4 | 26.6 |
| Hidden driver, strength 2 | linear | 0.35 | 0.59 | 2.2 | 29.0 | 25.4 |
| Hidden driver 2, no ph effect | linear | 0.37 | 0.63 | 2.8 | 28.2 | 0.0 |

The spline does not change the measurement-error and hidden-driver rows (within
±0.03). With a moderate ph effect (1), error sd 0.5 gives precision 0.77 and
error sd 1.0 gives 0.52.

**Smaller samples (base and nonlinear shapes)**

| n | Scenario | Precision cond. linear → spline | Sensitivity cond. linear → spline |
|---|---|---|---|
| 50 | Base | 0.83 → 0.84 | 0.40 → 0.34 |
| 50 | Unimodal | 0.41 → 0.81 | 0.28 → 0.31 |
| 100 | Base | 0.81 → 0.81 | 0.69 → 0.67 |
| 100 | Unimodal | 0.38 → 0.84 | 0.41 → 0.65 |

What this means for the user:

1. **"Environment-mediated" is trustworthy; "conditional" is an upper bound.**
   At n = 200, in every failure, the mediated edges stayed between true
   responders (94–100%; at n = 50 this falls to 60–98%).
   What fails is the other direction: environmental edges that the model does
   not remove are called *conditional*. Linear models, a noisy ph and an
   unmeasured driver all leak this way, and no output flags it.
2. **The spline repairs the shape** (unimodal fully, threshold partly) at almost
   no cost from n = 100.
3. **Measurement error is the most dangerous limit.** Reliability 0.8 (error sd
   0.5, a good field probe) already halves conditional precision under a strong
   gradient. The specification (edge origin) lists it as a limit to declare. This shows it is
   the largest one, and it calls for a sensitivity analysis in the report (sample size planner).
4. **An unmeasured driver cannot be fixed by conditioning**, and the placebo
   control does not detect it. Latent-factor adjustment (Kurtz et al. 2019,
   reference 29) is the natural candidate; see open question 6.

## Roadmap step 10: methodological decisions

The specification's step 10 is a meeting with statistics and microbial
ecology. These are the decisions taken before it, with the evidence; each one
stays open to that meeting.

### D17. Measurement error: moment correction with a known error sd

- **Literature.** Conditioning on a variable measured with error removes only
  part of its effect (residual confounding; Fewell, Davey Smith & Sterne 2007,
  *Am J Epidemiol*). The standard corrections are regression calibration,
  SIMEX (Cook & Stefanski 1994) and moment-based or likelihood methods. They
  need the error variance from replicates, a validation study or instrument
  specifications (Carroll et al., *Measurement Error in Nonlinear Models*;
  STRATOS guidance, Keogh et al. 2020, *Stat Med* 39:2197).
- **Why not regression calibration.** For a linear residualization, replacing
  W by E[X | W] spans the same column space, so the residuals do not change.
  The correction has to act on the covariance.
- **What MicroTriad does.** It applies a classical additive error model
  W = X + U and corrects the conditional covariance of the taxa by moments:
  S_zz − S_zw (S_ww − Σ_uu)⁻¹ S_wz. With more taxa than samples this matrix
  can be indefinite. It is projected onto the nearest positive semidefinite
  matrix by eigenvalue clipping (Higham 1988), in the spirit of CoCoLasso
  (Datta & Zou 2017, *Ann Stat* 45:2400), whose max-norm projection is too
  costly for hundreds of taxa. The lasso then runs on pseudo-data with exactly
  that covariance and zero means. Without error, this reproduces the
  uncorrected selection exactly (tested). The eigenvalues of S_ww − Σ_uu are
  floored at 5% of the smallest eigenvalue of S_ww, so the corrected variance
  never vanishes when the stated error is close to the observed variance.
- **Input.** `error_sd` per variable in the dictionary, in the variable's unit.
  It works with the linear response only; with spline it fails with C001
  (SIMEX would be the route there).
- **Evidence:** see the step 10 results table below.

### D18. Unmeasured drivers: latent factors, on by default

- **Literature.** Hidden drivers create associations that sparse estimators
  report as direct. Two remedies exist: sparse plus low-rank models (Kurtz,
  Bonneau & Müller 2019, bioRxiv 10.1101/2019.12.21.885889; Chandrasekaran,
  Parrilo & Willsky 2012) and removing leading principal components before
  network inference (Parsana et al. 2019, *Genome Biol* 20:94, on
  co-expression networks).
- **What MicroTriad does.** A third network is fitted on the environment plus
  the k leading principal components of the residual, removed inside each
  subsample. Edges that only this network explains are classed
  **`latent_mediated`**, a new class and column (`freq_latent`).
  `environment_mediated` keeps its meaning: explained by the *measured*
  environment.
- **Choosing k (`latent_factors: auto`).** Plain parallel analysis (Horn 1965)
  failed. A sparse association network also lifts several eigenvalues above the
  permutation null, so it found ~9 "factors" with no hidden driver and removed
  the true network (sensitivity 0). The eigenvalue ratio (Ahn & Horenstein
  2013) separated a single spike, but missed Tara's several factors of similar
  size. The rule kept counts leading eigenvalues ≥ **1.5×** the 99% permutation
  quantile (100 permutations), at most 10. In the simulator, networks reach
  ≤ 1.3× (40–150 taxa, 50–200 samples) and hidden drivers ≥ 1.6×. With no
  hidden driver it finds 0 factors at every n tested, so the default costs
  nothing there.
- **Default `auto`.** It costs nothing without a driver and gains a lot with
  one (results below). The count is reported as notice W202.

### D19. Spline as default: tested, rejected

The spline was made the default and tested: the full suite passed, then it was
checked against the truth. It loses sensitivity and purity of the mediated
edges at small n:

| n = 50 | Sensitivity cond. | Mediated from ph |
|---|---|---|
| linear | 0.40 | 0.98 |
| spline | 0.34 | 0.88 |

On the example project (n = 80, linear truth) it found 6 instead of 7 true
conditional edges. With latent factors on by default, the linear model already
recovers most of the nonlinear case (unimodal precision 0.44 → 0.84 at
n = 200; 0.41 → 0.82 at n = 50). **Default back to `linear`**; `spline` stays
recommended for n ≥ 100 when responses are expected to be curved.

### Step 10 results (simulator, n = 200, 5 repetitions)

Conditional precision; in brackets, edges leaked from ph or from the hidden
driver. "corrected" uses the true error sd (an oracle; real users supply an
estimate).

| Scenario | linear | linear + latent | spline + latent | corrected + latent |
|---|---|---|---|---|
| Base (linear) | 0.93 | 0.93 | 0.91 | 0.93 |
| Unimodal | 0.44 | 0.84 | 0.90 | 0.84 |
| Threshold | 0.53 | 0.56 | 0.71 | 0.56 |
| Error sd 0.5 | 0.45 | 0.92 | 0.90 | 0.96 |
| Error sd 1.0 | 0.35 | 0.89 | 0.93 | 0.94 |
| Hidden driver 1 | 0.47 | 0.84 | 0.89 | 0.84 |
| Hidden driver 2 | 0.35 | 0.87 | 0.86 | 0.87 |
| Hidden 2, no ph effect | 0.37 | 0.83 | 0.88 | 0.83 |

- `latent_mediated` edges are 88–92% true hidden-driver pairs.
- With error, the latent factors absorb the badly removed ph. Those edges become
  `latent_mediated` instead of `environment_mediated`. The error correction
  restores the right attribution (29 mediated edges instead of 0.8), at some
  cost in sensitivity (0.60 versus 0.79).
- n = 50 and 100: with no driver, 0 factors (identical to linear). With driver
  strength 2, precision goes 0.32 → 0.79 (n = 50) and 0.36 → 0.73 (n = 100).
- **Threshold responses remain the weak spot** (best 0.71, with spline).

**Tara Oceans** (benchmarks/public/tara_oceans/README.md):
- 8 latent factors. Conditional edges go 585 → 222; 469 edges are
  `latent_mediated`.
- Every one of the 8 factors is explained by metadata that were measured but
  not conditioned on: layer, salinity, size fraction, nutrients, season and
  longitude. R² is 0.20–0.55 against a permutation null of 0.16.
- Placebo: 0 environment-mediated edges.
- Among the most solid conditional edges are known reagent contaminants
  (*Acinetobacter*, *Pseudomonas*, Corynebacteriales; Salter et al. 2014).
  Conditional means "not explained by what was modelled", not "interaction".

## Roadmap step 7: comparison with other software (Decision A)

Setup, runners and pitfalls: `benchmarks/comparators/README.md`. Figures and tables
were in `Resultados/comparison/`, archived on 24-12-2026 outside the repository
(the scripts in `benchmarks/comparators/` recreate them). All methods read the same files and are scored by the
same script.

### D20. How each competitor is run

- **Defaults of each tool**, with one deviation each where the default cannot
  apply. FlashWeave: sensitive, homogeneous mode, environment as meta-variables.
  CAR-LASSO: environment as predictors, adaptive prior, horseshoe decision rule
  (the package's own); log relative abundance, because CLR is singular for a
  Gaussian model of all taxa. SPIEC-EASI: MB and sparse + low-rank (rank 3),
  StARS. EnDED: Spearman co-occurrence network (FDR 5%) with
  taxon–environment edges as input, Sign Pattern + Interaction Information +
  Data Processing Inequality (Overlap needs time series).
- **EnDED with two rules**: its default (all three methods agree) and a lenient
  one (two of three), because the default flags few edges.
- **FlashWeave and environment attribution**: an edge found without the
  meta-variables and lost with them counts as environmental. This is the same
  marginal-versus-conditional reading as MicroTriad, so FlashWeave is not
  penalised for lacking an environmental class.
- **Not tuned to the truth.** No competitor parameter was adjusted after seeing
  scores. MicroTriad runs with its defaults too.
- **Two bugs found in EnDED 1 (15-06-2019)**, worked around without changing its
  code: `log.cpp` lacks `#include <getopt.h>` (does not compile with GCC 14),
  and `--output_ID_ENV_edge_dont_print` silently turns every combined call into
  "not environmental". Environmental nodes must contain `ENV` in their name, and
  input files need LF line ends.

### Results on simulated data (n = 200, 40 taxa, 3 replicates)

Data from MicroTriad's own simulator, which favours MicroTriad; D63 repeats the
comparison on an independent generator, where the ranking is a trade-off.

Precision of direct edges (sensitivity in brackets):

| Method | Base | Unimodal | Error sd 0.5 | Unmeasured driver | Median time |
|---|---|---|---|---|---|
| MicroTriad | **0.91** (0.80) | **0.84** (0.77) | **0.93** (0.77) | **0.85** (0.67) | 2.8 s |
| MicroTriad, no latent | 0.91 (0.80) | 0.46 (0.61) | 0.43 (0.63) | 0.33 (0.54) | 1.8 s |
| SPIEC-EASI sparse + low-rank | 0.88 (0.70) | 0.64 (0.60) | 0.88 (0.70) | 0.79 (0.63) | 17 s |
| FlashWeave | 0.69 (0.63) | 0.11 (0.28) | 0.33 (0.58) | 0.28 (0.43) | 0.4 s |
| EnDED, 2 of 3 | 0.35 (0.63) | 0.33 (0.68) | 0.22 (0.66) | 0.12 (0.52) | 1 s |
| EnDED, 3 of 3 | 0.24 (0.67) | 0.27 (0.69) | 0.16 (0.70) | 0.10 (0.54) | 1 s |
| SPIEC-EASI MB | 0.18 (0.24) | 0.37 (0.49) | 0.18 (0.24) | 0.10 (0.20) | 6 s |
| Spearman, FDR 5% | 0.15 (0.70) | 0.22 (0.70) | 0.15 (0.70) | 0.09 (0.58) | < 1 s |
| CAR-LASSO | 0.10 (0.77) | 0.10 (0.72) | 0.10 (0.77) | 0.09 (0.70) | 41 s |

- MicroTriad has the best precision and sensitivity in all four scenarios.
- **The closest competitor is SPIEC-EASI sparse + low-rank**, which ignores the
  measured environment and lets a low-rank term absorb it. That supports D18:
  removing latent structure is what makes the difference. What MicroTriad adds
  is the attribution. It says which edges were environmental (30–63 per data
  set, 97–99% truly environment- or driver-driven); SPIEC-EASI only removes
  them.
- FlashWeave conditions on the measured variables only, so it behaves like
  MicroTriad without latent factors: good when the environment is measured
  well and acts linearly, poor otherwise.
- EnDED flags environmental edges with high purity (95–100%), but too few of
  them, so its output network keeps most environmental pairs.
- CAR-LASSO's horseshoe rule keeps ~230 of 780 pairs at n = 200, so precision
  is ~0.10. With 40 taxa and 200 samples the unpenalised reference estimate is
  noisy, and the 50% shrinkage rule keeps too much. A stricter rule would help,
  but would be tuning to the truth.
- Timing: MicroTriad uses 8 processes (block subsampling, 50 subsamples, three
  networks); the others run on one.

### Results on Tara Oceans (133 samples, 232 genera; no known truth)

| Method | Direct edges | Of those, MicroTriad called: conditional / latent-mediated / not selected |
|---|---|---|
| MicroTriad | 222 | — |
| MicroTriad, no latent | 585 | 20% / 52% / 0% |
| FlashWeave | 543 | 14% / 37% / 35% |
| SPIEC-EASI MB | 967 | 9% / 30% / 51% |
| SPIEC-EASI sparse + low-rank | 1,083 | 8% / 28% / 55% |
| EnDED, 2 of 3 | 5,979 | 2% / 5% / 92% |
| EnDED, 3 of 3 | 13,680 | 1% / 3% / 94% |
| Spearman, FDR 5% | 15,352 (57% of all pairs) | 1% / 3% / 95% |
| CAR-LASSO | failed | more taxa than samples (`inv_sympd`: matrix singular) |

- FlashWeave agrees more with MicroTriad without latent factors (Jaccard 0.34)
  than with the default (0.11). That is expected, since both condition on the
  same measured variables. 37% of FlashWeave's edges are ones that MicroTriad
  attributes to the 8 latent factors (layer, salinity, size fraction, season).
- SPIEC-EASI sparse + low-rank, the best competitor on simulations, removes
  little here: its rank is fixed at 3, while MicroTriad found 8 factors in
  Tara. Its network stays close to SPIEC-EASI MB (Jaccard 0.34), and it took
  33 minutes against 1.5 for MB. Choosing the rank from the data, as
  MicroTriad does, matters on real data.
- The co-occurrence route (Spearman then EnDED) keeps thousands of edges. With
  133 samples, most genus pairs correlate through the ocean's gradients, and
  EnDED only examines triplets with a *measured* variable.

## D21. Module names instead of numbers

The specification numbers its modules M1 to M18. Code, documents and figures
use names; this table is the only link to the specification's numbers.

| Specification | Name in MicroTriad |
|---|---|
| M1 | input validation |
| M2 | quality control |
| M3 | compositional transform |
| M4 | alpha diversity |
| M5 | beta diversity |
| M6 | differential abundance |
| M7 | environmental gradients |
| M8 | stability network |
| M9 | edge origin |
| M10 | function layer |
| M11 | modules |
| M12 | diversity–network link |
| M13 | gradient networks |
| M14 | network fragility |
| M15 | sample size planner |
| M16 | block-validated prediction |
| M17 | evidence card |
| M18 | report |

## Suggestions implemented (23-12-2026)

Each item was tested on the simulator, where the truth is known, before
becoming part of the method. Numbers are means over seeds unless stated.

### D22. Categorical conditioning

Categorical environment or technical variables (site, soil type, size
fraction) enter as indicator columns against a reference level (the most
frequent, or `reference` in the dictionary), named `variable=level`. They are
never splined nor corrected for measurement error. Simulator (n = 200, site
effect 2): precision of conditional edges 0.44 → 0.96 and 0.42 → 0.94 (two
seeds), edges between site-driven taxa 20 → 0 and 16 → 0. Latent factors alone
did not fix it (0.49 and 0.43). Dates cannot be conditioned on (C003 with a hint).

### D23. Latent factor count: a scale that does not shrink with n

Parallel analysis with a 1.5 margin counted spurious factors as n grew: the
permutation null shrinks towards 1 while the eigenvalues a sparse network
creates do not (1 factor at n = 400, 2 at n = 800, no driver). A factor must now
also have a bias-corrected population eigenvalue ≥ 4 (inverting the spiked
model, Baik and Silverstein 2006). Three seeds, n = 50 to 800: 0 factors
without a driver, 1 with one, at every n. With 1000 taxa the first factor found
tracks the share of zeros per sample (r = 0.93): a real technical artifact of
the CLR with a pseudocount, which it is right to remove.

### D24. Empirical FDR of conditional edges

Null data: fitted part + residuals of each taxon permuted independently
(within blocks), each taxon's stream seeded by its name so the result does not
depend on column order. The null is solved down the λ path to the final
network's λ, on the same subsamples. FDR(t) = mean null count ≥ t / observed
count ≥ t; q-values by running minimum (column `fdr`, notice W203). It
measures sampling noise only, never unmeasured confounding. True vs estimated
FDR at 0.8: n = 50, 0.23 vs 0.36; n = 100, 0.17 vs 0.29; n = 200, 0.13 vs 0.14
(conservative at small n). Cost +70% with 5 null sets; the null sets now run
one task per (set, subsample), so every core is used.

With a hidden driver (k = 1 found), the estimate stays conservative and tracks
the truth: p = 40, n = 150: 0.21–0.31 vs 0.11–0.13; p = 120: 0.57–0.64 vs
0.42. On Tara Oceans (232 genera, 133 samples, k = 8) it is **0.96**, with no
conditional q-value below 0.5. Diagnostic: a null of permuted residuals alone
(no fitted part, no factor removal) gave even more stable pairs (266–308) than
the observed final network (240), so leftover factors do not explain it. With
p > n and subsamples sharing 80% of the samples, a chance correlation in the
full data repeats in most subsamples and looks stable. Conclusion: the 222
Tara conditional edges cannot be told apart from noise; the mediated edges
(large frequency differences between networks) keep strong evidence. The
classes themselves are unchanged from the first version (901 of 901).

### D25. Attribution and factor interpretation

Mediated edges are refitted conditioning on each variable alone (all its spline
or indicator columns together) and removing each latent factor direction alone;
`explained_by` names the term with the largest drop if it accounts for half of
it, else `joint`. pH only: 29/29 mediated edges named ph. pH + site: 0.94 of
site pairs named site, 0.89 of pH pairs named ph. Hidden driver: 39/44
latent-mediated edges named `latent_factor_1`, whose R² with the driver was
0.96 (null 0.017). `latent_factors.tsv` gives R² of each factor on every
unused metadata column, with a permutation null.

### D26. Sensitivity analysis and evidence card

Thresholds ±0.1, pseudocount 0.1 and 1, latent factors k ± 1, error sd × 0.5 and
× 1.5; `class_stability` is the share of scenarios keeping an edge's class.
Evidence: strong (margin ≥ 0.1, stability ≥ 0.8, q ≤ 0.05), moderate (margin
≥ 0, stability ≥ 0.6, q ≤ 0.2), else weak, with a one-line reason. Base scenario:
90% of strong edges true, 0% of weak; stability of true edges 0.95 against
0.71 for false ones.

### D27. Sign and weight of conditional edges

The specification's `sign` and `weight` columns: partial correlations from the
precision matrix refitted by maximum likelihood on the selected support, with
no penalty (covariance selection, Hastie, Tibshirani and Friedman, algorithm
17.1), on the data adjusted as the final network. Lasso coefficients would be
shrunk. Every true edge found gets its true sign (tested). The refit costs
O(p × degree) per sweep: 0.5 s with 1000 taxa.

### D28. Sample size planner

Plasmode: CLR of the pilot, environmental effects by least squares, k leading
components as a low-rank part, and on the rest a graphical lasso that picks a
support with as many edges as the pilot's conditional network. The precision
matrix is then **refitted on that support without penalty**: simulating from
the shrunken lasso matrix made the planner predict a sensitivity of 0.03–0.13
where the real one was 0.50–0.90. After the refit (seed 0; predicted vs actual
precision / sensitivity): n = 50, 0.75/0.38 vs 0.94/0.50; n = 100, 0.85/0.72 vs
0.82/0.77; n = 200, 0.95/0.78 vs 0.93/0.90; n = 400, 1.00/0.90 vs 1.00/0.97.
Command `microtriad design config.yaml --n 50,100,200,400` (options `--reps`,
`--depth`, `--gradient`) writes `plan.tsv`, `plan_summary.tsv`, `plan.svg`.
File names are in English (D1), not `planejamento.tsv`. Several domains are
not simulated yet (C005).

> **Update (D40).** The planner now simulates several domains.

### D29. Report, figures and GraphML

`report.html` is one self-contained file (no network access, no new
dependency), in the order of specification section 10.6: notices come before
any chart. Figures are hand-written SVG in `figures/`: network with edge class
by color **and** line style, marginal × conditional frequencies with class by
color **and** marker shape, D(λ) curves, edges by class. Colors follow a
colorblind-checked order and follow the reader's light or dark setting. PNG at
300 dpi would need a rasterizing dependency and is left out. `network.graphml`
opens in Cytoscape and Gephi.

> **Update (D39).** PNG figures are written too (matplotlib, 200 dpi by default).

### D30. Performance with many taxa

StARS keeps the smallest λ whose monotonized instability stays ≤ β, so the λ
below the first one with D(λ) > β can never be chosen and are the costly end of
the path (2–3.5× the time of the rest). The path is now solved in pieces across
all subsamples and stops there; warm starts resume each piece where the last
one ended, so the frequencies are **bit-identical** to the full path (tested).
`stability_curve.tsv` is empty below that point. Counts are kept as 16-bit
integers. 1000 taxa, n = 200, 20 cores: 295 s for three networks with 50
subsamples; the full default (100 subsamples, 5 null sets, attribution) took
1772 s while sharing the machine with other benchmarks.

### D31. Joint sparse + low-rank latent adjustment (option)

`latent_method: joint` fits the latent variable graphical model (Chandrasekaran,
Parrilo and Willsky 2012) by ADMM (Ma, Xue and Zou 2013) once on the residual
correlation, and removes the hidden variation within each subsample with
Bartlett scores on its loadings. Choosing the rank by BIC failed (5–7 factors
for 1 true driver), so the rank comes from parallel analysis (D23) and the
joint model only gives the directions. Twelve hidden-driver scenarios: PCA
precision 0.81, sensitivity 0.64, 27 leaked edges; joint 0.78, 0.64, 30. No
gain in this simulator, so PCA stays the default; joint is limited to 600 taxa
(W206 otherwise).

### D32. Networks along a gradient (exploratory)

Kernel-weighted local networks (Zhou, Lafferty and Wasserman 2010; Kolar et al.
2010) at quantiles of one continuous variable, on the subsamples of the main
run. The bandwidth is chosen per point for the same effective sample size, and
λ is scaled by √(n / n_eff). Fixed thresholds (≥ high at one point, ≤ low at
another) flagged 14–36 noise edges per data set; an edge now switches when its
frequency range exceeds the 99% quantile of the same analysis with the gradient
shuffled, stratified by mean frequency. Simulator (associations present only
where pH > 0): 1–3 of 6 flagged at n = 200–500 and 3 of 4 strong ones at n =
300, with no noise edge. Edges whose detectability changes along the gradient
are flagged too. Output `gradient_edges.tsv`, `gradient_frequencies.tsv`.

### D33. Several domains in one network

`inputs.abundance` takes one table per domain (`{16S: a.tsv, ITS: b.tsv}`).
Taxa become `domain:taxon`; samples missing from a table are listed (W109); the
depth filter applies to every library; alpha diversity is per domain; the CLR
is per domain (Tipton et al. 2018), because libraries sequenced separately are
separate compositions. Simulator, no latent factors: sensitivity 0.47 and 0.49
with one CLR over the joined table, 0.84 and 0.89 per domain. With latent
factors on, the joined CLR produced an artificial factor that the adjustment
then removed.

### D34. Distribution

`packaging/bioconda/meta.yaml` is a recipe draft (version and sha256 to fill
at the first PyPI release; a test keeps its dependencies equal to
pyproject's). `microtriad.q2` is a QIIME 2 plugin: `qiime microtriad network`
turns a feature table and metadata into a MicroTriad project inside the
visualization and shows the report. The adapter is tested here; the
registration needs a QIIME 2 environment (Linux or macOS conda); it was
tested in Docker on 23-12-2026 (D37, D38).

## Professional release work (23-12-2026)

### D35. Complementary-pairs subsampling (option)

`network.subsampling: complementary` draws pairs of disjoint halves
(Shah & Samworth 2013) instead of StARS subsamples of min(0.8n, 10√n). Blocks
are split the same way. Tested on simulated data (n = 150, 3 repetitions, 50
subsamples, `benchmarks/subsampling_simulated.py`):

| Taxa | Hidden driver | Scheme | Conditional edges | True FDR | Sensitivity | Estimated FDR |
|---|---|---|---|---|---|---|
| 40 | no | stars | 36 | 0.11 | 0.81 | 0.24 |
| 40 | no | complementary | 18 | 0.00 | 0.45 | 0.00 |
| 40 | yes | stars | 32 | 0.14 | 0.69 | 0.22 |
| 40 | yes | complementary | 14 | 0.00 | 0.35 | 0.00 |
| 120 | no | stars | 149 | 0.32 | 0.85 | 0.59 |
| 120 | no | complementary | 56 | 0.01 | 0.47 | 0.02 |
| 120 | yes | stars | 141 | 0.37 | 0.74 | 0.56 |
| 120 | yes | complementary | 42 | 0.02 | 0.34 | 0.02 |

Half-size subsamples remove almost every false edge but find about half as
many true ones. Neither scheme wins on both counts, so StARS stays the default
(the specification's choice) and complementary pairs are the conservative
mode for short lists to validate. The empirical FDR tracks the truth under
both schemes (conservative under StARS).

### D36. BIOM, .qza and taxonomy input

Count tables can be `.biom` (HDF5 2.1 or JSON 1.0) or a QIIME 2
`FeatureTable[Frequency]` `.qza`; relative-frequency artifacts are refused.
The reader is about 60 lines over the BIOM 2.1 layout (CSR matrix under
`observation/`) instead of `biom-format`, which pulls in a large stack; HDF5
needs `h5py` (extra `biom`). `inputs.taxonomy` (TSV or `FeatureData[Taxonomy]`
`.qza`) is now read: nodes get `label` and `taxonomy`, edges `label_a` and
`label_b`, figures the label. IDs stay the keys, so results remain joinable
with the input. Unreadable files raise E007, so E001 keeps its meaning
(duplicate IDs). Codes are listed in `docs/codes.md`.

### D37. QIIME 2 plugin, tested

The plugin had never run. In QIIME 2 2026.1 it failed at registration:
`from __future__ import annotations` turns the annotations into strings and
QIIME 2 reads them. Fixed, and the plugin now takes one or several tables
(`--i-tables`, names in `--p-domains`), an optional taxonomy and the
subsampling scheme. QIIME 2 2026.1 runs Python 3.10, so `requires-python` went
from 3.11 to 3.10 (only `StrEnum` needed a change; CI tests 3.10 and 3.13).

### D38. Docker images

`packaging/docker/Dockerfile` builds a standalone image (Python 3.13 slim,
dependencies pinned by `requirements.lock`, non-root user, `microtriad` as the
entry point). `Dockerfile.qiime2` adds the plugin to the official QIIME 2
amplicon image without changing its dependencies (`--no-deps`; the image
already has all of them).

### D39. Figures in PNG and SVG

Figure specifications are rendered by two backends: SVG (CSS light/dark, in
the report) and PNG (matplotlib Agg, `report.png_dpi`). `report.figure_formats`
picks svg, png or both (default both). Both backends use the same colours,
line styles and markers, so the two formats read the same in print.

### D40. Several domains everywhere

Any number of domain tables (two or more) works in `run`, in the sample size
planner (each domain simulated with its own multinomial depth, taken from the
same pilot sample) and in the QIIME 2 plugin.

### D41. Comments and docstrings

At the user's request, code comments and docstrings were removed; modules with
a method keep a short methodology note at the top (what it does and the
reference).

### D42. Real-data checks of the release (Atacama soils, Tara Oceans)

**Atacama soils** (QIIME 2 tutorial data, 10% of the reads; Neilson et al.
2017). DADA2 and a Greengenes 13_8 classifier ran in QIIME 2 2026.1; the
table went to MicroTriad twice, through the plugin and through the command
line reading the `.qza` directly. Both gave the same result (52 samples with
≥ 1,000 reads, 39 ASVs, 14 edges), which checks the BIOM reader against
QIIME 2's own view. The run also found four defects, now fixed:

- the plugin's annotations (string annotations, then a union type for the
  taxonomy, then a `list[...]` view for a list input; QIIME 2 wants the element
  view type);
- species labels without the genus ("denitrificans");
- a categorical column with one value per sample (`barcode-sequence`) explained
  the latent factor with R² = 1; such columns are now skipped;
- W104 flagged every correlated pair of environmental variables, eleven of
  them, most not used; it now flags only pairs that involve a conditioning
  variable.

QIIME 2 metadata files (`#q2:types` line) are read directly.

**Tara Oceans with complementary pairs** (D35). The FDR of the conditional
edges dropped from 0.96 to 0.25: 20 conditional edges instead of 222, all of
them among the 222, all positive, q ≤ 0.19. Reading them showed an artefact
the software can detect: 4 link a taxon to its own ancestor lineage (for
example "SAR11 clade" and "SAR11 clade; Surface 1"), reads of one clade
classified to different depths, which co-occur by construction. Notice W207
now reports them. Five more involve reagent-contaminant or freshwater genera
(*Pseudomonas*, *Acinetobacter*, *Microcystis*, *Massilia*,
*Polynucleobacter*). About 12 plausible marine pairs remain (e.g.
*Marinoscillum*–NS2b, *Alteromonas*–*Methylophaga*,
*Idiomarina*–*Pseudidiomarina*).

The same run exposed a crash in the gradient networks: with half-size
subsamples a gradient point can lie far from every sample, the kernel weights
underflow to zero and the bandwidth search fails. Weights are now computed
relative to the nearest sample; selection standardizes the data, so results
do not change where no underflow happened.

## Extensions (23-12-2026)

### D43. Defects found by a full code review, fixed

A review of every module (method notes in the project vault) found defects that
change results or mislead the user. Each fix has a test.

- **Joint latent model, null data.** The removal map of the joint model was
  returned on the standardized scale, so the FDR null data (D24) kept too much
  of the signal unpermuted and the FDR was overestimated. The map is now on
  the original scale; selection is unchanged (it standardizes).
- **Gradient networks** now reuse the conditioning of the main network (spline
  basis, categorical columns and the joint model's map) instead of a linear
  design. They cannot apply the measurement-error correction (no per-sample
  residuals); notice W210 says so.
- **Joint model rank.** When the joint model keeps fewer factors than
  requested, a W202 notice says how many.
- **W103** also checks conditioning variables whose role is not `environment`,
  and is no longer raised twice.
- **Planner.** Simulated studies grow by whole pilot blocks and carry the
  measurement error of the pilot (`error_sd`); before, blocks were ignored and
  every simulated environment was exact.
- **`validate` checks the run.** The depth filter against `min_samples`, the
  taxonomy file, the conditioning, block and gradient variables and the number
  of model terms against the subsample size are now checked before a run
  starts (`microtriad validate`). W113 flags a block variable whose dictionary
  role is not `block`.
- **Messages.** A missing config raises C004 and a missing input E007 with the
  path; E003 no longer suggests proportions mode (not implemented).
- **Report.** The methods text describes the joint model when it was used,
  omits alpha diversity when it was not computed and no longer writes "fewer
  than 0 reads"; edge tables use taxonomy labels; each edge class keeps one
  colour and line style whatever classes are present; the design chart draws
  every depth and gradient scenario and leaves gaps instead of zeros.
- **Portable results.** `manifest.json` and `config_used.yaml` store paths
  relative to the config file and the result folder, so a shared result folder
  no longer contains local folder names.
- `n_jobs` must be −1 or positive (C004); `tomli` covers the packaging test on
  Python 3.10; the comparator benchmark times each EnDED variant on its own.

### D44. Run profiles

`profile: quick | standard | publication` (or `microtriad run --profile`) sets
the number of subsamples (30 / 100 / 200), FDR null sets (0 / 5 / 20),
attribution (off / on / on), sensitivity (off / off / on) and the module
search (Leiden runs 10 / 50 / 100, rewired networks 20 / 100 / 500). A key
written in `config.yaml` always wins over the profile; the template leaves
these keys commented out for that reason. `quick` is for exploring a data set,
`publication` for the final run.

### D45. Checkpoints and resume

Each expensive stage is saved to `<output>/.microtriad_checkpoints/`: network,
modules, fragility, knockoffs, differential network, niche curves, prediction
(one file per target), beta diversity (one file per distance) and the function
layer. Differential abundance and the diversity link are fast and always rerun.
The key is made of the MicroTriad version, every setting except output,
resources and report, and the SHA-256 of every input file (abundance,
metadata, dictionary, taxonomy, tree and functions; the tree was added on
24-12-2026). `microtriad run --resume` reuses a saved stage only when the key
matches; any change to data or settings recomputes it. Files are joblib
pickles written by MicroTriad itself; they are local caches, never inputs to
share.

### D46. Taxa split across ranks: option to leave out ancestors

W207 (D42) reports conditional edges between a taxon and its own ancestor
lineage. `preprocessing.nested_lineages: drop_ancestors` leaves out of the
network every taxon whose lineage is a strict prefix (two ranks or more) of
another taxon's lineage, for example "SAR11 clade" when "SAR11 clade; Surface
1" exists. The reads stay in alpha diversity; `qc_taxa.tsv` names the
descendant that caused the removal and W211 counts them. The default keeps
them (`keep`), because the ancestor feature can be a real organism without a
deeper classification.

### D47. Time series: conditioning on the past (AR(1))

Repeated samples of the same subject are autocorrelated: two taxa that each
persist in time co-occur within a subject without any link. With
`network.time` (a date or a number) and `network.subject`, each taxon's CLR
value is replaced by its innovation, the residual of an AR(1) fit on its own
previous value in the same subject (one slope per taxon, pooled over
subjects; Box and Jenkins prewhitening, as in cross-correlation analysis of
time series). The first sample of each subject serves only as a lag (W212).
The environment of the current sample is then conditioned on as usual, and
blocks (`subsample_by: subject`) keep a subject's samples together.

On simulated data with no true edge (12 subjects × 20 time points, 10
independent taxa, persistence 0.97, five data sets), the plain network found
1–2 false conditional edges per data set and the conditioned one none.
Subsampling by subject alone also removed them in this setting.

### D48. Reagent contaminants (decontam method)

`contaminants:` reproduces the frequency and prevalence methods of decontam
(Davis et al. 2018, *Microbiome* 6:226), checked against decontam 1.34.0 in R
on 5 data sets × 15 settings: the largest score difference was 7 × 10⁻¹⁴ and
no call differed. Negative controls are marked by a metadata column
(`control_column`; yes/true/control/blank/ntc), DNA concentration by
`concentration_column`, batches by `batch_column`. The check runs before the
depth filter (controls are usually shallow). Controls never enter the
analysis; flagged taxa are either flagged (`contaminant` column in the edge
tables) or removed before the network (`action: remove`).

Deviations from decontam: a missing concentration only drops that sample from
the frequency score; without controls and concentration the check returns no
flags with notice W112 instead of an error; fewer than 5 controls also give
W112.

Simulation (60 samples, 8 controls, 200 taxa + 20 contaminants, 20
repetitions, `benchmarks/contaminants_simulated.py`): the combined method at
threshold 0.1 found 0.97 of the contaminants with precision 1.00; in low-
biomass samples the prevalence method fails (contaminants are everywhere), as
in the decontam paper. With no contaminant the false-positive rates were 0.0%
(frequency), 1.9% (prevalence) and 0.2% (combined).

**Real data show the frequency method's weak point.** In the Atacama soils,
DNA concentration follows the environment (Spearman ρ of log concentration
with plant cover 0.82, elevation 0.78, humidity 0.76): richer soils give more
DNA. The frequency method then flags typical desert-soil taxa (29 ASVs at 0.1,
1.2% of the reads; *Rubrobacter*, *Kaistobacter*, *Gemmatimonas*…), not
reagent contaminants. W114 now warns when |ρ| between log concentration and a
conditioning variable exceeds 0.5, and recommends negative controls.

### D49. Modules, hubs, fragility and the diversity link

**Modules** (`modules:`) use Leiden (Traag, Waltman and van Eck 2019) from 50
starts and a consensus partition (Lancichinetti and Fortunato 2012). The
default edge set is `non_mediated` (conditional and indeterminate edges): the
conditional network alone is often too sparse to hold modules. The modularity
is tested against networks rewired with the same degrees (Maslov and Sneppen
2002), each taking the best of the same number of Leiden runs; on 300 random
graphs the test rejected 3.3% of the time at α = 0.05. Zachary's karate club
gives Q = 0.4198 (the known maximum). Node roles follow Guimerà and Amaral
(2005) with the thresholds of Olesen et al. (2007); hubs and connectors are
reported as keystone *candidates* only (Berry and Widder 2014).

In Tara Oceans the 222 conditional edges form 23 "modules" with Q = 0.80, but
rewired networks of the same degrees reach the same (z = 1.35, p = 0.14):
not evidence of modules (W303). With non-mediated edges (406), 13 modules
are real (Q = 0.59, z = 3.4, p = 0.01).

**Fragility** removes taxa at random (100 repeats) or by degree or betweenness
(once, or recomputed after each removal) and records the largest connected
part and the global efficiency; robustness R follows Schneider et al. (2011).
It describes the estimated graph, not what losing a microbe would do. In Tara,
random removal gives R = 0.19 on conditional edges against 0.47 on all edges.

**Diversity link.** Each module gets a score (first principal component of
its taxa, Langfelder and Horvath 2007) that is correlated with Hill numbers
computed *without the module's own taxa*; otherwise a blooming module lowers
evenness by construction (a planted module gave ρ < −0.8 with its own taxa and
|ρ| < 0.3 without them). Module scores are also tested against each
environmental variable, partial Spearman with the others as covariates
(type I error 0.057 at α = 0.05).

**A limit of the latent factors, found here.** A topology benchmark
(`benchmarks/topology_simulated.py`; random, modular and scale-free networks,
no hidden factor) showed that dense positive modules and scale-free hubs are
counted as about one latent factor (top eigenvalue of the correlation ≈ 5),
which turns 13–25 true edges into latent-mediated edges. Random sparse and
mixed-sign modular networks gave 0–0.4 spurious factors. W213 now warns when
the taxa that load most on a factor are mostly the members of one module, and
suggests checking that module with `latent_factors: 0`.

### D50. Function layer without circularity

Stratified functional profiles (HUMAnN 3, or any long table function–taxon–
sample–value) are read from `inputs.functions`. A taxon that carries a gene
always "correlates" with that gene's total. MicroTriad separates two things:

- **carrier**: the taxon contributes more than 1% of the function in at least
  10% of the samples where the function is present;
- **associated**: the function of the *rest of the community* (total minus the
  taxon's own contribution, CLR over functions) follows the taxon, after
  conditioning on the environment. The test must pass with and without the
  unclassified stratum (intersection–union test; Berger 1982), because reads of
  the taxon that HUMAnN could not assign leak into "unclassified".

With blocks the test permutes within blocks (ter Braak 1992). Functional
redundancy is the effective number of contributing taxa per sample (Hill q1
and q2), averaged over samples.

Simulation (`benchmarks/function_simulated.py`, 20 repetitions, 40 taxa, 80
functions, 5% of each taxon's reads leaking to unclassified): at n = 100 the
naive test (taxon against function total) had a false discovery rate of 0.89
and called 85% of pure carriers associated; MicroTriad had 0.04 and called
none, with power 0.995. With carriers hidden entirely in the unclassified
stratum the requirement of both analyses kept the FDR at 0.04 (0.51–0.66 with
the unclassified stratum alone). A predicted function table (PICRUSt2) is
accepted with W106: its links restate the reference genomes.

### D51. Interactive network in the report

The report embeds an offline viewer of the network (plain JavaScript, data as
JSON, no external file): pan, zoom, filters by class, evidence and frequency,
search, and evidence cards for edges and taxa. The layout is the one of the
static figure (same seed) up to 300 taxa and a grid-accelerated
Fruchterman–Reingold above. All text from the data enters the page as text,
never as HTML. On Tara (232 taxa, 901 edges) the viewer adds 267 KB to the
report.

### D52. Differential abundance by consensus

`differential:` compares a group (or tests continuous variables) with three
compositional methods implemented in Python and checked against their R
packages on the same data: LinDA (Zhou et al. 2022; MicrobiomeStat 1.4,
differences ≤ 10⁻¹⁰), ANCOM-BC (Lin and Peddada 2020; ANCOMBC 2.16,
differences ≤ 10⁻⁹) and an ALDEx2-style Monte Carlo CLR test (Fernandes et al.
2014; r ≥ 0.999 with ALDEx2 1.46). ANCOM-BC2, MaAsLin 3 and the R LinDA run
too when R is available (`r_methods`). A taxon is reported when at least two
methods agree (q < 0.05, same sign); p-values are never combined, following
the specification and the evidence that methods disagree widely (Nearing et
al. 2022, *Nat Commun* 13:342). Effects are log2 fold changes.

- **Blocks.** The native methods use cluster-robust standard errors (CR1, t
  with G − 1 degrees of freedom) with at least 3 blocks; with fewer, blocks are
  ignored. Mixed models stay in the R methods.
- **ANCOM-BC with the bias variance** (`conserve = TRUE`) inside the consensus:
  without it the FDR reached 0.086 (n = 40) and 0.163 (n = 20).
- Two defects of the reference packages were found and avoided: LinDA's
  "adaptive" zero handling never imputes (a case mismatch in the code), and
  ANCOMBC drops a one-column metadata frame to a vector.

Simulation (`benchmarks/differential_abundance_simulated.py`; 20 repetitions,
40 samples, 200 taxa): the consensus kept the FDR at or below 0.042 in every
scenario (balanced, 90% of changes in one direction, n = 20, weak effects,
continuous variable), with power 0.83 in the balanced case (LinDA 0.84,
ANCOM-BC 0.85, ALDEx2 0.55). ALDEx2 is conservative; ANCOM-BC is slightly
liberal at n = 20.

### D53. Beta diversity with permutations that respect the design

`beta:` computes the Aitchison distance (Euclidean on CLR, the compositional
choice; Aitchison et al. 2000; Gloor et al. 2017) and Bray-Curtis by default;
Jaccard and unweighted/weighted UniFrac (Lozupone and Knight 2005; with
`inputs.tree`) are available. Then PCoA, PERMANOVA (Anderson 2001) with the
dispersion test (PERMDISP2, Anderson 2006), dbRDA (Legendre and Anderson
1999), environmental vectors (envfit) and, when `space` or `time` are given,
variance partitioning (Borcard et al. 1992). Terms default to
`network.condition_on`; blocks come from `network.subsample_by`.

- **Permutations follow the design.** Residuals of the reduced model are
  permuted (Freedman and Lane 1983; vegan's `adonis2` scheme). With blocks, a
  term that varies inside blocks is permuted within blocks; a term constant
  inside each block is permuted by moving whole blocks (`permute::how`
  equivalents). The scheme of each term is written in the table
  (`permutation_scheme`).
- **Why.** Null simulation (`benchmarks/beta_null_simulated.py`, 500 data sets
  each): with free permutations the false-positive rate was 0.036 (Aitchison)
  and 0.048 (Bray-Curtis) when samples were independent, but 0.322 and 0.180
  when the tested variable was confounded inside blocks, and 0.996 and 0.864
  for a block-level variable. With the restricted schemes the rates were
  0.044/0.050 and 0.046/0.042.
- **Dispersion is always reported** next to PERMANOVA (W302 when it differs),
  because PERMANOVA mixes location and spread with unbalanced groups (Anderson
  and Walsh 2013). With blocks, PERMDISP recomputes the centroids in each
  permutation, like `vegan::permutest`; its rate under the null rose to
  0.11–0.12, so its p-value is read as a warning, not as a test.
- **Non-Euclidean distances.** Bray-Curtis gives negative PCoA eigenvalues; the
  share is reported (W301) and the Lingoes or Cailliez correction is optional
  (`pcoa_correction`), as in `ape::pcoa`. PERMANOVA does not need it.
- **Validation.** Distances match scikit-bio 0.7.4 (differences ≤ 8 × 10⁻¹⁶);
  PERMANOVA, PERMDISP, dbRDA, variance partitioning and envfit match vegan 2.7.8
  (≤ 10⁻⁸); PCoA matches `ape::pcoa` (ape 5.8.1). scikit-bio was used only to check, and it
  is not a dependency.
- **Profiles.** 199 permutations (quick), 999 (standard), 4999 (publication).

### D54. Poisson log-normal coordinates with a diagonal covariance

`preprocessing.transform: pln` replaces the CLR by the latent means of a
Poisson log-normal model (Aitchison and Ho 1989; Chiquet et al. 2018, 2021),
fitted by variational inference with log sequencing depth as offset. It
matches PLNmodels 1.3.2 (equal or higher ELBO) and is faster (150 × 250: 7.1 s
against 62.3 s with a full covariance).

The specification suggests the full model. We fit a **diagonal covariance**
for the network, because a full Σ already borrows information between taxa:
the network would then be estimated twice from the same dependence.
Simulation (`benchmarks/pln_simulated.py`; 150 samples, 100 taxa, 100 true
edges, 3 repetitions):

| Mean depth | Precision: full Σ | Precision: diagonal Σ | Precision: CLR | Sensitivity full / diagonal / CLR |
|---|---|---|---|---|
| 200 | 0.166 | 0.454 | 0.389 | 0.430 / 0.297 / 0.203 |
| 1,000 | 0.323 | 0.623 | 0.578 | 0.613 / 0.500 / 0.473 |
| 5,000 | 0.516 | 0.653 | 0.688 | — |
| 50,000 | 0.686 | 0.726 | 0.723 | — |

The full model found many more edges (260 against 66 at depth 200), most of
them false. The diagonal PLN gains most over the CLR at low depth, where the
pseudocount distorts the CLR; at high depth they are equivalent. With PLN, the
sensitivity analysis skips the pseudocount scenarios, which do not apply. W308
marks a fit that did not converge.

**Offset = full depth (fixed 24-12-2026).** The offset was the log of the
reads of the *network* taxa. In Atacama one sample with more than 1,000 reads
had none among the 39 retained ASVs, and the fit stopped with E002. The
offset is now the log of the sample's full sequencing depth (all taxa of its
domain, before the prevalence filter), as PLNmodels does when the offset is
computed on the full table: the depth describes the sample, and the retained
taxa are only part of its reads. Taxa removed earlier on purpose (contaminants with
`contaminants.action: remove`, ancestors with `nested_lineages: drop_ancestors`)
are not counted: their reads are judged not to belong to the sample's community. PLN coordinates feed the network only (and its
time-series residuals): knockoffs, the differential network, niche curves and
prediction use CLR coordinates in every run, so their results do not change with
`transform`. On Atacama (52 samples, 39 ASVs) PLN gives 15
edges against 14 with CLR; 12 are shared, 9 with the same class. The edge
mediated by pH is the same; neither of the two CLR conditional edges stays
conditional (one becomes latent-mediated, the other indeterminate), and the one
PLN conditional edge has FDR 0.73. With 52 samples the conditional edges are
unstable under either transform.

### D55. Niche curves tested within blocks

`niche:` fits, for every network taxon and every gradient (default: the
continuous conditioning variables), a penalized spline (P-spline; Eilers and
Marx 1996) on the CLR scale, with the smoothing chosen by REML (Wood 2011) or
GCV and optional linear covariates. Per taxon it reports the shape (flat,
increasing, decreasing, unimodal, bimodal, other; in the spirit of HOF models,
Huisman, Olff and Fresco 1993), the optimum and the breadth (ter Braak and
Looman 1986 tolerance: half-width where the curve stays within 0.5 log units of
the maximum), with block-bootstrap intervals.

- **Optimum only inside the data.** Following the specification, when the
  curve does not fall by at least 10% of its range towards both ends, the
  optimum is "outside the sampled range" and no value is given. `edge_share`
  gives the share of bootstrap replicates whose maximum lies on an edge.
- **F test reference degrees of freedom.** The naive F test with the estimated
  edf ignores the choice of the smoothing and was anticonservative (type I
  error 9–10% with REML, 14–15% with GCV). The reference uses
  max(2, ⌈edf⌉), in the spirit of Wood (2013): 5.2–6.1% with REML.
- **`test: auto`.** F test only without blocks and with REML; otherwise
  permutation of the residuals of the null model (Freedman and Lane 1983) within
  blocks, re-choosing the smoothing in each permutation, or of whole blocks
  when the variable is constant inside blocks. Benjamini-Hochberg per variable.
- **Simulation** (`benchmarks/niche_prediction_simulated.py`; 10 repetitions,
  100 samples, 160 taxa): detection 100%, correct shape in 92.4% of the
  detected responses, optimum bias +0.07 (gradient 0–10, RMSE 0.44) with 91%
  interval coverage; type I error 5.0% (F), 5.5% (within blocks), 4.5% (whole
  blocks).
- **Compositional effect.** 54.5% of the taxa simulated as flat came out
  significant: when many taxa respond, the geometric mean used by the CLR moves
  along the gradient, so their CLR curve is not flat (median amplitude 0.80 log
  units). The report says so; a reference of stable taxa (ALR) is a future
  option.
- **Atacama** (52 samples, 39 ASVs, 17 sites): with permutations that respect
  the sites, 2 of 39 ASVs respond to elevation at q < 0.05 (a third at
  q = 0.052; all with the optimum outside the sampled range) and none to pH
  (run of 23-12-2026; results archived on 24-12-2026, outside the repository). Ignoring the sites (F test, pseudo-
  replication) gave 22 and 5.

### D56. Prediction of the environment with block cross-validation

`prediction:` asks whether the community predicts a variable *beyond* the
covariates. Nested cross-validation (5 outer, 3 inner folds) never splits a
block (GroupKFold; StratifiedGroupKFold for categories; own implementation since D62); every learned step
(variance filter, scaling, hyperparameters) stays inside the fold. Models:
elastic net (Zou and Hastie 2005) and random forest (Breiman 2001), always
compared with a model of the covariates alone (or the mean/class proportions).
The community "adds information" when the lower bound of the gain (block
bootstrap, 95%, 1000 replicates) is above 0 in R² or balanced accuracy.

- **Why block validation.** When the samples of a block share an effect,
  random cross-validation gave R² 0.80 against −0.37 with block validation
  (10 repetitions); the random estimate is an artifact of shared blocks
  (Roberts et al. 2017).
- **Why the comparator.** When the community only mirrors a measured
  covariate w, the gain was 0.90 without w and −0.01 with w as covariate: the
  comparison removes the information already in the covariates.
- **AUC is averaged within folds**: pooled across folds it is biased (a
  constant model gave 0.28).
- No signal: R² −0.03 (never "adds"); strong signal: 0.94 (always).
- Importance is the loss when a taxon is permuted in the test folds; on CLR
  coordinates this breaks the zero sum and is read as a ranking only.
- Off by default (`targets: []`): it answers a specific question and the
  random forest is slow (40–150 s for 96 samples and 120 taxa).

### D57. A group nested in blocks is not a confounded group

The specification blocks the contrast of a group "fully confounded with a
block" (W105). The first implementation blocked any group that is constant
inside every block. That also caught designs where the group is only *nested*
in blocks, which are common and analysable: in a longitudinal study every
person has a single disease status, but each status spans many people.
Blocking it removed the main comparison of such studies.

Now:

- **W105 (blocked)** when some level of the group occurs in a single block:
  the group and that block cannot be separated.
- **W115 (not blocked)** when the group is constant inside blocks but each
  level spans at least two blocks. The contrast is between blocks, so its
  replication is the number of blocks, not of samples. The analyses already
  treat it that way: differential abundance uses cluster-robust errors with
  the block as cluster (D52), PERMANOVA permutes whole blocks for such terms
  (D53), niche curves and prediction keep blocks whole (D55, D56).

This follows the usual treatment of between-cluster effects in mixed and
cluster-robust models (Cameron and Miller 2015): estimable, with the clusters
as the unit of replication.

### D58. Controlled FDR: what the q-values promise, and knockoffs

The recommendation was to let users ask for a target FDR. Two routes were
implemented and measured (`benchmarks/knockoff_simulated.py`, 50 repetitions).

**Stability-selection q-values** (`network.target_fdr`) mark the edges with
q ≤ target (`within_target_fdr`). In Gaussian data they kept the realized FDR
within the target in every configuration (0.004–0.100; for example p = 30,
n = 100: 0.044 with power 0.53). **In CLR data of a dense band graph they did
not**: 0.304 at n = 400 and 0.189 at n = 1000 for a target of 0.1. The null
data sets permute residuals taxon by taxon, which breaks the dependence that
the closure of compositions creates. This agrees with the high FDR estimated
in Tara and Atacama. MicroTriad therefore writes the column with notice W214
and calls it a ranking.

**GGM knockoffs** (`knockoff:`; Li and Maathuis 2021, JRSS-B 83:534; knockoffs
of Barber and Candès 2015) give a finite-sample FDR bound. Fixed-X
equicorrelated knockoffs per taxon on the residuals after conditioning, the
signed entry point of the lasso path as statistic, and the global threshold of
the article's Algorithm 2. Choices:

- `offset` 0.01, as the article recommends (c_a = 102); with offset 1 nothing
  was ever selected.
- With few residual degrees of freedom, rows are augmented (Barber and Candès
  §2.1.2) or model-X knockoffs from a Ledoit–Wolf covariance are used, with
  approximate control (W208).
- Several draws are combined by e-values and e-BH (Ren and Barber 2024; Wang
  and Ramdas 2022), an extension that keeps the bound of the article.

Results: in sparse networks (as many edges as taxa) with p ≤ 60 the filter
selected **nothing in all 2,400 configurations**. That is the method, not a
defect: it reports edges only when about a·c_a·p/(2q) of them pass (153 for
p = 30, q = 0.1). In a denser band graph (p = 30, 84 edges, q = 0.2) it
controlled the FDR with good power: 0.050/0.70 at n = 400 and 0.064/0.999 at
n = 1000 (Gaussian), 0.058/0.75 and 0.088/1.00 on CLR data. It is therefore off
by default and documented as a tool for dense networks or many samples.

### D59. Differential networks by permutation of group labels

`differential_network:` asks which edges differ between two groups. Each group
is centered and regressed on the environment separately; without this, mean
differences between groups leaked into the permuted groups as a common factor
and removed all power. One λ (StARS on the pooled residuals) is used for both
groups and every permutation, and both groups are subsampled to the same size,
so a difference in frequency does not reflect different sparsity or n. The
statistic is the difference in selection frequency; its null permutes group
labels within blocks, or whole blocks when the group is constant inside them;
p-values follow Phipson and Smyth (2010) and q-values pool the permutation
null (Tusher et al. 2001) with Storey's π₀ (2002). Benjamini-Hochberg is
available but has no power with fewer than about 1000 permutations.

Simulation (`benchmarks/differential_network_simulated.py`; 20 repetitions,
20 taxa, 3 edges lost, 3 gained, 1 sign change, mean shift in half the taxa):
no discovery in 40 null repetitions; with 200 samples per group, realized FDR
0.13 (SE 0.035) for a target of 0.1, power 0.78, and the sign change found in
95%; with 100 per group, power 0.03. `sign_change` is descriptive (not
tested). W209 warns below 20 samples or 10 blocks per group.

### D60. Real metadata: stripped cells and batches with one sample

Two failures on the Atacama metadata (QIIME 2 tutorial) set two rules.

1. **Metadata cells are stripped of surrounding spaces**, and a cell that is
   then empty is missing. The batch column held both `E` and `E `, which the
   contaminant test read as two batches. QIIME 2 strips metadata cells the
   same way, so a file valid there gives the same groups here.
2. **A batch with fewer than 2 samples with reads is left out of the
   batch-wise contaminant test** with notice W116, instead of stopping the
   run. The frequency test fits one line per batch and cannot fit it to one
   point; the taxa of the remaining batches are still scored. Error E004 is
   kept for the case where no batch has two samples. In Atacama, batch J has
   one sample with reads; 30 of 2,934 taxa were flagged with or without it.

### D61. Coverage-standardized Hill numbers, checked against iNEXT

Specification section on alpha diversity: rarefaction and extrapolation by
coverage with bootstrap intervals (Chao et al. 2014), and "the values match
the iNEXT package on reference data". Until 24-12-2026 only observed Hill
numbers existed. `microtriad.diversity.coverage` now follows the formulas of
iNEXT 3.0.2 for abundance data, read from its R and C++ source:

- sample coverage Ĉ(m) (Chao and Jost 2012), linear between integer sizes;
- rarefied Hill numbers from the expected abundance frequencies (iNEXT `RTD`),
  computed as a sum over taxa of hypergeometric expectations (exact for q = 0
  and 2, a ±15 SD window of the hypergeometric for other q) instead of a loop
  over every size k = 1…m, which is infeasible with millions of reads;
- extrapolation as iNEXT 3: observed + (asymptotic − observed)(1 − (1 − β)^m*),
  β from the size n − 1; q = 2 in closed form;
- asymptotic estimators: Chao1, the Chao et al. (2013) entropy and the
  unbiased Simpson-type estimator for integer q; non-integer q is skipped
  (W313), because iNEXT's estimator for it sums over every size up to n;
- bootstrap from the estimated community (`EstiBootComm.Ind`), interval
  estimate ± z·SE, lower limit at 0;
- default level: the smallest coverage at twice each sample's size (iNEXT
  `estimateD`), so no sample is extrapolated beyond twice its size.

Three deliberate differences, all more exact than iNEXT:

1. **Inverse of the coverage.** iNEXT minimizes |Ĉ(m) − C| with `optimize`;
   on a flat stretch of the curve it stops short (one singleton, C = 0.99:
   it returns a size whose coverage is 0.987). The exact root of the same
   piecewise-linear curve is used; it always reaches C.
2. **Entropy tail.** iNEXT computes Σ_{r≥n}(1 − A)^r / r as −log A minus
   the first n − 1 terms, rounded to 12 decimals. The tail is integrated
   directly (agreement with the series to 10⁻¹²).
3. **Log binomials.** R's `lchoose` is used as R computes it (lbeta with the
   Stirling remainder), not as differences of lgamma, which cost iNEXT
   5 × 10⁻⁹ in the coverage at m = 1 for n = 60,000 (checked against exact
   rational arithmetic).

`tests/reference/inext/` holds six communities (many singletons, none, one,
no doubletons, n = 5,000 and n = 60,000), the R script and the iNEXT output.
Size-based estimates and coverage agree to 10⁻⁸, asymptotic estimates and
the bootstrap community to 10⁻¹⁰, coverage-based estimates to 10⁻⁵ (the
`optimize` tolerance). Output: `03_diversity/alpha_coverage.tsv`; bootstrap
replicates 0 / 50 / 200 by profile.

### D62. QIIME 2 plugin covers every analysis but the function layer

The plugin was written when MicroTriad had only the network (D37); the later
analyses were reachable only from the command line. `qiime microtriad network`
now takes a rooted phylogeny (`Phylogeny[Rooted]`, for UniFrac) and the
parameters of beta diversity, the coverage level, the target FDR, the knockoff
filter, the differential network, differential abundance, niche curves and
prediction; each maps to the configuration key of the same analysis, and a
column that is not in the metadata stops with C002 before the run. The
function layer stays out: QIIME 2 has no type for a stratified function table
(PICRUSt2 writes its own), and passing it as metadata would lose the strata.

Testing the new options found a defect: a distance that is zero between every
pair of samples (unweighted UniFrac or Jaccard when every sample has every
taxon) divided by zero in PERMANOVA. Such a metric is now skipped with W314.

The real run (Atacama soils through the plugin in Docker, 24-12-2026,
`Resultados/atacama_qiime2/`) found two more:

- **Empty samples.** With `min_depth: 0` (the plugin's default) samples with
  no reads passed the depth filter and stopped beta diversity (E002). A
  sample without reads carries no information; it is now always removed,
  with the reason "no reads" in the removed-samples table.
- **Prediction folds depended on scikit-learn.** `GroupKFold` and
  `StratifiedGroupKFold` assign blocks differently in scikit-learn 1.4 (the
  QIIME 2 image) and 1.10: the covariate-only model, which has no randomness,
  gave R² 0.02 and 0.29 on the same data. Folds are now assigned by
  MicroTriad: blocks in a seeded random order, larger first, each to the fold
  with fewest samples; for a categorical target, to the fold that keeps the
  class proportions most even (the criterion of `StratifiedGroupKFold`).

- **UniFrac against QIIME 2.** With a real tree (MAFFT + FastTree) on the 52
  Atacama samples, unweighted and weighted UniFrac agree with `qiime diversity
  beta-phylogenetic` to 6 × 10⁻⁷; the weighted distance is the normalized one
  (QIIME 2's `weighted_normalized_unifrac`, not its `weighted_unifrac`), which
  the documentation and the plugin help now say.
- **R methods without a seed.** Re-running the ACVD case study showed MaAsLin 3
  p-values moving by up to 0.003 between identical runs (no significance
  changed): the R script never set a seed. It now calls `set.seed` with the
  project seed.

**Reproducibility across environments.** Comparing the plugin (Python 3.10,
numpy 1.26, scikit-learn 1.4) with the command line (Python 3.13, numpy 2.5,
scikit-learn 1.10) on the same project: 41 of 52 tables identical, every point
estimate identical; the differences are in Monte Carlo quantities (bootstrap
intervals, selection frequencies, null-set q-values, knockoff statistics,
random forest). numpy's `Generator.multinomial` gives different draws in the
two versions, and numpy does not promise the same stream across versions. A
run is therefore exactly reproducible within one environment (`requirements.lock`
or a Docker image), and within Monte Carlo error across environments.

### D63. An independent benchmark, and the case studies rerun

The comparison of D20 simulated its data with MicroTriad's own simulator:
Gaussian CLR data from the model MicroTriad fits. A method tested on its own
model is favoured, so the comparison was repeated on data from an independent
generator, the NorTA scheme of SPIEC-EASI (Kurtz et al. 2015), the usual
benchmark of network-inference papers (`benchmarks/comparators/r/make_norta.R`,
`make_independent_datasets.py`).

- **Design.** 100 taxa with zero-inflated negative binomial marginals fitted
  by SpiecEasi to its American Gut table; a cluster graph with 100 edges.
  The environment enters as extra nodes of the same Gaussian graph (E1, E2
  measured; H hidden in one scenario), each linked to 12 taxa, and is removed
  from the counts. Conditioning on a node removes the dependence it induces,
  so the truth is exact: taxa sharing an environmental neighbour co-vary
  without an edge. Three scenarios (measured; E1 with error sd 0.5; H
  unmeasured), 10 replicates, 200 samples. The scenarios, sizes and settings
  were fixed before any program ran; every program kept its defaults.
- **Result** (`Resultados/comparison_independent/`). Sparse + low-rank
  SPIEC-EASI was the most precise (0.94–0.97 against MicroTriad's
  0.84–0.89); MicroTriad found more true edges (sensitivity 0.28–0.30 against
  0.20–0.23) and had the highest F1 of every program in every scenario
  (0.42–0.44; next SPIEC-EASI MB 0.37–0.41). MicroTriad, FlashWeave and
  sparse + low-rank SPIEC-EASI kept at most 2 environmental pairs per data set
  as direct; SPIEC-EASI MB 22–26, Spearman 71–92. MicroTriad's environmental
  calls were 82–85% correct. The claim of D20 that MicroTriad leads on both
  precision and sensitivity holds on its own simulator only; on independent
  data it is a trade-off, and the documents now say so.
- **Latent factors.** Parallel analysis chose 0 factors in all 30 data sets,
  including the 10 with a hidden driver: a node linked to 12 of 100 taxa
  explains too little variance to stand out from the null eigenvalues. The
  driver still pushed only 1.9 of its 66 pairs into the network. Not tuned:
  lowering the margin of the factor rule to catch it would be tuning to this
  truth, and the rule (margin and population eigenvalue ≥ 4, D23) was
  calibrated against false factors.
- **CAR-LASSO** took 37.5 minutes on one data set of 100 taxa (330 edges,
  precision 0.085) and was not run on all 30; its result on the first
  comparison was the same (precision about 0.10).
- **Second generator and mLDM:** done in D64 (gLV via miaSim; mLDM too slow
  for the full set).

The case studies of 23-12-2026 (Tara Oceans, Atacama, IBDMDB) were run again
on 28-12-2026 with the current code, the same configurations and seed, and
every table was compared with the archived run. Tara Oceans: all tables of the
five runs identical. Atacama and IBDMDB: identical except where D62 changed
the code: prediction (new folds), differential-abundance p-values (R seed,
≤ 0.009, no call changed) and the reason given for empty samples. The
prediction moved by more than its sampling error suggests: Atacama vegetation
balanced accuracy 0.70 → 0.89 (elastic net), and IBDMDB's random forest gain
0.07 [−0.002, 0.15] → 0.11 [0.04, 0.18], which turned W305 off. With 17 sites
or 78 people in 5 folds, the assignment of blocks to folds matters; the
intervals describe the error of the test set given the folds, not the
variation between fold assignments. Repeated cross-validation over several
fold assignments would report that variation; it was added in D66.

### D64. Precision against sparse + low-rank SPIEC-EASI, and a second independent generator

D63 left one question: can MicroTriad be made as precise as sparse + low-rank
SPIEC-EASI (SLR) on NorTA without giving up its sensitivity? It was answered
in two steps, with the rule that nothing tuned on NorTA would become a default
unless it also held on data from another generator.

**Diagnosis on NorTA (30 data sets).**

- *Not only the cut-off.* Taking from MicroTriad as many conditional edges as
  SLR reports on each data set (677 in all), 591 are true (0.87); SLR's 677
  hold 640 (0.95). The ranking is weaker, not only the threshold.
- *What the false edges are.* Of MicroTriad's 131 false direct edges, 84 join
  taxa in different clusters of the true graph with no environmental node in
  common (no dependence at all), 26 are environment- or driver-driven pairs
  and 21 join taxa of the same cluster two or more steps apart.
  They do not follow the share of zeros or the read depth (|r| of every taxon
  with either ≤ 0.06), and they involve abundant taxa.
- *Tried, none closer to SLR at the same sensitivity:* forcing 1–3 PCA
  factors (precision 0.82–0.91, sensitivity down to 0.11–0.24); the joint
  latent model of D31 with 1 or 3 factors (0.75–0.83); complementary pairs
  (0.93–0.99 but 5–7 edges per data set, sensitivity 0.05–0.07); ranking by
  |partial correlation| instead of frequency (579–592 of 677); graphical lasso
  on the same residuals (571 of 677); CLR pseudocount 1 instead of 0.5
  (precision 0.853 → 0.867 on 9 data sets). The AND rule was already in use.
- A higher frequency threshold buys precision only by losing edges: above 0.95
  the conditional edges are 97% true, but they are 14 per data set (SLR: 22
  at 0.95).

**A second independent generator: gLV.** `benchmarks/comparators/r/make_glv.R`
simulates generalized Lotka–Volterra communities with miaSim (Gao et al.
2023): a sparse random interaction matrix (`randomA`, connectance 0.05, 61
interacting pairs among 50 taxa), growth rates shifted by E1, E2 and a hidden
H (8 responders each, effects 0.25–0.4) plus idiosyncratic noise (sd 0.2);
each sample grows from its own random start to steady state (t = 200) and
reads are drawn by multinomial sampling (median depth 20,000). Direct edges
are the interacting pairs. The noise level was set once, on one trial data set
and before any program was scored, so that environmental and interaction
signals were both visible (R² on the environment 0.55 for responders, 0.03
for the others; median |r| 0.21 for interacting pairs, 0.11 overall).

| Program | NorTA precision | NorTA F1 | gLV precision | gLV F1 |
|---|---|---|---|---|
| MicroTriad | 0.84–0.89 | **0.42–0.44** | **0.55–0.67** | 0.25–0.30 |
| MicroTriad, no latent factors | 0.84–0.89 | **0.42–0.44** | 0.40–0.66 | **0.26–0.34** |
| SPIEC-EASI sparse + low-rank | **0.94–0.97** | 0.31–0.37 | 0.14–0.21 | 0.11–0.14 |
| SPIEC-EASI MB | 0.52–0.54 | 0.37–0.41 | 0.21–0.25 | 0.19–0.22 |
| FlashWeave | 0.76–0.83 | 0.25–0.26 | 0.24–0.29 | 0.27–0.31 |
| EnDED, Spearman | 0.06 | 0.10–0.11 | 0.09–0.13 | 0.15–0.19 |

- **Each SPIEC-EASI advantage belongs to its own generator.** NorTA is the
  Gaussian-copula model SPIEC-EASI was built and benchmarked on, as
  MicroTriad's simulator is the model MicroTriad fits; on the neutral gLV
  data SLR is the least precise of the graphical models and MicroTriad the
  most precise, about three times SLR. MicroTriad is the only program in the
  top group on all three generators.
- On gLV the latent factors were found where they should be: in the
  unmeasured scenario they raised precision from 0.40 to 0.55 and cut the
  driver pairs kept as direct from 11.5 to 4.7 per data set, at a cost of
  0.03 in sensitivity. FlashWeave matches MicroTriad's F1 there with higher
  sensitivity and half the precision.
- **mLDM** (Yang, Chen and Chen 2017, now runnable: `run_r_methods.R mldm`)
  did not finish one NorTA data set of 100 taxa in 30 minutes and took 17
  minutes on one gLV data set of 50 taxa, returning 2 edges, both false; it
  was not run on all 60.

**Decision.** No default changes. The NorTA gap is a property of the data
model, not a defect found in MicroTriad: every change that closed part of it
cost more sensitivity than it gained, and SLR's own lead disappears on the
second generator. Users who want a short, very precise list already have the
conservative mode (`subsampling: complementary`) and the frequency columns.

### D65. Figures: one panel per class for dense networks, three hues and grey

The four static figures were redrawn after a review against charting practice
(Tufte 1983; Munzner 2014) and a colour-vision check.

- **Edge classes in three hues plus grey.** Four categorical hues cannot all
  be told apart in a scatter plot under colour-vision deficiency: orange and
  amber, the third and fourth, collide. Conditional, environment-mediated and
  latent-mediated edges keep blue, orange and aqua (a set that clears a
  colour-vision-deficiency ΔE of 12 in light and dark mode for every pair),
  and `indeterminate`, which means "not decided", is neutral grey. Marker
  shape (scatter) and line pattern (single-panel network) remain as a second
  channel. The interactive network uses the same colours.
- **Small multiples above 120 edges.** On Tara Oceans (901 edges) a single
  drawing was unreadable. Above 120 edges, and with more than one class, the
  network is drawn once per class on the same layout, the other edges in
  light grey for context, so each class can be read in place.
- **Readable labels.** Lineage strings are shortened to the deepest named rank
  (repeats get a number), labels are placed only where they do not overlap and
  carry a halo against the lines.
- **Counts and decisions on the figures.** Every figure has a subtitle; class
  counts and shares are printed in the legend or next to the bars; the
  scatter names its thresholds; the stability curve gives the λ chosen for
  each network in its legend.

The figures change only in drawing; no table changed.

A first look at the Atacama network through the rebuilt QIIME 2 image showed
three defects, fixed the same day: a label could cover another node (labels
now try four positions, right, left, above and below, before being left out,
and avoid every node but their own; in networks of more than 80 nodes with
edges they avoid only the other labelled nodes, because on the Tara Oceans
layout, 232 nodes, the strict rule left 2 labels in four panels instead of
about 20); a long name lost its identifier when cut
(the name is now shortened and the identifier kept, "Brachymonas denitrif…
(dc8a2f47)"); and in the PNG legends the dash patterns, which matplotlib
scales with the line width, were longer than the legend key, so the
dash-dot line of `indeterminate` looked solid (thinner keys, longer legend
handles). Every case study was run again to redraw its figures.

### D66. Prediction repeated over fold assignments

Open question 11 (D63): with few blocks, the prediction result depended on
which blocks shared a fold. On Atacama (17 sites) the balanced accuracy of the
vegetation model was 0.70 under one assignment and 0.89 under another, and
IBDMDB's random forest crossed the decision rule between two assignments.
Best practice is to repeat the cross-validation over several random
partitions and average them (repeated k-fold; Kuhn and Johnson 2013), so that
the estimate does not hang on one partition and its variance can be shown.

- `prediction.n_repeats` (2 / 5 / 10 by profile, 5 by default) seeded
  assignments of blocks to folds; the first uses the run seed, so it is the
  assignment a single run gave. An assignment identical to an earlier one is
  skipped; with as many folds as blocks only one exists, and the run says so in
  `params` (`n_repeats` against `n_repeats_requested`).
- `pooled` is the mean over assignments, `pooled_sd` its standard deviation,
  and `gain_min`/`gain_max` the range of the gain over assignments.
- The interval of the gain resamples whole blocks, as before, and in each
  bootstrap replicate averages the gain over every assignment, so it covers
  both sources of variation. The decision rule (lower bound above zero) is
  unchanged.

Rerun of the case studies on 28-12-2026 (all other tables identical):

| Study, target, model | One assignment | Five assignments (mean ± sd) | Gain [95% interval]; range over assignments | Adds information |
|---|---|---|---|---|
| Atacama, vegetation, elastic net | balanced accuracy 0.887 | 0.793 ± 0.064 | 0.29 [0.19, 0.39]; 0.22–0.39 | yes, as before |
| Atacama, vegetation, random forest | 0.860 | 0.768 ± 0.069 | 0.27 [0.14, 0.37]; 0.20–0.36 | yes, as before |
| Atacama, pH, both models | R² −0.10 and −0.17 | −0.09 and −0.06 | intervals include 0 | no, as before |
| IBDMDB, IBD, random forest | balanced accuracy 0.587 | 0.579 ± 0.010 | 0.085 [0.023, 0.148]; 0.063–0.106 | yes, now in every assignment |
| IBDMDB, IBD, elastic net | 0.499 | 0.544 ± 0.031 | 0.049 [−0.006, 0.100] | no, as before |
| ACVD, disease, elastic net | AUC 0.866 | 0.862 ± 0.008 | AUC gain 0.36 [0.31, 0.41] | yes, as before |
| ACVD, BMI, both models | R² 0.01 and 0.04 | 0.02 and 0.02 | intervals include 0 | no, as before |

The single assignment of the earlier Atacama run was the favourable one: the
vegetation model is about 0.1 less accurate on average than it showed, and
still clearly predictive. The IBDMDB random forest, called borderline in D63,
beats the covariates under every one of the five assignments. With 385
samples, ACVD barely moves (sd ≤ 0.01). The price is time: prediction took 2
to 4.6 times longer (ACVD 19 s to 87 s per target, IBDMDB 36 s to 79 s).

### D67. ANCOM-BC2 leaves out the taxa it cannot fit

On the Atacama soils run, `r_methods: [ancombc2, ...]` gave W306: ANCOM-BC2
stopped with the lmerTest error "contrasts can be applied only to factors with
2 or more levels", so the method contributed nothing. ANCOM-BC2 fits each taxon
on its non-zero samples only (the log of zero is left out), and 11 of the 39
ASVs have reads only under vegetation: on their non-zero samples the group
factor has one level. A single such taxon makes lmerTest stop the whole run.
ANCOM-BC2's own answer, `struc_zero = TRUE`, does not help here: with the
random intercept for the site (ANCOMBC 2.16.0) it stops with the same error.

- Before calling R, `ancombc2_untestable` checks each taxon on its non-zero
  samples: the fixed-effect design must keep full rank, leave at least one
  residual degree of freedom, and, with blocks, cover at least two blocks and
  fewer blocks than samples (lmer refuses both).
- The taxa that fail are left out of ANCOM-BC2 only. They are listed in
  `differential_removed.tsv` ("left out of ancombc2 only") and counted in
  notice W315; the other methods still test them, and the consensus counts
  the methods that tested each taxon. This is what ANCOM-BC2 does itself with
  structural zeros when it can: those taxa are not tested by its model.
- R runs with `LANGUAGE=en`, so its messages no longer follow the language of
  the machine.

On the Atacama data, ANCOM-BC2 now runs on 28 taxa.

### D68. Niche curves on a compositional reference (mode)

Open point of D55: on the CLR scale, 54.5% of the taxa simulated as flat came
out significant. When many taxa respond to a gradient, the geometric mean of
the sample moves along it, and every flat taxon inherits that movement. The
shift is the same for every taxon in a sample, so it can be estimated if the
taxa that do not respond are the largest group with a common behaviour. This
is the assumption, and the estimator, LinDA uses for the same bias in
regression coefficients (Zhou et al. 2022): the mode across taxa.

- `niche.reference: mode` (new default): fit the curves once on CLR, centre
  each taxon's fitted values over samples, take in each sample the mean-shift
  mode across taxa, subtract it from every taxon, then fit, test and bootstrap
  as before. `clr` keeps the previous behaviour.
- With fewer than 20 taxa the mode is not estimated; the run stays on CLR and
  says so (W316). The manifest records the scale used
  (`params.niche.reference`).

Simulation (`benchmarks/niche_prediction_simulated.py --niche-only`, 10
repetitions, 100 samples, 160 taxa of which 110 flat):

| Measure | CLR | Mode |
|---|---|---|
| Flat taxa called responsive | 54.5% | 5.5% |
| Responding taxa detected | 100% | 100% |
| Optimum bias / RMSE | +0.07 / 0.44 | −0.01 / 0.37 |
| Optimum / breadth interval coverage | 91% / 88% | 94% / 96% |
| Type I error, null gradients (free, within blocks, whole blocks) | 5.0 / 5.5 / 4.5% | 5.7 / 5.6 / 5.0% |

When most taxa respond (4 repetitions, no bootstrap): with 40% of the taxa
flat, CLR called 78% of them responsive and the mode 6%; with 25% flat, 89%
and 5%. The responding taxa had different shapes, so the flat ones were still
the largest common group. The limit is a gradient to which most taxa respond
**in the same way**; then no compositional method can tell which taxa are
flat, and the curves describe change relative to that majority.

### D69. Measurement error in the factor count and in the FDR null

Two steps did not use the measurement-error correction (D17).

- **The latent-factor count** read the uncorrected residual. Conditioning on an
  error-prone variable leaves part of its effect, and that leftover is a
  common direction across the responding taxa, so it was counted as a factor.
  Removing that false factor took true associations with it. The count now
  reads the corrected residual covariance, the same one the network is
  selected on.
- **The FDR null data** were the fitted part plus permuted residuals, with the
  fitted part linear in the error-prone variable W. The corrected conditioning
  over-corrects such a part and leaves correlations between the responding
  taxa in the null. The fitted part is now built on error-free variables drawn
  to match the error model (regression calibration plus the variance it
  removes), so that the corrected conditioning removes it exactly. In a test
  with reliability 0.67, the mean absolute correlation left in the null after
  correction fell from 0.136 to 0.079 (pure noise: 0.04).

Stress simulation (`benchmarks/stress_simulated.py`, method
`corrected+latent`, pH effect 2, n = 200, 10 repetitions; reliability 0.82
with error sd 0.5, 0.55 with error sd 1.0):

| | Error sd 0.5, before | after | Error sd 1.0, before | after |
|---|---|---|---|---|
| Latent factors (truth 0) | 1.0 | 0.0 | 1.0 | 0.0 |
| Conditional precision | 0.97 | 0.92 | 0.96 | 0.86 |
| Conditional sensitivity | 0.56 | 0.74 | 0.60 | 0.66 |
| pH pairs kept as conditional | 0.2 | 0.6 | 0.3 | 2.2 |
| Estimated FDR / realized | 0.06 / 0.03 | 0.08 / 0.08 | 0.07 / 0.04 | 0.07 / 0.14 |

The false factor had been removing part of the pH leftover by accident, at the
cost of a quarter of the true edges. Without it the method finds more true
edges (F1 0.71 → 0.82 at reliability 0.82, 0.74 → 0.75 at 0.55). At
reliability 0.82 the estimated FDR now matches the realized one. At 0.55 the
correction itself leaves a leak, which is a bias, not sampling noise, so no
permutation null can count it (with the previous null the estimate was 0.05).
Notice **W215** now reports any corrected variable whose reliability
(1 − error variance / variance) is below 0.7. The base scenario without error
is unchanged.

### D70. Weak hidden drivers: the factor rule is kept

Open question 12 (D63): a hidden driver acting on 12 of 100 taxa in the NorTA
benchmark was never counted as a latent factor. Whether a lower threshold could
catch it was measured on the saved data sets
(`benchmarks/results/independent/`) and on the own simulator without any
driver, with the statistics of the rule: the leading eigenvalue against the
99% permutation quantile, and its bias-corrected population value ℓ.

| Data | Ratio to the null | ℓ |
|---|---|---|
| NorTA, hidden driver (10 data sets) | 0.91–1.36 (median 1.15) | 1.8–3.3 |
| NorTA, no hidden driver (20) | 0.82–1.01 | 1.8–2.0 |
| Own simulator, no driver, n 100–400, 40 or 100 taxa (30) | 1.11–1.62 | 2.3–3.8 |
| Rule (D23) | ≥ 1.5 | ≥ 4 |

A sparse association network with no driver at all already lifts the leading
eigenvalue as far as the NorTA driver does, so no threshold on these
statistics separates the two: a lower one would remove true network structure
in data without any driver. The rule is kept. The cost of missing the weak
driver was measured in D63: 1.9 of its 66 pairs kept as direct (SPIEC-EASI MB
7, Spearman 27). In the gLV data sets the leading eigenvalue is high in every
scenario, with or without the hidden driver (ratio 1.6–4.0, ℓ 3.2–8.8): the
dynamics create community-wide structure that no eigenvalue rule can tell
from a driver either.

## Open methodological questions

1. **λ per network.** Each network picks its λ by StARS separately. Comparing
   frequencies at the same λ is an alternative; both should be tested in the
   benchmark.
2. **Precision depends on n.** Conditional precision falls from 0.94 (n = 200)
   to 0.80 (n = 100). Now reported per edge (q-values, D24) and in advance
   (sample size planner, D28).
3. **Small n.** With n = 50, sensitivity stays at ~0.42 with or without
   conditioning, and in 1 of 5 repetitions without an environmental effect a
   spurious "mediated" edge appeared. The sample size planner (D28) now
   quantifies this for the user.
4. **Categorical environment.** Solved (D22).
5. **Indeterminate edges on real data.** Tara gave 193 indeterminate edges
   against 64 under placebo. The surplus are edges partly explained by the
   environment. How to report them (separately, or with the change in frequency)
   is open.
6. **Network topology.** The latent-factor rule was calibrated on random
   sparse networks (eigenvalues ≤ 1.3× the null). Modular or scale-free
   networks (section 13.2) may lift eigenvalues further and be mistaken for
   latent factors. The simulator needs those topologies before the 1.5 margin
   is final.
7. **Error-sd sensitivity.** Solved by the sensitivity analysis (D26).
8. **Interpreting `latent_mediated`.** Solved: `latent_factors.tsv` and the
   report (D25).
9. **Joint latent model.** No gain over PCA in random sparse networks (D31);
   modular networks, where PCA should absorb more of the network, may differ.
10. **Gradient networks.** Power is modest (D32); a test with the frequency
    change modelled directly (instead of a range) may do better.
11. **Fold assignment in prediction.** Solved (D66): the cross-validation is
    repeated over seeded assignments and the tables report the spread.
12. **Weak hidden drivers.** Answered (D70): a driver acting on about 12% of
    the taxa lifts the residual eigenvalues no more than a sparse network
    without any driver, so no threshold can catch it without creating false
    factors. The rule is kept; the measured cost is small (1.9 of 66 pairs).

## Roadmap step 5 results (own simulator, favorable scenario)

Means per scenario; 40 taxa, 30 true associations, 12 responding taxa, 50
subsamples. Reproduce with `benchmarks/sweep_simulated.py`.

**Section 9.6 table (n = 200, 10 repetitions)**

| Effect | Precision marginal | Precision conditional | Sensitivity marginal | Sensitivity conditional |
|---|---|---|---|---|
| 0 | 0.92 | 0.92 | 0.88 | 0.89 |
| 1 | 0.44 | 0.95 | 0.69 | 0.87 |
| 2 | 0.33 | 0.94 | 0.58 | 0.84 |

Environment-mediated edges between taxa that respond to the environment: 100%.

**Varying n (5 repetitions)**

| n | Effect | Precision marg. | Precision cond. | Sens. marg. | Sens. cond. |
|---|---|---|---|---|---|
| 50 | 0 | 0.83 | 0.83 | 0.44 | 0.42 |
| 50 | 2 | 0.37 | 0.83 | 0.33 | 0.40 |
| 100 | 0 | 0.78 | 0.80 | 0.69 | 0.69 |
| 100 | 2 | 0.25 | 0.81 | 0.35 | 0.69 |
| 500 | 0 | 1.00 | 1.00 | 0.97 | 0.97 |
| 500 | 2 | 0.38 | 1.00 | 0.68 | 0.96 |

With 8 processes, each data set (two networks, 50 subsamples) took ~1.7 s.

These numbers do **not** compare the method with FlashWeave, EnDED or CARlasso
(roadmap steps 6 and 7, Decision A).
