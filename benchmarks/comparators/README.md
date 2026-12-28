# Comparison with other software (roadmap step 7, Decision A)

MicroTriad is compared with tools that also try to separate direct associations from
environmental ones, plus two baselines that ignore the environment:

| Method | How the environment enters | Version | Runner |
|---|---|---|---|
| MicroTriad | conditioning on measured variables + latent factors (default) | this repo | `run_microtriad.py` |
| MicroTriad, no latent factors | conditioning on measured variables only | this repo | `run_microtriad.py` |
| [FlashWeave](https://github.com/meringlab/FlashWeave.jl) (Tackmann et al. 2019) | meta-variables in the conditional-independence tests | 0.19.2 | `julia/run_flashweave.jl` + `flashweave_calls.py` |
| [CAR-LASSO](https://github.com/YunyiShen/CAR-LASSO) (Shen & Solís-Lemus 2021) | predictors of a Bayesian chain graph | 0.1.2 | `r/run_r_methods.R carlasso` |
| [SPIEC-EASI](https://github.com/zdk123/SpiecEasi) sparse + low-rank (Kurtz et al. 2019) | absorbed by a rank-3 latent component | 1.99.0 | `r/run_r_methods.R spieceasi_slr` |
| SPIEC-EASI MB (Kurtz et al. 2015) | not at all | 1.99.0 | `r/run_r_methods.R spieceasi_mb` |
| [EnDED](https://github.com/InaMariaDeutschmann/EnDED) (Deutschmann et al. 2021) | flags environmentally driven edges of a co-occurrence network | 1 (15-06-2019) | `run_ended.py` |
| Spearman, FDR 5% | not at all (EnDED's input network) | SciPy | `run_ended.py` |
| [mLDM](https://github.com/tinglab/mLDM) (Yang, Chen & Chen 2017) | covariates of a lognormal-Dirichlet-multinomial model | 1.0 | `r/run_r_methods.R mldm` |

Every runner writes the same *calls* format, `<calls>/<method>/<dataset>.tsv` with
columns `taxon_a`, `taxon_b`, `call` (`direct` or `environmental`), so one scorer
reads them all.

## Data

* **Simulated** (`make_datasets.py`): the MicroTriad simulator, n = 200 samples,
  40 taxa, 30 true associations, 12 ph responders, 3 replicates of four scenarios:
  base (linear response, measured without error), unimodal response, ph measured
  with error (sd 0.5, reliability 0.8), and an unmeasured driver (strength 2).
  The truth is known, so `score.py` gives precision, sensitivity and leaks.
* **Independent simulated** (`make_independent_datasets.py --generator norta`,
  which calls `r/make_norta.R`): the NorTA scheme of SPIEC-EASI (Kurtz et al.
  2015), so the data do not come from MicroTriad's own model. The taxa graph
  is `SpiecEasi::make_graph` (cluster, as many edges as taxa) and the
  precision matrix `graph2prec`; the marginals are zero-inflated negative
  binomials fitted by SpiecEasi to the 100 most abundant taxa of the American
  Gut data that ship with it (`amgut1.filt`). Two environmental variables and,
  in one scenario, a hidden driver are extra nodes of the same graph, each
  linked to 12 random taxa, and are dropped from the counts; the measured ones
  are written as metadata. Conditioning on a node removes the dependence it
  induces among its neighbours, so the truth is exact: direct edges are the
  taxon–taxon edges, environment-driven pairs are pairs of neighbours of E1 or
  E2, hidden pairs are pairs of neighbours of H. n = 200, 100 taxa (all pass
  the 20% prevalence filter), 10 replicates of three scenarios: `measured`,
  `error_sd_0.5` (noise added to E1) and `unmeasured` (H not in the metadata).
* **Independent simulated, community dynamics** (`make_independent_datasets.py
  --generator glv --taxa 50`, which calls `r/make_glv.R`): generalized
  Lotka–Volterra communities simulated with miaSim (Gao et al. 2023). A
  sparse random interaction matrix (`randomA`, connectance 0.05, diagonal −1,
  off-diagonal scale 0.3); growth rates 0.6–1.2 shifted by E1, E2 and, in one
  scenario, a hidden H (8 responding taxa each, effects ±0.25–0.4) plus
  idiosyncratic noise (sd 0.2); each sample grows from its own random start
  to t = 200 and reads are drawn by multinomial sampling (log-normal depth,
  median 20,000). Direct edges are the pairs that interact in either
  direction; environment-driven pairs share a responding variable. Same
  scenarios, replicates and output format as NorTA. About 70 minutes for 30
  data sets.
* **Tara Oceans** (`make_tara_dataset.py`): the 133 samples × 232 genera that
  MicroTriad analysed in `Resultados/tara_linear_latent`, conditioning on
  temperature, depth and oxygen. The truth is unknown, so `compare_tara.py` reports
  agreement: how MicroTriad classified the edges each method keeps.

## Reproduce

```bash
# data
python benchmarks/comparators/make_datasets.py --out benchmarks/results/comparators/data
python benchmarks/comparators/make_tara_dataset.py --project data/tara_linear_latent \
    --result Resultados/tara_linear_latent/<DD-MM-YYYY>_tara_oceans \
    --out benchmarks/results/comparators/tara/data

# independent simulated data (needs R with SpiecEasi and VGAM)
python benchmarks/comparators/make_independent_datasets.py --generator norta \
    --out benchmarks/results/independent/norta/data --reps 10 --samples 200 --taxa 100
python benchmarks/comparators/make_independent_datasets.py --generator glv \
    --out benchmarks/results/independent/glv/data --reps 10 --samples 200 --taxa 50

# methods (simulated: --data .../data --out .../calls; Tara: .../tara/data and .../tara/calls)
python benchmarks/comparators/run_microtriad.py --data <data> --out <calls> --jobs 8
julia --project=benchmarks/comparators/julia benchmarks/comparators/julia/run_flashweave.jl <data> <calls>
python benchmarks/comparators/flashweave_calls.py --out <calls> [--env temperature log10_depth oxygen]
python benchmarks/comparators/run_ended.py --ended <path to EnDED executable> --data <data> --out <calls>
Rscript benchmarks/comparators/r/run_r_methods.R carlasso|spieceasi_mb|spieceasi_slr|mldm <data> <calls>

# scores and figures
python benchmarks/comparators/score.py --data <data> --calls <calls> --out benchmarks/results/comparators
python benchmarks/comparators/compare_tara.py --tara benchmarks/results/comparators/tara \
    --microtriad "microtriad=Resultados/tara_linear_latent/<DD-MM-YYYY>_tara_oceans" \
    --microtriad "microtriad_no_latent=Resultados/tara_linear_no_latent/<DD-MM-YYYY>_tara_oceans"
python benchmarks/comparators/figures.py --results benchmarks/results/comparators --out <figures>
python benchmarks/comparators/figures.py --results <independent scores> --out <figures> \
    --title "NorTA, independent generator (n = 200, 100 taxa, 10 replicates)"
```

## Installing the comparators

* **Julia** ≥ 1.10, then `julia --project=benchmarks/comparators/julia -e "using Pkg; Pkg.instantiate()"`
  (the Manifest pins FlashWeave 0.19.2).
* **R** ≥ 4.5 with Rtools (Windows) for compiling, then
  `remotes::install_github(c("zdk123/SpiecEasi", "YunyiShen/CAR-LASSO"))`.
  Neither is on CRAN.
* **mLDM** is not on CRAN or installable with `remotes`: install its source
  tarball (`mLDM_1.0.tar.gz` in github.com/tinglab/mLDM) with
  `install.packages(<file>, repos = NULL, type = "source")`, after `lbfgs`
  (CRAN) and `QUIC` 1.1.1 (CRAN archive, removed from CRAN). It is slow: one
  NorTA data set of 100 taxa did not finish in 30 minutes, one gLV data set of
  50 taxa took 17 minutes. `miaSim` comes from Bioconductor.
* **EnDED** is a C++ program (needs g++ and Boost headers, both in Rtools on
  Windows). Its sources lack `#include <getopt.h>` in `log.cpp`; compile with
  `g++ -std=c++11 -O3 -include getopt.h src/*.cpp -o EnDED`.

## Choices and pitfalls, recorded so the comparison can be checked

* **EnDED**: it recognises environmental nodes by an `ENV` substring in the name,
  and its parser needs LF line endings; `run_ended.py` handles both. The option
  `--output_ID_ENV_edge_dont_print` silently turns every combined call into "not
  environmental" in this version, so it is not used. Overlap needs time series
  and is left out; Sign Pattern, Interaction Information and Data Processing
  Inequality are combined with EnDED's default rule (all agree) and a lenient
  rule (two of three).
  EnDED seeds its permutation test from the clock (`prob.cpp`, no option to
  fix it), so reruns differ by about one edge per data set. Every other method
  here reproduced exactly in a full rerun (23-12-2026).
* **FlashWeave** has no environmental class; an edge found without the
  meta-variables but not with them is counted as `environmental`, the same
  marginal-versus-conditional reading MicroTriad uses. Sensitive, homogeneous
  mode (dense tables, no structural zeros).
* **CAR-LASSO** is a Gaussian model of all taxa; CLR is singular for that, so it
  gets standardised log relative abundance (pseudocount 1). Edges by the
  package's horseshoe decision rule, 2000 iterations after 1000 burn-in. It
  cannot run on Tara: with more taxa (232) than samples (133) its matrix
  inversion fails (`inv_sympd`: matrix singular).
* **SPIEC-EASI** runs with its defaults (StARS, 20 λ, 50 subsamples); the
  low-rank rank is 3 (two measured variables plus one possible driver).
