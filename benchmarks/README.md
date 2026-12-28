# Benchmarks

Simulations of each method, the public case studies (`public/`) and the
comparison with other software (`comparators/`). Generated tables go to
`benchmarks/results/`; the case studies write their result folders to a local
`Resultados/` folder. Neither is part of the repository: both are rebuilt by
the commands in each README.

## `sweep_simulated.py` (roadmap step 5)

Varies the number of samples and the gradient strength in the package simulator
and measures precision and sensitivity of the marginal and conditional networks.

```bash
# Reproduces the table of specification section 9.6
python benchmarks/sweep_simulated.py --n 200 --effects 0 1 2 --reps 10 --jobs 8 \
    --out benchmarks/results/table_9_6.tsv

# Sweep over n
python benchmarks/sweep_simulated.py --n 50 100 500 --effects 0 1 2 --reps 5 --jobs 8 \
    --out benchmarks/results/sweep_n.tsv
```

`benchmarks/results/` is not versioned: everything is reproducible from the command.

**Limit:** the simulator follows the model assumptions (linear response,
error-free environment, independent samples). The numbers are an optimistic ceiling.

## `stress_simulated.py` (roadmap step 8)

Scenarios where the method should break, one factor at a time around n = 200
and a strong gradient: unimodal and threshold responses, measurement error on
ph, and an unmeasured driver. `--methods linear spline` compares the two ways
of removing the environment. Results and reading: docs/decisions.md, "Roadmap
step 8 results".

```bash
python benchmarks/stress_simulated.py --methods linear spline --reps 5 --jobs 8 \
    --out benchmarks/results/stress.tsv
python benchmarks/stress_simulated.py --n 100 --methods linear spline \
    --scenarios "base (linear)" unimodal threshold --reps 5 --jobs 8 \
    --out benchmarks/results/stress_n100.tsv
```

## Simulations of each analysis

Every script has `--help` and writes a TSV to `benchmarks/results/`. The
decision that uses its numbers is given in `docs/decisions.md`.

| Script | Question | Decision |
|---|---|---|
| `subsampling_simulated.py` | StARS against complementary pairs | D35 |
| `contaminants_simulated.py` | Contaminant detection against decontam | D48 |
| `beta_null_simulated.py` | False positives of PERMANOVA with and without restricted permutations | D53 |
| `pln_simulated.py` | Poisson log-normal (full and diagonal Σ) against CLR | D54 |
| `topology_simulated.py` | Modules and spurious latent factors by network topology | D49 |
| `function_simulated.py` | Function layer against the naive taxon–function test | D50 |
| `differential_abundance_simulated.py` | FDR and power of each method and of the consensus | D52 |
| `niche_prediction_simulated.py` | Niche curves (shape, optimum, type I error); prediction with random and block validation | D55, D56 |
| `knockoff_simulated.py` | GGM knockoffs and stability q-values: realized FDR and power | D58 |
| `differential_network_simulated.py` | Differential networks under the null and with planted changes | D59 |

`comparators/` runs FlashWeave, CAR-LASSO, SPIEC-EASI, EnDED and a Spearman
baseline on shared data (roadmap step 7); see its README.

## `public/` (case studies)

Real public data, with scripts to download, prepare and check.

- `public/tara_oceans/`: Tara Oceans prokaryotes (case study 1), with a
  placebo-conditioning negative control.
- `public/atacama/`: Atacama soils from the QIIME 2 tutorial (case study 2):
  QIIME 2 commands, dictionary and the two configurations (CLR and PLN).
- `public/ibdmdb/`: IBDMDB / HMP2 gut metagenomes over time, with stratified
  pathways (case study 3).
- `public/acvd/`: gut metagenomes in atherosclerotic cardiovascular disease
  (Jie et al. 2017), one sample per person, with clinical measurements and
  stratified pathways (case study 4).

## Next

- Third-party simulators: SparseDOSSA 2 and MIDASim.
- Snakemake orchestration of the comparisons.
