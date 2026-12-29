# Case study 4: gut metagenomes in atherosclerotic cardiovascular disease

Stool metagenomes of 385 adults from China: 214 with atherosclerotic
cardiovascular disease (ACVD) and 171 controls, one sample per person, with
blood lipids, BMI and age. The host measurements play the role of the
environment: the network is conditioned on them, and the niche curves,
prediction and differential abundance use them.

**Data:** Jie Z et al. *The gut microbiome in atherosclerotic cardiovascular
disease.* Nature Communications 8, 845 (2017). doi:10.1038/s41467-017-00900-1.
Processed profiles from curatedMetagenomicData (Pasolli et al. 2017, Nat
Methods 14:1023; study `JieZ_2017`): MetaPhlAn 3 species counts and HUMAnN 3
pathway abundances stratified by species.

| File (written by `fetch.R`) | Content |
|---|---|
| `species_counts.tsv` | 683 species × 385 samples, estimated read counts |
| `pathway_abundance.tsv` | 27,599 rows (pathways and their species strata) × 385 samples |
| `sample_metadata.tsv` | 33 columns: disease, age, sex, BMI, lipids, creatinine, blood pressure… |

## Reproduce, all from the command line

```bash
Rscript benchmarks/public/acvd/fetch.R data/raw/acvd          # needs curatedMetagenomicData
microtriad init data/acvd                                     # config.yaml template
python -I benchmarks/public/acvd/prepare.py data/raw/acvd data/acvd
cp benchmarks/public/acvd/config.yaml data/acvd/config.yaml   # or edit the template by hand
microtriad validate data/acvd/config.yaml
microtriad run data/acvd/config.yaml
microtriad design data/acvd/config.yaml --n 100,200,400,800 --reps 3
```

`config.yaml` here is the template of `microtriad init` with these keys
changed: taxonomy and functions, the three beta distances and their terms,
`condition_on` (disease, age, BMI, HDL, LDL, triglycerides), sensitivity
analysis, networks along BMI, target FDR 0.1, knockoffs, the differential
network by disease, differential abundance (ACVD vs healthy, adjusted for age,
plus BMI as a continuous variable, with the three R methods), niche curves
along BMI, lipids and age, prediction of disease and BMI beyond age,
`function.taxon_map: species`, all cores and the output folder.

`prepare.py` checks that there is one sample per person, keeps the species
with reads, names them by binomial (the names HUMAnN uses in its strata),
keeps the 100 most prevalent pathways with their strata and writes the
dictionary: disease and the clinical measurements as `environment`, sex as
`group`, the number of reads as `technical`. It records the SHA-256 of the
three raw files in `prepare_summary.json`.

## Choices

| Choice | Why |
|---|---|
| Condition on LDL, not total cholesterol | They correlate at r = 0.91 (W104); total cholesterol stays available to interpret latent factors |
| Blood pressure, HbA1c and creatinine not conditioned on | 22% to 69% missing (W103); conditioning would drop those samples from the network |
| No contaminant screen | The study has no negative controls nor DNA concentrations; the check would only report W112 |
| No blocks | One sample per person |

## Results (run of 28-12-2026)

Full results, with figures, are written to the local folder
`Resultados/acvd/29-12-2026_acvd/`. The run repeats that of 24-12-2026 with the
current code; every table is identical except the prediction, now repeated
over five fold assignments (D66). Run again on 29-12-2026 after D67 and D68:
every table identical except the niche curves, now on the mode reference
(9 responses in 870 tests instead of 8: age 2, HDL 5, triglycerides 2, LDL 0,
BMI 0). In short (385 samples, 275 in the network,
174 species, 10 min 17 s on 20 cores):

- **Network.** 189 edges: 55 conditional (estimated FDR 0.10), 66
  latent-mediated, 68 indeterminate, none environment-mediated. Four latent
  factors that no unused measurement explains (R² ≤ 0.03). 31 of the 55
  conditional edges join species of the same genus.
- **Host contrast.** ACVD explains 2.2–2.8% of beta diversity (p = 0.001 for
  the three distances; dispersion also differs, except for Jaccard). 80 of 177
  species agree in at least two of five differential-abundance methods: more
  Enterobacteriaceae and oral *Streptococcus* in ACVD, fewer butyrate
  producers, as in the original study.
- **Prediction.** The community predicts ACVD beyond age (elastic net AUC
  0.86 ± 0.01 over five fold assignments, against 0.50 for age alone); it
  does not predict BMI.
- **Sample-size plan** (`design`, 3 repetitions): precision 0.32 / 0.60 /
  0.93 / 0.99 and sensitivity 0.52 / 0.68 / 0.77 / 0.80 at 100 / 200 / 400 /
  800 samples.
- **Nothing found** by the knockoff filter, the differential network (138
  pairs, minimum q 0.87) or the niche curves along BMI.
- **Defect found and fixed** by this run: the function layer stopped with E002
  when a conditioning variable had missing values; it now uses the complete
  samples and reports the others (W107).
