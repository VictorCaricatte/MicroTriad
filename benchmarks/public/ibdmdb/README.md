# Case study 3: IBDMDB / HMP2 (gut metagenomes over time)

Stool metagenomes of people with Crohn's disease, ulcerative colitis or no
inflammatory bowel disease, sampled about every two weeks for a year. These
public data exercise what the soil and ocean studies cannot: repeated samples
of the same person (time series), a host condition nested in the person, and
measured function stratified by species.

**Data:** Lloyd-Price J et al. *Multi-omics of the gut microbial ecosystem in
inflammatory bowel diseases.* Nature 569, 2019. doi:10.1038/s41586-019-1237-9.
Processed profiles from curatedMetagenomicData (Pasolli et al. 2017, Nat
Methods 14:1023; study `HMP_2019_ibdmdb`): MetaPhlAn 3 species counts and
HUMAnN 3 pathway abundances stratified by species.

| File (written by `fetch.R`) | Content |
|---|---|
| `species_counts.tsv` | 585 species × 1,627 samples, estimated read counts |
| `pathway_abundance.tsv` | 22,113 rows (pathways and their species strata) × 1,627 samples, relative abundance |
| `sample_metadata.tsv` | 25 columns: person, days since the first sample, disease, age, antibiotics… |

## Reproduce

```bash
Rscript benchmarks/public/ibdmdb/fetch.R data/raw/ibdmdb     # needs curatedMetagenomicData
python -I benchmarks/public/ibdmdb/prepare.py data/raw/ibdmdb data/ibdmdb
microtriad validate data/ibdmdb/config.yaml
microtriad run data/ibdmdb/config.yaml
```

`prepare.py` records the SHA-256 of the three files in
`prepare_summary.json`. `data/` is not versioned. The files are read as data
only; `-I` keeps Python from importing modules from the current folder.

## Preparation choices (`prepare.py`)

| Choice | Why |
|---|---|
| One sample per person and day (the one with most reads; 44 replicates dropped) | `X` and `X_P` are the same stool sequenced twice; two samples at one time point break the AR(1) conditioning (E001) |
| 78 people with at least 8 visits: 26 without IBD, 26 with Crohn's disease, 26 with ulcerative colitis (seed 42) | Balanced subtypes; enough visits per person for the time series. A first trial with 40 people had too little power for the host contrast (PERMANOVA p = 0.12) |
| First 10 visits per person (772 samples) | Keeps the people comparable in weight |
| Species named by their binomial (`Bacteroides vulgatus`), lineage in `taxonomy.tsv` | The same names HUMAnN uses in its strata (`function.taxon_map: species`) |
| 100 most prevalent pathways, with their species strata | The function layer tests every taxon × function pair |
| `disease` (IBD or healthy) declared as host environment; `disease_subtype` and `gender` as groups | The network is conditioned on it; differential abundance, PERMANOVA, prediction and the differential network test it |
| `min_prevalence: 0.3` | Leaves 63 of 498 species for 772 samples |

The counts are MetaPhlAn relative abundances multiplied by the number of reads
(curatedMetagenomicData `counts = TRUE`): they are integers on the read scale,
but not raw read counts. Compositional methods are unaffected; tests that
model counting noise (ALDEx2-style, PLN) see more precision than the data
hold.

## Results (run of 28-12-2026)

The result folder, with the tables of every analysis, is written to the local
folder `Resultados/ibdmdb_hmp2/29-12-2026_ibdmdb_hmp2/`. It repeats the run of
23-12-2026 with the current code: every table is identical except the
prediction (new folds, D62, and five fold assignments, D66) and
differential-abundance p-values (R seed, changes ≤ 0.004, no call changed).
Run again on 29-12-2026 after D67 and D68: every table identical except the
niche curves, now on the mode reference (still no species responds to age).
In short (772 samples, 63 species, 7 min 33 s on 20 cores):

- **Time series.** Conditioning each visit on the previous one (median AR(1)
  slope 0.74) leaves 9 edges: 4 conditional with strong or moderate evidence
  (three Proteobacteria, two of them Sutterellaceae, in a triangle; and
  *Haemophilus parainfluenzae* – *Veillonella parvula*) and 5 indeterminate.
  Estimated FDR of the conditional edges: 0.00.
- **Host contrast** (26 healthy against 52 people with IBD): PERMANOVA on
  Aitchison distances R² 0.019, p = 0.003 (whole people); no taxon at
  q < 0.05 in any differential-abundance method; the random forest predicts IBD
  slightly beyond age and antibiotics (balanced accuracy 0.58 ± 0.01 over
  five fold assignments, gain 0.085 [0.023, 0.148], positive under each
  assignment; a single assignment had given 0.07 [−0.002, 0.15] or 0.11
  [0.04, 0.18]). The leading taxa (*E. coli*, *R. gnavus*,
  *C. symbiosum*, *B. fragilis* higher in IBD) agree with Lloyd-Price et al.
- **Function layer.** 1,642 carrier pairs and 487 weak associations (median
  |ρ| 0.14) between a species and the rest of the community's pathway; 77 of
  100 pathways are more than 30% unclassified, so every association was also
  required without the unclassified stratum.

The first trial (40 people, quick profile) gave PERMANOVA p = 0.12 for the
host contrast; doubling the people made it detectable, but the
differential-abundance tests, which use the person as the unit, still lack
power.
