# Case study 2: Atacama soils (QIIME 2 tutorial data)

75 soil samples from two transects in the Atacama desert, along an elevation
and aridity gradient (Neilson et al. 2017, mSystems 2:e00195-16), as used in
the QIIME 2 "Atacama soil microbiome" tutorial. The case study checks that
QIIME 2 files are read directly, that the QIIME 2 plugin works, and that every
analysis runs on one real data set.

| File | Content |
|---|---|
| `qiime2_commands.sh` | QIIME 2 2026.1 commands (in the `microtriad-qiime2` image): import, demultiplexing, DADA2, Greengenes classifier, samples with ≥ 1,000 reads, then the MicroTriad plugin on one table and on two tables split by phylum |
| `dictionary.yaml` | role, type and unit of each metadata column: elevation, pH and the soil measurements as `environment`, `site-name` as `block` (several samples per site) |
| `config.yaml` | the `microtriad init` template with the keys of this study (CLR) |
| `config_pln.yaml` | the same with `preprocessing.transform: pln` |
| `compare_plugin_cli.py` | compares two result folders table by table (plugin against command line) |

## Reproduce

The raw files (`forward.fastq.gz`, `reverse.fastq.gz`, `barcodes.fastq.gz`,
`sample-metadata.tsv` and the classifier) come from the QIIME 2 tutorial. The
script expects them in `/data` and works in `/work`.

```bash
bash qiime2_commands.sh                  # inside the microtriad-qiime2 container
# project folder: data/table.qza (DADA2 table, all 75 samples; the configs set
# min_depth: 1000), data/taxonomy.qza,
# data/metadata.tsv (= sample-metadata.tsv), data/dictionary.yaml
microtriad validate config.yaml
microtriad run config.yaml
microtriad run config_pln.yaml
microtriad design config.yaml --n 50,100,200,400 --reps 5
```

The usage guide (`Documentos/MicroTriad_guia_de_uso.pdf`, in Portuguese)
follows this project step by step.

## Results

The runs of 28-12-2026 (local folders `Resultados/atacama_soils/` and
`Resultados/atacama_pln/`) repeat those of 23-12-2026 and 24-12-2026 with the
current code: 14 edges, of which 2 conditional (PLN: 15 edges), with every
table identical except the prediction and differential-abundance p-values (R
seed, changes ≤ 0.009, the same calls). The prediction is now repeated over
five fold assignments (D66): vegetation is predicted with balanced accuracy
0.79 ± 0.06 (elastic net) and 0.77 ± 0.07 (random forest), AUC 0.92 and 0.88;
single assignments had given 0.70 (23-12-2026) and 0.89. Earlier findings are in
[docs/decisions.md](../../../docs/decisions.md) (D54, D55, D57).

Run again on 29-12-2026 after D67 and D68 (folders now dated 29-12-2026):
the network, beta diversity and prediction are identical. ANCOM-BC2, which had
stopped (W306), now runs on 28 of 39 ASVs; the other 11 have reads only in
vegetated soils and are left out of it alone (W315); it finds none, and the
consensus is the same 9 taxa. On the mode reference, 5 ASVs respond to
elevation (q 0.039–0.047, two with an optimum inside the sampled range)
against 2 on the CLR scale; none to pH.

On 24-12-2026 the same table went through the plugin with every analysis it
offers (beta diversity, coverage-standardized diversity, differential
abundance, differential network, knockoffs, niche, prediction), inside the
`microtriad-qiime2` image, and the project inside the `.qzv` was run again
from the command line and compared with `compare_plugin_cli.py`. Command,
results and comparison: `Resultados/atacama_qiime2/README.md`. A second run
added a real tree (MAFFT + FastTree in QIIME 2): both UniFrac distances agree
with `qiime diversity beta-phylogenetic` to 6 × 10⁻⁷ (weighted against
`weighted_normalized_unifrac`).
