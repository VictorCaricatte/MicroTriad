# Usage

## Command line

```bash
microtriad init my_project                 # config.yaml template and data/ folder
microtriad validate my_project/config.yaml # checks data and configuration, writes nothing
microtriad run my_project/config.yaml      # the whole analysis
microtriad design my_project/config.yaml --n 50,100,200,400   # sample-size plan
microtriad explain W115                    # what a message code means and what to do
microtriad info                            # version, optional packages, R methods found
```

Every command has its own help with examples: `microtriad -h`,
`microtriad run -h`. `microtriad --version` (or `-V`) prints the version, and
`python -m microtriad` works where the `microtriad` script is not on the PATH.

Options of `run`:

| Option | Effect |
|---|---|
| `--only network` / `--only diversity` | Run one part |
| `--profile quick\|standard\|publication` | Effort preset (subsamples, null sets, permutations); explicit values in `config.yaml` win |
| `--resume` / `--no-resume` | Every run saves its finished stages in `<output>/.microtriad_checkpoints/`; `--resume` reuses them when the inputs, version and settings are unchanged (default: `--no-resume`) |
| `--quiet` | No progress lines |

Progress lines go to the error stream (`[HH:MM:SS] network…`), so the
standard output stays clean for scripts.

## Inputs

Paths in `config.yaml` are relative to it.

- **abundance**: taxa in rows, samples in columns, **raw integer counts**
  (`.tsv`, `.csv`, `.biom`, QIIME 2 `FeatureTable[Frequency]` `.qza`). One table
  per domain when they were sequenced separately:
  `{16S: data/16S.qza, ITS: data/ITS.biom}`.
- **metadata**: one row per sample; an empty cell is missing (`NA` and `N/A`
  are read as missing too; never `0`, `-` or `ND`).
- **dictionary**: role (`environment`, `group`, `block`, `technical`, `time`),
  type (`continuous`, `categorical`, `date`) and unit of every metadata column;
  optionally `min`, `max`, `reference` and `error_sd`. Dates as `DD-MM-YYYY`.
  When a column is missing, `validate` writes `dictionary.template.yaml` to
  review.
- **taxonomy** (optional): feature ID and lineage (`Taxon`), TSV or `.qza`.
- **tree** (optional): Newick tree of the taxa, for UniFrac distances.
- **functions** (optional): HUMAnN table stratified by taxon (gene families
  or pathways) or a long table `function, taxon, sample, value`.

## QIIME 2

```bash
qiime microtriad network --i-tables table.qza --i-taxonomy taxonomy.qza \
  --m-metadata-file sample-metadata.tsv --p-condition-on ph elevation \
  --p-profile standard --o-visualization microtriad.qzv
```

One `--i-tables` per domain (`--p-domains` names them). Dates in the QIIME 2
format (`YYYY-MM-DD`) are converted to `DD-MM-YYYY`.

The other analyses are switched on by their parameters (`qiime microtriad
network --help` lists them all):

```bash
qiime microtriad network --i-tables table.qza --i-taxonomy taxonomy.qza \
  --i-phylogeny rooted-tree.qza --m-metadata-file sample-metadata.tsv \
  --p-condition-on ph elevation \
  --p-beta-metrics aitchison weighted_unifrac --p-beta-terms ph elevation \
  --p-differential-group transect-name --p-differential-reference Baquedano \
  --p-niche-variables elevation --p-prediction-targets ph \
  --p-target-fdr 0.1 --p-knockoff \
  --o-visualization microtriad.qzv
```

| Parameter | Analysis |
|---|---|
| `--i-phylogeny` | UniFrac distances (`--p-beta-metrics`) |
| `--p-beta-metrics`, `--p-beta-terms` | beta diversity, PERMANOVA and dbRDA |
| `--p-coverage` | coverage of the standardized Hill numbers (default as iNEXT) |
| `--p-target-fdr`, `--p-knockoff` | edges marked by q-value; knockoff filter |
| `--p-differential-network-group` | does each edge differ between two groups? |
| `--p-differential-group`, `--p-differential-reference`, `--p-differential-adjust`, `--p-differential-continuous` | differential abundance |
| `--p-niche-variables` | niche curves |
| `--p-prediction-targets`, `--p-prediction-covariates` | prediction |

The function layer needs a stratified function table, which has no QIIME 2
type: run it with the command line (`inputs.functions`).

## Python

```python
from microtriad.config import load_config
from microtriad.pipeline import run

result = run(load_config("my_project/config.yaml"))
result.network.edges.query("edge_class == 'conditional'")
result.tables["04_differential/differential_consensus.tsv"]
```

Every analysis is also a function: see [Python API](python.md).

## Exit codes

`0` success, `1` data error (`E0xx`), `2` configuration error (`C0xx`), `3`
internal failure. Notices (`W1xx`, `W2xx`, `W3xx`) never stop a run; they are
printed and recorded in the manifest. See [messages](../codes.md).
