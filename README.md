# MicroTriad

Environment-aware microbial association networks.

MicroTriad reads a microbial abundance table together with the environmental
data of the same samples and returns an association network in which every
edge is classified by its most likely origin: a direct association, an effect
of the measured environment, or an effect of unmeasured drivers.

**Status:** alpha (0.1.0). The method, the command line, the Python API and
the QIIME 2 plugin are complete and tested; configuration keys and result
columns may still change before 1.0.

## Contents

- [How it works](#how-it-works)
- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Inputs and outputs](#inputs-and-outputs)
- [Validation](#validation)
- [Messages and exit codes](#messages-and-exit-codes)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## How it works

MicroTriad estimates three networks on the same centred log-ratio (CLR) data,
by neighbourhood selection with stability selection (StARS):

1. **marginal**: taxa only;
2. **conditional**: taxa conditioned on the measured environment;
3. **latent**: taxa conditioned on the environment and on latent factors that
   stand for unmeasured drivers (the final network).

A pair of taxa is an edge when it is selected in at least 80% of the
subsamples (`high_threshold`) in at least one network. Comparing its selection
frequencies across the three networks gives its class:

| Class | Rule (thresholds 0.8 and 0.3) |
|---|---|
| `conditional` | Selected in at least 80% of the subsamples of the final network, including pairs that appear only after adjustment (`masked = true`) |
| `environment_mediated` | Selected in at most 30% once the measured environment is accounted for |
| `latent_mediated` | Above 30% with the environment alone, at most 30% once the latent factors are also removed |
| `indeterminate` | Between 30% and 80% in the final network, and above 30% with the environment alone |

Every edge also carries its selection frequency in each network and, when
enabled, a q-value from an empirical false discovery rate (`fdr`), the
variable or latent factor that explains it (`explained_by`) and an evidence
level.

Edges are **associations**, never interactions or causes. Read `conditional`
as an upper bound: environmental effects that the model does not remove also
end up in that class. Three safeguards are available: latent factors for
unmeasured drivers (`latent_factors: auto`, the default), measurement-error
correction (`error_sd` in the variable dictionary) and a curved response
(`response: spline`). The reasoning behind every methodological choice is
recorded in [docs/decisions.md](docs/decisions.md).

## Features

| Area | What is available |
|---|---|
| Input | TSV, CSV, BIOM (HDF5 or JSON) and QIIME 2 `.qza` tables; taxonomy (TSV or `.qza`); Newick tree; HUMAnN stratified functions; one table or one per sequencing domain |
| Validation | `config.yaml` and a variable dictionary, checked before any computation, with coded messages that say how to fix each problem; run profiles `quick`, `standard` and `publication` |
| Preprocessing | Contaminant detection from negative controls or DNA concentration; prevalence and depth filters; CLR per domain or Poisson log-normal coordinates |
| Diversity | Hill numbers, coverage-standardised diversity (checked against iNEXT); Aitchison, Bray-Curtis, Jaccard and UniFrac distances; PCoA, PERMANOVA with restricted permutations, dbRDA, environmental vectors |
| Network | Neighbourhood selection with StARS and block subsampling; continuous and categorical conditioning; linear or spline response; measurement-error correction; latent factors by PCA or a joint sparse plus low-rank model; time series (AR(1) conditioning) |
| Evidence | Empirical and target FDR, Gaussian graphical model knockoffs, attribution of mediated edges, sensitivity analysis, an evidence level per edge |
| Further analyses | Gradient and differential networks; consensus modules, hubs and fragility; niche curves; prediction of the environment with repeated block cross-validation; differential abundance by consensus of several methods; taxon-function links without circularity |
| Study design | `microtriad design`: expected precision and sensitivity of the network for each sample size |
| Reporting | Dated result folder, manifest with checksums, self-contained `report.html` with an interactive network, figures in SVG and PNG, GraphML; checkpoints and `--resume` |
| Integration | QIIME 2 plugin (`qiime microtriad network`), R package for phyloseq users (`packaging/r/microtriad`), Docker images |

## Installation

MicroTriad requires Python 3.10 or newer. From PyPI:

```bash
pip install microtriad            # add [biom]: pip install "microtriad[biom]"
```

From a clone of the repository:

```bash
git clone <repository-url> microtriad
cd microtriad
pip install .              # add [biom] for HDF5 BIOM and QIIME 2 .qza tables
```

With Docker, from the repository root:

```bash
docker build -f packaging/docker/Dockerfile -t microtriad .
docker run --rm -v "$PWD/my_project:/work" microtriad run config.yaml
```

The container only sees the mounted folder: keep the data, `config.yaml` and
the output folder inside it, with paths relative to `config.yaml`.

The container runs in UTC unless told otherwise, and result folders are named
by the date: add `-e TZ=<your time zone>` (for example `-e
TZ=America/Sao_Paulo`) to `docker run` to name them by the local date.

A second image adds the QIIME 2 plugin:

```bash
docker build -f packaging/docker/Dockerfile.qiime2 -t microtriad-qiime2 .
docker run --rm -v "$PWD:/data" -w /data microtriad-qiime2 qiime microtriad network --help
```

For development:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev,biom]"
pytest
```

## Quick start

```bash
microtriad init my_project                     # config.yaml template and data/ folder
microtriad validate my_project/config.yaml     # check the inputs before running
microtriad run my_project/config.yaml          # full analysis (or --only network)
microtriad design my_project/config.yaml --n 50,100,200,400   # sample size plan
microtriad explain W115                        # meaning of a message code
microtriad info                                # version and optional components
```

Every command accepts `-h` and prints examples.

In QIIME 2 (one `--i-tables` per domain; `--p-domains` names them):

```bash
qiime microtriad network --i-tables table.qza --i-taxonomy taxonomy.qza \
  --m-metadata-file sample-metadata.tsv --p-condition-on ph elevation \
  --o-visualization microtriad.qzv
```

From Python:

```python
from microtriad.config import load_config
from microtriad.pipeline import run

result = run(load_config("my_project/config.yaml"))
conditional = result.network.edges.query("edge_class == 'conditional'")
```

## Inputs and outputs

Paths in `config.yaml` are relative to the file.

| Input | Content |
|---|---|
| `abundance` | Taxa in rows, samples in columns, raw integer counts (`.tsv`, `.csv`, `.biom` or `FeatureTable[Frequency]` `.qza`). For domains sequenced separately, one table each, for example `{16S: data/16S.qza, ITS: data/ITS.biom}` |
| `taxonomy` (optional) | Feature ID and lineage, TSV or `FeatureData[Taxonomy]` `.qza`. Figures and tables then show the deepest named rank |
| `metadata` | One row per sample; an empty cell means missing |
| `dictionary` | Role (`environment`, `group`, `block`, `technical`, `time`), type (`continuous`, `categorical`, `date`) and unit of each metadata column, and optionally its measurement-error standard deviation. Dates are written `DD-MM-YYYY`. `validate` writes a template for missing entries |

Each run writes a new folder, `<output>/<DD-MM-YYYY>_<project>/`, and never
overwrites an earlier one. It contains `report.html`, `manifest.json`,
`config_used.yaml`, one folder per analysis (`01_validation/` to
`10_prediction/`), `figures/` and `logs/`. Every file is described in
[docs/guide/outputs.md](docs/guide/outputs.md).

## Validation

### Public data

Each case study has a folder under [benchmarks/public/](benchmarks/public/)
with the data source, the configuration and the commands that reproduce it.

| Study | Data | What it checks |
|---|---|---|
| [Tara Oceans](benchmarks/public/tara_oceans/README.md) | 139 ocean samples, 232 genera (Sunagawa et al. 2015) | Latent factors against measured variables not used for conditioning; a placebo-conditioning negative control |
| [Atacama soils](benchmarks/public/atacama/README.md) | QIIME 2 tutorial data | QIIME 2 files read directly, the QIIME 2 plugin, every analysis in one run |
| [IBDMDB / HMP2](benchmarks/public/ibdmdb/README.md) | Gut metagenomes of 78 people over time (Lloyd-Price et al. 2019) | Repeated measures, stratified pathways, the function layer |
| [Cardiovascular disease](benchmarks/public/acvd/README.md) | 385 gut metagenomes (Jie et al. 2017) | A full command-line run against the findings of the original study |

### Comparison with other software

MicroTriad was compared with FlashWeave, CAR-LASSO, SPIEC-EASI (Meinshausen-
Bühlmann and sparse plus low-rank), mLDM, EnDED and a Spearman co-occurrence
network, each run with its defaults on the same simulated data sets with known
truth (CAR-LASSO and mLDM were too slow for more than one data set each).
Precision refers to the direct edges. For the two independent generators,
ranges are over three scenarios (environment measured, measured with error,
hidden driver) of 10 data sets each; MicroTriad's own simulator had four
scenarios of three data sets each.

| Data generator | MicroTriad precision | Best competitor precision | Note |
|---|---|---|---|
| NorTA scheme of SPIEC-EASI (100 taxa) | 0.84–0.89 | 0.94–0.97 (SPIEC-EASI sparse plus low-rank) | MicroTriad finds more true edges and has the highest F1 (0.42–0.44) |
| Generalised Lotka-Volterra dynamics, miaSim (50 taxa) | **0.55–0.67** | 0.24–0.29 (FlashWeave) | SPIEC-EASI sparse plus low-rank falls to 0.14–0.21 |
| MicroTriad's own simulator (40 taxa) | **0.84–0.93** | below MicroTriad in every scenario | Favours MicroTriad, which assumes this model |

No program is best on every generator; MicroTriad is the only one near the top
on all three, and, with FlashWeave, the only one that reports which edges are
environmental. Details, including what was tried to close the gap on NorTA,
are in [docs/decisions.md](docs/decisions.md) (D20, D63 and D64). The
comparison is reproduced with [benchmarks/comparators/](benchmarks/comparators/README.md).

## Messages and exit codes

| Exit code | Meaning |
|---|---|
| `0` | Success |
| `1` | Data error (`E0xx`) |
| `2` | Configuration error (`C0xx`) |
| `3` | Internal failure |

Notices (`W1xx`, `W2xx`, `W3xx`) never stop a run; they are printed and
recorded in the manifest. Every code is listed in [docs/codes.md](docs/codes.md)
with what to do, and `microtriad explain <code>` prints the same entry.

## Documentation

The user guide (installation, usage, configuration, analyses, result folder,
R package and Python API) is in [docs/](docs/index.md). To build it as a site:

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Repository layout

```text
src/microtriad/
├── cli.py          command line
├── config.py       config.yaml and dictionary.yaml (Pydantic), run profiles
├── pipeline.py     order of a run; analyses.py holds the stages after the network
├── checkpoint.py   saved stages for --resume
├── errors.py       message codes
├── io/             readers (TSV/CSV, BIOM, .qza, taxonomy, Newick)
├── validate/       table and dictionary checks
├── preprocess/     filters, contaminants, CLR, Poisson log-normal
├── diversity/      Hill numbers, beta diversity, ordination, PERMANOVA, dbRDA
├── network/        neighbourhood selection, stability, classes, evidence,
│                   differential and time-series networks, modules, fragility
├── differential/   differential abundance
├── niche/          niche curves
├── predict/        prediction with repeated block cross-validation
├── function/       stratified functions and the function layer
├── integrate/      modules, diversity and environment
├── report/         result folder, manifest, HTML report, figures, GraphML
├── design/         sample size planner
├── q2/             QIIME 2 plugin
└── simulate.py     simulator with known truth
tests/              unit, integration and reference tests
benchmarks/         simulations of each method, public case studies, comparators
docs/               user guide, message codes, design decisions
packaging/          Dockerfiles, Bioconda recipe draft, R package
```

## Citation

If you use MicroTriad, please cite it as described in
[CITATION.cff](CITATION.cff).

## License

BSD 3-Clause. See [LICENSE](LICENSE).
