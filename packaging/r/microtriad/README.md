# microtriad (R)

R interface to the [MicroTriad](../../../README.md) command-line tool, for R and
phyloseq users. The package writes the project folder MicroTriad expects
(counts, metadata, variable dictionary, optional taxonomy and `config.yaml`),
runs the tool and reads the results back as data frames or an igraph graph.
The analysis itself runs in the Python tool; this package does not
reimplement it.

## Install

1. Install the MicroTriad command-line tool (Python >= 3.10) from the
   repository root: `pip install .` (MicroTriad is not on PyPI yet).
2. Install the R package from the repository root:

   ```sh
   R CMD INSTALL packaging/r/microtriad
   ```

   or from R:

   ```r
   remotes::install_local("packaging/r/microtriad")
   ```

The package finds the tool in this order: `options(microtriad.cli = "...")`,
the `MICROTRIAD_CLI` environment variable, then `microtriad` on the `PATH`.
With a virtual environment, point to its executable:

```r
options(microtriad.cli = "/path/to/.venv/bin/microtriad")          # Linux, macOS
options(microtriad.cli = "C:/path/to/.venv/Scripts/microtriad.exe") # Windows
```

Imports: `yaml`, `jsonlite`. Suggests: `phyloseq`, `igraph`, `testthat`.

## Use

```r
library(microtriad)

# From a phyloseq object with ph and temperature in sample_data(ps)
config <- mt_from_phyloseq(ps, "my_project", condition_on = c("ph", "temperature"))

# Or from a taxa x samples count matrix and a metadata data frame
config <- mt_write_project(counts, metadata, "my_project",
                           condition_on = c("ph", "temperature"),
                           block = "site",                 # repeated measures, optional
                           profile = "standard",
                           modules = list(enabled = TRUE)) # any config section

mt_validate(config)                     # stops with "Error E00x: ..." if the data are not valid
out <- mt_run(config, profile = "quick")  # path of the dated results folder
res <- mt_read(out)

table(res$edges$edge_class)  # conditional, environment_mediated, latent_mediated, indeterminate
res$notices                  # notice codes and messages from manifest.json
g <- mt_to_igraph(res, classes = "conditional")
```

| Function | What it does |
| --- | --- |
| `mt_cli()` | Path of the command-line tool; clear error when it is missing |
| `mt_version()` | Version of the tool |
| `mt_guess_dictionary()` | Role and type of each metadata column (numeric: environment/continuous; `Date`: time/date; block column: block; other: group/categorical; `condition_on`: environment) |
| `mt_write_project()` | Writes `data/abundance.tsv`, `data/metadata.tsv` (dates as DD-MM-YYYY), `data/dictionary.yaml`, `data/taxonomy.tsv` and `config.yaml` |
| `mt_from_phyloseq()` | Same from a phyloseq object (OTU table in either orientation, ranks collapsed into `k__...; p__...; g__...`) |
| `mt_validate()` | `microtriad validate` |
| `mt_run()` | `microtriad run`; returns the results folder |
| `mt_design()` | `microtriad design` (sample-size planning) |
| `mt_read()` | Every TSV in the results folder as a data frame, plus `manifest` and `notices` |
| `mt_to_igraph()` | Network as an undirected igraph graph with node and edge attributes |

The guessed dictionary is a starting point: give technical variables (batch,
DNA concentration, sequencing run) the role `technical` with the `dictionary`
argument, for example
`dictionary = list(batch = list(role = "technical", type = "categorical"))`.

## Tests

```sh
R CMD build packaging/r/microtriad
MICROTRIAD_CLI=/path/to/microtriad R CMD check --no-manual microtriad_0.1.0.tar.gz
```

The end-to-end test runs the real tool with the `quick` profile and is
skipped when the tool is not found.

## License

BSD 3-Clause, as MicroTriad (see `LICENSE`).
