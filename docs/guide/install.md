# Install

Python 3.10 or newer.

```bash
pip install microtriad            # from PyPI
pip install "microtriad[biom]"    # HDF5 BIOM tables and QIIME 2 .qza files
pip install .                     # from a clone of the repository
```

Optional extras: `bench` (Excel reader for the case studies), `docs` (this
site), `dev` (tests and linters).

## Docker

```bash
docker build -f packaging/docker/Dockerfile -t microtriad .
docker run --rm -v "$PWD/my_project:/work" microtriad run config.yaml

docker build -f packaging/docker/Dockerfile.qiime2 -t microtriad-qiime2 .
docker run --rm -v "$PWD:/data" -w /data microtriad-qiime2 qiime microtriad network --help
```

The container sees only the mounted folder. Keep the data, `config.yaml` and
the output folder inside it, with paths relative to `config.yaml`.

The container runs in UTC unless told otherwise, and result folders are named
by the date: add `-e TZ=<your time zone>` (for example `-e
TZ=America/Sao_Paulo`) to `docker run` to name them by the local date.

A run is exactly reproducible in one environment: the same seed, data and
package versions (`requirements.lock`, or one Docker image) give the same
tables. Across package versions, point estimates stay identical but Monte
Carlo quantities (bootstrap intervals, selection frequencies, q-values from
null data sets) can move within their own error, because numpy does not
promise the same random stream across versions (D62).

## R (optional)

Differential abundance can also run ANCOM-BC2, MaAsLin 3 and the R LinDA
(`differential.r_methods`). They need R with the Bioconductor packages
`ANCOMBC`, `maaslin3` and `MicrobiomeStat`; without R they are skipped with
notice W306. An R package that calls MicroTriad from phyloseq objects is in
`packaging/r/microtriad/` (see [R](r.md)).

## Development

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,biom]"
pytest -m "not slow"
mkdocs serve                       # this site, with pip install -e ".[docs]"
```
