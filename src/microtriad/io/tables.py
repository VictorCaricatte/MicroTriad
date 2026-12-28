from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from microtriad.errors import DataError, Notice
from microtriad.io.biom import read_biom, read_qza
from microtriad.validate import check_counts, check_unique_ids

MIN_SAMPLES = 20
DEPTH_RATIO_WARNING = 10.0
REMOVED_COLUMNS = ["sample_id", "stage", "reason"]


def empty_removed() -> pd.DataFrame:
    return pd.DataFrame(columns=REMOVED_COLUMNS)


@dataclass
class Dataset:
    counts: pd.DataFrame
    metadata: pd.DataFrame
    removed_samples: pd.DataFrame = field(default_factory=empty_removed)
    notices: list[Notice] = field(default_factory=list)
    domains: pd.Series | None = None


def _separator(path: Path) -> str:
    return "," if path.suffix.lower() == ".csv" else "\t"


def _read_raw(path: Path) -> tuple[pd.DataFrame, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    sep = _separator(path)
    header = pd.read_csv(path, sep=sep, header=None, nrows=1, dtype=str)
    raw_columns = [str(c).strip() for c in header.iloc[0].tolist()]
    table = pd.read_csv(path, sep=sep, dtype=str)
    table = table.set_index(table.columns[0])
    table.index = table.index.astype(str).str.strip()
    table.columns = raw_columns[1:]
    return table, raw_columns[1:]


def read_counts(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".biom", ".qza"):
        if not path.is_file():
            raise FileNotFoundError(f"file not found: {path}")
        raw = read_biom(path) if suffix == ".biom" else read_qza(path)
        sample_ids = list(raw.columns)
    else:
        raw, sample_ids = _read_raw(path)
    check_unique_ids(raw.index, "taxon", path.name)
    check_unique_ids(sample_ids, "sample", path.name)
    values = check_counts(raw, path.name, integer=True)
    counts = values.round().astype("int64").T
    counts.index.name, counts.columns.name = "sample_id", "taxon_id"
    return counts


def read_metadata(path: str | Path, *, infer_types: bool = True) -> pd.DataFrame:
    path = Path(path)
    raw, _ = _read_raw(path)
    raw = raw[~raw.index.str.startswith("#")]
    check_unique_ids(raw.index, "sample", path.name)
    raw = raw.apply(lambda col: col.str.strip().replace("", np.nan))
    if infer_types:
        for col in raw.columns:
            converted = pd.to_numeric(raw[col], errors="coerce")
            if converted.notna().sum() == raw[col].notna().sum():
                raw[col] = converted
    raw.index.name = "sample_id"
    return raw


def read_tables(
    abundance: str | Path,
    metadata: str | Path,
    *,
    min_samples: int = MIN_SAMPLES,
    depth_ratio_warning: float = DEPTH_RATIO_WARNING,
    infer_types: bool = True,
) -> Dataset:
    counts = read_counts(abundance)
    meta = read_metadata(metadata, infer_types=infer_types)
    notices: list[Notice] = []

    only_counts = counts.index.difference(meta.index, sort=False)
    only_meta = meta.index.difference(counts.index, sort=False)
    removed = pd.DataFrame(
        [(s, "alignment", f"no match in {Path(metadata).name}") for s in only_counts]
        + [(s, "alignment", f"no match in {Path(abundance).name}") for s in only_meta],
        columns=REMOVED_COLUMNS,
    )
    if len(removed):
        notices.append(
            Notice("W101", f"{len(removed)} sample(s) without a match between files were removed")
        )

    common = counts.index.intersection(meta.index, sort=False)
    check_min_samples(len(common), min_samples, "shared by abundance and metadata")
    counts, meta = counts.loc[common], meta.loc[common]

    depth = counts.sum(axis=1)
    positive = depth[depth > 0]
    if len(positive) and positive.max() > depth_ratio_warning * positive.min():
        notices.append(
            Notice(
                "W102",
                f"sequencing depths differ {positive.max() / positive.min():.0f}-fold "
                f"(from {positive.min()} to {positive.max()} reads)",
            )
        )
    return Dataset(counts=counts, metadata=meta, removed_samples=removed, notices=notices)


def check_min_samples(n: int, min_samples: int, context: str) -> None:
    if n < min_samples:
        raise DataError(
            "E004",
            f"only {n} samples {context} (minimum {min_samples})",
            "check that sample IDs are written the same way in every file.",
        )


DOMAIN_SEPARATOR = ":"


def combine_domains(tables: Mapping[str, Dataset], min_samples: int = MIN_SAMPLES) -> Dataset:
    names = list(tables)
    first = tables[names[0]]
    common = first.counts.index
    for name in names[1:]:
        common = common.intersection(tables[name].counts.index, sort=False)
    removed = [t.removed_samples for t in tables.values()]
    dropped = []
    seen: set[str] = set()
    for name in names:
        for sample in tables[name].counts.index.difference(common, sort=False):
            if sample not in seen:
                seen.add(sample)
                lacking = next(o for o in names if sample not in tables[o].counts.index)
                dropped.append((sample, "alignment", f"not in the {lacking} table"))
    dropped_frame = pd.DataFrame(dropped, columns=REMOVED_COLUMNS)
    notices = [n for t in tables.values() for n in t.notices]
    if len(dropped_frame):
        notices.append(
            Notice(
                "W109",
                f"{len(dropped_frame)} sample(s) missing from at least one domain table "
                "were removed",
            )
        )
    check_min_samples(len(common), min_samples, "shared by every domain table")
    parts, labels = [], []
    for name in names:
        part = tables[name].counts.loc[common]
        part.columns = [f"{name}{DOMAIN_SEPARATOR}{c}" for c in part.columns]
        parts.append(part)
        labels += [name] * part.shape[1]
    counts = pd.concat(parts, axis=1)
    removed_all = pd.concat([*removed, dropped_frame], ignore_index=True).drop_duplicates(
        "sample_id"
    )
    return Dataset(
        counts=counts,
        metadata=first.metadata.loc[common],
        removed_samples=removed_all,
        notices=notices,
        domains=pd.Series(labels, index=counts.columns, name="domain"),
    )
