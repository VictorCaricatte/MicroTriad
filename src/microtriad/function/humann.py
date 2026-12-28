"""Reader for stratified function tables: HUMAnN 3 gene families or pathway abundance
(`FUNCTION|g__Genus.s__Species` and `FUNCTION|unclassified` rows; Beghini et al. 2021,
eLife) or a generic long table with function, taxon, sample and value columns."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from microtriad.errors import DataError, Notice
from microtriad.validate.tables import check_unique_ids, preview

UNCLASSIFIED = "unclassified"
SPECIAL_FUNCTIONS = frozenset({"UNMAPPED", "UNINTEGRATED", "UNGROUPED"})
LONG_COLUMNS = ("function", "taxon", "sample", "value")
UNITS = ("rpk", "cpm", "relab", "unknown")
UNIT_TOLERANCE = 0.01
_SUFFIX = re.compile(r"[_-]?Abundance(-RPKs?|-CPM|-RELAB)?$", re.IGNORECASE)
_HUMANN_TAXON = re.compile(r"^g__(?P<genus>[^.]+)(\.s__(?P<species>.+))?$")

TaxonMap = Mapping[str, str] | Callable[[str], "str | None"] | pd.Series


@dataclass
class StratifiedTable:
    totals: pd.DataFrame
    strata: pd.DataFrame
    units: str = "unknown"
    function_names: dict[str, str] = field(default_factory=dict)
    notices: list[Notice] = field(default_factory=list)

    @property
    def samples(self) -> list[str]:
        return [str(s) for s in self.totals.index]

    @property
    def functions(self) -> list[str]:
        return [str(f) for f in self.totals.columns]

    @property
    def taxa(self) -> list[str]:
        return sorted(self.strata["taxon"].unique().tolist())

    def subset(self, samples: list[str]) -> StratifiedTable:
        strata = self.strata[self.strata["sample"].isin(samples)].reset_index(drop=True)
        return StratifiedTable(
            self.totals.loc[samples], strata, self.units, dict(self.function_names), []
        )


def humann_taxon_label(name: str, rank: str = "species") -> str:
    match = _HUMANN_TAXON.match(name)
    if match is None:
        return name
    genus = match.group("genus")
    species = match.group("species")
    if rank == "genus" or species is None:
        return genus.replace("_", " ")
    return species.replace("_", " ")


def _resolve(name: str, taxon_map: TaxonMap | None) -> str:
    if taxon_map is None or name == UNCLASSIFIED:
        return name
    if callable(taxon_map) and not isinstance(taxon_map, (Mapping, pd.Series)):
        mapped = taxon_map(name)
    else:
        mapped = taxon_map.get(name)
    return name if mapped is None or pd.isna(mapped) else str(mapped)


def map_taxa(table: StratifiedTable, taxon_map: TaxonMap) -> StratifiedTable:
    strata = table.strata.copy()
    names = pd.unique(strata["taxon"])
    lookup = {n: _resolve(str(n), taxon_map) for n in names}
    strata["taxon"] = strata["taxon"].map(lookup)
    strata = strata.groupby(["function", "taxon", "sample"], as_index=False, sort=True)[
        "value"
    ].sum()
    return StratifiedTable(
        table.totals, strata, table.units, dict(table.function_names), list(table.notices)
    )


def _units_from_header(columns: list[str]) -> str | None:
    text = " ".join(columns).upper()
    for tag, unit in (("RPK", "rpk"), ("CPM", "cpm"), ("RELAB", "relab")):
        if tag in text:
            return unit
    return None


def _units_from_sums(sums: np.ndarray, humann: bool) -> str:
    sums = sums[sums > 0]
    if sums.size:
        med = float(np.median(sums))
        if abs(med - 1.0) <= UNIT_TOLERANCE:
            return "relab"
        if abs(med - 1e6) <= UNIT_TOLERANCE * 1e6:
            return "cpm"
    return "rpk" if humann else "unknown"


def _numeric(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    values = raw.apply(pd.to_numeric, errors="coerce").astype(float)
    arr = values.to_numpy()
    bad = ~np.isfinite(arr) | (arr < 0)
    if bad.any():
        rows, cols = np.nonzero(bad)
        where = [
            f"row {raw.index[r]}, column {raw.columns[c]} ({raw.iat[r, c]!r})"
            for r, c in zip(rows[:5], cols[:5], strict=True)
        ]
        raise DataError(
            "E002",
            f"negative, missing, non-numeric or infinite value in {source}: {'; '.join(where)}",
            "function abundances must be non-negative numbers; use 0 when absent.",
        )
    return values


def _split_function(label: str) -> tuple[str, str]:
    fid, sep, name = label.partition(": ")
    return (fid.strip(), name.strip()) if sep else (label.strip(), "")


def _build(
    totals_rows: dict[str, np.ndarray],
    strata_rows: list[tuple[str, str, np.ndarray]],
    samples: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    functions = sorted(set(totals_rows) | {f for f, _, _ in strata_rows})
    n = len(samples)
    totals = pd.DataFrame(0.0, index=pd.Index(samples, name="sample"), columns=functions)
    if strata_rows:
        fn = np.repeat([f for f, _, _ in strata_rows], n)
        tx = np.repeat([t for _, t, _ in strata_rows], n)
        sm = np.tile(np.asarray(samples, dtype=object), len(strata_rows))
        val = np.concatenate([v for _, _, v in strata_rows])
        strata = pd.DataFrame({"function": fn, "taxon": tx, "sample": sm, "value": val})
        strata = strata[strata["value"] > 0]
        strata = strata.groupby(["function", "taxon", "sample"], as_index=False, sort=True)[
            "value"
        ].sum()
        summed = strata.pivot_table(
            index="sample", columns="function", values="value", aggfunc="sum", fill_value=0.0
        )
        summed = summed.reindex(index=samples, columns=functions, fill_value=0.0)
        totals.loc[:, :] = summed.to_numpy()
    else:
        strata = pd.DataFrame({c: pd.Series(dtype=object) for c in LONG_COLUMNS[:3]})
        strata["value"] = pd.Series(dtype=float)
    for f, values in totals_rows.items():
        totals[f] = values
    return totals, strata.reset_index(drop=True)


def read_humann(
    path: str | Path,
    *,
    taxon_map: TaxonMap | None = None,
    strip_sample_suffix: bool = True,
    keep_special: bool = False,
) -> StratifiedTable:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        raw = pd.read_csv(path, sep="\t", dtype=str, header=None, comment=None)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataError(
            "E007",
            f"unreadable function table {path.name}: {exc}",
            "give a tab-separated HUMAnN table (gene families or pathway abundance).",
        ) from exc
    if raw.shape[0] < 2 or raw.shape[1] < 2:
        raise DataError(
            "E007",
            f"function table {path.name} needs a header, at least one row and one sample",
            "give a tab-separated HUMAnN table with one column per sample.",
        )
    header = [str(c).strip() for c in raw.iloc[0].tolist()]
    humann = header[0].startswith("#")
    columns = header[1:]
    check_unique_ids(columns, "sample", path.name)
    unit = _units_from_header(columns)
    samples = [_SUFFIX.sub("", c) if strip_sample_suffix else c for c in columns]
    check_unique_ids(samples, "sample", path.name)
    body = raw.iloc[1:].copy()
    labels = body.iloc[:, 0].astype(str).str.strip()
    check_unique_ids(labels, "function row", path.name)
    body = body.iloc[:, 1:]
    body.index = pd.Index(labels.tolist())
    body.columns = columns
    values = _numeric(body, path.name).to_numpy()
    names: dict[str, str] = {}
    totals_rows: dict[str, np.ndarray] = {}
    strata_rows: list[tuple[str, str, np.ndarray]] = []
    special_sum = np.zeros(len(samples))
    for label, row in zip(labels, values, strict=True):
        func_label, sep, taxon = label.rpartition("|")
        if not sep:
            func_label, taxon = label, ""
        fid, fname = _split_function(func_label)
        if fname:
            names[fid] = fname
        if fid in SPECIAL_FUNCTIONS:
            if not taxon:
                special_sum += row
            if not keep_special:
                continue
        if taxon:
            strata_rows.append((fid, _resolve(taxon.strip(), taxon_map), row))
        else:
            if fid in totals_rows:
                raise DataError(
                    "E001",
                    f"duplicated function ID in {path.name}: {fid}",
                    "each function must appear only once per stratum.",
                )
            totals_rows[fid] = row
    if not totals_rows and not strata_rows:
        raise DataError("E007", f"function table {path.name} has no function rows")
    totals, strata = _build(totals_rows, strata_rows, samples)
    if unit is None:
        sums = np.asarray(totals.sum(axis=1)) + (0.0 if keep_special else special_sum)
        unit = _units_from_sums(np.asarray(sums, dtype=float), humann)
    return StratifiedTable(totals, strata, unit, names, [])


def stratified_from_long(
    long: pd.DataFrame,
    *,
    units: str = "unknown",
    taxon_map: TaxonMap | None = None,
    source: str = "table",
) -> StratifiedTable:
    cols = {str(c).strip().lower(): c for c in long.columns}
    missing = [c for c in LONG_COLUMNS if c not in cols]
    if missing:
        raise DataError(
            "E007",
            f"stratified table {source} lacks columns: {preview(missing)}",
            "give the columns function, taxon, sample and value.",
        )
    frame = pd.DataFrame({c: long[cols[c]] for c in LONG_COLUMNS})
    if frame[["function", "sample"]].isna().any().any():
        raise DataError("E002", f"missing function or sample ID in {source}")
    value = pd.to_numeric(frame["value"], errors="coerce").astype(float)
    bad = ~np.isfinite(value.to_numpy()) | (value.to_numpy() < 0)
    if bad.any():
        shown = [repr(v) for v in frame.loc[bad, "value"].head(5).tolist()]
        raise DataError(
            "E002",
            f"negative, missing, non-numeric or infinite value in {source}: {preview(shown)}",
            "function abundances must be non-negative numbers; use 0 when absent.",
        )
    frame["value"] = value
    frame["function"] = frame["function"].astype(str).str.strip()
    frame["sample"] = frame["sample"].astype(str).str.strip()
    taxon = frame["taxon"].astype(object)
    blank = taxon.isna() | taxon.astype(str).str.strip().isin(["", "total", "community"])
    frame["taxon"] = taxon.where(blank, taxon.astype(str).str.strip())
    keys = frame.assign(taxon=frame["taxon"].where(~blank, "")).loc[
        :, ["function", "taxon", "sample"]
    ]
    dup = keys.duplicated()
    if dup.any():
        shown = ["|".join(map(str, r)) for r in keys[dup].head(5).itertuples(index=False)]
        raise DataError(
            "E001",
            f"duplicated (function, taxon, sample) in {source}: {preview(shown)}",
            "each function, taxon and sample combination must appear once.",
        )
    samples = sorted(frame["sample"].unique().tolist())
    tot = frame[blank]
    strata = frame[~blank].copy()
    strata["taxon"] = [_resolve(str(t), taxon_map) for t in strata["taxon"]]
    strata = strata[strata["value"] > 0]
    strata = strata.groupby(["function", "taxon", "sample"], as_index=False, sort=True)[
        "value"
    ].sum()
    functions = sorted(set(frame["function"]))
    summed = strata.pivot_table(
        index="sample", columns="function", values="value", aggfunc="sum", fill_value=0.0
    ).reindex(index=samples, columns=functions, fill_value=0.0)
    if not tot.empty:
        given = tot.pivot(index="sample", columns="function", values="value")
        given = given.reindex(index=samples, columns=functions)
        summed = given.where(given.notna(), summed)
    summed.index.name = "sample"
    summed.columns.name = None
    if units not in UNITS:
        units = "unknown"
    return StratifiedTable(summed.astype(float), strata.reset_index(drop=True), units, {}, [])


def read_stratified(
    path: str | Path,
    *,
    taxon_map: TaxonMap | None = None,
    strip_sample_suffix: bool = True,
) -> StratifiedTable:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        first = pd.read_csv(path, sep="\t", dtype=str, nrows=0)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataError(
            "E007",
            f"unreadable function table {path.name}: {exc}",
            "give a tab-separated HUMAnN table or a long table (function, taxon, sample, value).",
        ) from exc
    header = {str(c).strip().lower() for c in first.columns}
    if set(LONG_COLUMNS) <= header:
        long = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_values=[""])
        return stratified_from_long(long, taxon_map=taxon_map, source=path.name)
    return read_humann(path, taxon_map=taxon_map, strip_sample_suffix=strip_sample_suffix)
