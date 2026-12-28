from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

import pandas as pd

from microtriad.errors import DataError

UNINFORMATIVE = {"", "uncultured", "unidentified", "unknown", "metagenome", "ambiguous_taxa"}
LINEAGE_COLUMNS = ("taxon", "taxonomy", "lineage")


def _from_table(frame: pd.DataFrame, name: str) -> pd.Series:
    frame = frame.set_index(frame.columns[0])
    lowered = {str(c).strip().lower(): c for c in frame.columns}
    column = next((lowered[c] for c in LINEAGE_COLUMNS if c in lowered), None)
    if column is None:
        if frame.shape[1] == 0:
            raise DataError("E007", f"{name} has no lineage column")
        column = frame.columns[0]
    lineage = frame[column].fillna("").astype(str)
    lineage.index = lineage.index.astype(str).str.strip()
    if lineage.index.duplicated().any():
        raise DataError("E001", f"{name} repeats feature IDs")
    return lineage.rename("taxonomy")


def read_taxonomy(path: str | Path) -> pd.Series:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    if path.suffix.lower() != ".qza":
        sep = "," if path.suffix.lower() == ".csv" else "\t"
        return _from_table(pd.read_csv(path, sep=sep, dtype=str, comment=None), path.name)
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise DataError("E007", f"{path.name} is not a QIIME 2 artifact (.qza)") from exc
    with archive:
        inner = next(
            (
                n
                for n in archive.namelist()
                if PurePosixPath(n).parts[1:] == ("data", "taxonomy.tsv")
            ),
            None,
        )
        if inner is None:
            raise DataError("E007", f"{path.name} is not a FeatureData[Taxonomy] artifact")
        raw = archive.read(inner).decode("utf-8")
    return _from_table(pd.read_csv(io.StringIO(raw), sep="\t", dtype=str), path.name)


def _short(feature: str) -> str:
    return feature if len(feature) <= 12 else feature[:8]


def _deepest(lineage: str) -> str:
    ranks = [r.strip() for r in lineage.split(";")]
    names = [(r.split("__", 1)[0], r.split("__", 1)[-1].strip()) for r in ranks]
    named = [(k, v) for k, v in names if v.lower() not in UNINFORMATIVE]
    if not named:
        return "Unassigned"
    rank, name = named[-1]
    if rank == "s" and ("_" in name or " " in name):
        return name.replace("_", " ")
    if rank == "s" and len(named) > 1 and named[-2][0] == "g":
        return f"{named[-2][1]} {name}"
    return name


def short_name(name: str, limit: int = 32) -> str:
    text = _deepest(name) if ";" in name else name
    if len(text) <= limit:
        return text
    # A trailing identifier, as in "Name (1a2b3c4d)", tells taxa apart: shorten the name.
    head, sep, tail = text.rpartition(" (")
    if sep and tail.endswith(")") and "(" not in tail and len(tail) + 2 < limit - 4:
        keep = limit - len(tail) - 3
        return head[:keep].rstrip() + "… (" + tail
    return text[: limit - 1].rstrip() + "…"


def _readable(feature: str, name: str) -> bool:
    return feature.replace("_", " ").strip() == name


def taxon_labels(features: Iterable[str], lineage: pd.Series | None) -> dict[str, str]:
    features = [str(f) for f in features]
    if lineage is None:
        return {f: f for f in features}
    names: dict[str, str] = {}
    for f in features:
        key = f.split(":", 1)[-1] if f not in lineage.index else f
        names[f] = _deepest(str(lineage.get(key, "")))
    labels = {f: n if _readable(f, n) else f"{n} ({_short(f)})" for f, n in names.items()}
    if len(set(labels.values())) < len(labels):
        labels = {f: n if _readable(f, n) else f"{n} ({f})" for f, n in names.items()}
    return labels


def lineage_of(features: Iterable[str], lineage: pd.Series) -> list[str]:
    return [str(lineage.get(f, lineage.get(str(f).split(":", 1)[-1], ""))) for f in features]


def _ranks(lineage: str) -> list[str]:
    return [r.strip() for r in lineage.split(";") if r.strip().split("__", 1)[-1]]


def nested_pairs(
    pairs: Iterable[tuple[str, str]], lineage: pd.Series | None = None
) -> list[tuple[str, str]]:
    out = []
    for a, b in pairs:
        la = lineage_of([a], lineage)[0] if lineage is not None else str(a).split(":", 1)[-1]
        lb = lineage_of([b], lineage)[0] if lineage is not None else str(b).split(":", 1)[-1]
        ra, rb = _ranks(la), _ranks(lb)
        short, long = sorted((ra, rb), key=len)
        if len(short) >= 2 and len(short) < len(long) and long[: len(short)] == short:
            out.append((a, b))
    return out


def ancestor_features(features: Iterable[str], lineage: pd.Series | None = None) -> dict[str, str]:
    names = list(features)
    ranks = {
        f: tuple(
            _ranks(lineage_of([f], lineage)[0] if lineage is not None else str(f).split(":", 1)[-1])
        )
        for f in names
    }
    prefixes: dict[tuple[str, ...], str] = {}
    for f, r in ranks.items():
        for k in range(2, len(r)):
            prefixes.setdefault(r[:k], f)
    return {f: prefixes[r] for f, r in ranks.items() if len(r) >= 2 and r in prefixes}
