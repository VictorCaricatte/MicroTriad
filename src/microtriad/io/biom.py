from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from scipy import sparse

from microtriad.errors import DataError

QZA_TABLE_TYPES = ("FeatureTable[Frequency]",)
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def _text(values: np.ndarray) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _from_hdf5(handle: io.BufferedIOBase | io.BytesIO, name: str) -> pd.DataFrame:
    try:
        import h5py
    except ImportError as exc:
        raise DataError(
            "E007",
            f"{name} is an HDF5 BIOM table and h5py is not installed",
            "pip install 'microtriad[biom]', or export the table as TSV.",
        ) from exc
    with h5py.File(handle, "r") as f:
        rows = _text(f["observation/ids"][:])
        cols = _text(f["sample/ids"][:])
        group = f["observation/matrix"]
        matrix = sparse.csr_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=(len(rows), len(cols)),
        )
    return pd.DataFrame(matrix.toarray(), index=rows, columns=cols)


def _from_json(raw: bytes, name: str) -> pd.DataFrame:
    try:
        doc = json.loads(raw)
        rows = [str(r["id"]) for r in doc["rows"]]
        cols = [str(c["id"]) for c in doc["columns"]]
        data = np.asarray(doc["data"], dtype=float)
    except (ValueError, KeyError, TypeError) as exc:
        raise DataError("E007", f"{name} is not a valid BIOM 1.0 table: {exc}") from exc
    if doc.get("matrix_type") == "sparse":
        dense = np.zeros((len(rows), len(cols)))
        if data.size:
            dense[data[:, 0].astype(int), data[:, 1].astype(int)] = data[:, 2]
    else:
        dense = data.reshape(len(rows), len(cols))
    return pd.DataFrame(dense, index=rows, columns=cols)


def _parse(raw: bytes, name: str) -> pd.DataFrame:
    if raw.startswith(HDF5_SIGNATURE):
        return _from_hdf5(io.BytesIO(raw), name)
    return _from_json(raw, name)


def read_biom(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return _parse(path.read_bytes(), path.name)


def read_qza(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise DataError("E007", f"{path.name} is not a QIIME 2 artifact (.qza)") from exc
    with archive:
        names = archive.namelist()
        meta = next((n for n in names if PurePosixPath(n).parts[1:] == ("metadata.yaml",)), None)
        kind = archive.read(meta).decode() if meta else ""
        if not any(f"type: {t}" in kind for t in QZA_TABLE_TYPES):
            found = next((ln for ln in kind.splitlines() if ln.startswith("type:")), "unknown")
            raise DataError(
                "E007",
                f"{path.name} is not a feature table of counts ({found})",
                "use the FeatureTable[Frequency] artifact, before any relative transform.",
            )
        table = next(
            (n for n in names if PurePosixPath(n).parts[1:] == ("data", "feature-table.biom")),
            None,
        )
        if table is None:
            raise DataError("E007", f"{path.name} has no data/feature-table.biom inside")
        return _parse(archive.read(table), path.name)
