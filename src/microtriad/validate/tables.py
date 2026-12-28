from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from microtriad.errors import DataError

INTEGER_TOLERANCE = 1e-8
MAX_LISTED = 5


def preview(items: Sequence[str], limit: int = MAX_LISTED) -> str:
    shown = ", ".join(items[:limit])
    extra = len(items) - limit
    return shown + (f" and {extra} more" if extra > 0 else "")


def check_unique_ids(ids: Iterable[str], what: str, source: str) -> None:
    series = pd.Series(list(ids), dtype=object)
    dup = series[series.duplicated()].unique().tolist()
    if dup:
        raise DataError(
            "E001",
            f"duplicated {what} ID in {source}: {preview([str(d) for d in dup])}",
            "each ID must appear only once; rename or merge the repeated rows.",
        )


def locate_cells(mask: pd.DataFrame, raw: pd.DataFrame) -> list[str]:
    rows, cols = np.nonzero(mask.to_numpy())
    out = []
    for r, c in zip(rows[:MAX_LISTED], cols[:MAX_LISTED], strict=True):
        value = raw.iat[r, c]
        shown = "empty" if pd.isna(value) else repr(value)
        out.append(f"row {raw.index[r]}, column {raw.columns[c]} ({shown})")
    if len(rows) > MAX_LISTED:
        out.append(f"{len(rows) - MAX_LISTED} more cells")
    return out


def check_counts(raw: pd.DataFrame, source: str, *, integer: bool = True) -> pd.DataFrame:
    values = raw.apply(pd.to_numeric, errors="coerce").astype(float)
    arr = values.to_numpy()
    bad = ~np.isfinite(arr) | (arr < 0)
    if bad.any():
        where = locate_cells(pd.DataFrame(bad, index=raw.index, columns=raw.columns), raw)
        raise DataError(
            "E002",
            f"negative, missing, non-numeric or infinite abundance in {source}: "
            + "; ".join(where),
            "use 0 for no reads and check that the file separator is right.",
        )
    if integer:
        frac = np.abs(arr - np.round(arr)) > INTEGER_TOLERANCE
        if frac.any():
            where = locate_cells(pd.DataFrame(frac, index=raw.index, columns=raw.columns), raw)
            raise DataError(
                "E003",
                f"the matrix in {source} does not contain integer counts: " + "; ".join(where),
                "provide raw read counts, without rarefaction or normalization (in QIIME 2, "
                "a FeatureTable[Frequency]); relative abundances cannot be analyzed.",
            )
    return values
