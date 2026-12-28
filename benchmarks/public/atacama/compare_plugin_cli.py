from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def compare(a_dir: Path, b_dir: Path) -> pd.DataFrame:
    names = sorted(p.relative_to(a_dir).as_posix() for p in a_dir.rglob("*.tsv"))
    other = sorted(p.relative_to(b_dir).as_posix() for p in b_dir.rglob("*.tsv"))
    if names != other:
        raise SystemExit(f"different files: {sorted(set(names) ^ set(other))}")
    rows = []
    for name in names:
        a = pd.read_csv(a_dir / name, sep="\t")
        b = pd.read_csv(b_dir / name, sep="\t")
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            rows.append({"file": name, "column": "", "max_abs_difference": np.nan, "rows": -1})
            continue
        differing = []
        for column in a.columns:
            if pd.api.types.is_numeric_dtype(a[column]) and pd.api.types.is_numeric_dtype(
                b[column]
            ):
                x = a[column].to_numpy(float)
                y = b[column].to_numpy(float)
                both = ~(np.isnan(x) & np.isnan(y))
                with np.errstate(invalid="ignore"):
                    gap = np.abs(x - y)[both]
                gap = np.where(np.isnan(gap), np.inf, gap)
                n = int((gap > 1e-9 * np.maximum(1.0, np.abs(y[both]))).sum())
                if n:
                    differing.append((column, float(gap.max()), n))
            else:
                n = int(
                    (a[column].fillna("").astype(str) != b[column].fillna("").astype(str)).sum()
                )
                if n:
                    differing.append((column, np.nan, n))
        if not differing:
            rows.append({"file": name, "column": "", "max_abs_difference": 0.0, "rows": 0})
        for column, gap, n in differing:
            rows.append({"file": name, "column": column, "max_abs_difference": gap, "rows": n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: compare_plugin_cli.py <plugin results> <cli results> <out.tsv>")
    plugin, cli, out = (Path(p) for p in sys.argv[1:4])
    table = compare(plugin, cli)
    table.to_csv(out, sep="\t", index=False, float_format="%.6g")
    identical = (table["rows"] == 0).sum()
    print(f"{identical} of {table['file'].nunique()} tables identical; differences in {out}")
