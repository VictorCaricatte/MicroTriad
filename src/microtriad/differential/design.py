"""Design matrices, ordinary least squares and cluster-robust standard errors shared by the
differential abundance methods. Cluster-robust variance: Liang & Zeger (1986, Biometrika) with
the small-sample factor G/(G-1)·(n-1)/(n-p) and G-1 degrees of freedom (Cameron & Miller 2015,
J Hum Resour). Multiple testing: Benjamini & Hochberg (1995, J R Stat Soc B)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError, DataError

INTERCEPT = "(intercept)"
MIN_CLUSTERS = 3
REMOVED_COLUMNS = ["id", "kind", "reason"]


@dataclass(frozen=True)
class Design:
    matrix: np.ndarray
    columns: list[str]
    tested: dict[str, str]
    samples: pd.Index
    removed: pd.DataFrame
    r_frame: pd.DataFrame
    r_formula: str
    r_terms: dict[str, str]
    r_reference: dict[str, str] = field(default_factory=dict)
    r_numeric: list[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def tested_index(self) -> list[int]:
        return [self.columns.index(c) for c in self.tested]


def empty_removed() -> pd.DataFrame:
    return pd.DataFrame(columns=REMOVED_COLUMNS)


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    order = np.argsort(p[ok], kind="mergesort")
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    q[ok] = out
    return q


def _levels(values: pd.Series) -> list[str]:
    return sorted(pd.unique(values.dropna().astype(str)).tolist())


def _is_numeric(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def build_design(
    metadata: pd.DataFrame,
    samples: Sequence[str] | pd.Index,
    *,
    group: str | None = None,
    reference: str | None = None,
    continuous: Sequence[str] = (),
    adjust: Sequence[str] = (),
) -> Design:
    continuous, adjust = list(continuous), list(adjust)
    if group is None and not continuous:
        raise ConfigError(
            "C001",
            "nothing to test: give a group and/or continuous variables",
            "set group='<column>' or continuous=['<column>'].",
        )
    used = ([group] if group else []) + continuous + adjust
    if len(set(used)) != len(used):
        raise ConfigError("C001", f"a variable is listed twice: {used}")
    missing = [v for v in used if v not in metadata.columns]
    if missing:
        raise ConfigError(
            "C002",
            f"variables missing from the metadata: {missing}",
            "check the column names in the metadata file.",
        )
    meta = metadata.reindex(pd.Index(samples))[used].copy()
    for name in continuous:
        if not _is_numeric(meta[name]):
            raise ConfigError(
                "C003",
                f"continuous variable '{name}' is not numeric",
                "give it as group or adjust instead, or fix its values.",
            )
    incomplete = meta.isna().any(axis=1)
    removed = pd.DataFrame(
        {
            "id": meta.index[incomplete].astype(str),
            "kind": "sample",
            "reason": [
                "missing value in " + ", ".join(meta.columns[row.isna()])
                for _, row in meta[incomplete].iterrows()
            ],
        },
        columns=REMOVED_COLUMNS,
    )
    meta = meta.loc[~incomplete]
    cols: dict[str, np.ndarray] = {INTERCEPT: np.ones(len(meta))}
    tested: dict[str, str] = {}
    r_frame = pd.DataFrame(index=[f"s{i + 1}" for i in range(len(meta))])
    r_terms: dict[str, str] = {}
    r_reference: dict[str, str] = {}
    r_numeric: list[str] = []
    r_names: list[str] = []
    for k, name in enumerate(used):
        rname = f"v{k + 1}"
        r_names.append(rname)
        values = meta[name]
        categorical = name == group or (name in adjust and not _is_numeric(values))
        if not categorical:
            x = values.to_numpy(dtype=float)
            if np.nanstd(x) == 0:
                raise ConfigError("C003", f"variable '{name}' is constant", "drop it.")
            cols[name] = x
            if name in continuous:
                tested[name] = name
            r_frame[rname] = x
            r_terms[rname] = name
            r_numeric.append(rname)
            continue
        text = values.astype(str)
        levels = _levels(text)
        ref = levels[0]
        if name == group and reference is not None:
            ref = str(reference)
            if ref not in levels:
                raise ConfigError(
                    "C001",
                    f"reference level '{ref}' not found in '{name}': {levels}",
                    "choose one of the listed levels.",
                )
        if len(levels) < 2:
            raise ConfigError("C003", f"variable '{name}' has a single level: {levels}")
        others = [lv for lv in levels if lv != ref]
        codes = {ref: "L0", **{lv: f"L{i + 1}" for i, lv in enumerate(others)}}
        r_frame[rname] = text.map(codes).to_numpy()
        r_reference[rname] = "L0"
        for lv in others:
            col = f"{name}[{lv}]"
            cols[col] = (text == lv).to_numpy(dtype=float)
            r_terms[f"{rname}{codes[lv]}"] = col
            if name == group:
                tested[col] = f"{name}: {lv} vs {ref}"
    matrix = np.column_stack(list(cols.values()))
    n, p = matrix.shape
    if n - p < 2:
        raise DataError(
            "E004",
            f"{n} complete samples for {p} model terms; at least {p + 2} are needed",
            "use fewer covariates or more samples.",
        )
    if np.linalg.matrix_rank(matrix) < p:
        raise ConfigError(
            "C003",
            "the design is rank-deficient (collinear or confounded variables)",
            "remove one of the redundant covariates.",
        )
    return Design(
        matrix=matrix,
        columns=list(cols),
        tested=tested,
        samples=meta.index,
        removed=removed,
        r_frame=r_frame,
        r_formula="~ " + " + ".join(r_names),
        r_terms=r_terms,
        r_reference=r_reference,
        r_numeric=r_numeric,
    )


def cluster_codes(blocks: np.ndarray | pd.Series | None) -> np.ndarray | None:
    if blocks is None:
        return None
    labels = pd.Series(np.asarray(blocks)).astype(str)
    codes = pd.factorize(labels, sort=True)[0]
    if len(np.unique(codes)) < MIN_CLUSTERS:
        raise ConfigError(
            "C001",
            f"blocks need at least {MIN_CLUSTERS} distinct labels for cluster-robust errors",
            "aggregate the samples of each block or drop the blocks.",
        )
    return codes


def ols(
    x: np.ndarray, y: np.ndarray, clusters: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n, p = x.shape
    xtx_inv = np.linalg.pinv(x.T @ x)
    u = xtx_inv @ x.T
    beta = u @ y
    resid = y - x @ beta
    if clusters is None:
        sigma2 = (resid**2).sum(axis=0) / (n - p)
        var = np.outer(np.diag(xtx_inv), sigma2)
        return beta, np.sqrt(var), resid, float(n - p)
    groups = np.unique(clusters)
    g = len(groups)
    var = np.zeros((p, y.shape[1]))
    for label in groups:
        idx = clusters == label
        var += (u[:, idx] @ resid[idx]) ** 2
    var *= g / (g - 1) * (n - 1) / (n - p)
    return beta, np.sqrt(var), resid, float(g - 1)
