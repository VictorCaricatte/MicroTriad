"""Distances between samples: Aitchison (Euclidean distance between CLR profiles; Aitchison
1986), Bray–Curtis on relative abundances (Bray & Curtis 1957), Jaccard on presence/absence,
unweighted UniFrac (Lozupone & Knight 2005, Appl Environ Microbiol) and weighted UniFrac
(Lozupone et al. 2007, Appl Environ Microbiol), normalized as in QIIME."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from microtriad.errors import ConfigError, DataError
from microtriad.io.tree import Tree
from microtriad.preprocess import clr

METRICS = (
    "aitchison",
    "bray_curtis",
    "jaccard",
    "unweighted_unifrac",
    "weighted_unifrac",
)
_ALIASES = {
    "aitchison": "aitchison",
    "clr": "aitchison",
    "bray_curtis": "bray_curtis",
    "braycurtis": "bray_curtis",
    "bray": "bray_curtis",
    "jaccard": "jaccard",
    "unweighted_unifrac": "unweighted_unifrac",
    "unifrac": "unweighted_unifrac",
    "unifrac_unweighted": "unweighted_unifrac",
    "weighted_unifrac": "weighted_unifrac",
    "unifrac_weighted": "weighted_unifrac",
}


def _metric_name(metric: str) -> str:
    key = metric.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _ALIASES:
        raise ConfigError(
            "C001", f"unknown beta diversity metric: {metric!r}", f"choose one of {METRICS}."
        )
    return _ALIASES[key]


def _checked_counts(counts: pd.DataFrame) -> np.ndarray:
    if not isinstance(counts, pd.DataFrame):
        raise DataError("E002", "the count table must be a DataFrame of samples × taxa")
    if counts.index.has_duplicates:
        dup = counts.index[counts.index.duplicated()].unique().tolist()
        raise DataError("E001", f"duplicate sample IDs: {dup[:5]}")
    if counts.columns.has_duplicates:
        dup = counts.columns[counts.columns.duplicated()].unique().tolist()
        raise DataError("E001", f"duplicate taxon IDs: {dup[:5]}")
    if counts.shape[0] < 2 or counts.shape[1] < 1:
        raise DataError("E004", f"beta diversity needs at least 2 samples, got {counts.shape[0]}")
    try:
        x = counts.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise DataError("E002", "the count table has non-numeric values") from exc
    if not np.isfinite(x).all() or (x < 0).any():
        raise DataError("E002", "the count table has negative, missing or infinite values")
    empty = counts.index[x.sum(axis=1) == 0].tolist()
    if empty:
        raise DataError(
            "E002",
            f"{len(empty)} samples have no counts: {empty[:5]}",
            "remove empty samples before computing beta diversity.",
        )
    return x


def _square(values: np.ndarray, index: pd.Index) -> pd.DataFrame:
    d = squareform(values, checks=False) if values.ndim == 1 else values
    d = np.maximum((d + d.T) / 2.0, 0.0)
    np.fill_diagonal(d, 0.0)
    return pd.DataFrame(d, index=index.copy(), columns=index.copy())


def node_abundances(counts: pd.DataFrame, tree: Tree) -> np.ndarray:
    x = _checked_counts(counts)
    tips = tree.tip_index()
    missing = [str(t) for t in counts.columns if str(t) not in tips]
    if missing:
        raise DataError(
            "E007",
            f"{len(missing)} taxa of the count table are not tips of the tree: {missing[:5]}",
            "use the tree built from the same features (for example the rooted tree from "
            "QIIME 2 phylogeny).",
        )
    abund = np.zeros((tree.n_nodes, x.shape[0]))
    rows = np.array([tips[str(t)] for t in counts.columns])
    np.add.at(abund, rows, x.T)
    for node in range(tree.n_nodes - 1):
        abund[tree.parent[node]] += abund[node]
    return abund


def unifrac(
    counts: pd.DataFrame, tree: Tree, weighted: bool = False, normalized: bool = True
) -> pd.DataFrame:
    abund = node_abundances(counts, tree)
    lengths = np.nan_to_num(tree.length, nan=0.0)
    lengths[tree.root] = 0.0
    if not weighted:
        present = (abund > 0).astype(float)
        weighted_present = present * lengths[:, None]
        shared = weighted_present.T @ present
        total = weighted_present.sum(axis=0)
        union = total[:, None] + total[None, :] - shared
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(union > 0, (union - shared) / np.where(union > 0, union, 1.0), 0.0)
        return _square(d, counts.index)
    rel = abund / abund[tree.root][None, :]
    u = squareform(pdist((rel * lengths[:, None]).T, metric="cityblock"))
    if normalized:
        depth = tree.root_distance()
        tips = tree.tip_indices()
        s = (rel[tips] * depth[tips, None]).sum(axis=0)
        denom = s[:, None] + s[None, :]
        u = np.divide(u, denom, out=np.zeros_like(u), where=denom > 0)
    return _square(u, counts.index)


def beta_distance(
    counts: pd.DataFrame,
    metric: str = "aitchison",
    tree: Tree | None = None,
    pseudocount: float = 0.5,
    domains: pd.Series | None = None,
    normalized: bool = True,
) -> pd.DataFrame:
    name = _metric_name(metric)
    x = _checked_counts(counts)
    if name == "aitchison":
        z = clr(counts, pseudocount=pseudocount, domains=domains).to_numpy()
        return _square(pdist(z, metric="euclidean"), counts.index)
    if name == "bray_curtis":
        rel = x / x.sum(axis=1, keepdims=True)
        return _square(pdist(rel, metric="cityblock") / 2.0, counts.index)
    if name == "jaccard":
        present = x > 0
        return _square(pdist(present, metric="jaccard"), counts.index)
    if tree is None:
        raise ConfigError(
            "C001",
            f"{name} needs a rooted phylogenetic tree",
            "give the tree in Newick format (microtriad.io.tree.read_newick).",
        )
    return unifrac(counts, tree, weighted=name == "weighted_unifrac", normalized=normalized)
