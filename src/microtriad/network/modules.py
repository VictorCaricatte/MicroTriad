"""Modules and candidate keystone taxa. Leiden modularity optimisation (Traag, Waltman &
van Eck 2019) from many seeds, combined by consensus clustering of the co-assignment
matrix (Lancichinetti & Fortunato 2012). Modularity is tested against degree-preserving
rewired graphs (Maslov & Sneppen 2002). Node roles from the within-module degree z-score
and the participation coefficient (Guimerà & Amaral 2005) with the thresholds of
Olesen et al. (2007); a hub or connector is only a candidate keystone taxon
(Berry & Widder 2014)."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import igraph as ig
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.errors import ConfigError, DataError, Notice
from microtriad.io.taxonomy import UNINFORMATIVE, lineage_of
from microtriad.network.classify import CONDITIONAL, INDETERMINATE

EDGE_SETS = ("conditional", "non_mediated", "all")
WEIGHTS = ("frequency", "partial_correlation", "none")
ROLES = ("peripheral", "connector", "module_hub", "network_hub")
FREQUENCY_COLUMNS = ("freq_marginal", "freq_conditional", "freq_latent")
MIN_EDGES = 10
HUB_Z = 2.5
CONNECTOR_P = 0.62
MAJORITY = 0.5
RANK_NAMES = {
    "d": "domain",
    "k": "kingdom",
    "p": "phylum",
    "c": "class",
    "o": "order",
    "f": "family",
    "g": "genus",
    "s": "species",
}
POSITION_NAMES = ("domain", "phylum", "class", "order", "family", "genus", "species")

MODULE_COLUMNS = ["taxon", "module", "consensus_stability"]
CENTRALITY_COLUMNS = [
    "taxon",
    "module",
    "degree",
    "strength",
    "within_module_z",
    "participation",
    "betweenness",
    "closeness",
    "role",
    "keystone_candidate",
]
SUMMARY_COLUMNS = [
    "module",
    "n_taxa",
    "internal_edges",
    "external_edges",
    "density",
    "mean_stability",
    "keystone_candidates",
    "top_taxa",
    "dominant_taxon",
    "dominant_rank",
    "dominant_share",
]
MODULARITY_COLUMNS = [
    "edge_set",
    "weight",
    "n_nodes",
    "n_edges",
    "n_modules",
    "modularity",
    "modularity_best",
    "null_mean",
    "null_sd",
    "z_score",
    "p_value",
    "n_random",
]


@dataclass(frozen=True)
class ModuleResult:
    modules: pd.DataFrame
    centrality: pd.DataFrame
    summary: pd.DataFrame
    modularity: pd.DataFrame
    params: dict[str, object]
    notices: list[Notice] = field(default_factory=list)


@contextmanager
def seeded(seed: int) -> Iterator[None]:
    ig.set_random_number_generator(random.Random(int(seed)))
    try:
        yield
    finally:
        ig.set_random_number_generator(random)


def _check_edges(edges: pd.DataFrame, needed: Sequence[str]) -> None:
    missing = [c for c in needed if c not in edges.columns]
    if missing:
        raise DataError(
            "E002",
            f"the edge table lacks the columns {missing}",
            "pass the edges table written by MicroTriad (05_network/edges.tsv).",
        )


def edge_subset(
    edges: pd.DataFrame, edge_set: str = "conditional", *, positive_only: bool = False
) -> pd.DataFrame:
    if edge_set not in EDGE_SETS:
        raise ConfigError("C001", f"unknown edge set '{edge_set}'", f"use one of {EDGE_SETS}.")
    _check_edges(edges, ["taxon_a", "taxon_b", "edge_class"])
    if edge_set == "conditional":
        keep = edges["edge_class"] == CONDITIONAL
    elif edge_set == "non_mediated":
        keep = edges["edge_class"].isin([CONDITIONAL, INDETERMINATE])
    else:
        keep = pd.Series(True, index=edges.index)
    if positive_only:
        _check_edges(edges, ["sign"])
        keep &= pd.to_numeric(edges["sign"], errors="coerce").fillna(0).to_numpy() > 0
    out = edges.loc[keep.to_numpy()].copy()
    out = out[out["taxon_a"].astype(str) != out["taxon_b"].astype(str)]
    return out.reset_index(drop=True)


def edge_weights(edges: pd.DataFrame, weight: str = "frequency") -> np.ndarray:
    if weight not in WEIGHTS:
        raise ConfigError("C001", f"unknown edge weight '{weight}'", f"use one of {WEIGHTS}.")
    if weight == "none" or edges.empty:
        return np.ones(len(edges))
    if weight == "partial_correlation":
        _check_edges(edges, ["weight"])
        w = np.abs(pd.to_numeric(edges["weight"], errors="coerce").to_numpy(dtype=float))
        if np.isnan(w).any() or (w <= 0).any():
            raise ConfigError(
                "C001",
                "partial correlations exist only for conditional edges",
                "use weight: frequency, or the conditional edge set.",
            )
        return w
    present = [c for c in FREQUENCY_COLUMNS if c in edges.columns]
    if not present:
        _check_edges(edges, ["freq_conditional"])
    freq = edges[present].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    w = np.nanmax(np.where(np.isnan(freq), -np.inf, freq), axis=1)
    if not np.isfinite(w).all() or (w <= 0).any():
        raise DataError("E002", "every edge needs a positive selection frequency")
    return w


def build_graph(
    edges: pd.DataFrame, *, weight: str = "frequency", taxa: Sequence[str] | None = None
) -> ig.Graph:
    _check_edges(edges, ["taxon_a", "taxon_b"])
    a = edges["taxon_a"].astype(str).tolist()
    b = edges["taxon_b"].astype(str).tolist()
    names = sorted(set(a) | set(b) | {str(t) for t in (taxa or [])})
    index = {t: k for k, t in enumerate(names)}
    w = edge_weights(edges, weight)
    merged: dict[tuple[int, int], float] = {}
    for x, y, v in zip(a, b, w, strict=True):
        if x == y:
            continue
        key = (min(index[x], index[y]), max(index[x], index[y]))
        merged[key] = max(merged.get(key, 0.0), float(v))
    pairs = sorted(merged)
    graph = ig.Graph(n=len(names), edges=pairs)
    graph.vs["name"] = names
    graph.es["weight"] = [merged[e] for e in pairs]
    return graph


def _leiden(graph: ig.Graph, resolution: float, seed: int, weighted: bool = True) -> list[int]:
    with seeded(seed):
        part = graph.community_leiden(
            objective_function="modularity",
            weights="weight" if weighted and graph.ecount() else None,
            resolution=resolution,
            n_iterations=-1,
        )
    return list(part.membership)


def _seeds(seed: int, count: int) -> list[int]:
    return [int(s) for s in np.random.default_rng(seed).integers(0, 2**31 - 1, count)]


def leiden_partitions(
    graph: ig.Graph, n_partitions: int = 50, *, resolution: float = 1.0, seed: int = 42
) -> np.ndarray:
    if n_partitions < 1:
        raise ConfigError("C001", f"n_partitions must be >= 1: {n_partitions}")
    if resolution <= 0:
        raise ConfigError("C001", f"resolution must be > 0: {resolution}")
    runs = [_leiden(graph, resolution, s) for s in _seeds(seed, n_partitions)]
    return np.array(runs, dtype=int).reshape(n_partitions, graph.vcount())


def coassignment(partitions: np.ndarray) -> np.ndarray:
    parts = np.asarray(partitions)
    n = parts.shape[1]
    d = np.zeros((n, n))
    for row in parts:
        d += row[:, None] == row[None, :]
    return d / len(parts)


def _relabel(labels: Sequence[int] | np.ndarray, names: Sequence[str]) -> np.ndarray:
    labels = np.asarray(labels)
    groups: dict[int, list[int]] = {}
    for k, lab in enumerate(labels.tolist()):
        groups.setdefault(int(lab), []).append(k)
    ordered = sorted(groups.values(), key=lambda m: (-len(m), min(names[i] for i in m)))
    out = np.empty(len(labels), dtype=int)
    for new, members in enumerate(ordered, start=1):
        out[members] = new
    return out


def consensus_partition(
    partitions: np.ndarray,
    *,
    threshold: float = 0.5,
    resolution: float = 1.0,
    max_iter: int = 20,
    seed: int = 42,
) -> np.ndarray:
    if not 0.0 < threshold < 1.0:
        raise ConfigError("C001", f"consensus_threshold must be between 0 and 1: {threshold}")
    parts = np.asarray(partitions, dtype=int)
    n_runs, n = parts.shape
    current = parts
    for iteration in range(max_iter):
        d = coassignment(current)
        if np.all((d < 1e-12) | (d > 1 - 1e-12)):
            return current[0].copy()
        d[d < threshold] = 0.0
        np.fill_diagonal(d, 0.0)
        iu = np.triu_indices(n, 1)
        keep = d[iu] > 0
        graph = ig.Graph(n=n, edges=list(zip(iu[0][keep], iu[1][keep], strict=True)))
        graph.es["weight"] = d[iu][keep].tolist()
        current = np.array(
            [_leiden(graph, resolution, s) for s in _seeds(seed + iteration + 1, n_runs)]
        )
    return current[0].copy()


def _stability(membership: np.ndarray, d0: np.ndarray) -> np.ndarray:
    out = np.empty(len(membership))
    for i, m in enumerate(membership):
        mates = np.flatnonzero((membership == m) & (np.arange(len(membership)) != i))
        if len(mates):
            out[i] = d0[i, mates].mean()
        else:
            others = np.delete(d0[i], i)
            out[i] = 1.0 - (others.max() if len(others) else 0.0)
    return out


def node_roles(
    graph: ig.Graph,
    membership: Sequence[int] | np.ndarray,
    *,
    hub_z: float = HUB_Z,
    connector_p: float = CONNECTOR_P,
) -> pd.DataFrame:
    memb = np.asarray(membership, dtype=int)
    n = graph.vcount()
    adj = np.zeros((n, n))
    for (x, y), w in zip(graph.get_edgelist(), graph.es["weight"] or [], strict=True):
        adj[x, y] = adj[y, x] = w
    binary = (adj > 0).astype(float)
    degree = binary.sum(axis=1)
    labels = np.unique(memb)
    onehot = (memb[:, None] == labels[None, :]).astype(float)
    k_is = binary @ onehot
    within = k_is[np.arange(n), np.searchsorted(labels, memb)]
    z = np.zeros(n)
    for lab in labels:
        idx = memb == lab
        sd = within[idx].std()
        if sd > 0:
            z[idx] = (within[idx] - within[idx].mean()) / sd
    with np.errstate(invalid="ignore", divide="ignore"):
        participation = np.where(degree > 0, 1.0 - ((k_is / degree[:, None]) ** 2).sum(axis=1), 0.0)
    between = np.asarray(graph.betweenness(directed=False), dtype=float)
    if n > 2:
        between = 2.0 * between / ((n - 1) * (n - 2))
    close = np.asarray(graph.closeness(), dtype=float)
    hub = z >= hub_z
    conn = participation > connector_p
    role = np.where(
        hub & conn,
        "network_hub",
        np.where(hub, "module_hub", np.where(conn, "connector", "peripheral")),
    )
    frame = pd.DataFrame(
        {
            "taxon": graph.vs["name"],
            "module": memb,
            "degree": degree.astype(int),
            "strength": adj.sum(axis=1),
            "within_module_z": z,
            "participation": participation,
            "betweenness": between,
            "closeness": close,
            "role": role,
            "keystone_candidate": role != "peripheral",
        }
    )
    frame = frame.sort_values(
        ["module", "within_module_z", "degree", "taxon"], ascending=[True, False, False, True]
    )
    return frame.reset_index(drop=True)[CENTRALITY_COLUMNS]


def _null_modularity(
    graph: ig.Graph, resolution: float, n_starts: int, seed: int, weighted: bool
) -> float:
    h = graph.copy()
    weights = list(graph.es["weight"])
    with seeded(seed):
        h.rewire(n=10 * max(h.ecount(), 1))
    rng = np.random.default_rng(seed)
    h.es["weight"] = [weights[k] for k in rng.permutation(len(weights))]
    best = -np.inf
    for s in _seeds(seed, n_starts):
        memb = _leiden(h, resolution, s, weighted)
        best = max(best, h.modularity(memb, weights="weight" if weighted else None))
    return float(best)


def modularity_test(
    graph: ig.Graph,
    *,
    n_random: int = 100,
    n_starts: int = 10,
    resolution: float = 1.0,
    weighted: bool = True,
    seed: int = 42,
    n_jobs: int = 1,
) -> tuple[float, np.ndarray]:
    if n_random < 1 or n_starts < 1:
        raise ConfigError("C001", f"n_random and n_starts must be >= 1: {n_random}, {n_starts}")
    w = "weight" if weighted else None
    observed = max(
        graph.modularity(_leiden(graph, resolution, s, weighted), weights=w)
        for s in _seeds(seed, n_starts)
    )
    seeds = _seeds(seed + 1, n_random)
    null = Parallel(n_jobs=n_jobs)(
        delayed(_null_modularity)(graph, resolution, n_starts, s, weighted) for s in seeds
    )
    return float(observed), np.asarray(null, dtype=float)


def _taxonomy(members: Sequence[str], lineage: pd.Series) -> tuple[str, str, float]:
    paths: list[list[tuple[str, str]]] = []
    for text in lineage_of(members, lineage):
        path: list[tuple[str, str]] = []
        for pos, raw in enumerate(str(text).split(";")):
            raw = raw.strip()
            prefix, _, name = raw.partition("__") if "__" in raw else ("", "", raw)
            name = name.strip()
            if name.lower() in UNINFORMATIVE:
                break
            rank = RANK_NAMES.get(prefix.strip().lower()) or (
                POSITION_NAMES[pos] if pos < len(POSITION_NAMES) else f"level_{pos + 1}"
            )
            path.append((rank, name))
        paths.append(path)
    total = len(members)
    depth = max((len(p) for p in paths), default=0)
    for d in range(depth, 0, -1):
        counts = Counter(tuple(p[:d]) for p in paths if len(p) >= d)
        prefix_, count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if count / total >= MAJORITY:
            rank, name = prefix_[-1]
            return name, rank, count / total
    return "mixed", "", 0.0


def module_summary(
    graph: ig.Graph,
    modules: pd.DataFrame,
    centrality: pd.DataFrame,
    *,
    lineage: pd.Series | None = None,
    top: int = 3,
) -> pd.DataFrame:
    module_of = {str(t): int(m) for t, m in zip(modules["taxon"], modules["module"], strict=True)}
    names = graph.vs["name"]
    internal: Counter[int] = Counter()
    external: Counter[int] = Counter()
    for x, y in graph.get_edgelist():
        mx, my = module_of[names[x]], module_of[names[y]]
        if mx == my:
            internal[mx] += 1
        else:
            external[mx] += 1
            external[my] += 1
    rows = []
    for mod in sorted(int(m) for m in modules["module"].unique()):
        members = modules[modules["module"] == mod]
        taxa = members["taxon"].tolist()
        size = len(taxa)
        cent = centrality[centrality["module"] == mod]
        ranked = cent.sort_values(
            ["degree", "within_module_z", "taxon"], ascending=[False, False, True]
        )
        dominant, rank, share = ("", "", float("nan"))
        if lineage is not None:
            dominant, rank, share = _taxonomy(taxa, lineage)
        rows.append(
            {
                "module": mod,
                "n_taxa": size,
                "internal_edges": internal[mod],
                "external_edges": external[mod],
                "density": internal[mod] / (size * (size - 1) / 2) if size > 1 else 0.0,
                "mean_stability": float(members["consensus_stability"].mean()),
                "keystone_candidates": int(cent["keystone_candidate"].sum()),
                "top_taxa": " | ".join(ranked["taxon"].head(top)),
                "dominant_taxon": dominant,
                "dominant_rank": rank,
                "dominant_share": share,
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _empty(columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({c: [] for c in columns})


def find_modules(
    edges: pd.DataFrame,
    *,
    edge_set: str = "conditional",
    weight: str = "frequency",
    positive_only: bool = False,
    n_partitions: int = 50,
    consensus_threshold: float = 0.5,
    resolution: float = 1.0,
    n_random: int = 100,
    n_starts: int = 10,
    alpha: float = 0.05,
    hub_z: float = HUB_Z,
    connector_p: float = CONNECTOR_P,
    lineage: pd.Series | None = None,
    top: int = 3,
    seed: int = 42,
    n_jobs: int = 1,
) -> ModuleResult:
    if not 0 < alpha < 1:
        raise ConfigError("C001", f"alpha must be between 0 and 1: {alpha}")
    subset = edge_subset(edges, edge_set, positive_only=positive_only)
    params: dict[str, object] = {
        "edge_set": edge_set,
        "weight": weight,
        "positive_only": positive_only,
        "n_partitions": n_partitions,
        "consensus_threshold": consensus_threshold,
        "resolution": resolution,
        "n_random": n_random,
        "n_starts": n_starts,
        "hub_z": hub_z,
        "connector_p": connector_p,
        "seed": seed,
        "igraph_version": ig.__version__,
    }
    graph = build_graph(subset, weight=weight)
    if graph.ecount() < MIN_EDGES:
        notice = Notice(
            "W303",
            f"only {graph.ecount()} {edge_set} edge(s); modules need at least {MIN_EDGES} "
            "and were not computed",
        )
        return ModuleResult(
            _empty(MODULE_COLUMNS),
            _empty(CENTRALITY_COLUMNS),
            _empty(SUMMARY_COLUMNS),
            _empty(MODULARITY_COLUMNS),
            params,
            [notice],
        )
    names = list(graph.vs["name"])
    weighted = weight != "none"
    partitions = leiden_partitions(graph, n_partitions, resolution=resolution, seed=seed)
    d0 = coassignment(partitions)
    labels = consensus_partition(
        partitions, threshold=consensus_threshold, resolution=resolution, seed=seed
    )
    membership = _relabel(labels, names)
    modules = pd.DataFrame(
        {"taxon": names, "module": membership, "consensus_stability": _stability(membership, d0)}
    )
    modules = modules.sort_values(["module", "taxon"]).reset_index(drop=True)
    centrality = node_roles(graph, membership, hub_z=hub_z, connector_p=connector_p)
    summary = module_summary(graph, modules, centrality, lineage=lineage, top=top)

    w = "weight" if weighted else None
    q_consensus = graph.modularity(membership.tolist(), weights=w)
    q_best, null = modularity_test(
        graph,
        n_random=n_random,
        n_starts=n_starts,
        resolution=resolution,
        weighted=weighted,
        seed=seed,
        n_jobs=n_jobs,
    )
    sd = float(null.std(ddof=1)) if len(null) > 1 else float("nan")
    z = (q_best - null.mean()) / sd if sd and sd > 0 else float("nan")
    p_value = (1 + int((null >= q_best).sum())) / (1 + len(null))
    test = pd.DataFrame(
        [
            {
                "edge_set": edge_set,
                "weight": weight,
                "n_nodes": graph.vcount(),
                "n_edges": graph.ecount(),
                "n_modules": int(membership.max()),
                "modularity": float(q_consensus),
                "modularity_best": q_best,
                "null_mean": float(null.mean()),
                "null_sd": sd,
                "z_score": float(z),
                "p_value": p_value,
                "n_random": len(null),
            }
        ],
        columns=MODULARITY_COLUMNS,
    )
    notices: list[Notice] = []
    if p_value >= alpha:
        notices.append(
            Notice(
                "W303",
                f"modularity {q_best:.3f} is not above degree-preserving random graphs "
                f"(mean {null.mean():.3f}, p = {p_value:.3g}); read the modules with caution",
            )
        )
    return ModuleResult(modules, centrality, summary, test, params, notices)
