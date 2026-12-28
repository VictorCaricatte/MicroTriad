"""Network fragility: nodes are removed at random or in order of degree or betweenness,
computed once or recomputed after each removal (Albert, Jeong & Barabási 2000;
Holme et al. 2002). After each removal the largest connected component and the global
efficiency (Latora & Marchiori 2001), both relative to the intact node count N, are
recorded; the robustness index is R = (1/N) Σ s(k/N) (Schneider et al. 2011). The
same analysis on conditional edges only and on all edges shows how much of the
apparent cohesion comes from environment- or latent-mediated edges. It describes the
estimated graph; it does not predict what removing a microbe from the environment
would do."""

from __future__ import annotations

from collections.abc import Sequence

import igraph as ig
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.errors import ConfigError
from microtriad.network.modules import EDGE_SETS, build_graph, edge_subset

STRATEGIES = ("random", "degree", "betweenness", "degree_recomputed", "betweenness_recomputed")
CURVE_COLUMNS = [
    "edge_set",
    "strategy",
    "repeat",
    "removed",
    "fraction_removed",
    "largest_component",
    "efficiency",
]
SUMMARY_COLUMNS = [
    "edge_set",
    "strategy",
    "n_nodes",
    "n_edges",
    "repeats",
    "robustness",
    "robustness_sd",
    "efficiency_robustness",
    "efficiency_robustness_sd",
    "fraction_to_halve",
]


def _state(graph: ig.Graph, total: int) -> tuple[float, float]:
    if graph.vcount() == 0:
        return 0.0, 0.0
    giant = max(graph.connected_components().sizes())
    if total < 2:
        return giant / total, 0.0
    harmonic = graph.harmonic_centrality(normalized=False)
    return giant / total, float(np.sum(harmonic)) / (total * (total - 1))


def _score(graph: ig.Graph, kind: str) -> np.ndarray:
    if kind == "degree":
        return np.asarray(graph.degree(), dtype=float)
    return np.asarray(graph.betweenness(directed=False), dtype=float)


def _pick(graph: ig.Graph, kind: str) -> int:
    score = _score(graph, kind)
    names = np.asarray(graph.vs["name"], dtype=object)
    best = np.flatnonzero(score == score.max())
    return int(best[np.argmin(names[best])])


def _static_order(graph: ig.Graph, kind: str) -> list[str]:
    score = _score(graph, kind)
    names = list(graph.vs["name"])
    return [names[k] for k in sorted(range(len(names)), key=lambda k: (-score[k], names[k]))]


def attack(graph: ig.Graph, strategy: str, order: Sequence[str] | None = None) -> np.ndarray:
    if strategy not in STRATEGIES:
        raise ConfigError("C001", f"unknown strategy '{strategy}'", f"use one of {STRATEGIES}.")
    total = graph.vcount()
    g = graph.copy()
    out = np.empty((total + 1, 2))
    out[0] = _state(g, total)
    if strategy.endswith("_recomputed"):
        kind = strategy.removesuffix("_recomputed")
        for k in range(1, total + 1):
            g.delete_vertices(_pick(g, kind))
            out[k] = _state(g, total)
        return out
    if order is None:
        if strategy == "random":
            raise ConfigError("C001", "random removal needs an order")
        order = _static_order(graph, strategy)
    for k, name in enumerate(order, start=1):
        g.delete_vertices(g.vs.find(name=name).index)
        out[k] = _state(g, total)
    return out


def _random_curve(graph: ig.Graph, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    names = list(graph.vs["name"])
    return attack(graph, "random", [names[k] for k in rng.permutation(len(names))])


def _robustness(curve: np.ndarray) -> float:
    return float(curve[1:].mean()) if len(curve) > 1 else float("nan")


def _halve(fractions: np.ndarray, lcc: np.ndarray) -> float:
    below = np.flatnonzero(lcc <= lcc[0] / 2)
    return float(fractions[below[0]]) if len(below) else float("nan")


def fragility(
    edges: pd.DataFrame,
    *,
    edge_sets: Sequence[str] = ("conditional", "all"),
    strategies: Sequence[str] = STRATEGIES,
    n_repeats: int = 100,
    taxa: Sequence[str] | None = None,
    seed: int = 42,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if n_repeats < 1:
        raise ConfigError("C001", f"n_repeats must be >= 1: {n_repeats}")
    for name in edge_sets:
        if name not in EDGE_SETS:
            raise ConfigError("C001", f"unknown edge set '{name}'", f"use one of {EDGE_SETS}.")
    for name in strategies:
        if name not in STRATEGIES:
            raise ConfigError("C001", f"unknown strategy '{name}'", f"use one of {STRATEGIES}.")
    universe = sorted(
        {str(t) for t in edges["taxon_a"]}
        | {str(t) for t in edges["taxon_b"]}
        | {str(t) for t in (taxa or [])}
    )
    curves: list[pd.DataFrame] = []
    summary: list[dict[str, object]] = []
    seeds = [int(s) for s in np.random.default_rng(seed).integers(0, 2**31 - 1, n_repeats)]
    for edge_set in edge_sets:
        graph = build_graph(edge_subset(edges, edge_set), weight="none", taxa=universe)
        total = graph.vcount()
        fractions = np.arange(total + 1) / max(total, 1)
        for strategy in strategies:
            if strategy == "random":
                runs = Parallel(n_jobs=n_jobs)(delayed(_random_curve)(graph, s) for s in seeds)
            else:
                runs = [attack(graph, strategy)]
            for rep, curve in enumerate(runs):
                curves.append(
                    pd.DataFrame(
                        {
                            "edge_set": edge_set,
                            "strategy": strategy,
                            "repeat": rep,
                            "removed": np.arange(total + 1),
                            "fraction_removed": fractions,
                            "largest_component": curve[:, 0],
                            "efficiency": curve[:, 1],
                        }
                    )
                )
            r_lcc = np.array([_robustness(c[:, 0]) for c in runs])
            r_eff = np.array([_robustness(c[:, 1]) for c in runs])
            mean_lcc = np.mean([c[:, 0] for c in runs], axis=0)
            summary.append(
                {
                    "edge_set": edge_set,
                    "strategy": strategy,
                    "n_nodes": total,
                    "n_edges": graph.ecount(),
                    "repeats": len(runs),
                    "robustness": float(r_lcc.mean()),
                    "robustness_sd": float(r_lcc.std(ddof=1)) if len(runs) > 1 else 0.0,
                    "efficiency_robustness": float(r_eff.mean()),
                    "efficiency_robustness_sd": float(r_eff.std(ddof=1)) if len(runs) > 1 else 0.0,
                    "fraction_to_halve": _halve(fractions, mean_lcc),
                }
            )
    curve_frame = (
        pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=CURVE_COLUMNS)
    )
    return curve_frame[CURVE_COLUMNS], pd.DataFrame(summary, columns=SUMMARY_COLUMNS)
