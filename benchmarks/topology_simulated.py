from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from microtriad.design.topology import simulate_topology
from microtriad.network import CONDITIONAL, LATENT_MEDIATED, classify_edges
from microtriad.network.modules import find_modules
from microtriad.network.stability import condition, count_latent_factors
from microtriad.preprocess import clr

DESCRIPTION = (
    "Topology benchmark: random, modular and scale-free networks with no hidden factor. "
    "Counts the latent factors found by parallel analysis (truth 0) and measures how "
    "well Leiden modules on the estimated conditional network recover the planted blocks "
    "(adjusted Rand index)."
)
SCENARIOS: dict[str, dict[str, Any]] = {
    "random": {"topology": "random"},
    "modular": {"topology": "modular"},
    "modular_positive": {"topology": "modular", "positive_fraction": 1.0},
    "scale_free": {"topology": "scale_free", "attachment": 2},
}


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def _ari(modules: pd.DataFrame, blocks: pd.Series) -> float:
    found = dict(zip(modules["taxon"], modules["module"], strict=True))
    taxa = list(blocks.index)
    labels = [found.get(t, -1 - k) for k, t in enumerate(taxa)]
    return float(adjusted_rand_score(blocks.to_numpy(), labels))


def _edge_table(pairs: set[tuple[str, str]]) -> pd.DataFrame:
    rows = sorted(pairs)
    return pd.DataFrame(
        {
            "taxon_a": [a for a, _ in rows],
            "taxon_b": [b for _, b in rows],
            "edge_class": CONDITIONAL,
            "freq_conditional": 1.0,
        }
    )


def run_one(
    scenario: str,
    n: int,
    p: int,
    rep: int,
    strength: float,
    edges_per_taxon: float,
    subsamples: int,
    jobs: int,
    network: bool,
) -> dict[str, object]:
    options = dict(SCENARIOS[scenario])
    data = simulate_topology(
        n,
        p,
        n_edges=round(edges_per_taxon * p),
        n_blocks=max(2, p // 10),
        strength=strength,
        responders=p // 4,
        seed=rep,
        **options,
    )
    z = clr(data.counts)
    env = data.environment.to_numpy()
    eig = float(np.linalg.eigvalsh(data.network.correlation).max())
    row: dict[str, object] = {
        "scenario": scenario,
        "n": n,
        "p": p,
        "rep": rep,
        "strength": round(data.network.strength, 4),
        "true_edges": len(data.true_edges),
        "top_eigenvalue": round(eig, 3),
        "latent_factors": count_latent_factors(condition(z.to_numpy(), env), seed=rep),
    }
    modular = options["topology"] == "modular"
    oracle = find_modules(_edge_table(set(data.true_edges)), weight="none", n_random=20, seed=rep)
    row["ari_true_graph"] = _ari(oracle.modules, data.blocks) if modular else float("nan")
    if not network:
        return row
    start = time.perf_counter()
    res = classify_edges(
        z,
        data.environment,
        n_subsamples=subsamples,
        n_jobs=jobs,
        attribution=False,
        fdr_null_sets=0,
        seed=rep,
    )
    e = res.edges
    pairs = list(zip(e.taxon_a, e.taxon_b, strict=True))
    cond = {q for q, c in zip(pairs, e.edge_class, strict=True) if c == CONDITIONAL}
    truth = set(data.true_edges)
    found = find_modules(e, n_random=50, seed=rep)
    test = found.modularity
    row.update(
        {
            "pipeline_latent_factors": res.params["latent_factors"],
            "latent_mediated": int((e.edge_class == LATENT_MEDIATED).sum()),
            "conditional_edges": len(cond),
            "precision_conditional": _ratio(len(cond & truth), len(cond)),
            "sensitivity_conditional": _ratio(len(cond & truth), len(truth)),
            "n_modules": int(test["n_modules"].iloc[0]) if len(test) else 0,
            "modularity_z": float(test["z_score"].iloc[0]) if len(test) else float("nan"),
            "modularity_p": float(test["p_value"].iloc[0]) if len(test) else float("nan"),
            "ari_estimated": _ari(found.modules, data.blocks) if modular else float("nan"),
            "seconds": round(time.perf_counter() - start, 1),
        }
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument("--n", nargs="+", type=int, default=[100, 200], help="sample sizes")
    parser.add_argument("--p", nargs="+", type=int, default=[40, 120], help="numbers of taxa")
    parser.add_argument("--reps", type=int, default=3, help="data sets per cell")
    parser.add_argument("--strength", type=float, default=0.2, help="edge partial correlation")
    parser.add_argument(
        "--edges-per-taxon", type=float, default=2.0, help="true edges / taxa (random, modular)"
    )
    parser.add_argument("--subsamples", type=int, default=50, help="StARS subsamples")
    parser.add_argument("--jobs", type=int, default=1, help="processes inside each network fit")
    parser.add_argument("--workers", type=int, default=1, help="data sets fitted in parallel")
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="only count latent factors; skip network inference and module recovery",
    )
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/topology.tsv"))
    args = parser.parse_args()

    tasks = [
        (s, n, p, r)
        for s in args.scenarios
        for p in args.p
        for n in args.n
        for r in range(args.reps)
    ]
    rows = Parallel(n_jobs=args.workers, verbose=5)(
        delayed(run_one)(
            s,
            n,
            p,
            r,
            args.strength,
            args.edges_per_taxon,
            args.subsamples,
            args.jobs,
            not args.no_network,
        )
        for s, n, p, r in tasks
    )
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False, float_format="%.4f")
    metrics = [
        c
        for c in [
            "strength",
            "top_eigenvalue",
            "latent_factors",
            "pipeline_latent_factors",
            "latent_mediated",
            "precision_conditional",
            "sensitivity_conditional",
            "n_modules",
            "modularity_z",
            "ari_true_graph",
            "ari_estimated",
        ]
        if c in table.columns
    ]
    summary = table.groupby(["scenario", "p", "n"], sort=False)[metrics].mean().round(2)
    pd.set_option("display.width", 200)
    print(summary.to_string())
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.tsv"), sep="\t")


if __name__ == "__main__":
    main()
