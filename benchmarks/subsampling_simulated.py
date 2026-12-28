from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from microtriad.network import CONDITIONAL, classify_edges
from microtriad.preprocess import clr, filter_prevalence
from microtriad.simulate import simulate

SCENARIOS = [(40, 0.0), (40, 2.0), (120, 0.0), (120, 2.0)]


def run_one(p: int, hidden: float, rep: int, scheme: str, subsamples: int, jobs: int) -> dict:
    sim = simulate(n=150, p=p, edges=p, responders=p // 3, hidden_effect=hidden, seed=300 + rep)
    counts, _ = filter_prevalence(sim.counts)
    res = classify_edges(
        clr(counts),
        sim.environment,
        n_subsamples=subsamples,
        latent_factors="auto",
        n_jobs=jobs,
        attribution=False,
        seed=rep,
        subsampling=scheme,  # type: ignore[arg-type]
    )
    e = res.edges[res.edges["edge_class"] == CONDITIONAL]
    called = {tuple(sorted(t)) for t in zip(e.taxon_a, e.taxon_b, strict=True)}
    hits = len(called & sim.true_edges)
    return {
        "p": p,
        "hidden_effect": hidden,
        "rep": rep,
        "subsampling": scheme,
        "called": len(called),
        "true_fdr": 1 - hits / len(called) if called else 0.0,
        "sensitivity": hits / len(sim.true_edges),
        "estimated_fdr": res.params.get("fdr_conditional"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="StARS vs complementary-pairs subsampling")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--subsamples", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/subsampling.tsv"))
    args = parser.parse_args()
    rows = [
        run_one(p, hidden, rep, scheme, args.subsamples, args.jobs)
        for p, hidden in SCENARIOS
        for rep in range(args.reps)
        for scheme in ("stars", "complementary")
    ]
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False)
    summary = table.groupby(["p", "hidden_effect", "subsampling"])[
        ["called", "true_fdr", "sensitivity", "estimated_fdr"]
    ].mean()
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
