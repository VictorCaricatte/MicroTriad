from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from microtriad.network import CONDITIONAL, ENV_MEDIATED, classify_edges
from microtriad.preprocess import clr, filter_prevalence
from microtriad.simulate import simulate


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def run_one(n: int, effect: float, rep: int, subsamples: int, jobs: int) -> dict[str, object]:
    sim = simulate(n=n, effect=effect, seed=rep)
    counts, _ = filter_prevalence(sim.counts)
    kept = set(counts.columns)
    truth = {e for e in sim.true_edges if e[0] in kept and e[1] in kept}
    start = time.perf_counter()
    res = classify_edges(
        clr(counts), sim.environment, n_subsamples=subsamples, latent_factors=0, n_jobs=jobs
    )
    seconds = time.perf_counter() - start
    e = res.edges
    pairs = list(zip(e.taxon_a, e.taxon_b, strict=True))
    marg = {q for q, f in zip(pairs, e.freq_marginal, strict=True) if f >= 0.8}
    cond = {q for q, c in zip(pairs, e.edge_class, strict=True) if c == CONDITIONAL}
    med = {q for q, c in zip(pairs, e.edge_class, strict=True) if c == ENV_MEDIATED}
    responders = set(sim.responders)
    med_ok = sum(a in responders and b in responders for a, b in med)
    return {
        "n": n,
        "effect": effect,
        "rep": rep,
        "precision_marginal": _ratio(len(marg & truth), len(marg)),
        "precision_conditional": _ratio(len(cond & truth), len(cond)),
        "sensitivity_marginal": _ratio(len(marg & truth), len(truth)),
        "sensitivity_conditional": _ratio(len(cond & truth), len(truth)),
        "mediated": len(med),
        "mediated_between_responders": _ratio(med_ok, len(med)),
        "lambda_marginal": res.marginal.lambda_,
        "lambda_conditional": res.conditional.lambda_,
        "stable": res.marginal.stable and res.conditional.stable,
        "seconds": round(seconds, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precision and sensitivity of the networks on simulated data."
    )
    parser.add_argument("--n", type=int, nargs="+", default=[200])
    parser.add_argument("--effects", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--subsamples", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/sweep.tsv"))
    args = parser.parse_args()

    rows = []
    for n in args.n:
        for effect in args.effects:
            for rep in range(args.reps):
                rows.append(run_one(n, effect, rep, args.subsamples, args.jobs))
                print(f"n={n} effect={effect} rep={rep} ok", flush=True)
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False, float_format="%.4f")

    metrics = [
        "precision_marginal",
        "precision_conditional",
        "sensitivity_marginal",
        "sensitivity_conditional",
        "mediated_between_responders",
        "seconds",
    ]
    summary = table.groupby(["n", "effect"])[metrics].mean().round(2)
    print(summary.to_string())
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.tsv"), sep="\t")


if __name__ == "__main__":
    main()
