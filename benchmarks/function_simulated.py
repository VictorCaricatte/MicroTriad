from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.function import (
    ASSOCIATED,
    BOTH,
    function_layer,
    naive_association,
    simulate_function,
)

SCENARIOS = [
    (50, 0.3, 0),
    (50, 0.6, 0),
    (100, 0.3, 0),
    (100, 0.6, 0),
    (100, 0.6, 4),
    (100, 0.6, 8),
]
ALPHA = 0.05


def _metrics(called: pd.Series, truth: pd.DataFrame) -> dict[str, float]:
    true = truth["associated"].to_numpy()
    pure = (truth["carrier"] & ~truth["associated"]).to_numpy()
    focal_pure = pure & truth["focal"].to_numpy()
    leak = focal_pure & truth["hidden"].to_numpy()
    null = (~truth["carrier"] & ~truth["associated"]).to_numpy()
    c = called.to_numpy()
    n_called = int(c.sum())
    return {
        "called": n_called,
        "fdr": float((c & ~true).sum() / n_called) if n_called else 0.0,
        "power": float((c & true).sum() / max(true.sum(), 1)),
        "carrier_called": float(c[pure].mean()) if pure.any() else np.nan,
        "focal_carrier_called": float(c[focal_pure].mean()) if focal_pure.any() else np.nan,
        "hidden_carrier_called": float(c[leak].mean()) if leak.any() else np.nan,
        "null_called": float(c[null].mean()) if null.any() else np.nan,
    }


def run_one(n: int, effect: float, hidden: int, rep: int) -> list[dict]:
    sim = simulate_function(n=n, effect=effect, hidden_taxa=hidden, seed=1000 + rep)
    res = function_layer(sim.counts, sim.table, sim.environment, keep_all=True, alpha=ALPHA)
    naive = naive_association(sim.counts, sim.table, sim.environment)
    unconditioned = naive_association(sim.counts, sim.table, None)
    key = ["taxon", "function"]
    tf = res.taxon_function.merge(sim.truth, on=key, suffixes=("", "_true"))
    truth = tf.drop(columns=["carrier"]).rename(columns={"carrier_true": "carrier"})
    nv = naive.merge(sim.truth, on=key)
    nu = unconditioned.merge(sim.truth, on=key)
    base = {"n": n, "effect": effect, "hidden_taxa": hidden, "rep": rep}
    out = [
        {**base, "method": "naive_unconditioned", **_metrics(nu["q_value"] < ALPHA, nu)},
        {**base, "method": "naive", **_metrics(nv["q_value"] < ALPHA, nv)},
        {**base, "method": "without_taxon", **_metrics(tf["q_value"] < ALPHA, truth)},
        {
            **base,
            "method": "without_taxon_classified",
            **_metrics(tf["q_value_without_unclassified"] < ALPHA, truth),
        },
        {
            **base,
            "method": "microtriad_outcome",
            **_metrics(tf["outcome"].isin([ASSOCIATED, BOTH]), truth),
        },
    ]
    carrier_ok = float((tf["carrier"] == tf["carrier_true"]).mean())
    for row in out:
        row["carrier_flag_accuracy"] = carrier_ok
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Function layer without circularity versus the naive taxon-function test"
    )
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/function.tsv"))
    args = parser.parse_args()
    tasks = [(n, e, h, r) for n, e, h in SCENARIOS for r in range(args.reps)]
    results = Parallel(n_jobs=args.jobs)(delayed(run_one)(*t) for t in tasks)
    frame = pd.DataFrame([row for rows in results for row in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, sep="\t", index=False, float_format="%.4f")
    cols = [
        "called",
        "fdr",
        "power",
        "carrier_called",
        "focal_carrier_called",
        "hidden_carrier_called",
        "null_called",
    ]
    summary = frame.groupby(["n", "effect", "hidden_taxa", "method"], sort=False)[cols].mean()
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    print(f"carrier flag accuracy: {frame['carrier_flag_accuracy'].mean():.4f}")


if __name__ == "__main__":
    main()
