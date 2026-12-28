from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.differential import differential_abundance, simulate_differential

SCENARIOS: dict[str, dict[str, Any]] = {
    "null": {"prop_da": 0.0},
    "balanced": {"prop_da": 0.1, "prop_up": 0.5},
    "unbalanced 90% up": {"prop_da": 0.2, "prop_up": 0.9},
    "small n=20": {"n_samples": 20, "prop_da": 0.1, "prop_up": 0.5},
    "weak effect": {"prop_da": 0.1, "prop_up": 0.5, "log2_fc": 1.0},
    "continuous x": {"prop_da": 0.1, "prop_up": 0.7, "variable": "x"},
}
CONSENSUS = "consensus (>=2)"


def _metrics(called: set[str], truth: set[str], taxa: set[str]) -> dict[str, float]:
    tp = len(called & truth)
    return {
        "called": float(len(called)),
        "fdp": (len(called) - tp) / len(called) if called else 0.0,
        "power": tp / len(truth) if truth else float("nan"),
        "any_false": float(len(called - truth) > 0),
    }


def run_one(name: str, rep: int, n_taxa: int, mc: int, r_methods: list[str]) -> list[dict]:
    options = {"n_samples": 40, "n_taxa": n_taxa, **SCENARIOS[name]}
    sim = simulate_differential(seed=1000 + rep, **options)
    if options.get("variable") == "x":
        kw: dict[str, Any] = {"continuous": ["x"]}
    else:
        kw = {"group": "group", "reference": "control"}
    res = differential_abundance(
        sim.counts, sim.metadata, mc_samples=mc, r_methods=r_methods, seed=rep, **kw
    )
    taxa = set(res.results["taxon"])
    truth = set(sim.truth.index[sim.truth != 0]) & taxa
    rows = []
    for method, sub in res.results.groupby("method"):
        called = set(sub.loc[sub["significant"], "taxon"])
        null = sub[~sub["taxon"].isin(truth)]
        rows.append(
            {
                "scenario": name,
                "rep": rep,
                "method": method,
                "type1_p05": float((null["p_value"] < 0.05).mean()),
                **_metrics(called, truth, taxa),
            }
        )
    called = set(res.consensus.loc[res.consensus["consensus"], "taxon"])
    rows.append(
        {
            "scenario": name,
            "rep": rep,
            "method": CONSENSUS,
            "type1_p05": float("nan"),
            **_metrics(called, truth, taxa),
        }
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FDR, power and type-I error of the differential abundance methods and of "
        "their consensus on simulated compositional data with known truth."
    )
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--taxa", type=int, default=200)
    parser.add_argument("--mc", type=int, default=64, help="ALDEx2 Monte Carlo instances")
    parser.add_argument("--r", nargs="*", default=[], help="R methods to add (needs R)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--out", type=Path, default=Path("benchmarks/results/differential_abundance.tsv")
    )
    args = parser.parse_args()

    tasks = [(name, rep) for name in args.scenarios for rep in range(args.reps)]
    parts = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(name, rep, args.taxa, args.mc, args.r) for name, rep in tasks
    )
    table = pd.DataFrame([row for part in parts for row in part])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False, float_format="%.4f")
    summary = (
        table.groupby(["scenario", "method"], sort=False)[
            ["called", "fdp", "power", "type1_p05", "any_false"]
        ]
        .mean()
        .rename(columns={"fdp": "fdr", "any_false": "fwer"})
    )
    summary = summary.reindex(
        pd.MultiIndex.from_tuples(
            sorted(summary.index, key=lambda k: (args.scenarios.index(k[0]), k[1]))
        )
    )
    with pd.option_context("display.width", 200):
        print(summary.round(3).replace({np.nan: None}).to_string())
    summary.round(4).to_csv(args.out.with_name(args.out.stem + "_summary.tsv"), sep="\t")


if __name__ == "__main__":
    main()
