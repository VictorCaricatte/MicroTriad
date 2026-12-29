from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd

from microtriad.network import CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED, classify_edges
from microtriad.preprocess import clr, filter_prevalence
from microtriad.simulate import simulate

BASE: dict[str, Any] = {"n": 200, "effect": 2.0}
SCENARIOS: dict[str, dict[str, Any]] = {
    "base (linear)": {},
    "unimodal": {"response": "unimodal"},
    "threshold": {"response": "threshold"},
    "error sd 0.5": {"measurement_error": 0.5},
    "error sd 1.0": {"measurement_error": 1.0},
    "omitted 1": {"hidden_effect": 1.0},
    "omitted 2": {"hidden_effect": 2.0},
    "omitted 2, no ph effect": {"hidden_effect": 2.0, "effect": 0.0},
}


METHODS = ("linear", "spline", "latent", "spline+latent", "corrected", "corrected+latent")


def method_options(method: str, measurement_error: float) -> dict[str, Any]:
    options: dict[str, Any] = {"response": "spline" if "spline" in method else "linear"}
    options["latent_factors"] = "auto" if "latent" in method else 0
    if "corrected" in method:
        options["error_sd"] = [measurement_error, 0.0]
    return options


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def run_one(
    name: str,
    rep: int,
    subsamples: int,
    jobs: int,
    effect: float,
    method: str = "linear",
    n: int = BASE["n"],
) -> dict[str, object]:
    scenario = {**BASE, "n": n, "effect": effect, **SCENARIOS[name]}
    sim = simulate(seed=rep, **scenario)
    counts, _ = filter_prevalence(sim.counts)
    kept = set(counts.columns)

    def present(pairs: frozenset[tuple[str, str]]) -> set[tuple[str, str]]:
        return {e for e in pairs if e[0] in kept and e[1] in kept}

    truth, ph_pairs, hidden_pairs = (
        present(sim.true_edges),
        present(sim.env_pairs),
        present(sim.hidden_pairs) - present(sim.env_pairs),
    )
    start = time.perf_counter()
    res = classify_edges(
        clr(counts),
        sim.environment,
        n_subsamples=subsamples,
        n_jobs=jobs,
        **method_options(method, scenario.get("measurement_error", 0.0)),
    )
    seconds = time.perf_counter() - start
    e = res.edges
    pairs = list(zip(e.taxon_a, e.taxon_b, strict=True))
    marg = {q for q, f in zip(pairs, e.freq_marginal, strict=True) if f >= 0.8}
    cond = {q for q, c in zip(pairs, e.edge_class, strict=True) if c == CONDITIONAL}
    med = {q for q, c in zip(pairs, e.edge_class, strict=True) if c == ENV_MEDIATED}
    lat = {q for q, c in zip(pairs, e.edge_class, strict=True) if c == LATENT_MEDIATED}
    return {
        "scenario": name,
        "method": method,
        "n": n,
        "effect": effect,
        "rep": rep,
        "precision_marginal": _ratio(len(marg & truth), len(marg)),
        "precision_conditional": _ratio(len(cond & truth), len(cond)),
        "sensitivity_conditional": _ratio(len(cond & truth), len(truth)),
        "conditional_edges": len(cond),
        "leak_ph": len(cond & ph_pairs),
        "leak_hidden": len(cond & hidden_pairs),
        "mediated": len(med),
        "mediated_from_ph": _ratio(len(med & ph_pairs), len(med)),
        "fdr_estimated": res.params.get("fdr_conditional", float("nan")),
        "latent_factors": res.params["latent_factors"],
        "latent_mediated": len(lat),
        "latent_from_hidden": _ratio(len(lat & hidden_pairs), len(lat)),
        "stable": res.marginal.stable and res.conditional.stable,
        "seconds": round(seconds, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stress scenarios: where conditioning on the measured environment fails."
    )
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument("--n", type=int, default=BASE["n"], help="samples per data set")
    parser.add_argument(
        "--effect", type=float, default=BASE["effect"], help="ph effect of the base scenario"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["linear"],
        choices=METHODS,
        help="how the method removes the environment",
    )
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--subsamples", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/stress.tsv"))
    args = parser.parse_args()

    rows = []
    for method in args.methods:
        for name in args.scenarios:
            for rep in range(args.reps):
                rows.append(
                    run_one(name, rep, args.subsamples, args.jobs, args.effect, method, args.n)
                )
                print(f"{method} | {name} rep={rep} ok", flush=True)
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False, float_format="%.4f")

    metrics = [
        "precision_marginal",
        "precision_conditional",
        "sensitivity_conditional",
        "conditional_edges",
        "leak_ph",
        "leak_hidden",
        "mediated",
        "mediated_from_ph",
        "latent_factors",
        "latent_mediated",
        "latent_from_hidden",
    ]
    summary = table.groupby(["method", "scenario"], sort=False)[metrics].mean().round(2)
    print(summary.to_string())
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.tsv"), sep="\t")


if __name__ == "__main__":
    main()
