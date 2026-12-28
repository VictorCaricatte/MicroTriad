from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from microtriad.preprocess.contaminants import identify_contaminants

METHODS = ("frequency", "prevalence", "combined", "minimum", "either", "both")
THRESHOLDS = (0.1, 0.5)


@dataclass(frozen=True)
class Scenario:
    name: str
    n_samples: int = 60
    n_controls: int = 8
    n_true: int = 200
    n_contaminants: int = 20
    sample_dna: float = 5.0
    contaminant_dna: float = 0.1
    cross_talk: float = 0.0
    batches: int = 1


SCENARIOS = (
    Scenario("moderate_biomass"),
    Scenario("low_biomass", sample_dna=0.5),
    Scenario("few_controls", n_controls=3),
    Scenario("cross_talk_5pct", cross_talk=0.05),
    Scenario("two_batches", batches=2),
    Scenario("no_contaminants", n_contaminants=0, contaminant_dna=0.0, cross_talk=1.0),
)


@dataclass
class Simulated:
    counts: pd.DataFrame
    controls: pd.Series
    concentration: pd.Series
    batches: pd.Series
    contaminants: set[str]


def simulate_contaminated(sc: Scenario, seed: int) -> Simulated:
    rng = np.random.default_rng(seed)
    n, m, p_true, p_con = sc.n_samples, sc.n_controls, sc.n_true, sc.n_contaminants
    batch = np.arange(n + m) % sc.batches
    base = rng.lognormal(0.0, 2.0, p_true)
    prevalence = rng.uniform(0.2, 1.0, p_true)
    present = rng.random((n, p_true)) < prevalence
    q = base * rng.lognormal(0.0, 1.0, (n, p_true)) * present
    q = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-300)
    kits = rng.lognormal(0.0, 1.5, (sc.batches, max(p_con, 1)))[:, :p_con]
    kits = kits / np.maximum(kits.sum(axis=1, keepdims=True), 1e-300)
    kit = kits[batch]
    dna = rng.lognormal(np.log(sc.sample_dna), 1.0, n)
    reagent = sc.contaminant_dna * rng.lognormal(0.0, 0.2, n + m)
    total = dna + reagent[:n]
    mix = np.hstack([(dna / total)[:, None] * q, (reagent[:n] / total)[:, None] * kit[:n]])
    donor = rng.integers(0, n, m)
    control_mix = np.hstack([q[donor] * sc.cross_talk, kit[n:] * (1.0 - sc.cross_talk)])
    control_mix = control_mix / control_mix.sum(axis=1, keepdims=True)
    probs = np.vstack([mix, control_mix])
    depth = np.concatenate([rng.integers(10_000, 40_000, n), rng.integers(500, 5_000, m)])
    reads = np.vstack(
        [rng.multinomial(d, pr / pr.sum()) for d, pr in zip(depth, probs, strict=True)]
    )
    conc = np.maximum(np.concatenate([total, reagent[n:]]) * rng.lognormal(0.0, 0.1, n + m), 1e-3)
    samples = [f"S{i:03d}" for i in range(n)] + [f"NEG{i:02d}" for i in range(m)]
    taxa = [f"T{j:03d}" for j in range(p_true)] + [f"C{j:02d}" for j in range(p_con)]
    counts = pd.DataFrame(reads, index=samples, columns=taxa)
    return Simulated(
        counts=counts,
        controls=pd.Series([False] * n + [True] * m, index=samples),
        concentration=pd.Series(conc, index=samples),
        batches=pd.Series([f"b{b}" for b in batch], index=samples),
        contaminants={f"C{j:02d}" for j in range(p_con)},
    )


def evaluate(sc: Scenario, rep: int) -> list[dict[str, object]]:
    sim = simulate_contaminated(sc, seed=1000 + rep)
    observed = sim.counts.loc[~sim.controls.to_numpy()].sum(axis=0) > 0
    rows: list[dict[str, object]] = []
    for method in METHODS:
        for threshold in THRESHOLDS:
            table, _ = identify_contaminants(
                sim.counts,
                negative_controls=sim.controls,
                dna_concentration=sim.concentration,
                batches=sim.batches if sc.batches > 1 else None,
                method=method,
                threshold=threshold,
            )
            called = set(table.loc[table["contaminant"], "taxon"])
            truth = {t for t in sim.contaminants if observed[t]}
            true_taxa = set(observed.index[observed]) - sim.contaminants
            tp = len(called & truth)
            fp = len(called - sim.contaminants)
            rows.append(
                {
                    "scenario": sc.name,
                    "rep": rep,
                    "method": method,
                    "threshold": threshold,
                    "n_contaminants": len(truth),
                    "called": len(called),
                    "true_positives": tp,
                    "false_positives": fp,
                    "sensitivity": tp / len(truth) if truth else np.nan,
                    "precision": tp / len(called) if called else np.nan,
                    "false_positive_rate": fp / len(true_taxa) if true_taxa else np.nan,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sensitivity and precision of contaminant identification (frequency, "
        "prevalence and combined scores) on simulated communities with known reagent "
        "contaminants whose reads are inversely proportional to DNA concentration."
    )
    parser.add_argument("--reps", type=int, default=20, help="replicates per scenario")
    parser.add_argument(
        "--out", type=Path, default=Path("benchmarks/results/contaminants.tsv"), help="TSV path"
    )
    args = parser.parse_args()
    rows = [row for sc in SCENARIOS for rep in range(args.reps) for row in evaluate(sc, rep)]
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["scenario", "method", "threshold"], sort=False)
        .agg(
            n_contaminants=("n_contaminants", "mean"),
            called=("called", "mean"),
            sensitivity=("sensitivity", "mean"),
            precision=("precision", "mean"),
            false_positive_rate=("false_positive_rate", "mean"),
        )
        .reset_index()
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nreplicates per scenario: {args.reps}; written to {args.out}")


if __name__ == "__main__":
    main()
