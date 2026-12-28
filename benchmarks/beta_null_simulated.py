"""False-positive rate of PERMANOVA and of the dispersion test under simulated null hypotheses,
with free permutation, permutation within blocks and permutation of whole blocks."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from microtriad.diversity.beta import beta_distance
from microtriad.diversity.permanova import permanova

DESCRIPTION = (
    "False-positive rate of PERMANOVA and of the dispersion test under simulated null "
    "hypotheses (no effect of the tested variable), with and without blocks."
)
SCENARIOS: dict[str, str] = {
    "groups_free": "two balanced groups, independent samples",
    "continuous_free": "continuous predictor, independent samples",
    "within_block_confounded": (
        "binary predictor varying within blocks, unbalanced across blocks, strong block effect"
    ),
    "block_level": "predictor constant within blocks (block-level), random block effect",
}
METRICS = ("aitchison", "bray_curtis")


def simulate_counts(
    rng: np.random.Generator,
    n: int,
    n_taxa: int,
    block: np.ndarray | None,
    block_sd: float,
    depth: int,
) -> pd.DataFrame:
    base = rng.normal(0.0, 1.5, n_taxa)
    logits = base + rng.normal(0.0, 1.0, (n, n_taxa))
    if block is not None:
        shifts = rng.normal(0.0, block_sd, (int(block.max()) + 1, n_taxa))
        logits = logits + shifts[block]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    counts = np.array([rng.multinomial(depth, p) for p in prob])
    return pd.DataFrame(
        counts,
        index=[f"S{i:03d}" for i in range(n)],
        columns=[f"T{j:03d}" for j in range(n_taxa)],
    )


def design_for(
    scenario: str, rng: np.random.Generator, n: int, n_blocks: int
) -> tuple[pd.DataFrame, np.ndarray | None]:
    if scenario == "groups_free":
        x = np.array(["a", "b"] * (n // 2) + ["a"] * (n % 2), dtype=object)
        return pd.DataFrame({"x": rng.permutation(x)}), None
    if scenario == "continuous_free":
        return pd.DataFrame({"x": rng.normal(size=n)}), None
    block = np.repeat(np.arange(n_blocks), int(np.ceil(n / n_blocks)))[:n]
    if scenario == "within_block_confounded":
        share = np.where(np.arange(n_blocks) < n_blocks // 2, 0.8, 0.2)
        labels = np.empty(n, dtype=object)
        for b in range(n_blocks):
            idx = np.flatnonzero(block == b)
            k = round(float(share[b]) * len(idx))
            labels[idx] = rng.permutation(["t"] * k + ["c"] * (len(idx) - k))
        return pd.DataFrame({"x": labels}), block
    treated = rng.permutation(np.arange(n_blocks) < n_blocks // 2)
    return pd.DataFrame({"x": np.where(treated[block], "t", "c").astype(object)}), block


def run_one(scenario: str, rep: int, args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = np.random.default_rng([args.seed, rep, list(SCENARIOS).index(scenario)])
    meta, block = design_for(scenario, rng, args.samples, args.blocks)
    counts = simulate_counts(rng, args.samples, args.taxa, block, args.block_sd, args.depth)
    meta.index = counts.index
    rows = []
    for metric in METRICS:
        dist = beta_distance(counts, metric)
        schemes: list[tuple[str, np.ndarray | None]] = [("unrestricted", None)]
        if block is not None:
            schemes.append(("restricted", block))
        for label, blocks in schemes:
            res = permanova(
                dist,
                meta,
                ["x"],
                blocks=blocks,
                n_permutations=args.permutations,
                seed=rep,
            )
            row = res.table.iloc[0]
            disp = res.dispersion
            rows.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "permutation": label,
                    "permutation_scheme": row["permutation_scheme"],
                    "rep": rep,
                    "pseudo_f": float(row["pseudo_f"]),
                    "p_value": float(row["p_value"]),
                    "dispersion_p_value": float(disp["p_value"].iloc[0]) if len(disp) else np.nan,
                }
            )
    return rows


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def summarize(raw: pd.DataFrame, alpha: float) -> pd.DataFrame:
    out = []
    keys = ["scenario", "metric", "permutation", "permutation_scheme"]
    for key, part in raw.groupby(keys, sort=False):
        k = int((part["p_value"] < alpha).sum())
        n = len(part)
        low, high = wilson(k, n)
        disp = part["dispersion_p_value"].dropna()
        out.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n_datasets": n,
                "false_positive_rate": k / n,
                "ci95_low": low,
                "ci95_high": high,
                "binomial_p_vs_alpha": float(stats.binomtest(k, n, alpha).pvalue),
                "dispersion_false_positive_rate": float((disp < alpha).mean())
                if len(disp)
                else np.nan,
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument(
        "--datasets", type=int, default=500, help="simulated data sets per scenario"
    )
    parser.add_argument("--samples", type=int, default=40, help="samples per data set")
    parser.add_argument("--taxa", type=int, default=50, help="taxa per data set")
    parser.add_argument("--blocks", type=int, default=8, help="blocks in the blocked scenarios")
    parser.add_argument("--block-sd", type=float, default=1.0, help="sd of the block effect")
    parser.add_argument("--depth", type=int, default=5000, help="reads per sample")
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/beta_null.tsv"))
    args = parser.parse_args()

    start = time.perf_counter()
    tasks = [(s, r) for s in args.scenarios for r in range(args.datasets)]
    results = Parallel(n_jobs=args.jobs)(delayed(run_one)(s, r, args) for s, r in tasks)
    raw = pd.DataFrame([row for rows in results for row in rows])
    summary = summarize(raw, args.alpha)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, sep="\t", index=False, float_format="%.4f")
    raw.to_csv(args.out.with_name(args.out.stem + "_raw.tsv"), sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))
    print(f"\n{len(tasks)} data sets in {time.perf_counter() - start:.0f} s; table: {args.out}")


if __name__ == "__main__":
    main()
