from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.network.differential import bh_q_values, differential_network

EDGE_VALUE = 0.35
N_CHANGED = 3


def name(i: int) -> str:
    return f"t{i:02d}"


def precision(edges: dict[tuple[int, int], float], p: int, diagonal: float) -> np.ndarray:
    theta = np.eye(p) * diagonal
    for (i, j), sign in edges.items():
        theta[i, j] = theta[j, i] = sign * EDGE_VALUE
    return theta


def design(p: int, scenario: str, seed: int) -> tuple[dict, dict, set, tuple]:
    rng = np.random.default_rng([seed, p])
    pairs = [tuple(int(v) for v in e) for e in zip(*np.triu_indices(p, 1), strict=True)]
    pick = rng.choice(len(pairs), p + N_CHANGED, replace=False)
    base = {pairs[k]: float(rng.choice([-1.0, 1.0])) for k in pick[:p]}
    if scenario == "null":
        return base, dict(base), set(), ()
    keys = list(base)
    lost, flip = keys[:N_CHANGED], keys[N_CHANGED]
    gained = [pairs[k] for k in pick[p:]]
    second = {e: s for e, s in base.items() if e not in lost}
    second.update({e: float(rng.choice([-1.0, 1.0])) for e in gained})
    second[flip] = -base[flip]
    changed = {tuple(sorted((name(i), name(j)))) for i, j in lost + gained}
    return base, second, changed, tuple(sorted((name(flip[0]), name(flip[1]))))


def run_one(
    scenario: str, p: int, n: int, rep: int, subsamples: int, permutations: int, target: float
) -> dict:
    first, second, changed, flip = design(p, scenario, rep)
    raw = [
        precision(first, p, 1.0),
        precision(second, p, 1.0),
    ]
    diagonal = max(1.0, max(0.2 - float(np.linalg.eigvalsh(t - np.eye(p)).min()) for t in raw))
    rng = np.random.default_rng(10_000 + rep)
    shift = np.where(np.arange(p) < p // 2, 0.5, 0.0)
    blocks = []
    for g, edges in enumerate((first, second)):
        sigma = np.linalg.inv(precision(edges, p, diagonal))
        x = rng.multivariate_normal(np.zeros(p), sigma, n) + g * shift
        blocks.append(x)
    z = pd.DataFrame(np.vstack(blocks), columns=[name(i) for i in range(p)])
    groups = ["g1"] * n + ["g2"] * n
    res = differential_network(
        z,
        None,
        groups,
        n_subsamples=subsamples,
        n_permutations=permutations,
        target_fdr=target,
        all_pairs=True,
        seed=rep,
    )
    e = res.edges
    key = list(zip(e.taxon_a, e.taxon_b, strict=True))
    is_changed = np.array([k in changed for k in key])
    row = {"scenario": scenario, "p": p, "n_per_group": n, "rep": rep, "changed": len(changed)}
    for method, q in (
        ("pooled", e["q_value"].to_numpy()),
        ("bh", bh_q_values(e["p_value"].to_numpy())),
    ):
        called = q <= target
        hits = int((called & is_changed).sum())
        row[f"{method}_called"] = int(called.sum())
        row[f"{method}_fdp"] = (called.sum() - hits) / called.sum() if called.any() else 0.0
        row[f"{method}_power"] = hits / len(changed) if changed else np.nan
    testable = (e[["freq_group_1", "freq_group_2"]].max(axis=1) >= 0.2).to_numpy()
    null_edges = ~is_changed & testable
    row["type1_p05_testable"] = float((e["p_value"].to_numpy()[null_edges] <= 0.05).mean())
    row["any_false_pooled"] = bool(((e["q_value"] <= target).to_numpy() & ~is_changed).any())
    if flip:
        label = e.loc[[k == flip for k in key], "change"]
        row["flip_labelled_sign_change"] = bool((label == "sign_change").any())
    else:
        row["flip_labelled_sign_change"] = np.nan
    row["lambda"] = res.lambda_
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Differential network test: FDR, power and type-I error on two simulated groups"
    )
    parser.add_argument("--reps", type=int, default=25)
    parser.add_argument("--p", type=int, default=20)
    parser.add_argument("--n", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--scenarios", nargs="+", default=["null", "differential"])
    parser.add_argument("--subsamples", type=int, default=20)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--target", type=float, default=0.1)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument(
        "--out", type=Path, default=Path("benchmarks/results/differential_network.tsv")
    )
    args = parser.parse_args()
    jobs = [(s, n, r) for s in args.scenarios for n in args.n for r in range(args.reps)]
    rows = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(s, args.p, n, r, args.subsamples, args.permutations, args.target)
        for s, n, r in jobs
    )
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False)
    summary = table.groupby(["scenario", "n_per_group"]).agg(
        pooled_called=("pooled_called", "mean"),
        pooled_fdr=("pooled_fdp", "mean"),
        pooled_power=("pooled_power", "mean"),
        bh_called=("bh_called", "mean"),
        bh_fdr=("bh_fdp", "mean"),
        bh_power=("bh_power", "mean"),
        type1_p05=("type1_p05_testable", "mean"),
        any_false=("any_false_pooled", "mean"),
        sign_change_found=("flip_labelled_sign_change", "mean"),
        reps=("rep", "count"),
    )
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.tsv"), sep="\t")
    with pd.option_context("display.width", 200):
        print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
