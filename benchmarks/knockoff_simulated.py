from __future__ import annotations

import argparse
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.network.calibrate import null_frequencies, q_values
from microtriad.network.knockoff import (
    knockoff_statistics,
    select_from_statistics,
)
from microtriad.network.stability import draw_subsamples, selection_frequencies

GRAPHS = ("sparse", "moderate", "band", "band_clr")
EDGE_VALUE = 0.3
BAND_WIDTH = 3


def precision_matrix(p: int, graph: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, p])
    theta = np.zeros((p, p))
    if graph.startswith("band"):
        gap = np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
        theta[(gap >= 1) & (gap <= BAND_WIDTH)] = -EDGE_VALUE
        order = rng.permutation(p)
        theta = theta[np.ix_(order, order)]
    else:
        pairs = np.column_stack(np.triu_indices(p, 1))
        n_edges = p if graph == "sparse" else round(0.1 * len(pairs))
        chosen = pairs[rng.choice(len(pairs), n_edges, replace=False)]
        theta[chosen[:, 0], chosen[:, 1]] = rng.choice([-1.0, 1.0], n_edges) * EDGE_VALUE
        theta += theta.T
    np.fill_diagonal(theta, max(1.0, 0.2 - float(np.linalg.eigvalsh(theta).min())))
    return theta


def sample(theta: np.ndarray, n: int, graph: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(np.linalg.inv(theta))
    x = rng.standard_normal((n, len(theta))) @ chol.T
    if graph.endswith("_clr"):
        x = x - x.mean(axis=1, keepdims=True)
    return x


def metrics(selected: np.ndarray, truth: np.ndarray) -> tuple[int, float, float]:
    iu = np.triu_indices(len(truth), 1)
    s, t = selected[iu], truth[iu]
    hits = int((s & t).sum())
    called = int(s.sum())
    return called, (called - hits) / called if called else 0.0, hits / max(int(t.sum()), 1)


def stability_q(x: np.ndarray, subsamples: int, null_sets: int, seed: int) -> np.ndarray:
    env = np.zeros((len(x), 0))
    subs = draw_subsamples(len(x), subsamples, seed=seed)
    res = selection_frequencies(x, env, subsamples=subs, seed=seed)
    null = null_frequencies(
        x,
        env,
        lambda_=res.lambda_,
        lambdas=res.lambdas,
        subsamples=subs,
        n_sets=null_sets,
        seed=seed,
    )
    p = x.shape[1]
    iu = np.triu_indices(p, 1)
    q = np.ones((p, p))
    q[iu] = q_values(res.frequencies[iu], null)
    freq = np.zeros((p, p))
    freq[iu] = res.frequencies[iu]
    return np.minimum(q, q.T), freq + freq.T


def jaccard(draws: list[np.ndarray]) -> float:
    values = []
    for a, b in combinations(draws, 2):
        union = (a | b).sum()
        if union:
            values.append((a & b).sum() / union)
    return float(np.mean(values)) if values else float("nan")


def run_one(
    graph: str, p: int, n: int, rep: int, draws: int, subsamples: int, null_sets: int
) -> list[dict]:
    theta = precision_matrix(p, graph, rep)
    truth = (theta != 0) & ~np.eye(p, dtype=bool)
    x = sample(theta, n, graph, 1000 + rep)
    start = time.time()
    stats = knockoff_statistics(x, n_draws=draws, seed=rep)
    seconds = time.time() - start
    q_stab, f_stab = stability_q(x, subsamples, null_sets, rep)
    base = {"graph": graph, "p": p, "n": n, "rep": rep, "true_edges": int(truth.sum() / 2)}
    rows = []
    for target in (0.1, 0.2):
        for rule in ("AND", "OR"):
            for offset in (1.0, 0.01):
                single_sel, _, single_freq, _ = select_from_statistics(
                    stats.draws[:1], target, rule, offset
                )
                multi_sel, *_ = select_from_statistics(stats.draws, target, rule, offset)
                per_draw = [
                    select_from_statistics([w], target, rule, offset)[2] > 0 for w in stats.draws
                ]
                counts = [int(np.triu(d, 1).sum()) for d in per_draw]
                for method, sel in (
                    ("ggm_filter", single_freq > 0),
                    ("ebh_one_draw", single_sel),
                    (f"ebh_{draws}_draws", multi_sel),
                ):
                    called, fdp, power = metrics(sel, truth)
                    rows.append(
                        base
                        | {
                            "method": method,
                            "rule": rule,
                            "offset": offset,
                            "target_fdr": target,
                            "selected": called,
                            "fdp": fdp,
                            "power": power,
                            "draw_sd_selected": float(np.std(counts)),
                            "draw_jaccard": jaccard(per_draw),
                            "knockoff_method": stats.method,
                            "seconds": seconds,
                        }
                    )
        for method, sel in (
            ("stability_q", q_stab <= target),
            ("stability_q_freq08", (q_stab <= target) & (f_stab >= 0.8)),
        ):
            called, fdp, power = metrics(sel, truth)
            rows.append(
                base
                | {
                    "method": method,
                    "rule": "AND",
                    "offset": np.nan,
                    "target_fdr": target,
                    "selected": called,
                    "fdp": fdp,
                    "power": power,
                    "draw_sd_selected": np.nan,
                    "draw_jaccard": np.nan,
                    "knockoff_method": "",
                    "seconds": np.nan,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GGM knockoff filter vs stability-selection q-values on simulated GGMs"
    )
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--p", type=int, nargs="+", default=[30, 60])
    parser.add_argument("--n", type=int, nargs="+", default=[100, 200, 400])
    parser.add_argument("--graphs", nargs="+", default=["sparse"], choices=GRAPHS)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--subsamples", type=int, default=50)
    parser.add_argument("--null-sets", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/knockoff.tsv"))
    args = parser.parse_args()
    jobs = [
        (graph, p, n, rep)
        for graph in args.graphs
        for p in args.p
        for n in args.n
        for rep in range(args.reps)
    ]
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one)(g, p, n, r, args.draws, args.subsamples, args.null_sets)
        for g, p, n, r in jobs
    )
    table = pd.DataFrame([row for rows in results for row in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False)
    keys = ["graph", "p", "n", "target_fdr", "method", "rule", "offset"]
    summary = (
        table.groupby(keys, dropna=False)
        .agg(
            true_edges=("true_edges", "mean"),
            selected=("selected", "mean"),
            fdr=("fdp", "mean"),
            fdr_se=("fdp", "sem"),
            power=("power", "mean"),
            draw_sd=("draw_sd_selected", "mean"),
            draw_jaccard=("draw_jaccard", "mean"),
            reps=("rep", "count"),
        )
        .reset_index()
    )
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.tsv"), sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 1000):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
