from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.niche import INSIDE, OUTSIDE, niche_curves, optimum_and_breadth
from microtriad.predict import ELASTIC_NET, RANDOM_FOREST, predict_environment
from microtriad.preprocess import clr

GRID = np.linspace(0, 10, 400)
KINDS = {"unimodal": 20, "increasing": 10, "decreasing": 10, "beyond": 10, "flat": 110}
EXPECTED_SHAPE = {
    "unimodal": "unimodal",
    "increasing": "increasing",
    "decreasing": "decreasing",
    "beyond": "increasing",
}


def to_counts(logmu: np.ndarray, rng: np.random.Generator, depth: float = 20000) -> np.ndarray:
    logmu = logmu + rng.normal(0, 0.5, logmu.shape)
    prob = np.exp(logmu - logmu.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    depths = rng.lognormal(np.log(depth), 0.3, logmu.shape[0]).astype(int)
    return np.vstack([rng.multinomial(d, p) for d, p in zip(depths, prob, strict=True)])


def niche_truth(rng: np.random.Generator, null: bool) -> tuple[list[str], np.ndarray]:
    kinds, params = [], []
    for kind, count in KINDS.items():
        for _ in range(count):
            k = "flat" if null else kind
            a = rng.normal(0, 1)
            if k == "unimodal":
                params.append((k, a, rng.uniform(2.5, 7.5), rng.uniform(1.5, 3.0)))
            elif k == "beyond":
                params.append((k, a, rng.uniform(11, 14), rng.uniform(2.5, 3.5)))
            elif k in ("increasing", "decreasing"):
                slope = rng.uniform(0.25, 0.5) * (1 if k == "increasing" else -1)
                params.append((k, a, slope, 0.0))
            else:
                params.append((k, a, 0.0, 0.0))
            kinds.append(k)
    return kinds, np.array([p[1:] for p in params], dtype=float)


def log_means(x: np.ndarray, kinds: list[str], params: np.ndarray) -> np.ndarray:
    cols = []
    for k, (a, u, t) in zip(kinds, params, strict=True):
        if k in ("unimodal", "beyond"):
            cols.append(a - (x - u) ** 2 / (2 * t**2))
        elif k in ("increasing", "decreasing"):
            cols.append(a + u * x)
        else:
            cols.append(np.full_like(x, a))
    return np.column_stack(cols) + 6.0


def niche_rep(
    rep: int, n: int, bootstrap: int, permutations: int, reference: str = "mode"
) -> list[dict[str, object]]:
    rng = np.random.default_rng(1000 + rep)
    rows: list[dict[str, object]] = []
    kinds, params = niche_truth(rng, null=False)
    x = rng.uniform(0, 10, n)
    counts = to_counts(log_means(x, kinds, params), rng)
    taxa = [f"{k}_{j}" for j, k in enumerate(kinds)]
    idx = [f"s{i}" for i in range(n)]
    z = clr(pd.DataFrame(counts, index=idx, columns=taxa))
    meta = pd.DataFrame({"x": x}, index=idx)
    table = niche_curves(
        z, meta, ["x"], n_bootstrap=bootstrap, reference=reference, seed=rep
    ).table.set_index("taxon")
    true_logmu = log_means(GRID, kinds, params)
    true_clr = true_logmu - true_logmu.mean(axis=1, keepdims=True)
    # the target of the fit: the CLR curve, or the absolute (log-mean) curve with the mode reference
    target = true_clr if reference == "clr" else true_logmu
    t_opt, t_breadth = optimum_and_breadth(target, GRID)
    for j, taxon in enumerate(taxa):
        row = table.loc[taxon]
        kind = kinds[j]
        out: dict[str, object] = {
            "part": "niche",
            "scenario": "mixed",
            "rep": rep,
            "kind": kind,
            "detected": float(row["q_value"] <= 0.05),
            "shape_correct": float(row["shape"] == EXPECTED_SHAPE.get(kind, "flat")),
            "inside": float(row["optimum_status"] == INSIDE),
            "outside": float(row["optimum_status"] == OUTSIDE),
            "p_value": float(row["p_value"]),
            "true_clr_range": float(np.ptp(true_clr[:, j])),
        }
        if kind == "unimodal" and row["optimum_status"] == INSIDE:
            out["optimum_error"] = float(row["optimum"] - t_opt[j])
            out["optimum_covered"] = float(row["optimum_low"] <= t_opt[j] <= row["optimum_high"])
            out["breadth_error"] = float(row["breadth"] - t_breadth[j])
            out["breadth_covered"] = float(
                row["breadth_low"] <= t_breadth[j] <= row["breadth_high"]
            )
        rows.append(out)
    for design in ("free", "within_blocks", "block_level"):
        kinds0, params0 = niche_truth(rng, null=True)
        if design == "block_level":
            x0 = np.repeat(rng.uniform(0, 10, n // 5), 5)
        else:
            x0 = rng.uniform(0, 10, n)
        counts0 = to_counts(log_means(x0, kinds0, params0), rng)
        z0 = clr(pd.DataFrame(counts0, index=idx, columns=[f"t{j}" for j in range(len(kinds0))]))
        meta0 = pd.DataFrame({"x": x0}, index=idx)
        blocks = None if design == "free" else np.repeat(np.arange(n // 5), 5)
        null = niche_curves(
            z0,
            meta0,
            ["x"],
            blocks=blocks,
            n_permutations=permutations,
            n_bootstrap=0,
            reference=reference,
            seed=rep,
        ).table
        rows.append(
            {
                "part": "niche",
                "scenario": f"null_{design}",
                "rep": rep,
                "kind": "flat",
                "type_one_error": float((null["p_value"] < 0.05).mean()),
                "any_discovery": float((null["q_value"] <= 0.05).any()),
            }
        )
    return rows


def prediction_data(
    scenario: str, rep: int, n_sites: int, per: int, p: int
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(5000 + rep)
    n = n_sites * per
    site = np.repeat(np.arange(n_sites), per)
    w = rng.normal(0, 1, n)
    logmu = rng.normal(0, 1, p)[None, :] + 6.0 + np.zeros((n, p))
    if scenario == "shared_block":
        y = rng.normal(0, 1, n_sites)[site] + rng.normal(0, 0.3, n)
        logmu += rng.normal(0, 0.8, (n_sites, p))[site]
    elif scenario == "covariate_proxy":
        y = 2 * w + rng.normal(0, 0.5, n)
        logmu[:, :10] += 0.8 * w[:, None]
    else:
        y = rng.normal(0, 1, n)
        if scenario == "signal":
            logmu[:, :10] += 0.8 * y[:, None]
    counts = to_counts(logmu, rng)
    idx = [f"s{i}" for i in range(n)]
    z = clr(pd.DataFrame(counts, index=idx, columns=[f"t{j}" for j in range(p)]))
    meta = pd.DataFrame({"y": y, "w": w}, index=idx)
    return z, meta, np.array([f"site{s}" for s in site])


def prediction_rep(rep: int, rf_reps: int, bootstrap: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    runs = [
        ("no_signal", "block", ()),
        ("signal", "block", ()),
        ("shared_block", "block", ()),
        ("shared_block", "random", ()),
        ("covariate_proxy", "block", ()),
        ("covariate_proxy", "block", ("w",)),
    ]
    for scenario, validation, covariates in runs:
        z, meta, sites = prediction_data(scenario, rep, 12, 8, 120)
        forest = rep < rf_reps and scenario != "covariate_proxy"
        models = [ELASTIC_NET, RANDOM_FOREST] if forest else [ELASTIC_NET]
        res = predict_environment(
            z,
            meta,
            "y",
            covariates=covariates,
            blocks=sites if validation == "block" else None,
            models=models,
            n_bootstrap=bootstrap,
            importance_repeats=0,
            n_trees=200,
            seed=rep,
        )
        s = res.summary[res.summary["metric"] == "r2"]
        cov_r2 = float(s.loc[s["model"] == "covariates", "pooled"].iloc[0])
        for _, row in s[s["model"] != "covariates"].iterrows():
            rows.append(
                {
                    "part": "prediction",
                    "scenario": scenario,
                    "validation": validation,
                    "covariates": ",".join(covariates) or "none",
                    "model": row["model"],
                    "rep": rep,
                    "r2": float(row["pooled"]),
                    "covariate_r2": cov_r2,
                    "gain": float(row["gain"]),
                    "adds_information": float(row["community_adds_information"] == "yes"),
                }
            )
    return rows


def atacama(root: Path, bootstrap: int, permutations: int, jobs: int) -> pd.DataFrame:
    from microtriad.io import read_counts, read_metadata
    from microtriad.preprocess import filter_depth, filter_prevalence

    counts = read_counts(root / "table.qza")
    meta = read_metadata(root / "metadata.tsv")
    common = counts.index.intersection(meta.index)
    counts, _ = filter_depth(counts.loc[common], 1000)
    counts, _ = filter_prevalence(counts, 0.2)
    meta = meta.loc[counts.index]
    tables = []
    for test in ("permutation", "f"):
        res = niche_curves(
            clr(counts),
            meta,
            ["elevation", "ph"],
            blocks=meta["site-name"],
            test=test,
            n_bootstrap=bootstrap,
            n_permutations=permutations,
            n_jobs=jobs,
        )
        tables.append(res.table.assign(test=test))
    print(f"Atacama: {counts.shape[0]} samples, {counts.shape[1]} ASVs,", end=" ")
    print(f"{meta['site-name'].nunique()} sites; notices: {[str(n) for n in res.notices]}")
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Niche curves and block-validated prediction on simulated data"
    )
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--rf-reps", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--atacama", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/niche_prediction.tsv"))
    parser.add_argument("--reference", choices=["mode", "clr"], default="mode")
    parser.add_argument("--niche-only", action="store_true", help="skip the prediction part")
    args = parser.parse_args()
    niche_rows = Parallel(n_jobs=args.jobs)(
        delayed(niche_rep)(r, args.n, args.bootstrap, args.permutations, args.reference)
        for r in range(args.reps)
    )
    pred_rows = (
        []
        if args.niche_only
        else Parallel(n_jobs=args.jobs)(
            delayed(prediction_rep)(r, args.rf_reps, args.bootstrap) for r in range(args.reps)
        )
    )
    niche = pd.DataFrame([r for rows in niche_rows for r in rows])
    pred = pd.DataFrame([r for rows in pred_rows for r in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([niche, pred], ignore_index=True).to_csv(args.out, sep="\t", index=False)
    pd.set_option("display.width", 160)
    mixed = niche[niche["scenario"] == "mixed"]
    print("Niche curves, simulated responses (mean over taxa and replicates)")
    print(
        mixed.groupby("kind")[
            ["detected", "shape_correct", "inside", "outside", "optimum_error", "optimum_covered"]
        ]
        .mean()
        .round(3)
    )
    uni = mixed[mixed["kind"] == "unimodal"]
    print(
        "unimodal optimum: bias {:.3f}, RMSE {:.3f}, coverage {:.3f}; breadth: bias {:.3f}, "
        "coverage {:.3f}".format(
            uni["optimum_error"].mean(),
            np.sqrt((uni["optimum_error"] ** 2).mean()),
            uni["optimum_covered"].mean(),
            uni["breadth_error"].mean(),
            uni["breadth_covered"].mean(),
        )
    )
    flat = mixed[mixed["kind"] == "flat"]
    print(
        "flat taxa: true CLR range {:.3f} (median), detected {:.3f}; below the median range "
        "{:.3f}, above it {:.3f}".format(
            flat["true_clr_range"].median(),
            flat["detected"].mean(),
            flat.loc[flat["true_clr_range"] < flat["true_clr_range"].median(), "detected"].mean(),
            flat.loc[flat["true_clr_range"] >= flat["true_clr_range"].median(), "detected"].mean(),
        )
    )
    detected = mixed[(mixed["detected"] == 1) & (mixed["kind"] != "flat")]
    print(f"shape accuracy among detected responders: {detected['shape_correct'].mean():.3f}")
    print("Null gradients: type-I error at alpha 0.05 and share of runs with any FDR discovery")
    nulls = niche[niche["scenario"].str.startswith("null")]
    print(nulls.groupby("scenario")[["type_one_error", "any_discovery"]].mean().round(3))
    if pred.empty:
        return
    print("Prediction (pooled out-of-fold R2; share of runs where the community adds information)")
    print(
        pred.groupby(["scenario", "validation", "covariates", "model"])[
            ["r2", "covariate_r2", "gain", "adds_information"]
        ]
        .agg(["mean"])
        .round(3)
    )
    if args.atacama is not None:
        table = atacama(args.atacama, args.bootstrap, max(args.permutations, 1999), args.jobs)
        print(table.groupby(["test", "variable", "optimum_status", "shape"]).size())
        out = args.out.with_name("niche_atacama.tsv")
        table.to_csv(out, sep="\t", index=False)


if __name__ == "__main__":
    main()
