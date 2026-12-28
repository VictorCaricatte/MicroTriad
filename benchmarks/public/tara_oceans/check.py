from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from microtriad.config import load_config
from microtriad.io import Dataset
from microtriad.network import ENV_MEDIATED, infer, spline_basis
from microtriad.network.infer import conditioning_design
from microtriad.pipeline import run
from microtriad.preprocess import clr, filter_prevalence


def response_r2(z: pd.DataFrame, env: pd.DataFrame) -> pd.Series:
    x = np.column_stack([np.ones(len(env)), env.to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(x, z.to_numpy(), rcond=None)
    resid = z.to_numpy() - x @ beta
    return pd.Series(1 - resid.var(axis=0) / z.to_numpy().var(axis=0), index=z.columns)


def class_counts(edges: pd.DataFrame) -> str:
    return ", ".join(f"{k} {v}" for k, v in edges["edge_class"].value_counts().items())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Negative control (placebo environment) and R² checks of a Tara Oceans run."
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--group", default="layer", help="group variable for alpha diversity")
    parser.add_argument("--placebo-seed", type=int, default=7)
    parser.add_argument(
        "--out",
        type=Path,
        help="folder for check_summary.json, taxon_r2.tsv and placebo_edges.tsv",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = run(cfg)
    assert result.network is not None and result.alpha is not None
    params = result.network.params
    condition_on: list[str] = list(params["condition_on"])
    block = params["block"]
    meta = result.data.metadata
    complete = meta.index[meta[[*condition_on, *([block] if block else [])]].notna().all(axis=1)]
    edges = result.network.edges.copy()
    taxa = sorted(set(edges["taxon_a"]) | set(edges["taxon_b"]))

    counts = result.data.counts.loc[complete]
    kept, _ = filter_prevalence(counts, cfg.preprocessing.min_prevalence)
    z = clr(kept, pseudocount=cfg.preprocessing.pseudocount)[taxa]
    design = conditioning_design(meta.loc[complete], condition_on)
    env = design.continuous.to_numpy(dtype=float)
    if cfg.network.response == "spline" and env.shape[1]:
        env = spline_basis(env, cfg.network.spline_df, list(design.continuous.columns))
    env = np.column_stack([env, design.categorical.to_numpy(dtype=float)])
    r2 = response_r2(z, pd.DataFrame(env, index=complete))
    edges["r2_min"] = np.minimum(r2[edges["taxon_a"]].to_numpy(), r2[edges["taxon_b"]].to_numpy())
    print(f"network: {len(complete)} samples, {params['n_taxa_in_network']} taxa")
    print(
        f"conditioning on: {', '.join(condition_on)} "
        f"({cfg.network.response} response; block: {block})"
    )
    print(f"edges: {len(edges)} ({class_counts(edges)}); masked: {int(edges['masked'].sum())}")
    print(f"\nR2 of taxa on the environment: median {r2.median():.2f}")
    summary = edges.groupby("edge_class").agg(
        edges=("r2_min", "size"),
        r2_min_median=("r2_min", "median"),
        both_r2_over_half=("r2_min", lambda s: float((s >= 0.5).mean())),
    )
    print(summary.round(2).to_string())

    rng = np.random.default_rng(args.placebo_seed)
    placebo_meta = meta.loc[complete].copy()
    order = rng.permutation(len(complete))
    placebo_vars = [f"placebo_{v}" for v in condition_on]
    for name, v in zip(placebo_vars, condition_on, strict=True):
        placebo_meta[name] = placebo_meta[v].to_numpy()[order]
    placebo, _ = infer(
        Dataset(counts, placebo_meta),
        placebo_vars,
        min_prevalence=cfg.preprocessing.min_prevalence,
        pseudocount=cfg.preprocessing.pseudocount,
        high=cfg.network.high_threshold,
        low=cfg.network.low_threshold,
        n_subsamples=cfg.network.n_subsamples,
        beta=cfg.network.stars_beta,
        seed=cfg.seed,
        block=block,
        response=cfg.network.response,
        spline_df=cfg.network.spline_df,
        latent_factors=cfg.network.latent_factors,
        n_jobs=cfg.resources.n_jobs,
    )
    mediated = int((placebo.edges["edge_class"] == ENV_MEDIATED).sum())
    print(f"\nplacebo conditioning: {len(placebo.edges)} edges ({class_counts(placebo.edges)})")
    print(
        f"environment-mediated under placebo: {mediated} (real conditioning: "
        f"{int((edges['edge_class'] == ENV_MEDIATED).sum())})"
    )

    if args.group in meta.columns:
        alpha = result.alpha.join(meta[args.group])
        print(f"\nHill numbers by {args.group} (median):")
        print(alpha.groupby(args.group).median(numeric_only=True).round(1).to_string())

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        counts_of = lambda e: {k: int(v) for k, v in e["edge_class"].value_counts().items()}  # noqa: E731
        summary_json = {
            "response": cfg.network.response,
            "condition_on": condition_on,
            "samples": len(complete),
            "taxa": int(params["n_taxa_in_network"]),
            "edges_real": counts_of(edges),
            "edges_placebo": counts_of(placebo.edges),
            "masked": int(edges["masked"].sum()),
            "latent_factors": int(params["latent_factors"]),
            "latent_factors_placebo": int(placebo.params["latent_factors"]),
            "r2_median": float(r2.median()),
            "r2_min_median_by_class": summary["r2_min_median"].round(3).to_dict(),
            "placebo_seed": args.placebo_seed,
        }
        (args.out / "check_summary.json").write_text(
            json.dumps(summary_json, indent=2) + "\n", encoding="utf-8"
        )
        r2.rename("r2").rename_axis("taxon_id").to_csv(args.out / "taxon_r2.tsv", sep="\t")
        placebo.edges.to_csv(args.out / "placebo_edges.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
