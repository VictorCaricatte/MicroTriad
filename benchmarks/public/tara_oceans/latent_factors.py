from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from microtriad.config import load_config
from microtriad.network.neighborhood import standardize
from microtriad.network.stability import residualize, spline_basis
from microtriad.pipeline import validate_inputs
from microtriad.preprocess import clr, filter_prevalence


def unused_metadata(meta: pd.DataFrame) -> pd.DataFrame:
    month = meta["date"].dt.month
    longitude = np.radians(meta["longitude"])
    return pd.DataFrame(
        {
            "salinity": meta["salinity"],
            "nitrate_nitrite": meta["nitrate_nitrite"],
            "phosphate": meta["phosphate"],
            "silicate": meta["silicate"],
            "abs_latitude": meta["latitude"].abs(),
            "longitude_sin": np.sin(longitude),
            "longitude_cos": np.cos(longitude),
            "size_fraction_0.22-3": (meta["size_fraction"] == "0.22-3").astype(float),
            "layer_DCM": (meta["layer"] == "DCM").astype(float),
            "layer_MES": (meta["layer"] == "MES").astype(float),
            "season_sin": np.sin(2 * np.pi * month / 12),
            "season_cos": np.cos(2 * np.pi * month / 12),
        },
        index=meta.index,
    )


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(1 - np.var(y - x @ beta) / np.var(y))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Relate each latent factor of a Tara Oceans run to the unused metadata."
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--components", type=int, default=12)
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    validation = validate_inputs(cfg)
    meta = validation.data.metadata
    condition_on = list(cfg.network.condition_on)
    block = [cfg.network.subsample_by] if cfg.network.subsample_by else []
    keep = meta.index[meta[condition_on + block].notna().all(axis=1)]
    counts, _ = filter_prevalence(
        validation.data.counts.loc[keep], cfg.preprocessing.min_prevalence
    )
    env = meta.loc[keep, condition_on].to_numpy(dtype=float)
    if cfg.network.response == "spline":
        env = spline_basis(env, cfg.network.spline_df, condition_on)
    residual = standardize(residualize(clr(counts, cfg.preprocessing.pseudocount).to_numpy(), env))
    u, singular, _ = np.linalg.svd(residual, full_matrices=False)

    extra = unused_metadata(meta.loc[keep])
    complete = extra.notna().all(axis=1).to_numpy()
    design = np.column_stack([np.ones(complete.sum()), extra[complete].to_numpy()])
    rng = np.random.default_rng(0)
    variance = singular**2 / (singular**2).sum()
    rows = []
    for k in range(args.components):
        y = u[complete, k]
        null = [r_squared(design, rng.permutation(y)) for _ in range(args.permutations)]
        corr = extra[complete].apply(lambda col, y=y: abs(np.corrcoef(col, y)[0, 1]))
        top = corr.sort_values(ascending=False).head(2)
        rows.append(
            {
                "component": k + 1,
                "variance_share": round(float(variance[k]), 4),
                "r2_unused_metadata": round(r_squared(design, y), 3),
                "r2_null_95": round(float(np.quantile(null, 0.95)), 3),
                "top_variable": top.index[0],
                "top_abs_r": round(float(top.iloc[0]), 2),
                "second_variable": top.index[1],
                "second_abs_r": round(float(top.iloc[1]), 2),
            }
        )
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False)
    print(f"samples: {int(complete.sum())}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
