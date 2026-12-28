from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from microtriad.network import CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED, classify_edges
from microtriad.preprocess import clr

METHODS = {"microtriad": "auto", "microtriad_no_latent": 0}


def calls_frame(edges: pd.DataFrame) -> pd.DataFrame:
    label = {CONDITIONAL: "direct", ENV_MEDIATED: "environmental", LATENT_MEDIATED: "environmental"}
    keep = edges[edges.edge_class.isin(label)]
    return pd.DataFrame(
        {"taxon_a": keep.taxon_a, "taxon_b": keep.taxon_b, "call": keep.edge_class.map(label)}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MicroTriad on every comparison data set.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    timings = []
    for folder in sorted(p for p in args.data.iterdir() if p.is_dir()):
        counts = pd.read_csv(folder / "counts.tsv", sep="\t", index_col=0)
        env = pd.read_csv(folder / "env.tsv", sep="\t", index_col=0)
        for method, latent in METHODS.items():
            start = time.perf_counter()
            res = classify_edges(
                clr(counts), env, latent_factors=latent, n_subsamples=50, n_jobs=args.jobs
            )
            seconds = time.perf_counter() - start
            target = args.out / method
            target.mkdir(parents=True, exist_ok=True)
            calls_frame(res.edges).to_csv(target / f"{folder.name}.tsv", sep="\t", index=False)
            timings.append({"method": method, "dataset": folder.name, "seconds": round(seconds, 2)})
            print(f"{method:22s} {folder.name:20s} {seconds:6.1f} s", flush=True)
    timing_file = args.out / "timings_microtriad.tsv"
    pd.DataFrame(timings).to_csv(timing_file, sep="\t", index=False)


if __name__ == "__main__":
    main()
