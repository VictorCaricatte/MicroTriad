from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

from microtriad.differential.r_methods import find_rscript
from microtriad.preprocess import filter_prevalence

HERE = Path(__file__).resolve().parent
GENERATORS = {"norta": HERE / "r" / "make_norta.R", "glv": HERE / "r" / "make_glv.R"}


def restrict(path: Path, kept: set[str]) -> None:
    frame = pd.read_csv(path, sep="\t", dtype=str)
    frame = frame[frame.taxon_a.isin(kept) & frame.taxon_b.isin(kept)]
    frame.to_csv(path, sep="\t", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate comparison data with generators written by other authors."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generator", choices=sorted(GENERATORS), default="norta")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--taxa", type=int, default=100)
    parser.add_argument("--graph", default="cluster", help="NorTA graph type")
    parser.add_argument(
        "--responders", type=int, default=8, help="gLV: taxa responding to each variable"
    )
    args = parser.parse_args()
    rscript = find_rscript()
    if rscript is None:
        raise SystemExit("Rscript not found")
    args.out.mkdir(parents=True, exist_ok=True)
    script = GENERATORS[args.generator]
    subprocess.run(
        [
            rscript,
            str(script),
            str(args.out),
            str(args.reps),
            str(args.samples),
            str(args.taxa),
            args.graph if args.generator == "norta" else str(args.responders),
        ],
        check=True,
    )
    index = []
    for folder in sorted(p for p in args.out.iterdir() if p.is_dir()):
        counts = pd.read_csv(folder / "counts.tsv", sep="\t", index_col=0)
        filtered, _ = filter_prevalence(counts, 0.2)
        kept = set(filtered.columns)
        filtered.to_csv(folder / "counts.tsv", sep="\t")
        for name in ("truth_edges.tsv", "env_pairs.tsv", "hidden_pairs.tsv"):
            restrict(folder / name, kept)
        scenario, rep = folder.name.rsplit("_rep", 1)
        index.append(
            {
                "dataset": folder.name,
                "generator": args.generator,
                "graph": args.graph if args.generator == "norta" else "random",
                "scenario": scenario,
                "rep": int(rep),
                "samples": len(filtered),
                "taxa": filtered.shape[1],
                "true_edges": len(pd.read_csv(folder / "truth_edges.tsv", sep="\t")),
            }
        )
    (args.out / "datasets.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"{len(index)} data sets in {args.out}")


if __name__ == "__main__":
    main()
