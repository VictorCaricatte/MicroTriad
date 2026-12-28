from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def pairs(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return {(min(a, b), max(a, b)) for a, b in zip(frame.taxon_a, frame.taxon_b, strict=True)}


def ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def score(calls: pd.DataFrame, truth: set, env: set, hidden: set) -> dict[str, float]:
    direct = pairs(calls[calls.call == "direct"])
    environmental = pairs(calls[calls.call == "environmental"])
    driven = (env | hidden) - truth
    return {
        "direct": len(direct),
        "precision": ratio(len(direct & truth), len(direct)),
        "sensitivity": ratio(len(direct & truth), len(truth)),
        "leak_env": len(direct & (env - truth)),
        "leak_hidden": len(direct & (hidden - truth)),
        "environmental": len(environmental),
        "env_purity": ratio(len(environmental & driven), len(environmental)),
        "true_as_env": len(environmental & truth),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the edge calls of every program against the simulated truth."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--calls", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads((args.data / "datasets.json").read_text(encoding="utf-8"))
    timings = pd.concat(
        [pd.read_csv(f, sep="\t") for f in args.calls.glob("timings_*.tsv")], ignore_index=True
    )
    rows = []
    method_dirs = [p for p in args.calls.iterdir() if p.is_dir() and p.name != "flashweave_raw"]
    for method_dir in sorted(method_dirs):
        for entry in index:
            name = entry["dataset"]
            calls_file = method_dir / f"{name}.tsv"
            if not calls_file.exists():
                continue
            folder = args.data / name
            truth, env, hidden = (
                pairs(pd.read_csv(folder / f, sep="\t"))
                for f in ("truth_edges.tsv", "env_pairs.tsv", "hidden_pairs.tsv")
            )
            calls = pd.read_csv(calls_file, sep="\t")
            rows.append(
                {
                    "method": method_dir.name,
                    "scenario": entry["scenario"],
                    "rep": entry["rep"],
                    **score(calls, truth, env, hidden),
                }
            )
    by_dataset = pd.DataFrame(rows)
    timings["method"] = timings.method.replace({"flashweave_meta": "flashweave"})
    seconds = timings.groupby("method").seconds.median()
    by_dataset.to_csv(args.out / "scores_by_dataset.tsv", sep="\t", index=False)
    summary = by_dataset.drop(columns="rep").groupby(["scenario", "method"], sort=False).mean()
    summary["median_seconds"] = [seconds.get(m, np.nan) for _, m in summary.index]
    summary = summary.round(3).reset_index()
    summary.to_csv(args.out / "scores.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
