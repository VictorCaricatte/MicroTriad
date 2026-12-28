from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from microtriad.preprocess import filter_prevalence
from microtriad.simulate import simulate

BASE: dict[str, Any] = {"n": 200, "p": 40, "edges": 30, "responders": 12, "effect": 2.0}
SCENARIOS: dict[str, dict[str, Any]] = {
    "base": {},
    "unimodal": {"response": "unimodal"},
    "error_sd_0.5": {"measurement_error": 0.5},
    "omitted_2": {"hidden_effect": 2.0},
}


def pairs_frame(pairs: set[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(sorted(pairs), columns=["taxon_a", "taxon_b"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate the comparison data sets (four scenarios, known truth)."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    index = []
    for name, options in SCENARIOS.items():
        for rep in range(args.reps):
            sim = simulate(seed=rep, **{**BASE, **options})
            counts, _ = filter_prevalence(sim.counts, 0.2)
            kept = set(counts.columns)

            def present(pairs: frozenset[tuple[str, str]], kept: set[str] = kept) -> set:
                return {e for e in pairs if e[0] in kept and e[1] in kept}

            folder = args.out / f"{name}_rep{rep}"
            folder.mkdir(parents=True, exist_ok=True)
            counts.to_csv(folder / "counts.tsv", sep="\t")
            sim.environment.to_csv(folder / "env.tsv", sep="\t")
            pairs_frame(present(sim.true_edges)).to_csv(
                folder / "truth_edges.tsv", sep="\t", index=False
            )
            pairs_frame(present(sim.env_pairs)).to_csv(
                folder / "env_pairs.tsv", sep="\t", index=False
            )
            hidden = present(sim.hidden_pairs) - present(sim.env_pairs)
            pairs_frame(hidden).to_csv(folder / "hidden_pairs.tsv", sep="\t", index=False)
            index.append(
                {
                    "dataset": folder.name,
                    "scenario": name,
                    "rep": rep,
                    "samples": len(counts),
                    "taxa": counts.shape[1],
                    **options,
                }
            )
    (args.out / "datasets.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"{len(index)} data sets in {args.out}")


if __name__ == "__main__":
    main()
