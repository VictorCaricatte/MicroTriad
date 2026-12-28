from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from microtriad.network import CONDITIONAL, ENV_MEDIATED, INDETERMINATE, LATENT_MEDIATED


def key(a: str, b: str) -> tuple[str, str]:
    return (min(a, b), max(a, b))


def microtriad_calls(result: Path, ids: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    edges = pd.read_csv(result / "05_network" / "edges.tsv", sep="\t")
    classes = {
        key(ids[a], ids[b]): c
        for a, b, c in zip(edges.taxon_a, edges.taxon_b, edges.edge_class, strict=True)
    }
    label = {CONDITIONAL: "direct", ENV_MEDIATED: "environmental", LATENT_MEDIATED: "environmental"}
    rows = [(a, b, label[c]) for (a, b), c in classes.items() if c in label]
    return pd.DataFrame(rows, columns=["taxon_a", "taxon_b", "call"]), classes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the edge sets of every program on Tara Oceans (agreement and Jaccard)."
    )
    parser.add_argument("--tara", type=Path, required=True)
    parser.add_argument(
        "--microtriad",
        action="append",
        required=True,
        help="label=result folder; the first one is the reference",
    )
    args = parser.parse_args()
    taxa = pd.read_csv(args.tara / "data" / "tara" / "taxa.tsv", sep="\t")
    ids = dict(zip(taxa.taxon, taxa.id, strict=True))
    calls_dir = args.tara / "calls"
    reference: dict = {}
    for i, spec in enumerate(args.microtriad):
        label, folder = spec.split("=", 1)
        calls, classes = microtriad_calls(Path(folder), ids)
        (calls_dir / label).mkdir(parents=True, exist_ok=True)
        calls.to_csv(calls_dir / label / "tara.tsv", sep="\t", index=False)
        if i == 0:
            reference = classes
    methods = {}
    for method_dir in sorted(p for p in calls_dir.iterdir() if (p / "tara.tsv").exists()):
        methods[method_dir.name] = pd.read_csv(method_dir / "tara.tsv", sep="\t")
    rows = []
    direct_sets = {}
    for name, calls in methods.items():
        direct = {key(a, b) for a, b, c in calls.itertuples(index=False) if c == "direct"}
        direct_sets[name] = direct
        seen = [reference.get(e, "below_threshold") for e in direct]
        share = {
            c: sum(s == c for s in seen) / len(direct) if direct else float("nan")
            for c in (CONDITIONAL, LATENT_MEDIATED, ENV_MEDIATED, INDETERMINATE, "below_threshold")
        }
        rows.append(
            {
                "method": name,
                "direct": len(direct),
                "environmental": int((calls.call == "environmental").sum()),
                **{f"mt_{c}": round(v, 3) for c, v in share.items()},
            }
        )
    agreement = pd.DataFrame(rows)
    agreement.to_csv(args.tara / "agreement.tsv", sep="\t", index=False)
    names = list(direct_sets)

    def overlap(a: set, b: set) -> float:
        return round(len(a & b) / max(len(a | b), 1), 3)

    jaccard = pd.DataFrame(
        [[overlap(direct_sets[a], direct_sets[b]) for b in names] for a in names],
        index=names,
        columns=names,
    )
    jaccard.to_csv(args.tara / "jaccard.tsv", sep="\t")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(agreement.to_string(index=False))
        print()
        print(jaccard.to_string())


if __name__ == "__main__":
    main()
