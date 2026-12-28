from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def read_edgelist(path: Path) -> set[tuple[str, str]]:
    edges = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        a, b = line.split("\t")[:2]
        edges.add((min(a, b), max(a, b)))
    return edges


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert FlashWeave output into the common edge-call format."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--env",
        nargs="+",
        default=["ph", "temperature"],
        help="meta-variable names, whose edges are left out",
    )
    args = parser.parse_args()
    raw = args.out / "flashweave_raw"
    target = args.out / "flashweave"
    target.mkdir(parents=True, exist_ok=True)
    env = set(args.env)
    for meta_file in sorted(raw.glob("*_meta.edgelist")):
        dataset = meta_file.name.removesuffix("_meta.edgelist")
        meta = {e for e in read_edgelist(meta_file) if not env & set(e)}
        nometa = read_edgelist(raw / f"{dataset}_nometa.edgelist")
        rows = [(a, b, "direct") for a, b in sorted(meta)]
        rows += [(a, b, "environmental") for a, b in sorted(nometa - meta)]
        pd.DataFrame(rows, columns=["taxon_a", "taxon_b", "call"]).to_csv(
            target / f"{dataset}.tsv", sep="\t", index=False
        )
        print(
            f"flashweave {dataset:20s} {len(meta):4d} direct, {len(nometa - meta):4d} environmental"
        )


if __name__ == "__main__":
    main()
