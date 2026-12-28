from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the Tara Oceans data in the input format of the comparators."
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((args.project / "config.yaml").read_text(encoding="utf-8"))
    env_vars = config["network"]["condition_on"]
    abundance = pd.read_csv(args.project / config["inputs"]["abundance"], sep="\t", index_col=0)
    metadata = pd.read_csv(args.project / config["inputs"]["metadata"], sep="\t", index_col=0)
    nodes = pd.read_csv(args.result / "05_network" / "nodes.tsv", sep="\t").taxon_id
    qc = pd.read_csv(args.result / "02_qc" / "qc_samples.tsv", sep="\t", index_col=0)
    samples = [s for s in qc.index[qc.kept] if metadata.loc[s, env_vars].notna().all()]
    ids = {name: f"G{i + 1:03d}" for i, name in enumerate(nodes)}
    counts = abundance.loc[list(nodes), samples].T.rename(columns=ids).rename_axis("sample_id")
    folder = args.out / "tara"
    folder.mkdir(parents=True, exist_ok=True)
    counts.to_csv(folder / "counts.tsv", sep="\t")
    metadata.loc[samples, env_vars].rename_axis("sample_id").to_csv(folder / "env.tsv", sep="\t")
    metadata.loc[samples, ["station"]].rename_axis("sample_id").to_csv(
        folder / "groups.tsv", sep="\t"
    )
    pd.DataFrame({"id": list(ids.values()), "taxon": list(ids)}).to_csv(
        folder / "taxa.tsv", sep="\t", index=False
    )
    print(f"{counts.shape[0]} samples × {counts.shape[1]} genera, env: {env_vars}")


if __name__ == "__main__":
    main()
