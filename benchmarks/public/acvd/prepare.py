from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPECIAL = {"UNMAPPED", "UNINTEGRATED"}
STUDY = "JieZ_2017"
COLUMNS = [
    "disease",
    "age",
    "gender",
    "BMI",
    "hdl",
    "ldl",
    "triglycerides",
    "cholesterol",
    "creatinine",
    "hba1c",
    "systolic_p",
    "dyastolic_p",
    "number_reads",
]


def continuous(unit: str, low: float, high: float) -> dict:
    return {"role": "environment", "type": "continuous", "unit": unit, "min": low, "max": high}


DICTIONARY = {
    "variables": {
        "disease": {"role": "environment", "type": "categorical", "reference": "healthy"},
        "age": continuous("years", 18, 110),
        "gender": {"role": "group", "type": "categorical", "reference": "female"},
        "BMI": continuous("kg/m2", 10, 80),
        "hdl": continuous("mg/dL", 5, 150),
        "ldl": continuous("mg/dL", 10, 400),
        "triglycerides": continuous("mg/dL", 10, 1500),
        "cholesterol": continuous("mg/dL", 50, 500),
        "creatinine": continuous("umol/L", 1, 1500),
        "hba1c": continuous("%", 3, 20),
        "systolic_p": continuous("mmHg", 60, 260),
        "dyastolic_p": continuous("mmHg", 30, 180),
        "number_reads": {"role": "technical", "type": "continuous", "unit": "reads"},
    }
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def species_name(lineage: str) -> str:
    return lineage.split("|")[-1].removeprefix("s__").replace("_", " ")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Prepare {STUDY} (curatedMetagenomicData) for MicroTriad: species counts, "
        "taxonomy, stratified pathways, metadata and dictionary, written to OUT/data/. "
        "Create the project first with 'microtriad init OUT'."
    )
    parser.add_argument("raw", type=Path, help="folder written by fetch.R")
    parser.add_argument("out", type=Path, help="project folder made by 'microtriad init'")
    parser.add_argument("--pathways", type=int, default=100, help="most prevalent pathways kept")
    parser.add_argument("--min-prevalence", type=float, default=0.2)
    args = parser.parse_args()

    data = args.out / "data"
    if not (args.out / "config.yaml").is_file():
        raise SystemExit(f"run 'microtriad init {args.out}' first")
    if (data / "abundance.tsv").exists():
        raise SystemExit(f"{data} already holds prepared data; nothing was overwritten")

    meta = pd.read_csv(args.raw / "sample_metadata.tsv", sep="\t", dtype={"subject_id": str})
    if meta["subject_id"].duplicated().any():
        raise SystemExit("more than one sample per person; this script expects one")
    samples = meta["sample_id"].tolist()

    counts = pd.read_csv(args.raw / "species_counts.tsv", sep="\t", index_col=0)
    counts = counts.loc[:, samples]
    counts = counts.loc[counts.sum(axis=1) > 0]
    lineages = pd.Series(counts.index, index=[species_name(t) for t in counts.index])
    if lineages.index.duplicated().any():
        raise SystemExit("duplicated species names after shortening the lineage")
    counts.index = lineages.index
    counts.index.name = "taxon_id"
    if not np.allclose(counts.to_numpy(), counts.to_numpy().round()):
        raise SystemExit("species table is not integer counts")
    counts = counts.round().astype(int)
    taxonomy = pd.DataFrame(
        {
            "Feature ID": lineages.index,
            "Taxon": ["; ".join(lineage.split("|")) for lineage in lineages.to_numpy()],
        }
    )

    pathways = pd.read_csv(args.raw / "pathway_abundance.tsv", sep="\t", index_col=0)
    pathways = pathways.loc[:, samples]
    name = pathways.index.to_series().str.split("|").str[0]
    total = pathways[~pathways.index.str.contains("|", regex=False)]
    total = total.loc[~total.index.isin(SPECIAL)]
    order = pd.DataFrame(
        {"prevalence": (total > 0).mean(axis=1), "mean": total.mean(axis=1)}
    ).sort_values(["prevalence", "mean"], ascending=False)
    keep = order.index[: args.pathways]
    functions = pathways.loc[name.isin(keep).to_numpy()]
    functions.index.name = "# Pathway"

    out_meta = meta.set_index("sample_id")[COLUMNS].copy()
    out_meta.index.name = "sample_id"

    data.mkdir(parents=True, exist_ok=True)
    counts.to_csv(data / "abundance.tsv", sep="\t")
    out_meta.to_csv(data / "metadata.tsv", sep="\t")
    taxonomy.to_csv(data / "taxonomy.tsv", sep="\t", index=False)
    functions.to_csv(data / "functions.tsv", sep="\t", float_format="%.6g")
    (data / "dictionary.yaml").write_text(
        yaml.safe_dump(DICTIONARY, sort_keys=False), encoding="utf-8"
    )
    summary = {
        "source": f"curatedMetagenomicData, study {STUDY} (Jie et al. 2017, Nat Commun 8:845)",
        "raw_sha256": {f.name: sha256(f) for f in sorted(args.raw.glob("*.tsv"))},
        "samples": len(out_meta),
        "by_disease": out_meta["disease"].value_counts().astype(int).to_dict(),
        "species": int(counts.shape[0]),
        "species_at_min_prevalence": int(((counts > 0).mean(axis=1) >= args.min_prevalence).sum()),
        "pathways": len(keep),
        "function_rows": len(functions),
        "complete_share": out_meta.notna().mean().round(3).to_dict(),
    }
    (args.out / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "raw_sha256"}, indent=2))


if __name__ == "__main__":
    main()
