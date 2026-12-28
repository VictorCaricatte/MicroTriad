from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from microtriad.preprocess import clr

FDR = 0.05
VARIANTS = {"ended": 100.0, "ended_2of3": 60.0}


def bh(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def spearman_network(z: pd.DataFrame, env: pd.DataFrame) -> pd.DataFrame:
    data = pd.concat([z, env], axis=1)
    rho, p = stats.spearmanr(data.to_numpy())
    names = list(data.columns)
    taxa = set(z.columns)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if names[i] in taxa or names[j] in taxa:
                rows.append((names[i], names[j], rho[i, j], p[i, j]))
    edges = pd.DataFrame(rows, columns=["X", "Y", "interaction_score", "p_value"])
    edges["q_value"] = bh(edges.p_value.to_numpy())
    return edges[edges.q_value < FDR].reset_index(drop=True)


def run_ended(
    exe: Path,
    z: pd.DataFrame,
    env: pd.DataFrame,
    network: pd.DataFrame,
    work: Path,
    method_threshold: float = 100.0,
) -> pd.DataFrame:
    rename = {name: f"ENV_{name}" for name in env.columns}
    network = network.replace({"X": rename, "Y": rename})
    is_env = network.X.isin(rename.values()) | network.Y.isin(rename.values())
    cols = ["X", "Y", "interaction_score", "p_value"]
    network.loc[~is_env, cols].to_csv(
        work / "network.txt", index=False, sep="\t", lineterminator="\n"
    )
    network.loc[is_env, cols].to_csv(
        work / "id_env.txt", index=False, sep="\t", lineterminator="\n"
    )
    z.T.rename_axis("abundance").to_csv(work / "abundance.txt", sep="\t", lineterminator="\n")
    env.rename(columns=rename).T.rename_axis("abundance").to_csv(
        work / "env.txt", sep="\t", lineterminator="\n"
    )
    command = [
        str(exe),
        "--input_network_file",
        str(work / "network.txt"),
        "--input_ID_ENV_nw_file",
        str(work / "id_env.txt"),
        "--input_ENV_identicator",
        "ENV",
        "--methods",
        "SP,II,DPI",
        "--SP_colnum_interaction_score",
        "3",
        "--II_DPI_abundance_file",
        str(work / "abundance.txt"),
        "--II_DPI_ENVparameter_file",
        str(work / "env.txt"),
        "--II_permutation_iteration",
        "100",
        "--method_count_threshold",
        str(method_threshold),
        "--output_network_file",
        str(work / "extended.txt"),
    ]
    subprocess.run(command, check=True, cwd=work, capture_output=True)
    extended = pd.read_csv(work / "extended.txt", sep="\t")
    keep = ~(extended.X.isin(rename.values()) | extended.Y.isin(rename.values()))
    return extended[keep].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Spearman co-occurrence and EnDED on every data set."
    )
    parser.add_argument("--ended", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for method in ("spearman", *VARIANTS):
        (args.out / method).mkdir(parents=True, exist_ok=True)
    timings = []
    for folder in sorted(p for p in args.data.iterdir() if p.is_dir()):
        counts = pd.read_csv(folder / "counts.tsv", sep="\t", index_col=0)
        env = pd.read_csv(folder / "env.tsv", sep="\t", index_col=0)
        z = clr(counts)
        start = time.perf_counter()
        network = spearman_network(z, env)
        spearman_seconds = time.perf_counter() - start
        timings.append(
            {"method": "spearman", "dataset": folder.name, "seconds": round(spearman_seconds, 2)}
        )
        taxon_edges = network[~(network.X.isin(env.columns) | network.Y.isin(env.columns))]
        pd.DataFrame({"taxon_a": taxon_edges.X, "taxon_b": taxon_edges.Y, "call": "direct"}).to_csv(
            args.out / "spearman" / f"{folder.name}.tsv", sep="\t", index=False
        )
        for method, threshold in VARIANTS.items():
            start = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                extended = run_ended(args.ended, z, env, network, Path(tmp), threshold)
            seconds = spearman_seconds + time.perf_counter() - start
            combi = next(c for c in extended.columns if c.startswith("COMBI"))
            call = np.where(extended[combi] == 0, "environmental", "direct")
            pd.DataFrame({"taxon_a": extended.X, "taxon_b": extended.Y, "call": call}).to_csv(
                args.out / method / f"{folder.name}.tsv", sep="\t", index=False
            )
            timings.append({"method": method, "dataset": folder.name, "seconds": round(seconds, 2)})
            print(
                f"{method:14s} {folder.name:20s} {len(extended):4d} edges, "
                f"{int((call == 'environmental').sum()):4d} environmental, {seconds:5.1f} s",
                flush=True,
            )
    pd.DataFrame(timings).to_csv(args.out / "timings_ended.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
