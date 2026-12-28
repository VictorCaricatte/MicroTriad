from __future__ import annotations

import argparse
import itertools
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from microtriad.network.stability import selection_frequencies
from microtriad.preprocess import clr
from microtriad.preprocess.pln import latent_coordinates, pln_fit

HIGH = 0.8
COVARIANCES = ("full", "diagonal")
RSCRIPT = r"C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
R_CODE = """
args <- commandArgs(trailingOnly = TRUE)
suppressMessages(library(PLNmodels))
y <- as.matrix(read.delim(args[1], row.names = 1, check.names = FALSE))
o <- as.matrix(read.delim(args[2], row.names = 1, check.names = FALSE))
t0 <- Sys.time()
fit <- PLN(Abundance ~ 1 + offset(O), data = list(Abundance = y, O = o),
           control = PLN_param(backend = "nlopt", trace = 0, covariance = args[4],
                               config_optim = list(ftol_rel = 1e-10, maxeval = 50000)))
el <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
sigma <- as.matrix(fit$model_par$Sigma)
write.table(sigma, file.path(args[3], "sigma.tsv"), sep = "\\t", quote = FALSE)
write.table(fit$var_par$M, file.path(args[3], "M.tsv"), sep = "\\t", quote = FALSE)
version <- as.character(packageVersion("PLNmodels"))
write.table(data.frame(loglik = fit$loglik, time = el, version = version),
            file.path(args[3], "summary.tsv"), sep = "\\t", quote = FALSE, row.names = FALSE)
"""


def simulate(
    n: int, p: int, depth: float, seed: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, set[tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    iu = np.column_stack(np.triu_indices(p, 1))
    pairs = iu[rng.choice(len(iu), p, replace=False)]
    omega = np.zeros((p, p))
    for i, j in pairs:
        omega[i, j] = omega[j, i] = rng.choice([-1, 1]) * 0.35
    np.fill_diagonal(omega, np.abs(omega).sum(axis=1) + 0.3)
    sigma = np.linalg.inv(omega)
    sd = np.sqrt(np.diag(sigma))
    sigma = sigma / np.outer(sd, sd)
    mu = rng.normal(0, 1.5, p)
    mu = mu - np.log(np.exp(mu).sum())
    z = mu + rng.multivariate_normal(np.zeros(p), sigma, size=n)
    reads = depth * np.exp(rng.normal(0, 0.5, n))
    y = rng.poisson(reads[:, None] * np.exp(z))
    counts = pd.DataFrame(y, index=[f"s{i}" for i in range(n)], columns=[f"t{j}" for j in range(p)])
    edges = {(int(i), int(j)) for i, j in pairs}
    return counts, z, sigma, np.log(reads), edges


def mean_corr(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(
        np.mean([np.corrcoef(estimate[:, j], truth[:, j])[0, 1] for j in range(truth.shape[1])])
    )


def recovery(z: np.ndarray, truth: set[tuple[int, int]], subsamples: int, jobs: int) -> dict:
    res = selection_frequencies(z, n_subsamples=subsamples, n_jobs=jobs, seed=1)
    iu = np.triu_indices(z.shape[1], 1)
    called = {(int(i), int(j)) for i, j in zip(*iu, strict=True) if res.frequencies[i, j] >= HIGH}
    hits = len(called & truth)
    return {
        "called": len(called),
        "precision": hits / len(called) if called else float("nan"),
        "sensitivity": hits / len(truth) if truth else float("nan"),
    }


def run_one(n: int, p: int, depth: float, rep: int, subsamples: int, jobs: int) -> dict:
    counts, z, sigma, log_reads, edges = simulate(n, p, depth, seed=1000 + rep)
    keep = np.flatnonzero(counts.sum(axis=0).to_numpy() > 0)
    counts = counts.iloc[:, keep]
    z = z[:, keep]
    sigma = sigma[np.ix_(keep, keep)]
    position = {int(k): i for i, k in enumerate(keep)}
    truth = {(position[i], position[j]) for i, j in edges if i in position and j in position}
    fits = {}
    seconds = {}
    for covariance in COVARIANCES:
        start = time.perf_counter()
        fits[covariance] = pln_fit(counts, n_jobs=jobs, covariance=covariance)
        seconds[covariance] = time.perf_counter() - start
    true_offsets = pln_fit(counts, offsets=log_reads, n_jobs=jobs)
    norm = np.linalg.norm(sigma)
    oracle = np.cov(z.T, bias=True)
    plugin = np.cov((np.log(counts.to_numpy() + 0.5) - log_reads[:, None]).T, bias=True)
    estimate = true_offsets.covariance.to_numpy()
    centred_truth = z - z.mean(axis=1, keepdims=True)
    inputs = {f"pln_{c}": latent_coordinates(fits[c]).to_numpy() for c in COVARIANCES}
    inputs["clr"] = clr(counts).to_numpy()
    row: dict[str, object] = {
        "depth": depth,
        "rep": rep,
        "taxa_kept": counts.shape[1],
        "zero_fraction": float((counts.to_numpy() == 0).mean()),
        "seconds_pln_full": seconds["full"],
        "seconds_pln_diagonal": seconds["diagonal"],
        "converged": all(f.converged for f in fits.values()) and true_offsets.converged,
        "sigma_error_pln": float(np.linalg.norm(estimate - sigma) / norm),
        "sigma_error_log_plugin": float(np.linalg.norm(plugin - sigma) / norm),
        "sigma_error_latent_oracle": float(np.linalg.norm(oracle - sigma) / norm),
        "sigma_gap_pln_to_oracle": float(np.linalg.norm(estimate - oracle) / norm),
        "sigma_gap_plugin_to_oracle": float(np.linalg.norm(plugin - oracle) / norm),
        "true_edges": len(truth),
    }
    for name, values in inputs.items():
        row[f"latent_corr_{name}"] = mean_corr(values, centred_truth)
    for name, values in inputs.items():
        for key, value in recovery(values, truth, subsamples, jobs).items():
            row[f"{key}_{name}"] = value
    return row


def timing(jobs_list: list[int]) -> pd.DataFrame:
    counts, *_ = simulate(150, 250, 20000, seed=7)
    counts = counts.loc[:, counts.sum(axis=0) > 0]
    rows = []
    for covariance in COVARIANCES:
        for jobs in jobs_list:
            start = time.perf_counter()
            fit = pln_fit(counts, n_jobs=jobs, covariance=covariance)
            rows.append(
                {
                    "covariance": covariance,
                    "samples": counts.shape[0],
                    "taxa": counts.shape[1],
                    "blas_threads": jobs,
                    "seconds": time.perf_counter() - start,
                    "iterations": fit.iterations,
                    "converged": fit.converged,
                    "elbo": fit.elbo,
                }
            )
    return pd.DataFrame(rows)


def against_plnmodels(rscript: str) -> pd.DataFrame:
    rows = []
    datasets = ((150, 100, 1000), (150, 250, 20000))
    for (n, p, depth), covariance in itertools.product(datasets, COVARIANCES):
        counts, *_ = simulate(n, p, depth, seed=0)
        counts = counts.loc[:, counts.sum(axis=0) > 0]
        start = time.perf_counter()
        fit = pln_fit(counts, n_jobs=4, covariance=covariance)
        seconds = time.perf_counter() - start
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "pln.R").write_text(R_CODE, encoding="utf-8")
            counts.to_csv(folder / "y.tsv", sep="\t")
            fit.offsets.to_csv(folder / "o.tsv", sep="\t")
            subprocess.run(
                [
                    rscript,
                    str(folder / "pln.R"),
                    str(folder / "y.tsv"),
                    str(folder / "o.tsv"),
                    tmp,
                    covariance,
                ],
                check=True,
                capture_output=True,
                env=dict(os.environ),
            )
            summary = pd.read_csv(folder / "summary.tsv", sep="\t")
            sigma = pd.read_csv(folder / "sigma.tsv", sep="\t", index_col=0).to_numpy()
            m = pd.read_csv(folder / "M.tsv", sep="\t", index_col=0).to_numpy()
        ours = fit.latent_means.to_numpy()
        centred = ours - ours.mean(axis=1, keepdims=True)
        theirs = m - m.mean(axis=1, keepdims=True)
        rows.append(
            {
                "covariance": covariance,
                "samples": counts.shape[0],
                "taxa": counts.shape[1],
                "depth": depth,
                "plnmodels_version": summary["version"].iloc[0],
                "elbo_microtriad": fit.elbo,
                "loglik_plnmodels": float(summary["loglik"].iloc[0]),
                "sigma_relative_difference": float(
                    np.linalg.norm(fit.covariance.to_numpy() - sigma) / np.linalg.norm(sigma)
                ),
                "latent_mean_correlation": float(
                    np.corrcoef(centred.ravel(), theirs.ravel())[0, 1]
                ),
                "latent_mean_max_abs_difference": float(np.abs(ours - m).max()),
                "seconds_microtriad": seconds,
                "seconds_plnmodels": float(summary["time"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Poisson log-normal latent means vs CLR (pseudocount 0.5) on simulated "
        "PLN counts: covariance recovery, latent accuracy, network recovery, run time and "
        "agreement with PLNmodels"
    )
    parser.add_argument("--samples", type=int, default=150)
    parser.add_argument("--taxa", type=int, default=100)
    parser.add_argument("--depths", type=float, nargs="+", default=[200, 1000, 5000, 50000])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--subsamples", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--rscript", default=RSCRIPT, help="Rscript with PLNmodels; '' skips")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/pln.tsv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(
        [
            run_one(args.samples, args.taxa, depth, rep, args.subsamples, args.jobs)
            for depth in args.depths
            for rep in range(args.reps)
        ]
    )
    table.to_csv(args.out, sep="\t", index=False)
    summary = table.drop(columns="rep").groupby("depth").mean(numeric_only=True)
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.tsv"), sep="\t")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(summary.round(3).T)

    speed = timing([1, args.jobs])
    speed.to_csv(args.out.with_name(args.out.stem + "_timing.tsv"), sep="\t", index=False)
    print(speed.round(3).to_string(index=False))

    if args.rscript and shutil.which(args.rscript):
        reference = against_plnmodels(args.rscript)
        reference.to_csv(
            args.out.with_name(args.out.stem + "_plnmodels.tsv"), sep="\t", index=False
        )
        with pd.option_context("display.width", 250, "display.max_columns", 50):
            print(reference.round(4).T)
    else:
        print("PLNmodels comparison skipped: Rscript not found")


if __name__ == "__main__":
    main()
