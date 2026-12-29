"""Optional reference implementations in R, run through Rscript on temporary TSV files when R and
the packages are installed: ANCOM-BC2 (Lin H. & Peddada S.D. 2024, Nature Methods 21:83-91;
package ANCOMBC), MaAsLin 3 (Nickols W.A. et al. 2026, Nature Methods; package maaslin3, abundance
model) and LinDA (Zhou H. et al. 2022, Genome Biology 23:95; package MicrobiomeStat). Blocks enter
as a random intercept. Effects are returned as log2 fold changes; ANCOM-BC2 natural-log
coefficients are divided by ln 2 and LinDA coefficients of standardized covariates are divided by
the covariate's standard deviation. Missing R or packages give a W306 notice, never an error.

ANCOM-BC2 fits each taxon on its non-zero samples only (log of zero is left out). A taxon whose
non-zero samples cannot carry the model (reads in one level of a tested factor: a structural zero;
no residual degree of freedom; a single block for the random intercept) makes lmerTest stop the
whole run, and ANCOM-BC2's own structural-zero option does not cover models with a random effect
(ANCOMBC 2.16). Such taxa are left out of ancombc2 only, with a W315 notice (decision D67); the
other methods still test them. R runs with LANGUAGE=en so its messages are in English."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from microtriad.differential.design import Design, bh
from microtriad.errors import ConfigError, Notice

R_PACKAGES = {"ancombc2": "ANCOMBC", "maaslin3": "maaslin3", "linda_r": "MicrobiomeStat"}
R_METHODS = tuple(R_PACKAGES)
NATURAL_LOG = ("ancombc2",)
TIMEOUT = 3600

SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
methods <- strsplit(args[2], ",")[[1]]
fixed <- args[3]
factors <- if (nchar(args[4])) strsplit(args[4], ",")[[1]] else character(0)
numerics <- if (nchar(args[5])) strsplit(args[5], ",")[[1]] else character(0)
set.seed(as.integer(args[6]))
counts <- as.matrix(read.delim(file.path(dir, "counts.tsv"), row.names = 1, check.names = FALSE))
meta <- read.delim(file.path(dir, "meta.tsv"), row.names = 1, check.names = FALSE,
                   stringsAsFactors = FALSE)
for (v in factors) {
  lv <- unique(meta[[v]])
  meta[[v]] <- factor(meta[[v]], levels = lv[order(as.integer(sub("L", "", lv)))])
}
has_blk <- "blk" %in% names(meta)
if (has_blk) meta$blk <- factor(meta$blk)
skip_path <- file.path(dir, "ancombc2_skip.txt")
ancombc2_skip <- if (file.exists(skip_path)) readLines(skip_path) else character(0)
out <- list()
status <- list()
put <- function(method, taxon, term, est, se, df, p, flag) {
  data.frame(method = method, taxon = taxon, term = term, estimate = est, se = se, df = df,
             p_value = p, flag = flag, stringsAsFactors = FALSE)
}
run <- function(method, pkg, f) {
  if (!(method %in% methods)) return(invisible(NULL))
  if (!requireNamespace(pkg, quietly = TRUE)) {
    status[[method]] <<- paste0("R package ", pkg, " is not installed")
    return(invisible(NULL))
  }
  res <- tryCatch(suppressWarnings(suppressMessages(f())), error = function(e) {
    status[[method]] <<- gsub("[\r\n\t]+", " ", conditionMessage(e))
    NULL
  })
  if (!is.null(res)) {
    out[[method]] <<- res
    status[[method]] <<- "ok"
  }
}
run("linda_r", "MicrobiomeStat", function() {
  f <- paste0("~", fixed, if (has_blk) " + (1 | blk)" else "")
  res <- MicrobiomeStat::linda(t(counts), meta, formula = f, feature.dat.type = "count",
                               verbose = FALSE)
  do.call(rbind, lapply(names(res$output), function(term) {
    o <- res$output[[term]]
    s <- if (term %in% numerics) sd(meta[[term]]) else 1
    put("linda_r", rownames(o), term, o$log2FoldChange / s, o$lfcSE / s, o$df, o$pvalue, TRUE)
  }))
})
run("ancombc2", "ANCOMBC", function() {
  rf <- if (has_blk) "(1 | blk)" else NULL
  m2 <- meta
  m2$mt_pad <- 0
  keep <- setdiff(colnames(counts), ancombc2_skip)
  res <- ANCOMBC::ancombc2(data = t(counts[, keep, drop = FALSE]), taxa_are_rows = TRUE,
                           meta_data = m2,
                           fix_formula = fixed, rand_formula = rf, prv_cut = 0, lib_cut = 0,
                           struc_zero = FALSE, neg_lb = FALSE, alpha = 0.05, n_cl = 1,
                           verbose = FALSE, global = FALSE, pairwise = FALSE)$res
  terms <- setdiff(sub("^lfc_", "", grep("^lfc_", names(res), value = TRUE)), "(Intercept)")
  do.call(rbind, lapply(terms, function(term) {
    ss <- paste0("passed_ss_", term)
    flag <- if (ss %in% names(res)) as.logical(res[[ss]]) else TRUE
    put("ancombc2", res$taxon, term, res[[paste0("lfc_", term)]], res[[paste0("se_", term)]],
        NA, res[[paste0("p_", term)]], flag)
  }))
})
run("maaslin3", "maaslin3", function() {
  f <- paste0("~ ", fixed, if (has_blk) " + (1 | blk)" else "")
  ref <- if (length(factors)) paste(paste0(factors, ",L0"), collapse = ";") else NULL
  fit <- maaslin3::maaslin3(input_data = as.data.frame(counts), input_metadata = meta,
                            output = file.path(dir, "maaslin3"), formula = f, reference = ref,
                            normalization = "TSS", transform = "LOG", standardize = FALSE,
                            min_prevalence = 0, plot_summary_plot = FALSE,
                            plot_associations = FALSE, save_models = FALSE,
                            verbosity = "ERROR", cores = 1)
  r <- fit$fit_data_abundance$results
  put("maaslin3", r$feature, r$name, r$coef, r$stderr, NA, r$pval_individual, TRUE)
})
res <- if (length(out)) do.call(rbind, out) else put(character(0), character(0), character(0),
                                                     numeric(0), numeric(0), numeric(0),
                                                     numeric(0), logical(0))
write.table(res, file.path(dir, "results.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
st <- data.frame(method = names(status), status = unlist(status), stringsAsFactors = FALSE)
write.table(st, file.path(dir, "status.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
"""

COLUMNS = ["method", "taxon", "term", "effect", "se", "df", "p_value", "q_value", "flag"]
ANCOMBC2_SKIP_REASON = "left out of ancombc2 only: its non-zero samples cannot fit the model"


def ancombc2_untestable(
    counts: pd.DataFrame, design: Design, clusters: np.ndarray | None = None
) -> list[str]:
    """Taxa that ANCOM-BC2 cannot fit, because it uses only the non-zero samples of a taxon.

    A taxon is left out when, on its non-zero samples, the fixed-effect design loses rank (for
    example all reads in one level of a tested factor), leaves no residual degree of freedom, or,
    with blocks, covers a single block or as many blocks as samples (lmer refuses both)."""
    table = counts.loc[design.samples].to_numpy()
    x = design.matrix
    p = x.shape[1]
    out = []
    for j, taxon in enumerate(counts.columns):
        nz = table[:, j] > 0
        n = int(nz.sum())
        ok = n > p and np.linalg.matrix_rank(x[nz]) == p
        if ok and clusters is not None:
            k = len(np.unique(np.asarray(clusters)[nz]))
            ok = 2 <= k < n
        if not ok:
            out.append(str(taxon))
    return out


def find_rscript(rscript: str | os.PathLike[str] | None = None) -> str | None:
    if rscript is not None:
        return str(rscript) if Path(rscript).is_file() else None
    found = shutil.which("Rscript")
    if found:
        return found
    if sys.platform.startswith("win"):
        hits = sorted(glob.glob("C:/Program Files/R/R-*/bin/Rscript.exe"))
        if hits:
            return hits[-1]
    return None


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def run_r_methods(
    counts: pd.DataFrame,
    design: Design,
    methods: Sequence[str],
    *,
    clusters: np.ndarray | None = None,
    rscript: str | os.PathLike[str] | None = None,
    r_libs: str | None = None,
    timeout: int = TIMEOUT,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[Notice]]:
    unknown = [m for m in methods if m not in R_METHODS]
    if unknown:
        raise ConfigError("C001", f"unknown R methods {unknown}; choose from {list(R_METHODS)}")
    if not methods:
        return _empty(), []
    exe = find_rscript(rscript)
    if exe is None:
        text = f"R methods skipped ({', '.join(methods)}): Rscript was not found"
        return _empty(), [Notice("W306", text)]
    taxa = [str(t) for t in counts.columns]
    tmap = {f"t{i + 1}": t for i, t in enumerate(taxa)}
    table = counts.loc[design.samples].to_numpy()
    frame = pd.DataFrame(table, index=design.r_frame.index, columns=list(tmap))
    meta = design.r_frame.copy()
    if clusters is not None:
        meta["blk"] = [f"b{c}" for c in clusters]
    env = dict(os.environ)
    env["LANGUAGE"] = "en"
    if r_libs:
        env["R_LIBS_USER"] = r_libs
    skipped: list[str] = []
    early: list[Notice] = []
    if "ancombc2" in methods:
        skipped = ancombc2_untestable(counts, design, clusters)
        if len(skipped) == len(taxa):
            methods = [m for m in methods if m != "ancombc2"]
            text = "method ancombc2 skipped: no taxon has non-zero samples that fit its model"
            early.append(Notice("W306", text))
            skipped = []
            if not methods:
                return _empty(), early
    inner = {t: k for k, t in tmap.items()}
    with tempfile.TemporaryDirectory(prefix="microtriad_r_") as tmp:
        work = Path(tmp)
        frame.to_csv(work / "counts.tsv", sep="\t", index_label="sample")
        if skipped:
            (work / "ancombc2_skip.txt").write_text(
                "\n".join(inner[t] for t in skipped) + "\n", encoding="utf-8"
            )
        meta.to_csv(work / "meta.tsv", sep="\t", index_label="sample")
        (work / "run.R").write_text(SCRIPT, encoding="utf-8")
        cmd = [
            exe,
            "--vanilla",
            str(work / "run.R"),
            str(work),
            ",".join(methods),
            design.r_formula.removeprefix("~ "),
            ",".join(design.r_reference),
            ",".join(design.r_numeric),
            str(int(seed) % 2**31),
        ]
        try:
            done = subprocess.run(
                cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return _empty(), [Notice("W306", f"R methods skipped: {exc}")]
        status_path, result_path = work / "status.tsv", work / "results.tsv"
        if done.returncode != 0 or not status_path.is_file():
            tail = " ".join(done.stderr.strip().splitlines()[-3:])
            return _empty(), [Notice("W306", f"R methods failed: {tail}")]
        status = pd.read_csv(status_path, sep="\t", dtype=str, keep_default_na=False)
        raw = pd.read_csv(result_path, sep="\t", dtype={"taxon": str, "term": str})
    notices = early + [
        Notice("W306", f"method {m} skipped: {s}")
        for m, s in zip(status["method"], status["status"], strict=True)
        if s != "ok"
    ]
    if skipped:
        notices.append(
            Notice(
                "W315",
                f"ancombc2 left out {len(skipped)} of {len(taxa)} taxa whose non-zero samples "
                "cannot fit its model (for example reads in one group only); the other methods "
                "still test them (listed in differential_removed.tsv)",
            )
        )
    missing = [m for m in methods if m not in set(status["method"])]
    notices += [Notice("W306", f"method {m} skipped: no result from R") for m in missing]
    raw = raw[raw["term"].isin(list(design.r_terms))]
    raw = raw[raw["term"].map(design.r_terms).isin(list(design.tested))]
    if raw.empty:
        return _empty(), notices
    out = pd.DataFrame(
        {
            "method": raw["method"].astype(str),
            "taxon": raw["taxon"].map(tmap),
            "term": raw["term"].map(design.r_terms),
            "effect": raw["estimate"].astype(float),
            "se": raw["se"].astype(float),
            "df": raw["df"].astype(float).fillna(np.inf),
            "p_value": raw["p_value"].astype(float),
            "flag": raw["flag"].astype(str).str.upper().eq("TRUE"),
        }
    )
    scale = np.where(out["method"].isin(NATURAL_LOG), np.log(2), 1.0)
    out["effect"] = out["effect"] / scale
    out["se"] = out["se"] / scale
    out["q_value"] = np.nan
    for _, idx in out.groupby(["method", "term"]).groups.items():
        out.loc[idx, "q_value"] = bh(out.loc[idx, "p_value"].to_numpy())
    return out[COLUMNS].reset_index(drop=True), notices
