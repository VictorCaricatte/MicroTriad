# Run the R comparators on the comparison data sets (see ../make_datasets.py).
#
# Usage:
#   Rscript benchmarks/comparators/r/run_r_methods.R <method> <data folder> <calls folder>
#
# method:
#   carlasso        CAR-LASSO (Shen & Solis-Lemus 2021): a Bayesian chain graph of
#                   taxa given the environment (ph, temperature as predictors),
#                   adaptive prior, identity link on log relative abundance
#                   (CLR is singular for a Gaussian model of all taxa), edges by the
#                   package's horseshoe decision rule.
#   spieceasi_mb    SPIEC-EASI (Kurtz et al. 2015), Meinshausen-Buhlmann with
#                   StARS; it has no environmental covariates.
#   spieceasi_slr   SPIEC-EASI sparse + low-rank (Kurtz, Bonneau & Muller 2019):
#                   the low-rank part (rank 3) absorbs latent drivers, environment
#                   included, so it is the closest relative of latent factors.
#   mldm            mLDM (Yang, Chen & Chen 2017): a hierarchical lognormal-Dirichlet-
#                   multinomial model of the counts with the environment as covariates;
#                   taxon-taxon edges are the nonzero entries of its precision matrix
#                   Theta at the lambdas chosen by its own EBIC model selection.
#
# Writes <calls>/<method>/<dataset>.tsv (taxon_a, taxon_b, call = direct) and
# <calls>/timings_<method>.tsv. Needs CARlasso and SpiecEasi (GitHub versions); mldm needs
# mLDM 1.0 (source tarball in github.com/tinglab/mLDM) with lbfgs and QUIC (CRAN archive).

suppressPackageStartupMessages({
  library(CARlasso)
  library(SpiecEasi)
})

args <- commandArgs(trailingOnly = TRUE)
method <- args[1]
data_dir <- args[2]
calls_dir <- args[3]
out_dir <- file.path(calls_dir, method)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

edges_from_matrix <- function(adj, taxa) {
  adj <- as.matrix(adj) != 0
  idx <- which(upper.tri(adj) & adj, arr.ind = TRUE)
  data.frame(taxon_a = taxa[idx[, 1]], taxon_b = taxa[idx[, 2]], call = rep("direct", nrow(idx)))
}

run_carlasso <- function(counts, env) {
  y <- log((counts + 1) / rowSums(counts + 1))
  y <- scale(y)
  taxa <- colnames(counts)
  safe <- make.names(taxa)
  dat <- data.frame(y, env, check.names = FALSE)
  colnames(dat)[seq_along(taxa)] <- safe
  f <- as.formula(paste(paste(safe, collapse = " + "), "~",
                        paste(colnames(env), collapse = " + ")))
  set.seed(42)
  res <- CARlasso(f, data = dat, link = "identity", adaptive = TRUE,
                  n_iter = 2000, n_burn_in = 1000, progress = FALSE, verbos = FALSE)
  hs <- horseshoe(res)
  edges_from_matrix(hs$horseshoe_binary$Omega_binary, taxa)
}

run_spieceasi <- function(counts, kind) {
  set.seed(42)
  pulsar <- list(rep.num = 50, seed = 42, ncores = 1)
  x <- as.matrix(counts)
  if (kind == "mb") {
    fit <- spiec.easi(x, method = "mb", nlambda = 20, lambda.min.ratio = 1e-2,
                      pulsar.params = pulsar, verbose = FALSE)
  } else {
    fit <- spiec.easi(x, method = "slr", r = 3, nlambda = 20, lambda.min.ratio = 1e-2,
                      pulsar.params = pulsar, verbose = FALSE)
  }
  edges_from_matrix(getRefit(fit), colnames(counts))
}

run_mldm <- function(counts, env) {
  if (!requireNamespace("mLDM", quietly = TRUE)) stop("mLDM is not installed")
  suppressPackageStartupMessages(library(mLDM))
  set.seed(42)
  fit <- mLDM::mLDM(as.matrix(counts), scale(as.matrix(env)), Z_mean = 1)
  theta <- fit$optimal[[3]]
  diag(theta) <- 0
  edges_from_matrix(abs(theta) > 1e-8, colnames(counts))
}

timings <- data.frame(method = character(), dataset = character(), seconds = numeric())
for (name in sort(list.dirs(data_dir, full.names = FALSE, recursive = FALSE))) {
  folder <- file.path(data_dir, name)
  counts <- read.delim(file.path(folder, "counts.tsv"), row.names = 1, check.names = FALSE)
  env <- read.delim(file.path(folder, "env.tsv"), row.names = 1, check.names = FALSE)
  start <- Sys.time()
  edges <- switch(method,
    carlasso = run_carlasso(counts, env),
    spieceasi_mb = run_spieceasi(counts, "mb"),
    spieceasi_slr = run_spieceasi(counts, "slr"),
    mldm = run_mldm(counts, env),
    stop("unknown method: ", method)
  )
  seconds <- round(as.numeric(difftime(Sys.time(), start, units = "secs")), 2)
  write.table(edges, file.path(out_dir, paste0(name, ".tsv")), sep = "\t",
              quote = FALSE, row.names = FALSE)
  timings[nrow(timings) + 1, ] <- list(method, name, seconds)
  cat(sprintf("%-15s %-20s %4d edges %7.1f s\n", method, name, nrow(edges), seconds))
}
write.table(timings, file.path(calls_dir, paste0("timings_", method, ".tsv")), sep = "\t",
            quote = FALSE, row.names = FALSE)
