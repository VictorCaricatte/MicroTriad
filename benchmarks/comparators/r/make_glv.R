# Independent simulated data from community dynamics: generalized Lotka-Volterra (gLV) with
# growth rates that depend on the environment, simulated by miaSim (Gao et al. 2023, Methods
# Ecol Evol 14:1967). Each sample is a community grown from its own random start to (near) steady
# state under its own environment; reads are then drawn by multinomial sampling.
#
# The interaction matrix comes from miaSim::randomA (sparse, self-limited). Direct edges are the
# pairs with a nonzero interaction in either direction. Environment-driven pairs are pairs of taxa
# whose growth rate responds to the same measured variable; hidden pairs, to the unmeasured one.
# Unlike NorTA, the truth here is the mechanism, not a conditional-independence graph: at steady
# state an environmental effect also propagates through the interactions, which is what a real
# community does and what a network method has to cope with.
#
# Usage: Rscript make_glv.R <out> <reps> <n> <p> [responders]

suppressPackageStartupMessages(library(miaSim))
args <- commandArgs(trailingOnly = TRUE)
out <- args[1]
reps <- as.integer(args[2])
n <- as.integer(args[3])
p <- as.integer(args[4])
responders <- if (length(args) >= 5) as.integer(args[5]) else 8

scenarios <- list(
  measured = list(env = c("E1", "E2"), hidden = character(0), error_sd = 0),
  error_sd_0.5 = list(env = c("E1", "E2"), hidden = character(0), error_sd = 0.5),
  unmeasured = list(env = c("E1", "E2"), hidden = "H", error_sd = 0)
)

write_pairs <- function(pairs, file) {
  frame <- if (length(pairs)) {
    do.call(rbind, lapply(pairs, function(x) data.frame(taxon_a = x[1], taxon_b = x[2])))
  } else {
    data.frame(taxon_a = character(0), taxon_b = character(0))
  }
  write.table(frame, file, sep = "\t", quote = FALSE, row.names = FALSE)
}

clique <- function(nodes) {
  if (length(nodes) < 2) return(list())
  combos <- combn(sort(nodes), 2)
  lapply(seq_len(ncol(combos)), function(j) combos[, j])
}

taxa <- sprintf("t%03d", seq_len(p))
for (name in names(scenarios)) {
  sc <- scenarios[[name]]
  nodes <- c(sc$env, sc$hidden)
  for (rep in seq_len(reps) - 1) {
    set.seed(2000 * match(name, names(scenarios)) + rep)
    A <- randomA(p, names_species = taxa, diagonal = -1, connectance = 0.05,
                 scale_off_diagonal = 0.3, symmetric = FALSE)
    base_rate <- runif(p, 0.6, 1.2)
    effects <- matrix(0, p, length(nodes))
    neighbours <- list()
    for (k in seq_along(nodes)) {
      who <- sample(p, responders)
      effects[who, k] <- sample(c(-1, 1), responders, replace = TRUE) * runif(responders, 0.25, 0.4)
      neighbours[[nodes[k]]] <- taxa[who]
    }
    drivers <- matrix(rnorm(n * length(nodes)), n, length(nodes))
    abundance <- matrix(0, n, p)
    for (s in seq_len(n)) {
      rates <- pmax(base_rate + effects %*% drivers[s, ] + rnorm(p, sd = 0.2), 0.05)
      sim <- simulateGLV(p, names_species = taxa, A = A, x0 = runif(p, 0.1, 1),
                         growth_rates = as.numeric(rates), stochastic = FALSE,
                         t_end = 200, norm = FALSE)
      final <- SummarizedExperiment::assay(sim, "counts")
      abundance[s, ] <- pmax(final[, ncol(final)], 0)
    }
    depth <- round(exp(rnorm(n, log(20000), 0.5)))
    counts <- t(vapply(seq_len(n), function(s) {
      prob <- abundance[s, ] / sum(abundance[s, ])
      as.numeric(rmultinom(1, depth[s], prob))
    }, numeric(p)))
    samples <- sprintf("s%03d", seq_len(n))
    dimnames(counts) <- list(samples, taxa)
    env <- data.frame(row.names = samples)
    for (k in seq_along(sc$env)) {
      value <- drivers[, k]
      if (k == 1 && sc$error_sd > 0) value <- value + rnorm(n, sd = sc$error_sd)
      env[[sc$env[k]]] <- value
    }
    folder <- file.path(out, sprintf("%s_rep%d", name, rep))
    dir.create(folder, recursive = TRUE, showWarnings = FALSE)
    write.table(data.frame(sample = samples, counts, check.names = FALSE),
                file.path(folder, "counts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
    write.table(data.frame(sample = samples, env, check.names = FALSE),
                file.path(folder, "env.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
    linked <- (A != 0 | t(A != 0)) & upper.tri(A)
    edges <- which(linked, arr.ind = TRUE)
    truth <- lapply(seq_len(nrow(edges)), function(i) taxa[edges[i, ]])
    write_pairs(truth, file.path(folder, "truth_edges.tsv"))
    write_pairs(unlist(lapply(sc$env, function(v) clique(neighbours[[v]])), recursive = FALSE),
                file.path(folder, "env_pairs.tsv"))
    write_pairs(unlist(lapply(sc$hidden, function(v) clique(neighbours[[v]])), recursive = FALSE),
                file.path(folder, "hidden_pairs.tsv"))
    cat(name, rep, "edges", length(truth), "zeros", round(mean(counts == 0), 3), "\n")
  }
}
cat("done", out, "\n")
