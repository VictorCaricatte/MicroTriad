# Independent simulated data: the NorTA scheme of SPIEC-EASI (Kurtz et al. 2015, PLoS Comput
# Biol 11:e1004226), with the environment as extra nodes of the graph.
#
# Taxa marginals are zero-inflated negative binomials fitted by SpiecEasi to the American Gut
# data that ship with it (amgut1.filt); the taxa graph is SpiecEasi::make_graph and the
# precision matrix SpiecEasi::graph2prec. Environmental variables are added as nodes linked to
# responder taxa; they keep their Gaussian scale and are written as metadata, then removed from
# the counts. Conditioning on a node removes the dependence it induces among its neighbours,
# so the truth is exact: direct edges are taxon-taxon edges; environment-driven pairs are pairs
# of neighbours of a measured node; hidden pairs are pairs of neighbours of an unmeasured node.
#
# Usage: Rscript make_norta.R <out> <reps> <n> <p> [graph]

suppressPackageStartupMessages(library(SpiecEasi))
args <- commandArgs(trailingOnly = TRUE)
out <- args[1]
reps <- as.integer(args[2])
n <- as.integer(args[3])
p <- as.integer(args[4])
graph_type <- if (length(args) >= 5) args[5] else "cluster"
responders <- 12

data(amgut1.filt)
abundant <- order(colSums(amgut1.filt), decreasing = TRUE)[seq_len(p)]
params <- get_comm_params(amgut1.filt[, abundant], mar = 2, distr = "zinegbin")
paramat <- data.frame(apply(do.call("rbind", params), 2, as.numeric))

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
    set.seed(1000 * match(name, names(scenarios)) + rep)
    g <- make_graph(graph_type, p, p)
    D <- p + length(nodes)
    full <- matrix(0, D, D)
    full[seq_len(p), seq_len(p)] <- g
    neighbours <- list()
    for (k in seq_along(nodes)) {
      who <- sample(p, responders)
      full[p + k, who] <- 1
      full[who, p + k] <- 1
      neighbours[[nodes[k]]] <- taxa[who]
    }
    full <- structure(full, class = "graph")
    theta <- graph2prec(full)
    cor <- cov2cor(prec2cov(theta))
    z <- rmvnorm(n, rep(0, D), Sigma = cor)
    u <- pnorm(z[, seq_len(p), drop = FALSE])
    counts <- t(matrix(VGAM::qzinegbin(t(u), munb = paramat$munb, size = paramat$size,
                                       pstr0 = paramat$pstr0), p, n))
    counts[!is.finite(counts)] <- max(counts[is.finite(counts)])
    samples <- sprintf("s%03d", seq_len(n))
    dimnames(counts) <- list(samples, taxa)
    env <- data.frame(row.names = samples)
    for (k in seq_along(sc$env)) {
      value <- z[, p + k]
      if (k == 1 && sc$error_sd > 0) value <- value + rnorm(n, sd = sc$error_sd)
      env[[sc$env[k]]] <- value
    }
    folder <- file.path(out, sprintf("%s_rep%d", name, rep))
    dir.create(folder, recursive = TRUE, showWarnings = FALSE)
    write.table(data.frame(sample = samples, counts, check.names = FALSE),
                file.path(folder, "counts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
    write.table(data.frame(sample = samples, env, check.names = FALSE),
                file.path(folder, "env.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
    edges <- which(g[seq_len(p), seq_len(p)] != 0 & upper.tri(g), arr.ind = TRUE)
    truth <- lapply(seq_len(nrow(edges)), function(i) taxa[edges[i, ]])
    write_pairs(truth, file.path(folder, "truth_edges.tsv"))
    write_pairs(unlist(lapply(sc$env, function(v) clique(neighbours[[v]])), recursive = FALSE),
                file.path(folder, "env_pairs.tsv"))
    write_pairs(unlist(lapply(sc$hidden, function(v) clique(neighbours[[v]])), recursive = FALSE),
                file.path(folder, "hidden_pairs.tsv"))
  }
}
cat("done", out, "\n")
