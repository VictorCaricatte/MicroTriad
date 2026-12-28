# Reference values from iNEXT (Hsieh, Ma and Chao 2016) for tests/unit/test_coverage.py.
# Run from the repository root: Rscript tests/reference/inext/make_reference.R
# Uses the package's internal functions so that no bootstrap noise enters.
suppressPackageStartupMessages(library(iNEXT))
here <- "tests/reference/inext"
data <- read.delim(file.path(here, "communities.tsv"))
ns <- asNamespace("iNEXT")
q <- c(0, 1, 2, 3)
communities <- split(data$count, data$community)
size_rows <- list(); cov_rows <- list(); asy_rows <- list(); boot_rows <- list()
default_c <- min(sapply(communities, function(x) ns$Chat.Ind(x, 2 * sum(x))))
for (name in names(communities)) {
  x <- communities[[name]]
  n <- sum(x)
  m <- sort(unique(c(1, 2, floor(n / 3), floor(n / 3) + 0.5, n - 1, n, n + 1,
                     floor(1.5 * n), 2 * n)))
  m <- m[m >= 1]
  qd <- ns$TD.m.est(x, m, q)
  size_rows[[name]] <- data.frame(community = name, m = rep(m, length(q)),
                                  q = rep(q, each = length(m)), qD = qd,
                                  SC = rep(ns$Chat.Ind(x, m), length(q)))
  levels <- c(0.5, 0.8, 0.9, 0.95, 0.99, default_c)
  levels <- levels[levels < 1]
  inv <- ns$invChat.Ind(x, q, levels)
  inv$C <- rep(levels, length(q))
  inv$community <- name
  cov_rows[[name]] <- inv
  asy_rows[[name]] <- data.frame(community = name, q = q,
                                 estimated = ns$Diversity_profile(x, q),
                                 empirical = ns$Diversity_profile_MLE(x, q))
  p <- ns$EstiBootComm.Ind(x)
  boot_rows[[name]] <- data.frame(community = name, rank = seq_along(p), prob = p)
}
write_tsv <- function(rows, file) {
  out <- do.call(rbind, rows)
  write.table(out, file.path(here, file), sep = "\t", quote = FALSE, row.names = FALSE)
}
write_tsv(size_rows, "size_based.tsv")
write_tsv(cov_rows, "coverage_based.tsv")
write_tsv(asy_rows, "asymptotic.tsv")
write_tsv(boot_rows, "bootstrap_community.tsv")
writeLines(c(paste("iNEXT", as.character(packageVersion("iNEXT"))),
             paste("default coverage", format(default_c, digits = 17))),
           file.path(here, "VERSION.txt"))
