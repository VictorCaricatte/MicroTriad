simulate_counts <- function(n = 40L, p = 15L, seed = 1L) {
  set.seed(seed)
  ph <- stats::runif(n, 5, 8)
  temperature <- stats::rnorm(n, 20, 3)
  eta <- matrix(stats::rnorm(n * p, 0, 0.3), n, p)
  eta[, 1:4] <- eta[, 1:4] + outer(ph - 6.5, c(1, 0.8, -0.8, -1))
  shared <- stats::rnorm(n)
  eta[, 5] <- eta[, 5] + shared
  eta[, 6] <- eta[, 6] + shared
  eta[, 7] <- eta[, 7] + 0.2 * (temperature - 20)
  counts <- t(matrix(stats::rnbinom(n * p, mu = exp(3 + eta), size = 5), n, p))
  ids <- sprintf("S%02d", seq_len(n))
  taxa <- sprintf("OTU%02d", seq_len(p))
  dimnames(counts) <- list(taxa, ids)
  metadata <- data.frame(
    ph = ph,
    temperature = temperature,
    sampled = as.Date("2026-03-01") + seq_len(n) - 1L,
    site = factor(rep(sprintf("site%d", 1:10), length.out = n)),
    row.names = ids
  )
  taxonomy <- cbind(
    Kingdom = "Bacteria",
    Phylum = rep(c("Firmicutes", "Proteobacteria", NA), length.out = p),
    Genus = sprintf("G%d", seq_len(p))
  )
  rownames(taxonomy) <- taxa
  list(counts = counts, metadata = metadata, taxonomy = taxonomy)
}

read_tsv_raw <- function(path) {
  utils::read.delim(path, colClasses = "character", check.names = FALSE, quote = "",
                    na.strings = character())
}

scratch_dir <- function() {
  path <- tempfile("mt_test_")
  dir.create(path)
  path
}
