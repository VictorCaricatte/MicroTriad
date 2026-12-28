#' Write a MicroTriad project from a phyloseq object
#'
#' Extracts the OTU table (respecting `taxa_are_rows`), the sample data and the
#' taxonomy table (ranks collapsed into `"k__...; p__...; g__..."`, skipping
#' missing ranks) and calls [mt_write_project()].
#'
#' @param ps A `phyloseq` object with an OTU table and sample data.
#' @param dir Project folder.
#' @param condition_on Sample-data columns the conditional network adjusts for.
#' @param ... Passed to [mt_write_project()] (`block`, `dictionary`,
#'   `profile`, config sections, `overwrite`).
#' @return The path of `config.yaml`.
#' @export
mt_from_phyloseq <- function(ps, dir, condition_on, ...) {
  if (!requireNamespace("phyloseq", quietly = TRUE)) {
    stop("mt_from_phyloseq() needs the phyloseq package", call. = FALSE)
  }
  otu <- phyloseq::otu_table(ps)
  counts <- methods::as(otu, "matrix")
  if (!phyloseq::taxa_are_rows(otu)) counts <- t(counts)
  samples <- phyloseq::sample_data(ps, errorIfNULL = FALSE)
  if (is.null(samples)) stop("the phyloseq object has no sample_data", call. = FALSE)
  metadata <- data.frame(methods::as(samples, "data.frame"), check.names = FALSE,
                         stringsAsFactors = FALSE)
  ranks <- phyloseq::tax_table(ps, errorIfNULL = FALSE)
  taxonomy <- if (is.null(ranks)) NULL else methods::as(ranks, "matrix")
  mt_write_project(counts, metadata, dir, condition_on, taxonomy = taxonomy, ...)
}
