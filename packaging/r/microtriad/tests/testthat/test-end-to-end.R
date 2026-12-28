test_that("a simulated project runs end to end with the real tool", {
  skip_if(microtriad:::mt_cli_or_null() == "", "MicroTriad command-line tool not found")
  sim <- simulate_counts(n = 40L, p = 15L)
  dir <- file.path(scratch_dir(), "e2e")
  config <- mt_write_project(sim$counts, sim$metadata, dir, c("ph", "temperature"),
                             taxonomy = sim$taxonomy, profile = "quick")
  expect_match(paste(mt_validate(config, quiet = TRUE), collapse = "\n"),
               "Samples aligned: 40 of 40 | taxa: 15", fixed = TRUE)
  out <- mt_run(config, profile = "quick")
  expect_true(dir.exists(out))
  expect_true(file.exists(file.path(out, "report.html")))
  res <- mt_read(out)
  expect_true(all(c("edges", "nodes", "qc_samples", "qc_taxa", "alpha") %in% names(res)))
  expect_gt(nrow(res$edges), 0L)
  expect_true(all(res$edges$edge_class %in%
                    c("conditional", "environment_mediated", "latent_mediated", "indeterminate")))
  expect_equal(nrow(res$qc_samples), 40L)
  expect_s3_class(res$notices, "data.frame")
  ph_driven <- sprintf("OTU%02d", 1:4)
  expect_true(any(res$edges$taxon_a %in% ph_driven & res$edges$taxon_b %in% ph_driven))
  if (requireNamespace("igraph", quietly = TRUE)) {
    g <- mt_to_igraph(res)
    expect_equal(igraph::ecount(g), nrow(res$edges))
  }
})

test_that("the tool's coded error is returned as an R error", {
  skip_if(microtriad:::mt_cli_or_null() == "", "MicroTriad command-line tool not found")
  sim <- simulate_counts(n = 30L, p = 8L)
  dir <- file.path(scratch_dir(), "broken")
  config <- mt_write_project(sim$counts, sim$metadata, dir, "ph")
  unlink(file.path(dir, "data", "abundance.tsv"))
  expect_error(mt_validate(config, quiet = TRUE), "^Error E007")
})
