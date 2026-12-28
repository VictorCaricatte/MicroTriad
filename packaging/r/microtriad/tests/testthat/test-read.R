write_fake_results <- function() {
  root <- file.path(scratch_dir(), "23-12-2026_fake")
  dir.create(file.path(root, "02_qc"), recursive = TRUE)
  dir.create(file.path(root, "05_network"))
  dir.create(file.path(root, "06_modules"))
  dir.create(file.path(root, "07_integration"))
  dir.create(file.path(root, "01_validation"))
  file.create(file.path(root, "01_validation", "removed_samples.tsv"))
  writeBin(charToRaw("\r\n"), file.path(root, "01_validation", "dispersion.tsv"))
  writeLines(c("taxon_a\ttaxon_b\tsign\tfreq_marginal\tedge_class\tmasked\tfdr\tlabel_a",
               "001\t002\t1\t0.9\tconditional\tFalse\t0.01\tG1 (001)",
               "001\t003\t-1\t0.5\tenvironment_mediated\tTrue\t\tG1 (001)"),
             file.path(root, "05_network", "edges.tsv"))
  writeLines(c("taxon_id\tprevalence\tdegree_conditional\tlabel",
               "001\t1\t1\tG1 (001)", "002\t0.5\t1\tG2 (002)", "003\t0.25\t0\tG3 (003)"),
             file.path(root, "05_network", "nodes.tsv"))
  writeLines(c("sample_id\tdepth\tkept", "S1\t100\tTrue", "S2\t5\tFalse"),
             file.path(root, "02_qc", "qc_samples.tsv"))
  writeLines(c("module\tsize", "1\t3"), file.path(root, "06_modules", "summary.tsv"))
  writeLines(c("factor\tr", "ph\t0.4"), file.path(root, "07_integration", "summary.tsv"))
  jsonlite::write_json(
    list(microtriad_version = "0.1.0", seed = 42,
         notices = list(list(code = "W202", message = "0 latent factor(s)"),
                        list(code = "W303", message = "few edges"))),
    file.path(root, "manifest.json"), auto_unbox = TRUE
  )
  root
}

test_that("every table, the manifest and the notices are read", {
  res <- mt_read(write_fake_results())
  expect_setequal(names(res), c("edges", "nodes", "qc_samples", "modules_summary",
                                "integration_summary", "removed_samples", "dispersion",
                                "manifest", "notices"))
  expect_equal(dim(res$dispersion), c(0L, 0L))
  expect_equal(nrow(res$edges), 2L)
  expect_equal(nrow(res$removed_samples), 0L)
  expect_type(res$edges$taxon_a, "character")
  expect_equal(res$edges$taxon_a, c("001", "001"))
  expect_type(res$edges$sign, "integer")
  expect_type(res$edges$freq_marginal, "double")
  expect_equal(res$edges$masked, c(FALSE, TRUE))
  expect_equal(res$edges$fdr, c(0.01, NA))
  expect_equal(res$nodes$taxon_id, c("001", "002", "003"))
  expect_equal(res$qc_samples$kept, c(TRUE, FALSE))
  expect_equal(res$manifest$seed, 42)
  expect_equal(res$notices, data.frame(code = c("W202", "W303"),
                                       message = c("0 latent factor(s)", "few edges")))
})

test_that("a folder without manifest gives empty notices", {
  root <- scratch_dir()
  writeLines(c("taxon_id\tdegree", "a\t1"), file.path(root, "nodes.tsv"))
  res <- mt_read(root)
  expect_null(res$manifest)
  expect_equal(nrow(res$notices), 0L)
  expect_equal(res$nodes$taxon_id, "a")
  expect_error(mt_read(file.path(root, "missing")), "existing results folder")
})

test_that("results become an igraph graph", {
  skip_if_not_installed("igraph")
  res <- mt_read(write_fake_results())
  g <- mt_to_igraph(res)
  expect_equal(igraph::vcount(g), 3L)
  expect_equal(igraph::ecount(g), 2L)
  expect_false(igraph::is_directed(g))
  expect_equal(igraph::E(g)$edge_class, c("conditional", "environment_mediated"))
  expect_equal(igraph::V(g)$label, c("G1 (001)", "G2 (002)", "G3 (003)"))
  only <- mt_to_igraph(res, classes = "conditional")
  expect_equal(igraph::ecount(only), 1L)
  res$nodes <- res$nodes[1:2, ]
  expect_equal(igraph::vcount(mt_to_igraph(res)), 3L)
})
