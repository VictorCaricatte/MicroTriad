test_that("a phyloseq object becomes a project, whatever the orientation", {
  skip_if_not_installed("phyloseq")
  local_mocked_bindings(mt_cli_or_null = function() "")
  sim <- simulate_counts(n = 25L, p = 8L)
  ps <- phyloseq::phyloseq(
    phyloseq::otu_table(t(sim$counts), taxa_are_rows = FALSE),
    phyloseq::sample_data(sim$metadata),
    phyloseq::tax_table(sim$taxonomy)
  )
  dir <- file.path(scratch_dir(), "ps")
  config <- mt_from_phyloseq(ps, dir, condition_on = c("ph", "temperature"), block = "site")
  abundance <- read_tsv_raw(file.path(dir, "data", "abundance.tsv"))
  expect_equal(abundance$taxon_id, rownames(sim$counts))
  expect_equal(names(abundance)[-1], colnames(sim$counts))
  expect_equal(as.numeric(abundance$S05), unname(sim$counts[, "S05"]))
  tax <- read_tsv_raw(file.path(dir, "data", "taxonomy.tsv"))
  expect_equal(tax$Taxon[1], "k__Bacteria; p__Firmicutes; g__G1")
  meta <- read_tsv_raw(file.path(dir, "data", "metadata.tsv"))
  expect_equal(meta$sample_id, rownames(sim$metadata))
  expect_equal(meta$sampled[1], "01-03-2026")
  expect_equal(yaml::read_yaml(config)$network$subsample_by, "site")
})

test_that("a phyloseq object without taxonomy writes no taxonomy file", {
  skip_if_not_installed("phyloseq")
  local_mocked_bindings(mt_cli_or_null = function() "")
  sim <- simulate_counts(n = 25L, p = 8L)
  ps <- phyloseq::phyloseq(phyloseq::otu_table(sim$counts, taxa_are_rows = TRUE),
                           phyloseq::sample_data(sim$metadata))
  dir <- file.path(scratch_dir(), "ps2")
  config <- mt_from_phyloseq(ps, dir, condition_on = "ph")
  expect_false(file.exists(file.path(dir, "data", "taxonomy.tsv")))
  expect_null(yaml::read_yaml(config)$inputs$taxonomy)
})
