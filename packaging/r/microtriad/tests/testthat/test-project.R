test_that("the dictionary is guessed from column classes", {
  sim <- simulate_counts()
  dict <- mt_guess_dictionary(sim$metadata, condition_on = "ph", block = "site")
  expect_equal(names(dict), names(sim$metadata))
  expect_equal(dict$ph, list(role = "environment", type = "continuous"))
  expect_equal(dict$temperature, list(role = "environment", type = "continuous"))
  expect_equal(dict$sampled, list(role = "time", type = "date"))
  expect_equal(dict$site, list(role = "block", type = "categorical"))
})

test_that("categorical condition_on columns stay environment", {
  meta <- data.frame(soil = c("clay", "sand"), batch = c("b1", "b2"))
  dict <- mt_guess_dictionary(meta, condition_on = "soil")
  expect_equal(dict$soil, list(role = "environment", type = "categorical"))
  expect_equal(dict$batch, list(role = "group", type = "categorical"))
})

test_that("given dictionary entries replace the guess", {
  sim <- simulate_counts()
  given <- data.frame(variable = c("temperature", "site"), role = c("technical", "group"),
                      type = c("continuous", "categorical"), unit = c("degC", NA))
  dict <- mt_guess_dictionary(sim$metadata, "ph", dictionary = given)
  expect_equal(dict$temperature, list(role = "technical", type = "continuous", unit = "degC"))
  expect_equal(dict$site, list(role = "group", type = "categorical"))
  listed <- mt_guess_dictionary(sim$metadata, "ph",
                                dictionary = list(ph = list(role = "environment",
                                                            type = "continuous", unit = "pH")))
  expect_equal(listed$ph$unit, "pH")
  expect_error(mt_guess_dictionary(sim$metadata, "ph", dictionary = list(nope = list())),
               "not metadata columns")
  expect_error(mt_guess_dictionary(sim$metadata, "site", block = "site"), "block column")
})

test_that("dates are written as DD-MM-YYYY and missing values as empty cells", {
  meta <- data.frame(
    when = as.Date(c("2026-03-02", NA, "2026-12-31")),
    at = as.POSIXct(c("2026-01-05 10:00:00", "2026-01-06 11:00:00", NA), tz = "UTC"),
    group = factor(c("a", NA, "b"))
  )
  out <- microtriad:::mt_format_dates(meta)
  expect_equal(out$when, c("02-03-2026", NA, "31-12-2026"))
  expect_equal(out$at, c("05-01-2026", "06-01-2026", NA))
  expect_type(out$group, "character")
})

test_that("ranks are collapsed into a lineage, skipping missing ranks", {
  ranks <- rbind(t1 = c("Bacteria", "Firmicutes", NA, "Bacillus"),
                 t2 = c("Archaea", "", "p__X", "g__Y"))
  colnames(ranks) <- c("Domain", "Phylum", "Class", "Genus")
  lineage <- microtriad:::mt_lineage(ranks)
  expect_equal(unname(lineage), c("d__Bacteria; p__Firmicutes; g__Bacillus",
                                  "d__Archaea; p__X; g__Y"))
  expect_equal(names(lineage), c("t1", "t2"))
  given <- c(t1 = "k__A; p__B")
  expect_identical(microtriad:::mt_lineage(given), given)
})

test_that("a project is written with the built-in template", {
  local_mocked_bindings(mt_cli_or_null = function() "")
  sim <- simulate_counts()
  dir <- file.path(scratch_dir(), "proj")
  config <- mt_write_project(sim$counts, sim$metadata, dir, c("ph", "temperature"),
                             taxonomy = sim$taxonomy, block = "site", profile = "quick",
                             modules = list(enabled = FALSE), seed = 7L)
  expect_true(file.exists(config))
  for (f in c("abundance.tsv", "metadata.tsv", "dictionary.yaml", "taxonomy.tsv")) {
    expect_true(file.exists(file.path(dir, "data", f)))
  }
  abundance <- read_tsv_raw(file.path(dir, "data", "abundance.tsv"))
  expect_equal(names(abundance), c("taxon_id", colnames(sim$counts)))
  expect_equal(abundance$taxon_id, rownames(sim$counts))
  expect_equal(as.numeric(abundance$S03), unname(sim$counts[, "S03"]))
  meta <- read_tsv_raw(file.path(dir, "data", "metadata.tsv"))
  expect_equal(names(meta)[1], "sample_id")
  expect_equal(meta$sampled[1:2], c("01-03-2026", "02-03-2026"))
  tax <- read_tsv_raw(file.path(dir, "data", "taxonomy.tsv"))
  expect_equal(names(tax), c("Feature ID", "Taxon"))
  expect_equal(tax$Taxon[3], "k__Bacteria; g__G3")
  cfg <- yaml::read_yaml(config)
  expect_equal(cfg$profile, "quick")
  expect_equal(cfg$seed, 7L)
  expect_equal(cfg$project, "proj")
  expect_equal(unlist(cfg$network$condition_on), c("ph", "temperature"))
  expect_equal(cfg$network$subsample_by, "site")
  expect_false(cfg$modules$enabled)
  expect_equal(cfg$inputs$taxonomy, "data/taxonomy.tsv")
  dict <- yaml::read_yaml(file.path(dir, "data", "dictionary.yaml"))$variables
  expect_equal(dict$site$role, "block")
  expect_error(mt_write_project(sim$counts, sim$metadata, dir, "ph"), "already exists")
})

test_that("one condition_on column is still written as a YAML list", {
  local_mocked_bindings(mt_cli_or_null = function() "")
  sim <- simulate_counts()
  dir <- file.path(scratch_dir(), "one")
  config <- mt_write_project(sim$counts, sim$metadata, dir, "ph",
                             report = list(figure_formats = "png"))
  text <- readLines(config)
  expect_true(any(grepl("^  - ph$", text)))
  expect_true(any(grepl("^  - png$", text)))
  expect_true(any(grepl("taxonomy: ~", text, fixed = TRUE)))
})

test_that("bad inputs are refused before anything is written", {
  sim <- simulate_counts()
  dir <- file.path(scratch_dir(), "bad")
  bad <- sim$counts
  bad[1, 1] <- 1.5
  expect_error(mt_write_project(bad, sim$metadata, dir, "ph"), "integer")
  bad[1, 1] <- -1
  expect_error(mt_write_project(bad, sim$metadata, dir, "ph"), "non-negative")
  expect_error(mt_write_project(sim$counts, sim$metadata, dir, "salinity"), "not metadata")
  expect_error(mt_write_project(sim$counts, sim$metadata, dir, character()), "condition_on")
  other <- sim$metadata
  rownames(other) <- paste0("X", rownames(other))
  expect_error(mt_write_project(sim$counts, other, dir, "ph"), "no sample ID")
  expect_false(dir.exists(dir))
})
