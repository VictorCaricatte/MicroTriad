test_that("a missing tool gives a clear error", {
  local_mocked_bindings(mt_cli_or_null = function() "")
  expect_error(mt_cli(), "MICROTRIAD_CLI")
  expect_error(mt_run(tempfile()), "MicroTriad command-line tool not found|config.yaml")
})

test_that("the tool is found through the option and the environment variable", {
  fake <- tempfile(fileext = ".exe")
  file.create(fake)
  withr_option <- options(microtriad.cli = fake)
  on.exit(options(withr_option), add = TRUE)
  expect_equal(mt_cli(), normalizePath(fake, winslash = "/"))
  options(microtriad.cli = NULL)
  old <- Sys.getenv("MICROTRIAD_CLI", unset = NA)
  Sys.setenv(MICROTRIAD_CLI = fake)
  on.exit(if (is.na(old)) Sys.unsetenv("MICROTRIAD_CLI") else Sys.setenv(MICROTRIAD_CLI = old),
          add = TRUE)
  expect_equal(mt_cli(), normalizePath(fake, winslash = "/"))
})

test_that("the results folder is parsed from the output", {
  out <- c("Notice W202: x", "Samples after QC: 40", "Results in C:\\a b\\results\\x")
  expect_match(microtriad:::mt_results_path(out), "a b/results/x$")
  expect_error(microtriad:::mt_results_path("nothing"), "Results in")
})
