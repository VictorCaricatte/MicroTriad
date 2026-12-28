#' Locate the MicroTriad command-line tool
#'
#' Looks for the executable in this order: the `microtriad.cli` option, the
#' `MICROTRIAD_CLI` environment variable, then `microtriad` on the `PATH`.
#'
#' @return The path of the executable (character scalar).
#' @export
mt_cli <- function() {
  path <- mt_cli_or_null()
  if (!nzchar(path)) {
    stop(
      "MicroTriad command-line tool not found. Install it (pip install . in the MicroTriad source folder) ",
      "and put it on the PATH, or point to it with ",
      "options(microtriad.cli = \"/path/to/microtriad\") or the MICROTRIAD_CLI ",
      "environment variable.",
      call. = FALSE
    )
  }
  path
}

mt_cli_or_null <- function() {
  candidates <- c(
    getOption("microtriad.cli", ""),
    Sys.getenv("MICROTRIAD_CLI", ""),
    unname(Sys.which("microtriad"))
  )
  for (candidate in candidates) {
    if (is.character(candidate) && length(candidate) == 1L && nzchar(candidate) &&
        file.exists(candidate)) {
      return(normalizePath(candidate, winslash = "/"))
    }
  }
  ""
}

mt_call <- function(args) {
  cli <- mt_cli()
  out <- suppressWarnings(system2(cli, args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  out <- as.character(out)
  if (!is.null(status) && status != 0L) {
    first <- grep("^(Error|Internal failure)", out)
    text <- if (length(first)) out[first[1L]:length(out)] else out
    if (!length(text)) text <- sprintf("microtriad exited with status %s", status)
    stop(paste(text, collapse = "\n"), call. = FALSE)
  }
  out
}

mt_results_path <- function(out) {
  line <- grep("^Results in ", out, value = TRUE)
  if (!length(line)) stop("could not find 'Results in <folder>' in the output", call. = FALSE)
  normalizePath(sub("^Results in ", "", line[length(line)]), winslash = "/", mustWork = FALSE)
}

mt_config_arg <- function(config) {
  if (!is.character(config) || length(config) != 1L || !file.exists(config)) {
    stop("config must be the path of an existing config.yaml", call. = FALSE)
  }
  shQuote(normalizePath(config, winslash = "/"))
}

mt_show <- function(out, quiet) {
  if (!quiet && length(out)) cat(out, sep = "\n")
  invisible(out)
}

#' Version of the MicroTriad command-line tool
#'
#' @return The version string printed by `microtriad version`.
#' @export
mt_version <- function() {
  out <- mt_call("version")
  trimws(out[length(out)])
}

#' Validate a MicroTriad project
#'
#' Runs `microtriad validate`: checks and aligns the data and the configuration
#' without analysing them.
#'
#' @param config Path of `config.yaml`.
#' @param quiet If `FALSE`, print the output of the tool.
#' @return The lines printed by the tool, invisibly. Stops with the tool's
#'   error text (for example `Error E003: ...`) when validation fails.
#' @export
mt_validate <- function(config, quiet = FALSE) {
  mt_show(mt_call(c("validate", mt_config_arg(config))), quiet)
}

#' Run a MicroTriad analysis
#'
#' Runs `microtriad run` and returns the folder with the results.
#'
#' @param config Path of `config.yaml`.
#' @param profile `NULL` (use the profile in `config.yaml`), `"quick"`,
#'   `"standard"` or `"publication"`.
#' @param resume Reuse stages saved by an earlier run with the same data and
#'   settings.
#' @param quiet If `FALSE`, print the output of the tool when it finishes.
#' @param only `NULL` (full analysis), `"diversity"` or `"network"`.
#' @return The path of the results folder; the tool's output lines are in the
#'   `"log"` attribute. Stops with the tool's error text when the run fails.
#' @export
mt_run <- function(config, profile = NULL, resume = FALSE, quiet = TRUE, only = NULL) {
  args <- c("run", mt_config_arg(config))
  if (!is.null(profile)) {
    profile <- match.arg(profile, c("quick", "standard", "publication"))
    args <- c(args, "--profile", profile)
  }
  if (!is.null(only)) {
    only <- match.arg(only, c("diversity", "network"))
    args <- c(args, "--only", only)
  }
  args <- c(args, if (isTRUE(resume)) "--resume" else "--no-resume")
  if (isTRUE(quiet)) args <- c(args, "--quiet")
  out <- mt_call(args)
  mt_show(out, quiet)
  structure(mt_results_path(out), log = out)
}

#' Plan the sample size with MicroTriad
#'
#' Runs `microtriad design`: simulates from the pilot data in `config.yaml`
#' and reports the expected precision and sensitivity for each sample size.
#'
#' @param config Path of `config.yaml`.
#' @param n Sample sizes to simulate (integer vector).
#' @param reps Simulations per scenario.
#' @param depth Sequencing depth relative to the pilot (numeric vector).
#' @param gradient Environmental effect relative to the pilot (numeric vector).
#' @param quiet If `FALSE`, print the output of the tool.
#' @return The path of the folder written by the tool; the output lines are in
#'   the `"log"` attribute.
#' @export
mt_design <- function(config, n, reps = 3L, depth = 1, gradient = 1, quiet = FALSE) {
  numbers <- function(x) paste(format(x, scientific = FALSE, trim = TRUE), collapse = ",")
  args <- c(
    "design", mt_config_arg(config), "--n", numbers(as.integer(n)),
    "--reps", as.integer(reps), "--depth", numbers(depth), "--gradient", numbers(gradient)
  )
  out <- mt_call(args)
  mt_show(out, quiet)
  structure(mt_results_path(out), log = out)
}
