#' Guess the variable dictionary from the metadata
#'
#' Every metadata column gets a role and a type: columns in `condition_on` are
#' `environment` (continuous when numeric, categorical otherwise); the `block`
#' column is `block`/`categorical`; other numeric columns are
#' `environment`/`continuous`; `Date` and date-time columns are `time`/`date`;
#' everything else is `group`/`categorical`. Review the guess before
#' publishing: technical variables (batch, DNA concentration) should get the
#' role `technical`.
#'
#' @param metadata Data frame, one row per sample.
#' @param condition_on Columns the network is conditioned on.
#' @param block Optional block column (repeated measures).
#' @param dictionary Optional entries that replace the guess: a named list
#'   (`list(ph = list(role = "environment", type = "continuous", unit = "pH"))`)
#'   or a data frame with columns `variable`, `role`, `type` and optionally
#'   `unit`, `min`, `max`, `reference`, `error_sd`.
#' @return A named list with one entry (`role`, `type`, ...) per column.
#' @export
mt_guess_dictionary <- function(metadata, condition_on = character(), block = NULL,
                                dictionary = NULL) {
  metadata <- as.data.frame(metadata, stringsAsFactors = FALSE)
  if (!is.null(block) && block %in% condition_on) {
    stop("the block column cannot also be in condition_on", call. = FALSE)
  }
  out <- list()
  for (name in names(metadata)) {
    x <- metadata[[name]]
    numeric <- is.numeric(x) && !is.logical(x)
    entry <- if (!is.null(block) && identical(name, block)) {
      list(role = "block", type = "categorical")
    } else if (name %in% condition_on) {
      list(role = "environment", type = if (numeric) "continuous" else "categorical")
    } else if (inherits(x, c("Date", "POSIXt"))) {
      list(role = "time", type = "date")
    } else if (numeric) {
      list(role = "environment", type = "continuous")
    } else {
      list(role = "group", type = "categorical")
    }
    out[[name]] <- entry
  }
  given <- mt_dictionary_list(dictionary)
  unknown <- setdiff(names(given), names(metadata))
  if (length(unknown)) {
    stop("dictionary has variables that are not metadata columns: ",
         paste(unknown, collapse = ", "), call. = FALSE)
  }
  for (name in names(given)) {
    entry <- given[[name]]
    if (is.null(entry$role) || is.null(entry$type)) {
      stop("dictionary entry '", name, "' needs role and type", call. = FALSE)
    }
    out[[name]] <- entry
  }
  out
}

mt_dictionary_list <- function(dictionary) {
  if (is.null(dictionary)) return(list())
  if (is.data.frame(dictionary)) {
    key <- intersect(c("variable", "name", "column"), names(dictionary))
    if (!length(key)) stop("dictionary data frame needs a 'variable' column", call. = FALSE)
    fields <- intersect(c("role", "type", "unit", "min", "max", "reference", "error_sd"),
                        names(dictionary))
    out <- list()
    for (i in seq_len(nrow(dictionary))) {
      entry <- lapply(fields, function(f) dictionary[[f]][[i]])
      names(entry) <- fields
      entry <- entry[!vapply(entry, function(v) length(v) == 0L || is.na(v), logical(1))]
      out[[as.character(dictionary[[key[1L]]][[i]])]] <- entry
    }
    return(out)
  }
  if (is.list(dictionary) && !is.null(names(dictionary))) {
    if (identical(names(dictionary), "variables")) dictionary <- dictionary$variables
    return(lapply(dictionary, as.list))
  }
  stop("dictionary must be a named list or a data frame", call. = FALSE)
}

mt_format_dates <- function(metadata) {
  for (name in names(metadata)) {
    x <- metadata[[name]]
    if (inherits(x, "POSIXt")) x <- as.Date(x)
    if (inherits(x, "Date")) {
      metadata[[name]] <- ifelse(is.na(x), NA_character_, format(x, "%d-%m-%Y"))
    } else if (is.factor(x)) {
      metadata[[name]] <- as.character(x)
    }
  }
  metadata
}

mt_check_counts <- function(counts) {
  counts <- as.matrix(counts)
  if (is.null(rownames(counts)) || is.null(colnames(counts))) {
    stop("counts needs taxon IDs as row names and sample IDs as column names", call. = FALSE)
  }
  if (!is.numeric(counts)) stop("counts must be numeric", call. = FALSE)
  if (anyNA(counts)) stop("counts has missing values", call. = FALSE)
  if (any(counts < 0) || any(abs(counts - round(counts)) > 1e-8)) {
    stop("counts must be raw, non-negative integer read counts", call. = FALSE)
  }
  if (anyDuplicated(rownames(counts))) stop("counts repeats taxon IDs", call. = FALSE)
  if (anyDuplicated(colnames(counts))) stop("counts repeats sample IDs", call. = FALSE)
  storage.mode(counts) <- "double"
  round(counts)
}

mt_lineage <- function(taxonomy) {
  if (is.null(taxonomy)) return(NULL)
  if (is.character(taxonomy) && is.null(dim(taxonomy))) {
    if (is.null(names(taxonomy))) stop("taxonomy vector needs taxon IDs as names", call. = FALSE)
    return(taxonomy)
  }
  ranks <- as.matrix(taxonomy)
  if (is.null(rownames(ranks))) stop("taxonomy needs taxon IDs as row names", call. = FALSE)
  lowered <- tolower(colnames(ranks))
  if (length(lowered) == 1L || any(lowered %in% c("taxon", "taxonomy", "lineage"))) {
    column <- if (length(lowered) == 1L) 1L else which(lowered %in% c("taxon", "taxonomy",
                                                                       "lineage"))[1L]
    return(stats_setNames(as.character(ranks[, column]), rownames(ranks)))
  }
  prefix <- mt_rank_prefix(colnames(ranks))
  lineage <- apply(ranks, 1L, function(row) {
    keep <- !is.na(row) & nzchar(trimws(row))
    values <- trimws(row[keep])
    has_prefix <- grepl("^[a-z]__", values)
    paste(ifelse(has_prefix, values, paste0(prefix[keep], values)), collapse = "; ")
  })
  stats_setNames(as.character(lineage), rownames(ranks))
}

stats_setNames <- function(x, nm) {
  names(x) <- nm
  x
}

mt_rank_prefix <- function(ranks) {
  known <- c(domain = "d__", kingdom = "k__", superkingdom = "k__", phylum = "p__",
             class = "c__", order = "o__", family = "f__", genus = "g__", species = "s__")
  lowered <- tolower(ranks)
  prefix <- unname(known[lowered])
  missing <- is.na(prefix)
  prefix[missing] <- paste0(substr(lowered[missing], 1L, 1L), "__")
  prefix
}

mt_write_tsv <- function(frame, path) {
  utils::write.table(frame, path, sep = "\t", quote = FALSE, row.names = FALSE,
                     col.names = TRUE, na = "", fileEncoding = "UTF-8")
}

mt_template <- function() {
  cli <- mt_cli_or_null()
  if (nzchar(cli)) {
    where <- tempfile("mt_init_")
    on.exit(unlink(where, recursive = TRUE), add = TRUE)
    status <- suppressWarnings(system2(cli, c("init", shQuote(where)),
                                       stdout = TRUE, stderr = TRUE))
    path <- file.path(where, "config.yaml")
    if (file.exists(path)) return(yaml::read_yaml(path))
  }
  list(
    project = "my_project", profile = "standard", seed = 42L,
    inputs = list(abundance = "data/abundance.tsv", metadata = "data/metadata.tsv",
                  dictionary = "data/dictionary.yaml", taxonomy = NULL),
    network = list(condition_on = list(), subsample_by = NULL),
    output = "results/"
  )
}

mt_merge <- function(base, update) {
  for (name in names(update)) {
    value <- update[[name]]
    if (is.list(value) && !is.null(names(value)) && is.list(base[[name]])) {
      base[[name]] <- mt_merge(base[[name]], value)
    } else {
      base[name] <- list(value)
    }
  }
  base
}

mt_list_fields <- function(cfg) {
  fields <- list(network = "condition_on", diversity = "hill_q",
                 differential = c("continuous", "adjust", "methods", "r_methods"),
                 report = "figure_formats")
  for (section in names(fields)) {
    for (key in fields[[section]]) {
      value <- cfg[[section]][[key]]
      if (!is.null(value) && !is.list(value)) cfg[[section]][[key]] <- as.list(value)
    }
  }
  cfg
}

mt_project_name <- function(dir) {
  name <- gsub("[^A-Za-z0-9_.-]", "_", basename(normalizePath(dir, winslash = "/")))
  if (nzchar(name)) name else "my_project"
}

#' Write a MicroTriad project folder
#'
#' Writes `data/abundance.tsv`, `data/metadata.tsv`, `data/dictionary.yaml`,
#' the optional `data/taxonomy.tsv` and `config.yaml` (from the template of
#' `microtriad init` when the tool is found, otherwise from a minimal
#' template with the same defaults).
#'
#' @param counts Taxa x samples matrix or data frame of raw integer counts,
#'   with taxon IDs as row names and sample IDs as column names.
#' @param metadata Data frame with one row per sample and sample IDs as row
#'   names. `Date` columns are written as DD-MM-YYYY; missing values as empty
#'   cells.
#' @param dir Project folder (created if needed).
#' @param condition_on Metadata columns the conditional network adjusts for.
#' @param dictionary `NULL` to guess every entry, or entries that replace the
#'   guess (see [mt_guess_dictionary()]).
#' @param taxonomy Optional: a character vector of lineages named by taxon ID,
#'   or a taxa x ranks matrix/data frame (ranks are collapsed into
#'   `"k__...; p__...; g__..."`, skipping missing ranks).
#' @param block Optional block column (repeated measures); it becomes
#'   `network.subsample_by`.
#' @param profile `"quick"`, `"standard"` or `"publication"`.
#' @param ... Named values merged into `config.yaml`: a list merges into the
#'   section of the same name (`modules = list(enabled = TRUE)`), a scalar sets
#'   a top-level field (`seed = 1`).
#' @param overwrite Replace an existing `config.yaml` in `dir`.
#' @return The path of `config.yaml`.
#' @export
mt_write_project <- function(counts, metadata, dir, condition_on, dictionary = NULL,
                             taxonomy = NULL, block = NULL, profile = "standard", ...,
                             overwrite = FALSE) {
  profile <- match.arg(profile, c("quick", "standard", "publication"))
  if (missing(condition_on) || !length(condition_on)) {
    stop("condition_on needs at least one metadata column", call. = FALSE)
  }
  counts <- mt_check_counts(counts)
  metadata <- as.data.frame(metadata, stringsAsFactors = FALSE, check.names = FALSE)
  missing_cols <- setdiff(c(condition_on, block), names(metadata))
  if (length(missing_cols)) {
    stop("not metadata columns: ", paste(missing_cols, collapse = ", "), call. = FALSE)
  }
  ids <- rownames(metadata)
  if (!length(intersect(ids, colnames(counts)))) {
    stop("no sample ID is shared by colnames(counts) and rownames(metadata)", call. = FALSE)
  }
  config <- file.path(dir, "config.yaml")
  if (file.exists(config) && !isTRUE(overwrite)) {
    stop(config, " already exists; use overwrite = TRUE to replace it", call. = FALSE)
  }
  dir.create(file.path(dir, "data"), recursive = TRUE, showWarnings = FALSE)

  entries <- mt_guess_dictionary(metadata, condition_on, block, dictionary)
  abundance <- data.frame(taxon_id = rownames(counts), counts, check.names = FALSE,
                          stringsAsFactors = FALSE)
  mt_write_tsv(abundance, file.path(dir, "data", "abundance.tsv"))
  meta <- data.frame(sample_id = ids, mt_format_dates(metadata), check.names = FALSE,
                     stringsAsFactors = FALSE)
  mt_write_tsv(meta, file.path(dir, "data", "metadata.tsv"))
  yaml::write_yaml(list(variables = entries), file.path(dir, "data", "dictionary.yaml"),
                   fileEncoding = "UTF-8")

  lineage <- mt_lineage(taxonomy)
  if (!is.null(lineage)) {
    lineage <- lineage[intersect(names(lineage), rownames(counts))]
    tax <- data.frame(`Feature ID` = names(lineage), Taxon = unname(lineage),
                      check.names = FALSE, stringsAsFactors = FALSE)
    mt_write_tsv(tax, file.path(dir, "data", "taxonomy.tsv"))
  }

  cfg <- mt_template()
  cfg$project <- mt_project_name(dir)
  cfg$profile <- profile
  cfg <- mt_merge(cfg, list(
    inputs = list(abundance = "data/abundance.tsv", metadata = "data/metadata.tsv",
                  dictionary = "data/dictionary.yaml",
                  taxonomy = if (is.null(lineage)) NULL else "data/taxonomy.tsv"),
    network = list(condition_on = as.list(condition_on), subsample_by = block)
  ))
  extra <- list(...)
  if (length(extra) && (is.null(names(extra)) || any(!nzchar(names(extra))))) {
    stop("arguments in ... must be named (config sections or fields)", call. = FALSE)
  }
  cfg <- mt_list_fields(mt_merge(cfg, extra))
  yaml::write_yaml(cfg, config, fileEncoding = "UTF-8")
  normalizePath(config, winslash = "/")
}
