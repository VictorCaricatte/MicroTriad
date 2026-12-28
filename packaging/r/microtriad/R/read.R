mt_id_columns <- function(names) {
  grepl("^(taxon|taxon_[ab]|taxon_id|sample|sample_id|feature|feature_id|id|label|label_[ab])$",
        names) | grepl("_id$", names)
}

mt_read_tsv <- function(path) {
  first <- if (file.size(path) > 0) readLines(path, n = 1L, warn = FALSE) else character()
  if (!length(first) || !nzchar(trimws(first))) return(data.frame())
  frame <- utils::read.delim(path, colClasses = "character", check.names = FALSE,
                             na.strings = c("", "NA"), quote = "", comment.char = "",
                             encoding = "UTF-8", fileEncoding = "UTF-8")
  ids <- mt_id_columns(names(frame))
  if (ncol(frame)) ids[1L] <- TRUE
  for (i in which(!ids)) {
    x <- frame[[i]]
    values <- unique(x[!is.na(x)])
    if (length(values) && all(values %in% c("True", "False"))) {
      frame[[i]] <- x == "True"
    } else {
      frame[[i]] <- utils::type.convert(x, as.is = TRUE)
    }
  }
  frame
}

mt_table_names <- function(files, root) {
  base <- sub("\\.tsv$", "", basename(files))
  folder <- sub("^[0-9]+_", "", basename(dirname(files)))
  folder[normalizePath(dirname(files), winslash = "/") ==
           normalizePath(root, winslash = "/")] <- ""
  repeated <- base %in% base[duplicated(base)]
  base[repeated] <- ifelse(nzchar(folder[repeated]),
                           paste(folder[repeated], base[repeated], sep = "_"),
                           base[repeated])
  make.unique(base, sep = "_")
}

#' Read a MicroTriad results folder
#'
#' @param result_dir Results folder (as returned by [mt_run()]).
#' @return A named list with one data frame per TSV file in the folder and its
#'   subfolders (`edges`, `nodes`, `evidence`, `qc_samples`, `qc_taxa`,
#'   `alpha`, module and integration tables when present; a name used in two
#'   subfolders is prefixed by the subfolder name, e.g. `modules_summary`), plus
#'   `manifest` (the parsed `manifest.json`) and `notices` (data frame with
#'   columns `code` and `message`). Columns with `True`/`False` values are
#'   logical; identifier columns stay character.
#' @export
mt_read <- function(result_dir) {
  if (!is.character(result_dir) || length(result_dir) != 1L || !dir.exists(result_dir)) {
    stop("result_dir must be an existing results folder", call. = FALSE)
  }
  files <- sort(list.files(result_dir, pattern = "\\.tsv$", recursive = TRUE,
                           full.names = TRUE))
  out <- lapply(files, mt_read_tsv)
  names(out) <- mt_table_names(files, result_dir)
  manifest_path <- file.path(result_dir, "manifest.json")
  manifest <- if (file.exists(manifest_path)) {
    jsonlite::read_json(manifest_path, simplifyVector = TRUE)
  } else {
    NULL
  }
  notices <- data.frame(code = character(), message = character(), stringsAsFactors = FALSE)
  raw <- manifest$notices
  if (is.data.frame(raw) && nrow(raw)) {
    notices <- data.frame(code = as.character(raw$code), message = as.character(raw$message),
                          stringsAsFactors = FALSE)
  } else if (is.list(raw) && length(raw)) {
    notices <- data.frame(
      code = vapply(raw, function(n) as.character(n$code %||% NA), character(1)),
      message = vapply(raw, function(n) as.character(n$message %||% NA), character(1)),
      stringsAsFactors = FALSE
    )
  }
  out$manifest <- manifest
  out$notices <- notices
  out
}

`%||%` <- function(x, y) if (is.null(x)) y else x

#' Convert MicroTriad results to an igraph graph
#'
#' @param result A list returned by [mt_read()] or the path of a results
#'   folder.
#' @param classes Optional edge classes to keep (for example `"conditional"`).
#' @return An undirected `igraph` graph whose vertex attributes come from
#'   `nodes.tsv` and edge attributes from `edges.tsv`.
#' @export
mt_to_igraph <- function(result, classes = NULL) {
  if (!requireNamespace("igraph", quietly = TRUE)) {
    stop("mt_to_igraph() needs the igraph package", call. = FALSE)
  }
  if (is.character(result)) result <- mt_read(result)
  edges <- result$edges
  if (is.null(edges)) stop("the results have no edges table", call. = FALSE)
  if (!is.null(classes)) edges <- edges[edges$edge_class %in% classes, , drop = FALSE]
  if ("weight" %in% names(edges) && all(is.na(edges$weight))) edges$weight <- NULL
  ends <- c("taxon_a", "taxon_b")
  edges <- edges[, c(ends, setdiff(names(edges), ends)), drop = FALSE]
  nodes <- result$nodes
  if (is.null(nodes)) {
    nodes <- data.frame(taxon_id = unique(c(edges$taxon_a, edges$taxon_b)),
                        stringsAsFactors = FALSE)
  }
  extra <- setdiff(unique(c(edges$taxon_a, edges$taxon_b)), nodes[[1L]])
  if (length(extra)) {
    add <- nodes[rep(NA_integer_, length(extra)), , drop = FALSE]
    add[[1L]] <- extra
    nodes <- rbind(nodes, add)
  }
  igraph::graph_from_data_frame(edges, directed = FALSE, vertices = nodes)
}
