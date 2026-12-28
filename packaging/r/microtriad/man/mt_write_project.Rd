\name{mt_write_project}
\alias{mt_write_project}
\title{Write a MicroTriad project folder}
\usage{
mt_write_project(counts, metadata, dir, condition_on, dictionary = NULL,
  taxonomy = NULL, block = NULL, profile = "standard", ...,
  overwrite = FALSE)
}
\arguments{
\item{counts}{Taxa x samples matrix or data frame of raw integer counts, with
taxon IDs as row names and sample IDs as column names.}
\item{metadata}{Data frame with one row per sample and sample IDs as row
names. \code{Date} columns are written as DD-MM-YYYY; missing values as empty
cells.}
\item{dir}{Project folder (created if needed).}
\item{condition_on}{Metadata columns the conditional network adjusts for.}
\item{dictionary}{\code{NULL} to guess every entry, or entries that replace
the guess (see \code{\link{mt_guess_dictionary}}).}
\item{taxonomy}{Optional: a character vector of lineages named by taxon ID,
or a taxa x ranks matrix or data frame (ranks are collapsed into
\code{"k__...; p__...; g__..."}, skipping missing ranks).}
\item{block}{Optional block column (repeated measures); it becomes
\code{network.subsample_by}.}
\item{profile}{\code{"quick"}, \code{"standard"} or \code{"publication"}.}
\item{...}{Named values merged into \code{config.yaml}: a list merges into the
section of the same name (\code{modules = list(enabled = TRUE)}), a scalar
sets a top-level field (\code{seed = 1}).}
\item{overwrite}{Replace an existing \code{config.yaml} in \code{dir}.}
}
\value{
The path of \code{config.yaml}.
}
\description{
Writes \code{data/abundance.tsv}, \code{data/metadata.tsv},
\code{data/dictionary.yaml}, the optional \code{data/taxonomy.tsv} and
\code{config.yaml}. The configuration starts from the template of
\code{microtriad init} when the tool is found, otherwise from a minimal
template that relies on the same defaults.
}
\examples{
counts <- matrix(rpois(60, 20), nrow = 3,
                 dimnames = list(c("t1", "t2", "t3"), sprintf("s\%02d", 1:20)))
meta <- data.frame(ph = runif(20, 5, 8), row.names = colnames(counts))
dir <- file.path(tempdir(), "mt_example")
config <- mt_write_project(counts, meta, dir, condition_on = "ph",
                           profile = "quick", overwrite = TRUE)
list.files(dir, recursive = TRUE)
unlink(dir, recursive = TRUE)
}
