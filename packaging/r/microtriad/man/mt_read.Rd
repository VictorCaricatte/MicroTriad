\name{mt_read}
\alias{mt_read}
\title{Read a MicroTriad results folder}
\usage{
mt_read(result_dir)
}
\arguments{
\item{result_dir}{Results folder (as returned by \code{\link{mt_run}}).}
}
\value{
A named list with one data frame per TSV file in the folder and its
subfolders (\code{edges}, \code{nodes}, \code{evidence}, \code{qc_samples},
\code{qc_taxa}, \code{alpha}, module and integration tables when present; a
name used in two subfolders is prefixed by the subfolder name), plus
\code{manifest} (the parsed \code{manifest.json}) and \code{notices} (data
frame with columns \code{code} and \code{message}). Columns with
\code{True}/\code{False} values are logical; identifier columns stay
character.
}
\description{
Reads every table written by \code{microtriad run} or \code{microtriad design}.
}
\examples{
\dontrun{
res <- mt_read(mt_run("project/config.yaml"))
table(res$edges$edge_class)
}
}
