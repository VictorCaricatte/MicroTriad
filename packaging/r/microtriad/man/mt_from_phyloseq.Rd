\name{mt_from_phyloseq}
\alias{mt_from_phyloseq}
\title{Write a MicroTriad project from a phyloseq object}
\usage{
mt_from_phyloseq(ps, dir, condition_on, ...)
}
\arguments{
\item{ps}{A \code{phyloseq} object with an OTU table and sample data.}
\item{dir}{Project folder.}
\item{condition_on}{Sample-data columns the conditional network adjusts for.}
\item{...}{Passed to \code{\link{mt_write_project}} (\code{block},
\code{dictionary}, \code{profile}, configuration sections,
\code{overwrite}).}
}
\value{
The path of \code{config.yaml}.
}
\description{
Extracts the OTU table (respecting \code{taxa_are_rows}), the sample data and
the taxonomy table (ranks collapsed into \code{"k__...; p__...; g__..."},
skipping missing ranks) and calls \code{\link{mt_write_project}}.
}
\examples{
\dontrun{
library(phyloseq)
config <- mt_from_phyloseq(ps, "project", condition_on = c("ph", "temperature"))
res <- mt_read(mt_run(config, profile = "quick"))
}
}
