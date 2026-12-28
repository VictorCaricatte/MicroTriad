\name{mt_to_igraph}
\alias{mt_to_igraph}
\title{Convert MicroTriad results to an igraph graph}
\usage{
mt_to_igraph(result, classes = NULL)
}
\arguments{
\item{result}{A list returned by \code{\link{mt_read}} or the path of a
results folder.}
\item{classes}{Optional edge classes to keep (for example
\code{"conditional"}).}
}
\value{
An undirected \code{igraph} graph whose vertex attributes come from
\code{nodes.tsv} and edge attributes from \code{edges.tsv}. The \code{weight}
column is dropped when it is missing for every edge (profiles without
conditional weights), so igraph does not treat it as a weight.
}
\description{
Needs the \pkg{igraph} package.
}
\examples{
\dontrun{
g <- mt_to_igraph(mt_read("results/23-12-2026_project"), classes = "conditional")
}
}
