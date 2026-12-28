\name{microtriad-package}
\alias{microtriad-package}
\alias{microtriad}
\docType{package}
\title{R Interface to the 'MicroTriad' Command-Line Tool}
\description{
Writes MicroTriad projects from count tables or \code{phyloseq} objects, runs
the MicroTriad command-line tool and reads its results back into R.

Typical use: \code{\link{mt_from_phyloseq}} or \code{\link{mt_write_project}}
to write the project, \code{\link{mt_validate}} to check it,
\code{\link{mt_run}} to analyse it, \code{\link{mt_read}} to load the tables
and \code{\link{mt_to_igraph}} to get the network as a graph.
The tool is located by \code{\link{mt_cli}}.
}
\keyword{package}
