\name{mt_validate}
\alias{mt_validate}
\title{Validate a MicroTriad project}
\usage{
mt_validate(config, quiet = FALSE)
}
\arguments{
\item{config}{Path of \code{config.yaml}.}
\item{quiet}{If \code{FALSE}, print the output of the tool.}
}
\value{
The lines printed by the tool, invisibly. Stops with the tool's error text
(for example \code{Error E003: ...} followed by how to fix it) when
validation fails.
}
\description{
Runs \code{microtriad validate}: checks and aligns the data and the
configuration without analysing them.
}
\examples{
\dontrun{
mt_validate("project/config.yaml")
}
}
