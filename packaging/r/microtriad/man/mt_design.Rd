\name{mt_design}
\alias{mt_design}
\title{Plan the sample size with MicroTriad}
\usage{
mt_design(config, n, reps = 3L, depth = 1, gradient = 1, quiet = FALSE)
}
\arguments{
\item{config}{Path of \code{config.yaml} describing pilot data.}
\item{n}{Sample sizes to simulate (integer vector).}
\item{reps}{Simulations per scenario.}
\item{depth}{Sequencing depth relative to the pilot (numeric vector).}
\item{gradient}{Environmental effect relative to the pilot (numeric
vector).}
\item{quiet}{If \code{FALSE}, print the output of the tool.}
}
\value{
The path of the folder written by the tool; the output lines are in the
\code{"log"} attribute.
}
\description{
Runs \code{microtriad design}: simulates data like the pilot and reports the
expected precision and sensitivity of the network for each sample size.
}
\examples{
\dontrun{
plan <- mt_design("project/config.yaml", n = c(50, 100), reps = 3)
mt_read(plan)
}
}
