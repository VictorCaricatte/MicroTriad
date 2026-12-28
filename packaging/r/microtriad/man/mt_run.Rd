\name{mt_run}
\alias{mt_run}
\title{Run a MicroTriad analysis}
\usage{
mt_run(config, profile = NULL, resume = FALSE, quiet = TRUE, only = NULL)
}
\arguments{
\item{config}{Path of \code{config.yaml}.}
\item{profile}{\code{NULL} (use the profile in \code{config.yaml}),
\code{"quick"}, \code{"standard"} or \code{"publication"}.}
\item{resume}{Reuse stages saved by an earlier run with the same data and
settings.}
\item{quiet}{If \code{FALSE}, print the output of the tool when it finishes.}
\item{only}{\code{NULL} (full analysis), \code{"diversity"} or
\code{"network"}.}
}
\value{
The path of the results folder; the output lines of the tool (notices,
number of samples and edges) are in the \code{"log"} attribute. Stops with the
tool's error text when the run fails.
}
\description{
Runs \code{microtriad run} and returns the folder with the results. Each run
writes a new dated folder under the \code{output} of the configuration.
}
\examples{
\dontrun{
out <- mt_run("project/config.yaml", profile = "quick")
res <- mt_read(out)
}
}
