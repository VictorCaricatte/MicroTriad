\name{mt_cli}
\alias{mt_cli}
\title{Locate the MicroTriad command-line tool}
\usage{
mt_cli()
}
\description{
Looks for the executable in this order: the \code{microtriad.cli} option, the
\code{MICROTRIAD_CLI} environment variable, then \code{microtriad} on the
\code{PATH}.
}
\value{
The path of the executable (character scalar). Stops with an explanation when
the tool is not found.
}
\examples{
\dontrun{
options(microtriad.cli = "/path/to/microtriad")
mt_cli()
}
}
