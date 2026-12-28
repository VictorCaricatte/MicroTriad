\name{mt_guess_dictionary}
\alias{mt_guess_dictionary}
\title{Guess the variable dictionary from the metadata}
\usage{
mt_guess_dictionary(metadata, condition_on = character(), block = NULL,
  dictionary = NULL)
}
\arguments{
\item{metadata}{Data frame, one row per sample.}
\item{condition_on}{Columns the network is conditioned on.}
\item{block}{Optional block column (repeated measures).}
\item{dictionary}{Optional entries that replace the guess: a named list
(\code{list(ph = list(role = "environment", type = "continuous", unit = "pH"))})
or a data frame with columns \code{variable}, \code{role}, \code{type} and
optionally \code{unit}, \code{min}, \code{max}, \code{reference},
\code{error_sd}.}
}
\value{
A named list with one entry (\code{role}, \code{type}, ...) per metadata
column, as written to \code{data/dictionary.yaml}.
}
\description{
Every metadata column gets a role and a type: columns in \code{condition_on}
are \code{environment} (continuous when numeric, categorical otherwise); the
\code{block} column is \code{block}/\code{categorical}; other numeric columns
are \code{environment}/\code{continuous}; \code{Date} and date-time columns
are \code{time}/\code{date}; everything else is
\code{group}/\code{categorical}. Review the guess: technical variables (batch,
DNA concentration) should get the role \code{technical}.
}
\examples{
meta <- data.frame(ph = c(6.1, 7.2), site = c("a", "b"),
                   sampled = as.Date(c("2026-03-01", "2026-03-02")))
str(mt_guess_dictionary(meta, condition_on = "ph", block = "site"))
}
