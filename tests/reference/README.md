# Reference tests

Compare MicroTriad results with established packages, within a numeric
tolerance (specification section 14). The reference values were generated once
in R and stored in the tests, so they run without R installed. They live next
to the unit tests of each method:

| Method | Reference | Tests |
|---|---|---|
| PERMANOVA, dispersion, dbRDA, variance partitioning | `vegan::adonis2`, `betadisper`, `dbrda`, `varpart` | `tests/unit/test_beta.py` |
| Contaminants | `decontam::isContaminant` | `tests/unit/test_contaminants.py` |
| ANCOM-BC, LinDA, R-method wrappers | `ANCOMBC`, `MicrobiomeStat` | `tests/unit/test_differential_abundance.py` |
| Poisson log-normal fit | `PLNmodels` | `tests/unit/test_pln.py` |
| Benjamini-Hochberg | `stats::p.adjust` | `tests/unit/test_function.py` |
| Coverage-based rarefaction and extrapolation of Hill numbers | `iNEXT` 3.0.2 | `tests/unit/test_coverage.py`, data in `inext/` (D61) |

`inext/make_reference.R` regenerates the iNEXT values from
`inext/communities.tsv` (`Rscript tests/reference/inext/make_reference.R`).
