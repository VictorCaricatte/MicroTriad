# Case study 1: Tara Oceans (specification section 5.8)

Prokaryotic communities of the global ocean with the environment measured in
situ. These public data test MicroTriad on real data, where no ground truth
exists.

**Data:** Sunagawa S et al. *Structure and function of the global ocean
microbiome.* Science 348, 2015. doi:10.1126/science.1261359. Files from the
companion website (<https://ocean-microbiome.embl.de/companion.html>), Zenodo
record doi:10.5281/zenodo.24029786, licence CC BY 4.0. Cite the article when
you use these results.

| File | Content |
|---|---|
| `miTAG.taxonomic.profiles.release.tsv.gz` | 16S miTAG counts: 35,650 OTUs × 139 samples, SILVA taxonomy |
| `OM.CompanionTables.xlsx` | W1: sample description (station, layer, date, depth); W8: environment |

## Reproduce

```bash
pip install -e ".[bench]"                       # openpyxl, to read the workbook
python -I benchmarks/public/tara_oceans/fetch.py data/raw/tara_oceans
python -I benchmarks/public/tara_oceans/prepare.py data/raw/tara_oceans data/tara_oceans
microtriad validate data/tara_oceans/config.yaml
microtriad run data/tara_oceans/config.yaml
python -I benchmarks/public/tara_oceans/check.py data/tara_oceans/config.yaml
```

- `fetch.py` pins both files by SHA-256 and stops if upstream changes.
- `data/` is not versioned. The downloaded files are treated as data only:
  they are never executed. `-I` keeps Python from importing modules from the
  current folder.

## Preparation choices (`prepare.py`)

| Choice | Why |
|---|---|
| Genus level (2,249 lineages) | At OTU level, ~5,700 taxa pass 20% prevalence for 139 samples; neighbourhood selection cannot resolve that |
| `min_prevalence: 0.8` | Leaves 232 genera for 133 samples |
| `unclassified` row dropped (5.3% of reads) | Not a taxon |
| `log10_depth` instead of depth in m | Depth spans 5 to ~1000 m; turnover follows its logarithm, and the conditional network residualises linearly |
| Nitrate = `NO2NO3` (6% missing) | `Mean_Nitrates` has 20% missing over the table |
| Dates `DD-MM-YYYY`, day only | W1 mixes `hh:mm` and `hh:mm:ss` |
| `station` as block | Samples of one station share water mass and day; 67 stations ≥ 10 |
| No clipping or imputation | What the dictionary refuses must surface as a MicroTriad error |

## Result (seed 42, 100 subsamples)

- **Validation:** 139 of 139 samples aligned. W104 flags nitrate+nitrite,
  phosphate and silicate as collinear (r = 0.81–0.97). That is why the default
  conditioning set is `temperature, log10_depth, oxygen`. W107 left out 6
  samples without oxygen.
- **Network:** 232 genera, 133 samples, about 20 s with every core.

  | Class | Edges |
  |---|---|
  | Conditional | 585 (141 of them masked) |
  | Indeterminate | 193 |
  | Environment-mediated | 27 |

`check.py` gives the sanity checks:

| Check | Real conditioning | Expected if the classes mean what they claim |
|---|---|---|
| Median R² on the environment of the weaker endpoint: mediated / conditional / indeterminate | 0.41 / 0.25 / 0.17 | Mediated > conditional |
| Edges with both endpoints R² ≥ 0.5: mediated / conditional | 30% / 15% | Mediated > conditional |
| Environment-mediated edges, **placebo** conditioning (rows permuted together) | **0** (vs 27) | ≈ 0 |
| Indeterminate edges, placebo | 64 (vs 193) | Fewer than with real conditioning |
| Median Hill q1 by layer: SRF / DCM / MES | 30.0 / 34.6 / 42.5 | Mesopelagic more diverse than surface (Sunagawa et al. 2015) |

Adding salinity and nitrate+nitrite to the conditioning set (five variables)
gives the same picture: 28 mediated and 525 conditional edges, on 126 samples.

### With the spline response (`response: spline`, docs/decisions.md D16)

```bash
sed 's/^  response: linear$/  response: spline/' data/tara_oceans/config.yaml \
    > data/tara_oceans/config_spline.yaml
python -I benchmarks/public/tara_oceans/check.py data/tara_oceans/config_spline.yaml
```

| | Linear | Spline (df 4) |
|---|---|---|
| Median R² of taxa on the environment | 0.35 | 0.50 |
| Conditional / indeterminate / mediated | 585 / 193 / 27 | 468 / 230 / 121 |
| Mediated under placebo | 0 | 6 |
| Indeterminate under placebo | 64 | 147 |

The environment acts nonlinearly on many genera. The spline explains 15 more
points of variance, and about 120 edges the straight line called conditional
become mediated or indeterminate, as the simulator predicted for humps (step 8).
The spline also costs something: on noise, 12 extra columns weaken some edges,
giving 6 false "mediated" edges and more indeterminate ones. With the spline,
the R² of the endpoints no longer separates the classes (0.37 versus 0.39), so
check 1 is informative only for the linear model.

## Latent factors (step 10)

With the current default (`latent_factors: auto`), the run finds 8 latent
factors. Conditional edges go 585 → 222, and 469 edges are `latent_mediated`.
`latent_factors.py` regresses each residual component on metadata that were
measured but not conditioned on. All 8 are explained well above a permutation
null (R² 0.20–0.55 against 0.16): layer, salinity, size fraction, nutrients,
season and longitude. The runs were repeated with the current code on
28-12-2026 (`Resultados/tara_*`, figures in `Resultados/tara_figures/`) and
every table is identical to the first run of 23-12-2026. They were run again
on 29-12-2026 after D67 and D68: every table identical except the niche
curves, now on the mode reference (in the full version, 197, 170 and 157 taxa
respond to depth, oxygen and temperature against 199, 166 and 158 on the
CLR scale).

## Limits of this test

- **Size fraction is confounded with the cruise.** Fractions 0.22–1.6 µm
  (36 samples) and 0.22–3 µm (103) were filtered at different stations. The
  fraction is `technical` in this case study. Categorical conditioning exists
  now (docs/decisions.md, D22), but conditioning on the fraction would also
  remove the cruise contrast; it is left out on purpose.
- **Unconditioned covariates still act.** Latitude, season and the omitted
  nutrients are not in the model. Part of the conditional edges may still be
  environmental, which is exactly roadmap step 8's "omitted variable" scenario.
- **Agreement with known biology is not ground truth.** The checks show
  internal consistency (mediated edges follow environmental response, and noise
  does not create them). They do not show that a conditional edge is an
  interaction.
