from __future__ import annotations

import pandas as pd
import pytest

from microtriad.errors import ConfigError
from microtriad.io import Dataset
from microtriad.network import CONDITIONAL, classify_edges, infer
from microtriad.network.infer import conditioning_design
from microtriad.preprocess import clr, filter_prevalence
from microtriad.simulate import simulate


def test_indicator_coding_drops_the_most_frequent_level():
    meta = pd.DataFrame({"ph": [1.0, 2, 3, 4], "soil": ["clay", "sand", "sand", "loam"]})
    d = conditioning_design(meta, ["ph", "soil"])
    assert list(d.continuous.columns) == ["ph"]
    assert list(d.categorical.columns) == ["soil=clay", "soil=loam"]
    assert d.references == {"soil": "sand"}
    assert d.terms == {"ph": ["ph"], "soil": ["soil=clay", "soil=loam"]}
    assert d.categorical["soil=clay"].tolist() == [1.0, 0, 0, 0]


def test_reference_level_from_the_dictionary():
    meta = pd.DataFrame({"soil": ["clay", "sand", "sand", "loam"]})
    d = conditioning_design(meta, ["soil"], {"soil": "clay"})
    assert d.references == {"soil": "clay"}
    assert list(d.categorical.columns) == ["soil=loam", "soil=sand"]
    assert d.continuous.shape == (4, 0)


def test_single_level_is_refused():
    meta = pd.DataFrame({"soil": ["clay"] * 4})
    with pytest.raises(ConfigError, match=r"C003.*single level"):
        conditioning_design(meta, ["soil"])


def _site_leak(sim, edges):
    cond = edges[edges.edge_class == CONDITIONAL]
    pairs = set(zip(cond.taxon_a, cond.taxon_b, strict=True))
    return len(pairs & sim.site_pairs), len(pairs & sim.true_edges) / max(len(pairs), 1)


def test_conditioning_on_a_categorical_site_removes_its_leak():
    sim = simulate(n=200, effect=2, site_effect=2, seed=0)
    meta = sim.environment.copy()
    meta["site"] = sim.site
    data = Dataset(sim.counts, meta)
    fast = {"n_subsamples": 20, "latent_factors": 0}
    without, _ = infer(data, ["ph", "temperature"], **fast)
    with_site, _ = infer(data, ["ph", "temperature", "site"], **fast)
    leak_without, precision_without = _site_leak(sim, without.edges)
    leak_with, precision_with = _site_leak(sim, with_site.edges)
    assert leak_without >= 10 and leak_with <= 1
    assert precision_with > precision_without + 0.3
    assert with_site.params["covariate_terms"] == 5
    assert with_site.params["categorical_references"] == {"site": sim.site.value_counts().idxmax()}


def test_covariates_only_and_error_correction_skip_indicators():
    sim = simulate(n=150, effect=2, site_effect=2, measurement_error=0.5, seed=2)
    counts, _ = filter_prevalence(sim.counts)
    dummies = pd.get_dummies(sim.site, drop_first=True, dtype=float)
    z = clr(counts)
    only_site = classify_edges(
        z, sim.environment.iloc[:, :0], covariates=dummies, n_subsamples=10, latent_factors=0
    )
    assert only_site.params["environment_terms"] == dummies.shape[1]
    corrected = classify_edges(
        z,
        sim.environment,
        covariates=dummies,
        error_sd=[0.5, 0.0],
        n_subsamples=10,
        latent_factors=0,
    )
    assert corrected.params["measurement_error_corrected"]
    with pytest.raises(ConfigError, match="continuous variable"):
        classify_edges(z, sim.environment, covariates=dummies, error_sd=[0.5] * 7)


def test_site_effect_does_not_change_the_default_scenario():
    a, b = simulate(seed=3), simulate(seed=3, site_effect=0.0)
    assert a.counts.equals(b.counts) and a.site is None
