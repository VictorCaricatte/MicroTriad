from __future__ import annotations

import numpy as np
import pandas as pd

from microtriad.io import Dataset
from microtriad.network import CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED, infer
from microtriad.network.attribution import JOINT, explain
from microtriad.simulate import simulate

FAST = {"n_subsamples": 20, "fdr_null_sets": 0}


def test_explain_picks_the_largest_drop_or_joint():
    base = np.array([1.0, 1.0, 1.0])
    adjusted = np.array([0.0, 0.0, 0.0])
    single = {"ph": np.array([0.1, 0.6, 0.9]), "site": np.array([0.9, 0.6, 0.2])}
    label, share = explain(base, single, adjusted)
    assert label.tolist() == ["ph", JOINT, "site"]
    assert np.allclose(share, [0.9, 0.4, 0.8])


def _labels(sim, edges, cls):
    sub = edges[edges.edge_class == cls]
    return dict(zip(zip(sub.taxon_a, sub.taxon_b, strict=True), sub.explained_by, strict=True))


def test_mediated_edges_name_the_variable_that_explains_them():
    sim = simulate(n=200, effect=2, site_effect=2, seed=0)
    meta = sim.environment.copy()
    meta["site"] = sim.site
    res, _ = infer(
        Dataset(sim.counts, meta), ["ph", "temperature", "site"], latent_factors=0, **FAST
    )
    labels = _labels(sim, res.edges, ENV_MEDIATED)
    site = [lab == "site" for pair, lab in labels.items() if pair in sim.site_pairs]
    ph = [lab == "ph" for pair, lab in labels.items() if pair in sim.env_pairs]
    assert len(site) >= 5 and np.mean(site) >= 0.8
    assert len(ph) >= 5 and np.mean(ph) >= 0.8
    assert res.edges.loc[res.edges.edge_class == CONDITIONAL, "explained_by"].isna().all()
    assert {"freq_ph", "freq_temperature", "freq_site"} <= set(res.attribution.columns)


def test_latent_factor_is_explained_by_the_hidden_driver():
    sim = simulate(n=200, effect=2, hidden_effect=2, seed=0)
    meta = sim.environment.copy()
    meta["hidden"] = sim.hidden
    meta["noise"] = np.random.default_rng(0).normal(size=len(meta))
    res, _ = infer(Dataset(sim.counts, meta), ["ph", "temperature"], **FAST)
    assert res.params["latent_factors"] == 1
    labels = _labels(sim, res.edges, LATENT_MEDIATED)
    assert np.mean([lab == "latent_factor_1" for lab in labels.values()]) >= 0.7
    f = res.factors.set_index("variable")
    assert f.loc["hidden", "r2"] > 0.8 and f.loc["hidden", "r2"] > 5 * f.loc["hidden", "null_r2_95"]
    assert f.loc["noise", "r2"] < f.loc["noise", "null_r2_95"] * 2


def test_attribution_can_be_switched_off():
    sim = simulate(n=100, p=15, edges=6, responders=4, effect=2, seed=5)
    res, _ = infer(Dataset(sim.counts, sim.environment), ["ph"], attribution=False, **FAST)
    assert res.attribution is None and res.edges["explained_by"].isna().all()


def test_identifier_columns_do_not_explain_factors():
    from microtriad.network.attribution import explain_factors

    rng = np.random.default_rng(0)
    scores = rng.normal(size=(40, 1))
    meta = pd.DataFrame(
        {"sample_code": [f"s{i}" for i in range(40)], "site": np.repeat(list("abcd"), 10)}
    )
    table = explain_factors(scores, np.array([0.2]), meta, n_permutations=20)
    assert set(table["variable"]) == {"site"}
