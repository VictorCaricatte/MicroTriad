from __future__ import annotations

import numpy as np
import pandas as pd

from microtriad.io import Dataset
from microtriad.network import CONDITIONAL, ENV_MEDIATED, infer
from microtriad.network.evidence import MODERATE, STRONG, WEAK, evidence_table
from microtriad.network.sensitivity import NO_EDGE, threshold_scenarios
from microtriad.simulate import simulate


def test_evidence_levels_follow_margin_fdr_and_stability():
    edges = pd.DataFrame(
        {
            "taxon_a": ["A", "A", "B", "C"],
            "taxon_b": ["B", "C", "C", "D"],
            "freq_marginal": [1.0, 0.95, 0.9, 0.9],
            "freq_conditional": [0.98, 0.85, 0.05, 0.5],
            "freq_latent": [np.nan] * 4,
            "edge_class": [CONDITIONAL, CONDITIONAL, ENV_MEDIATED, "indeterminate"],
            "masked": [False] * 4,
            "fdr": [0.01, 0.10, np.nan, np.nan],
            "explained_by": [None, None, "ph", "joint"],
        }
    )
    sens = edges[["taxon_a", "taxon_b"]].assign(class_stability=[1.0, 0.7, 1.0, 0.2], n_scenarios=6)
    card = evidence_table(edges, high=0.8, low=0.3, sensitivity=sens)
    assert card["evidence"].tolist() == [STRONG, MODERATE, STRONG, WEAK]
    assert "q 0.010" in card["reason"][0] and "6/6 scenarios" in card["reason"][0]
    assert "explained by ph" in card["reason"][2]
    assert (card["basis"] == "frequencies+fdr+sensitivity").all()


def test_sensitivity_reclassifies_every_edge_and_flags_fragile_ones():
    sim = simulate(n=150, effect=2, seed=0)
    res, _ = infer(
        Dataset(sim.counts, sim.environment),
        ["ph", "temperature"],
        n_subsamples=50,
        sensitivity=True,
        n_jobs=2,
    )
    sens = res.sensitivity
    scenarios = list(sens.columns[3:-2])
    assert {"high-0.1", "low+0.1", "pseudocount=0.1", "pseudocount=1", "latent_factors=1"} <= set(
        scenarios
    )
    merged = res.edges.merge(sens, on=["taxon_a", "taxon_b"])
    assert len(merged) == len(res.edges)
    assert (merged["edge_class"] == merged["baseline"]).all()
    assert sens["class_stability"].between(0, 1).all()
    assert (sens.loc[sens.baseline == NO_EDGE, "class_stability"] < 1).all()
    card = res.evidence
    cond = card[card.edge_class == CONDITIONAL]
    true = np.array([p in sim.true_edges for p in zip(cond.taxon_a, cond.taxon_b, strict=True)])
    strong = (cond.evidence == STRONG).to_numpy()
    assert strong.sum() >= 5 and true[strong].mean() >= 0.8
    assert cond.loc[true, "class_stability"].mean() > cond.loc[~true, "class_stability"].mean()


def test_threshold_scenarios_respect_the_bounds():
    sim = simulate(n=80, p=12, edges=5, responders=3, seed=3)
    res, _ = infer(
        Dataset(sim.counts, sim.environment),
        ["ph"],
        n_subsamples=10,
        fdr_null_sets=0,
        high=0.95,
        low=0.05,
    )
    names = set(threshold_scenarios(res))
    assert "high+0.1" not in names and "low-0.1" not in names
    assert {"high-0.1", "low+0.1"} <= names
    assert res.evidence is not None and res.sensitivity is None
