from __future__ import annotations

import numpy as np
import pytest

from microtriad.errors import DataError
from microtriad.io import Dataset, combine_domains
from microtriad.network import CONDITIONAL, infer
from microtriad.preprocess import clr
from microtriad.simulate import simulate


def test_clr_per_domain_centers_each_domain():
    sim = simulate(n=50, p=20, domains=2, seed=0)
    z = clr(sim.counts, domains=sim.domains)
    for name in ("d1", "d2"):
        cols = sim.domains.index[sim.domains == name]
        assert np.allclose(z[cols].sum(axis=1), 0)
    with pytest.raises(DataError):
        clr(sim.counts, domains=sim.domains.iloc[:5])


def test_simulated_domains_have_unrelated_depths():
    sim = simulate(n=200, p=40, domains=2, seed=0)
    d1 = sim.counts.loc[:, sim.domains == "d1"].sum(axis=1)
    d2 = sim.counts.loc[:, sim.domains == "d2"].sum(axis=1)
    assert abs(np.corrcoef(d1, d2)[0, 1]) < 0.2
    assert simulate(n=50, seed=0).domains is None


def test_combine_domains_aligns_samples_and_names_taxa():
    sim = simulate(n=40, p=10, edges=5, responders=4, seed=0)
    a = Dataset(sim.counts.iloc[:, :5], sim.environment)
    b = Dataset(sim.counts.iloc[2:, 5:], sim.environment.iloc[2:])
    both = combine_domains({"16S": a, "ITS": b}, min_samples=20)
    assert both.counts.shape == (38, 10)
    assert both.counts.columns[0] == f"16S:{sim.counts.columns[0]}"
    assert (both.domains.value_counts() == 5).all()
    assert [n.code for n in both.notices] == ["W109"]
    assert set(both.removed_samples.sample_id) == set(sim.counts.index[:2])
    assert (both.removed_samples.reason == "not in the ITS table").all()


def test_per_domain_clr_recovers_the_network_a_joint_clr_loses():
    sim = simulate(n=200, p=60, edges=45, effect=2, domains=2, seed=0)
    out = {}
    for name, domains in (("joint", None), ("per_domain", sim.domains)):
        res, _ = infer(
            Dataset(sim.counts, sim.environment, domains=domains),
            ["ph", "temperature"],
            n_subsamples=20,
            fdr_null_sets=0,
            attribution=False,
            latent_factors=0,
            n_jobs=2,
        )
        e = res.edges[res.edges.edge_class == CONDITIONAL]
        found = set(zip(e.taxon_a, e.taxon_b, strict=True)) & sim.true_edges
        out[name] = len(found) / len(sim.true_edges)
    assert out["per_domain"] > out["joint"] + 0.2


def test_domain_names_are_checked():
    from pydantic import ValidationError

    from microtriad.config import Inputs

    with pytest.raises(ValidationError):
        Inputs(abundance={"16S": "a.tsv"}, metadata="m.tsv", dictionary="d.yaml")
    with pytest.raises(ValidationError):
        Inputs(abundance={"a:b": "a.tsv", "c": "c.tsv"}, metadata="m.tsv", dictionary="d.yaml")
    ok = Inputs(abundance={"16S": "a.tsv", "ITS": "b.tsv"}, metadata="m.tsv", dictionary="d.yaml")
    assert isinstance(ok.abundance, dict)
