from __future__ import annotations

from microtriad.io import Dataset
from microtriad.network import infer
from microtriad.simulate import simulate


def test_pln_coordinates_feed_the_network():
    sim = simulate(n=80, p=15, edges=8, responders=4, seed=5)
    data = Dataset(sim.counts, sim.environment)
    kwargs = {"n_subsamples": 20, "fdr_null_sets": 0, "attribution": False, "sensitivity": True}
    clr_net, _ = infer(data, ["ph"], **kwargs)
    pln_net, _ = infer(data, ["ph"], composition="pln", **kwargs)
    assert pln_net.params["transform"] == "pln" and clr_net.params["transform"] == "clr"
    assert len(pln_net.edges) > 0
    assert not any(c.startswith("pseudocount=") for c in pln_net.sensitivity.columns)
    assert any(c.startswith("pseudocount=") for c in clr_net.sensitivity.columns)


def test_pln_offsets_use_the_full_depth_of_each_sample():
    sim = simulate(n=60, p=12, edges=6, responders=3, seed=7)
    counts = sim.counts.copy()
    rare = [f"rare{i}" for i in range(10)]
    for name in rare:
        counts[name] = 0
    first = counts.index[0]
    counts.loc[first, sim.counts.columns] = 0
    counts.loc[first, rare] = 50
    data = Dataset(counts, sim.environment)
    net, _ = infer(
        data,
        ["ph"],
        min_prevalence=0.2,
        n_subsamples=10,
        fdr_null_sets=0,
        attribution=False,
        composition="pln",
    )
    assert net.params["transform"] == "pln"
    assert not set(rare) & (set(net.edges["taxon_a"]) | set(net.edges["taxon_b"]))
