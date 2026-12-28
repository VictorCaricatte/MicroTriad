from __future__ import annotations

import numpy as np
import pytest

from microtriad.errors import ConfigError
from microtriad.io import Dataset
from microtriad.network import infer
from microtriad.network.gradient import bandwidth, effective_size, gradient_points
from microtriad.simulate import simulate


def test_bandwidth_gives_the_target_effective_size():
    x = np.random.default_rng(0).normal(size=200)
    for point in np.quantile(x, [0.1, 0.5, 0.9]):
        h = bandwidth(x, point, 100)
        w = np.exp(-((x - point) ** 2) / (2 * h * h))
        assert effective_size(w) == pytest.approx(100, rel=1e-3)
    assert list(gradient_points(np.arange(101.0), 3)) == [10.0, 50.0, 90.0]
    with pytest.raises(ConfigError):
        gradient_points(x, 1)


def test_simulated_gradient_edges_exist_only_in_half_of_the_gradient():
    sim = simulate(n=400, effect=0, gradient_edges=3, gradient_strength=1.5, seed=0)
    assert len(sim.gradient_pairs) == 3 and not sim.gradient_pairs & sim.true_edges
    clr = np.log(sim.counts + 0.5)
    on = sim.true_environment["ph"].to_numpy() > 0
    for a, b in sim.gradient_pairs:
        r_on = abs(np.corrcoef(clr.loc[on, a], clr.loc[on, b])[0, 1])
        r_off = abs(np.corrcoef(clr.loc[~on, a], clr.loc[~on, b])[0, 1])
        assert r_on > r_off + 0.3


@pytest.mark.slow
def test_switching_edges_are_found_without_noise_edges():
    sim = simulate(n=300, effect=2, gradient_edges=4, gradient_strength=1.5, seed=0)
    res, _ = infer(
        Dataset(sim.counts, sim.environment),
        ["ph", "temperature"],
        n_subsamples=30,
        fdr_null_sets=0,
        attribution=False,
        latent_factors=0,
        gradient="ph",
        n_jobs=2,
    )
    g = res.gradient
    assert g is not None and res.gradient_frequencies is not None
    flagged = g[g.switching]
    pairs = list(zip(flagged.taxon_a, flagged.taxon_b, strict=True))
    hits = [p in sim.gradient_pairs for p in pairs]
    assert sum(hits) >= 2
    noise = [p for p in pairs if p not in sim.gradient_pairs and p not in sim.true_edges]
    assert noise == []
    assert (flagged.trend[hits] > 0).all()
    assert len(res.gradient_frequencies) == 3 * len(g)


def test_gradient_must_be_continuous_and_complete():
    sim = simulate(n=60, seed=0)
    meta = sim.environment.assign(group=["a", "b", "c"] * 20)
    with pytest.raises(ConfigError, match="C003"):
        infer(
            Dataset(sim.counts, meta),
            ["ph"],
            n_subsamples=10,
            fdr_null_sets=0,
            attribution=False,
            gradient="group",
        )


def test_kernel_weights_survive_points_far_from_the_subsample():
    from microtriad.network.gradient import kernel_weights

    x = np.linspace(0.0, 1.0, 40)
    w = kernel_weights(x, 25.0, 1e-3)
    assert np.isfinite(w).all() and w.max() == 1.0
    h = bandwidth(x, 25.0, 16)
    assert np.isfinite(h) and effective_size(kernel_weights(x, 25.0, h)) > 1
    near = kernel_weights(x, 0.5, 0.2)
    plain = np.exp(-((x - 0.5) ** 2) / (2 * 0.2**2))
    assert np.allclose(near / near.sum(), plain / plain.sum())


def test_gradient_reuses_the_spline_design_and_the_joint_map():
    sim = simulate(n=120, effect=2, hidden_effect=2, seed=3)
    result, _ = infer(
        Dataset(sim.counts, sim.environment),
        ["ph"],
        n_subsamples=10,
        fdr_null_sets=0,
        attribution=False,
        response="spline",
        latent_factors=1,
        latent_method="joint",
        gradient="ph",
    )
    assert result.conditioning is not None and result.conditioning.shape[1] > 1
    assert isinstance(result.latent_map, np.ndarray)
    assert result.gradient is not None
