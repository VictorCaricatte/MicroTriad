from __future__ import annotations

import numpy as np

from microtriad.network import CONDITIONAL, classify_edges
from microtriad.network.calibrate import fdr_curve, null_data, q_values
from microtriad.network.joint import fit_joint, removal_map
from microtriad.network.stability import residualize
from microtriad.preprocess import clr, filter_prevalence
from microtriad.simulate import simulate


def test_null_keeps_environment_effect_and_each_taxon_residuals():
    rng = np.random.default_rng(0)
    env = rng.normal(size=(60, 1))
    z = rng.normal(size=(60, 5)) + 2 * env
    z[:, 1] += z[:, 0]
    null = null_data(z, env, 0, (1, 2), list("abcde"))
    r = residualize(z, env)
    permuted = null - (z - r)
    for j in range(5):
        assert np.allclose(np.sort(r[:, j]), np.sort(permuted[:, j]))
    assert abs(np.corrcoef(permuted[:, 0], permuted[:, 1])[0, 1]) < 0.4
    assert abs(np.corrcoef(r[:, 0], r[:, 1])[0, 1]) > 0.6


def test_joint_null_keeps_only_the_low_rank_part_unpermuted():
    sim = simulate(n=200, effect=2, hidden_effect=2, seed=0)
    counts, _ = filter_prevalence(sim.counts)
    z, env = clr(counts).to_numpy(), sim.environment.to_numpy()
    r = residualize(z, env)
    removal = removal_map(fit_joint(r, rank=1), r)
    null = null_data(z, env, removal, (3,), [str(c) for c in counts.columns])
    cleaned = (r - r.mean(0)) @ removal
    factor_part = r - cleaned
    assert np.linalg.svd(factor_part - factor_part.mean(0), compute_uv=False)[1] < 1e-6
    fitted = z - cleaned
    for j in range(z.shape[1]):
        assert np.allclose(np.sort(null[:, j] - fitted[:, j]), np.sort(cleaned[:, j]))


def test_null_permutes_within_blocks():
    rng = np.random.default_rng(1)
    z, env = rng.normal(size=(40, 3)), rng.normal(size=(40, 1))
    groups = np.repeat(np.arange(4), 10)
    null = null_data(z, env, 0, (0,), ["a", "b", "c"], groups)
    r = residualize(z, env)
    permuted = null - (z - r)
    for g in range(4):
        rows = groups == g
        assert np.allclose(np.sort(r[rows, 0]), np.sort(permuted[rows, 0]))
        assert not np.allclose(r[rows, 0], permuted[rows, 0])


def test_q_values_are_monotone_and_bounded():
    rng = np.random.default_rng(2)
    observed = rng.uniform(size=200)
    null = rng.uniform(size=(5, 200)) * 0.8
    q = q_values(observed, null)
    order = np.argsort(observed)
    assert ((q >= 0) & (q <= 1)).all()
    assert (np.diff(q[order]) <= 1e-12).all()
    assert fdr_curve(observed, null, np.array([0.95]))[0] == 0.0


def test_fdr_is_low_with_a_real_network_and_high_without_one():
    real = simulate(n=200, effect=0, seed=4)
    noise = simulate(n=200, edges=0, effect=0, seed=4)
    out = {}
    for name, sim in (("real", real), ("noise", noise)):
        counts, _ = filter_prevalence(sim.counts)
        res = classify_edges(
            clr(counts), sim.environment, n_subsamples=20, latent_factors=0, fdr_null_sets=4
        )
        out[name] = res
    real_res = out["real"]
    assert real_res.params["fdr_conditional"] < 0.35
    cond = real_res.edges[real_res.edges.edge_class == CONDITIONAL]
    assert cond["fdr"].between(0, 1).all()
    noise_res = out["noise"]
    called = (noise_res.edges.edge_class == CONDITIONAL).sum()
    assert called == 0 or noise_res.params["fdr_conditional"] >= 0.5
    assert "W203" in [n.code for n in real_res.notices]


def test_fdr_can_be_switched_off():
    sim = simulate(n=100, p=15, edges=6, responders=4, seed=5)
    res = classify_edges(clr(sim.counts), sim.environment, n_subsamples=10, fdr_null_sets=0)
    assert res.edges["fdr"].isna().all() and res.params["fdr_conditional"] is None
