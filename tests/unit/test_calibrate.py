from __future__ import annotations

import numpy as np

from microtriad.network import CONDITIONAL, classify_edges
from microtriad.network.calibrate import fdr_curve, null_data, q_values
from microtriad.network.joint import fit_joint, removal_map
from microtriad.network.stability import corrected_pseudodata, residualize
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
    # Without a network only 1-4 edges are called, so the FDR estimate of one
    # data set ranges from about 0.2 to 1; the property is read over four seeds.
    real_fdr, noise_fdr, notices = [], [], []
    for seed in range(4):
        for edges, store in ((None, real_fdr), (0, noise_fdr)):
            extra = {} if edges is None else {"edges": edges}
            sim = simulate(n=200, effect=0, seed=seed, **extra)
            counts, _ = filter_prevalence(sim.counts)
            res = classify_edges(
                clr(counts), sim.environment, n_subsamples=20, latent_factors=0, fdr_null_sets=4
            )
            called = res.edges[res.edges.edge_class == CONDITIONAL]
            assert called["fdr"].between(0, 1).all()
            if len(called):
                store.append(res.params["fdr_conditional"])
            if edges is None:
                notices += [n.code for n in res.notices]
    assert max(real_fdr) < 0.35
    assert np.mean(noise_fdr) >= 0.45 and np.mean(noise_fdr) > 3 * np.mean(real_fdr)
    assert "W203" in notices


def test_fdr_can_be_switched_off():
    sim = simulate(n=100, p=15, edges=6, responders=4, seed=5)
    res = classify_edges(clr(sim.counts), sim.environment, n_subsamples=10, fdr_null_sets=0)
    assert res.edges["fdr"].isna().all() and res.params["fdr_conditional"] is None


def _noisy_environment(n: int = 400, p: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (n, 1))
    w = x + rng.normal(0, 0.7, (n, 1))  # reliability about 0.67
    z = x @ rng.uniform(0.8, 1.5, (1, p)) + rng.normal(0, 0.4, (n, p))
    return z, w, np.array([0.49])


def test_null_without_measurement_error_is_unchanged():
    z, w, _ = _noisy_environment()
    keys = [str(k) for k in range(z.shape[1])]
    plain = null_data(z, w, 0, (5,), keys)
    assert np.array_equal(plain, null_data(z, w, 0, (5,), keys, None, np.zeros(1)))


def test_null_with_measurement_error_has_no_environment_left_after_correction():
    # A fitted part linear in the error-prone W is over-corrected by the moment correction and
    # leaves correlations between responding taxa in the null; the error-free fit does not (D69).
    z, w, ev = _noisy_environment()
    p = z.shape[1]
    keys = [str(k) for k in range(p)]

    def mean_abs_corr(null: np.ndarray) -> float:
        d = corrected_pseudodata(null, w, ev)
        c = np.corrcoef(d.T)
        return float(np.abs(c[np.triu_indices(p, 1)]).mean())

    old = np.mean([mean_abs_corr(null_data(z, w, 0, (s,), keys)) for s in range(10)])
    new = np.mean([mean_abs_corr(null_data(z, w, 0, (s,), keys, None, ev)) for s in range(10)])
    assert new < 0.75 * old
    again = null_data(z, w, 0, (3,), keys, None, ev)
    assert np.array_equal(again, null_data(z, w, 0, (3,), keys, None, ev))


def test_factor_count_uses_the_corrected_covariance_and_low_reliability_is_reported():
    sim = simulate(n=200, effect=2, measurement_error=1.0, seed=2)
    counts, _ = filter_prevalence(sim.counts)
    res = classify_edges(
        clr(counts),
        sim.environment,
        n_subsamples=20,
        fdr_null_sets=2,
        error_sd=[1.0, 0.0],
        attribution=False,
    )
    # no hidden driver: the leftover of the noisy pH is not counted as a latent factor
    assert res.params["latent_factors"] == 0
    w215 = [n for n in res.notices if n.code == "W215"]
    assert len(w215) == 1 and "'ph'" in w215[0].message
    mild = simulate(n=200, effect=2, measurement_error=0.5, seed=2)
    counts, _ = filter_prevalence(mild.counts)
    res = classify_edges(
        clr(counts),
        mild.environment,
        n_subsamples=20,
        fdr_null_sets=2,
        error_sd=[0.5, 0.0],
        attribution=False,
    )
    assert not [n for n in res.notices if n.code == "W215"]
