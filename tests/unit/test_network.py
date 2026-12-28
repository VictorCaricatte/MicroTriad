from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError, DataError
from microtriad.network import (
    CONDITIONAL,
    EDGE_CLASSES,
    EDGE_COLUMNS,
    ENV_MEDIATED,
    LATENT_MEDIATED,
    classify_edges,
    count_latent_factors,
    draw_subsamples,
    neighborhood_selection,
    residualize,
    selection_frequencies,
    spline_basis,
)
from microtriad.network.stability import corrected_pseudodata, subsample_size
from microtriad.preprocess import clr, filter_prevalence
from microtriad.simulate import simulate

FAST = {"n_subsamples": 10}


@pytest.fixture(scope="module")
def classified(network_sim):
    counts, _ = filter_prevalence(network_sim.counts)
    return classify_edges(clr(counts), network_sim.environment, **FAST)


def _pairs(edges: pd.DataFrame, mask) -> set[tuple[str, str]]:
    sub = edges[mask]
    return set(zip(sub.taxon_a, sub.taxon_b, strict=True))


def test_conditioning_reduces_false_environmental_edges(classified, network_sim):
    e = classified.edges
    cond = _pairs(e, e.edge_class == CONDITIONAL)
    marg = _pairs(e, e.freq_marginal >= 0.8)
    assert len(cond & network_sim.env_pairs) < len(marg & network_sim.env_pairs)


def test_mediated_edges_link_responding_taxa(classified, network_sim):
    e = classified.edges
    mediated = _pairs(e, e.edge_class == ENV_MEDIATED)
    assert mediated, "expected environment-mediated edges in this scenario"
    responders = set(network_sim.responders)
    assert all(a in responders and b in responders for a, b in mediated)


def test_table_format(classified):
    e = classified.edges
    assert list(e.columns) == EDGE_COLUMNS
    assert set(e.edge_class) <= set(EDGE_CLASSES)
    assert (e.taxon_a < e.taxon_b).all()
    assert e.equals(e.sort_values(["taxon_a", "taxon_b"]).reset_index(drop=True))
    assert (np.maximum(e.freq_marginal, e.freq_conditional) >= 0.8).all()
    assert (e.masked == (e.freq_marginal < 0.8)).all()
    assert classified.params["n_subsamples"] == 10


def test_sign_and_weight_of_conditional_edges(network_sim):
    counts, _ = filter_prevalence(network_sim.counts)
    res = classify_edges(clr(counts), network_sim.environment, n_subsamples=30)
    e = res.edges
    cond = e[e.edge_class == CONDITIONAL]
    assert cond["weight"].notna().all() and (cond["weight"].abs() < 1).all()
    assert (cond["sign"] == np.sign(cond["weight"])).all()
    assert e.loc[e.edge_class != CONDITIONAL, "sign"].isna().all()
    true = [
        (np.sign(network_sim.true_partial[(a, b)]), s)
        for a, b, s in zip(cond.taxon_a, cond.taxon_b, cond["sign"], strict=True)
        if (a, b) in network_sim.true_partial
    ]
    assert len(true) >= 10
    assert all(t == s for t, s in true)


def test_latent_factor_count_does_not_grow_with_n():
    for n in (400, 800):
        sim = simulate(n=n, effect=2, seed=0)
        counts, _ = filter_prevalence(sim.counts)
        r = residualize(clr(counts).to_numpy(), sim.environment.to_numpy())
        assert count_latent_factors(r, n_permutations=30) == 0


def test_taxon_order_does_not_change_the_network(network_sim):
    counts, _ = filter_prevalence(network_sim.counts)
    z = clr(counts)
    shuffled = z[z.columns[np.random.default_rng(5).permutation(z.shape[1])]]
    a = classify_edges(z, network_sim.environment, **FAST).edges
    b = classify_edges(shuffled, network_sim.environment, **FAST).edges
    pd.testing.assert_frame_equal(a, b)


def test_parallel_equals_serial(network_sim):
    z = clr(network_sim.counts).to_numpy()[:, :15]
    subs = draw_subsamples(len(z), 6, seed=3)
    serial = selection_frequencies(z, subsamples=subs, n_jobs=1)
    parallel = selection_frequencies(z, subsamples=subs, n_jobs=2)
    np.testing.assert_array_equal(serial.frequencies, parallel.frequencies)


def test_block_subsampling_never_splits_a_block():
    groups = np.repeat([f"animal{i:02d}" for i in range(30)], 4)
    subs = draw_subsamples(len(groups), 20, seed=1, groups=groups)
    for s in subs:
        chosen = set(groups[s])
        assert all((groups[s] == g).sum() == 4 for g in chosen)
        assert len(s) >= subsample_size(len(groups))


def test_block_subsampling_needs_enough_blocks():
    with pytest.raises(ConfigError, match="at least 10 blocks"):
        draw_subsamples(40, 5, groups=np.repeat(["a", "b", "c", "d"], 10))


def test_neighborhood_is_symmetric_without_diagonal(network_sim):
    z = clr(network_sim.counts).to_numpy()[:, :12]
    sel = neighborhood_selection(z, np.array([0.5, 0.2, 0.05]))
    assert sel.shape == (3, 12, 12)
    assert (sel == sel.transpose(0, 2, 1)).all()
    assert not sel[:, np.arange(12), np.arange(12)].any()
    assert sel[0].sum() <= sel[-1].sum()


def test_residuals_are_orthogonal_to_environment():
    rng = np.random.default_rng(0)
    env = rng.normal(size=(50, 2))
    z = env @ rng.normal(size=(2, 5)) + rng.normal(size=(50, 5))
    r = residualize(z, env)
    design = np.column_stack([np.ones(50), env])
    assert np.allclose(design.T @ r, 0, atol=1e-8)


def test_instability_is_monotone_and_stars_picks_densest_stable(network_sim):
    z = clr(network_sim.counts).to_numpy()[:, :15]
    res = selection_frequencies(z, n_subsamples=8)
    solved = res.instability[np.isfinite(res.instability)]
    assert (np.diff(solved) >= 0).all()
    assert (np.diff(res.lambdas) < 0).all()
    if res.stable:
        k = list(res.lambdas).index(res.lambda_)
        assert res.instability[k] <= 0.05
        assert k == len(res.lambdas) - 1 or res.instability[k + 1] > 0.05


def test_early_stop_on_the_lambda_path_changes_nothing(network_sim):
    z = clr(network_sim.counts).to_numpy()
    env = network_sim.environment.to_numpy()
    for e in (None, env):
        full = selection_frequencies(z, e, n_subsamples=10, full_path=True)
        early = selection_frequencies(z, e, n_subsamples=10)
        assert np.array_equal(full.frequencies, early.frequencies)
        assert full.lambda_ == early.lambda_
        solved = np.isfinite(early.instability)
        assert 0 < solved.sum() < len(solved)
        assert np.allclose(full.instability[solved], early.instability[solved])
        assert early.instability[solved][-1] > 0.05


def test_input_checks(network_sim):
    z = clr(network_sim.counts)
    env = network_sim.environment
    with pytest.raises(ConfigError, match="C001"):
        classify_edges(z, env, high=0.3, low=0.5)
    with pytest.raises(DataError, match="E002"):
        classify_edges(z, env.iloc[:10])
    bad = env.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(DataError, match="missing"):
        classify_edges(z, bad, **FAST)


def test_spline_basis_shape_and_span():
    x = np.random.default_rng(0).normal(size=(60, 2))
    basis = spline_basis(x, df=4)
    assert basis.shape == (60, 8)
    z = (3 * x[:, :1] - x[:, 1:]) @ np.ones((1, 3))
    assert np.abs(residualize(z, basis)).max() < 1e-8


def test_spline_basis_refuses_variables_with_few_values():
    x = np.repeat([0.0, 1.0, 2.0], 10)
    with pytest.raises(ConfigError, match=r"C001.*'depth' has 3 distinct values"):
        spline_basis(x, df=4, names=["depth"])


def test_spline_removes_a_unimodal_environment_effect():
    sim = simulate(n=200, effect=2, response="unimodal", seed=0)
    counts, _ = filter_prevalence(sim.counts)
    z = clr(counts)

    def leaked(response):
        edges = classify_edges(z, sim.environment, response=response, **FAST).edges
        cond = edges[edges.edge_class == CONDITIONAL]
        return len(set(zip(cond.taxon_a, cond.taxon_b, strict=True)) & sim.env_pairs)

    linear, spline = leaked("linear"), leaked("spline")
    assert spline < linear / 3


def test_too_many_environment_terms_for_the_subsamples():
    sim = simulate(n=30, p=10, edges=4, responders=3, seed=1)
    env = pd.DataFrame(np.random.default_rng(1).normal(size=(30, 3)), index=sim.counts.index)
    with pytest.raises(ConfigError, match=r"C001.*environmental terms"):
        classify_edges(clr(sim.counts), env, response="spline", spline_df=4, **FAST)


def test_corrected_pseudodata_without_error_equals_residuals():
    rng = np.random.default_rng(0)
    z, w = rng.normal(size=(80, 30)), rng.normal(size=(80, 2))
    z[:, :5] += 2 * w[:, :1]
    r = residualize(z, w)
    d = corrected_pseudodata(z, w, np.zeros(2))
    assert np.abs(d.mean(axis=0)).max() < 1e-10
    assert np.allclose(r.T @ r / len(r), d.T @ d / len(d), atol=1e-12)
    lam = np.geomspace(0.6, 0.05, 8)
    assert (neighborhood_selection(r, lam) == neighborhood_selection(d, lam)).all()


def test_corrected_pseudodata_handles_more_taxa_than_samples():
    rng = np.random.default_rng(1)
    d = corrected_pseudodata(rng.normal(size=(30, 50)), rng.normal(size=(30, 1)), np.array([0.3]))
    assert d.shape[1] == 50 and np.isfinite(d).all()


def _leaked(sim, **options):
    counts, _ = filter_prevalence(sim.counts)
    edges = classify_edges(clr(counts), sim.environment, **FAST, **options).edges
    cond = edges[edges.edge_class == CONDITIONAL]
    pairs = set(zip(cond.taxon_a, cond.taxon_b, strict=True))
    return len(pairs & sim.env_pairs), len(pairs & sim.hidden_pairs), edges


def test_measurement_error_correction_removes_the_leak():
    sim = simulate(n=200, effect=2, measurement_error=0.7, seed=0)
    naive, _, _ = _leaked(sim, latent_factors=0)
    corrected, _, _ = _leaked(sim, error_sd=[0.7, 0.0], latent_factors=0)
    assert corrected < naive / 3


def test_error_correction_needs_the_linear_response():
    sim = simulate(n=100, p=10, edges=4, responders=3, seed=1)
    with pytest.raises(ConfigError, match=r"C001.*linear"):
        classify_edges(clr(sim.counts), sim.environment, response="spline", error_sd=[0.1, 0.1])


def test_latent_factor_count():
    clean = simulate(n=200, effect=2, seed=0)
    hidden = simulate(n=200, effect=2, hidden_effect=2, seed=0)
    for sim, expected in ((clean, 0), (hidden, 1)):
        counts, _ = filter_prevalence(sim.counts)
        r = residualize(clr(counts).to_numpy(), sim.environment.to_numpy())
        assert count_latent_factors(r) == expected


def test_latent_factors_catch_an_unmeasured_driver():
    sim = simulate(n=200, effect=2, hidden_effect=2, seed=0)
    _, leak_off, _ = _leaked(sim, latent_factors=0)
    _, leak_on, edges = _leaked(sim, latent_factors="auto")
    assert leak_on < leak_off / 3
    latent = edges[edges.edge_class == LATENT_MEDIATED]
    from_hidden = [p in sim.hidden_pairs for p in zip(latent.taxon_a, latent.taxon_b, strict=True)]
    assert len(latent) > 0 and np.mean(from_hidden) > 0.7


def test_no_latent_network_without_a_latent_signal():
    sim = simulate(n=200, effect=2, seed=0)
    counts, _ = filter_prevalence(sim.counts)
    res = classify_edges(clr(counts), sim.environment, latent_factors="auto", **FAST)
    assert res.latent is None and res.params["latent_factors"] == 0
    assert res.edges["freq_latent"].isna().all()
    assert [n.code for n in res.notices] == ["W202", "W203"]


def test_complementary_subsamples_are_disjoint_halves():
    subs = draw_subsamples(41, 6, seed=2, scheme="complementary")
    assert len(subs) == 6 and all(len(s) == 20 for s in subs)
    for a, b in zip(subs[::2], subs[1::2], strict=True):
        assert not set(a) & set(b)
    groups = np.repeat(np.arange(12), 3)
    halves = draw_subsamples(36, 4, seed=1, groups=groups, scheme="complementary")
    for a, b in zip(halves[::2], halves[1::2], strict=True):
        assert not set(groups[a]) & set(groups[b])
        assert len(set(groups[a])) == 6
    with pytest.raises(ConfigError):
        draw_subsamples(30, 4, scheme="bootstrap")
