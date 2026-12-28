from __future__ import annotations

import numpy as np
import pytest

from microtriad.design import PLAN_COLUMNS, fit_pilot, pilot_run, plan, simulate_from, summarize
from microtriad.io import Dataset
from microtriad.network.partial import refit_on_support
from microtriad.report import plan_chart
from microtriad.simulate import simulate


def test_refit_matches_the_covariance_on_the_support_and_keeps_zeros():
    rng = np.random.default_rng(0)
    p = 6
    theta = np.eye(p)
    for a, b in [(0, 1), (1, 2), (3, 4)]:
        theta[a, b] = theta[b, a] = 0.4
    x = rng.multivariate_normal(np.zeros(p), np.linalg.inv(theta), 4000)
    cov = np.cov(x, rowvar=False)
    support = theta != 0
    np.fill_diagonal(support, False)
    fit = refit_on_support(cov, support)
    sigma = np.linalg.inv(fit)
    on = support | np.eye(p, dtype=bool)
    assert np.allclose(sigma[on], cov[on], atol=1e-4)
    assert (fit[~on] == 0).all()
    assert np.allclose(fit[0, 1] / np.sqrt(fit[0, 0] * fit[1, 1]), 0.4, atol=0.05)


@pytest.fixture(scope="module")
def pilot():
    sim = simulate(n=100, effect=2, seed=0)
    data = Dataset(sim.counts, sim.environment)
    result = pilot_run(data, list(sim.environment.columns), n_subsamples=30)
    return sim, data, result, fit_pilot(data, list(sim.environment.columns), result)


def test_pilot_model_reproduces_the_pilot_shape(pilot):
    _, data, result, model = pilot
    assert len(model.taxa) == result.params["n_taxa_in_network"]
    assert abs(len(model.truth) - (result.edges["edge_class"] == "conditional").sum()) <= 5
    assert model.n_latent == 0
    counts, x = simulate_from(model, 80, seed=3)
    assert counts.shape == (80, len(model.taxa))
    assert x.shape == (80, model.design.shape[1])
    depth = counts.sum(axis=1)
    assert depth.min() >= data.counts.sum(axis=1).min() * 0.5
    again, _ = simulate_from(model, 80, seed=3)
    assert (again.to_numpy() == counts.to_numpy()).all()
    deeper, _ = simulate_from(model, 80, seed=3, depth_factor=2)
    assert deeper.sum(axis=1).mean() == pytest.approx(2 * depth.mean(), rel=0.05)


def test_sensitivity_grows_with_n_and_chart_is_written(pilot):
    _, _, _, model = pilot
    table = plan(model, [40, 160], reps=2, n_subsamples=30, n_jobs=2)
    assert list(table.columns) == PLAN_COLUMNS
    assert len(table) == 4
    summary = summarize(table).set_index("n")
    assert summary.loc[160, "sensitivity_mean"] > summary.loc[40, "sensitivity_mean"] + 0.2
    assert summary.loc[160, "precision_mean"] > 0.7
    assert (summary["reps"] == 2).all()
    svg = plan_chart(summary.reset_index())
    assert svg.startswith("<svg") and "Sensitivity" in svg and "Precision" in svg


def test_planner_simulates_each_domain_with_its_own_depth():
    sim = simulate(n=90, p=30, edges=20, responders=8, effect=2, domains=3, seed=4)
    data = Dataset(sim.counts, sim.environment, domains=sim.domains)
    env = list(sim.environment.columns)
    result = pilot_run(data, env, n_subsamples=20)
    model = fit_pilot(data, env, result)
    assert model.domains is not None and len(set(model.domains)) == 3
    assert model.depths.shape[1] == 3
    counts, _ = simulate_from(model, 60, seed=1)
    labels = np.asarray(model.domains)
    for g, d in enumerate(dict.fromkeys(model.domains)):
        simulated = counts.loc[:, labels == d].sum(axis=1).to_numpy()
        assert set(simulated) <= set(model.depths[:, g].astype(int))
    table = plan(model, [60], reps=1, n_subsamples=20)
    assert table["called"].iloc[0] > 0


def test_simulated_studies_grow_by_whole_blocks_and_carry_measurement_error(pilot):
    from dataclasses import replace

    from microtriad.design.planner import simulate_study

    _, _, _, model = pilot
    blocks = tuple(f"site{i // 5}" for i in range(len(model.design)))
    blocked = replace(model, blocks=blocks)
    _, _, ids = simulate_study(blocked, 37, seed=1)
    assert len(ids) == 37 and ids.max() >= 7
    for b in np.unique(ids)[:-1]:
        assert (ids == b).sum() == 5
    exact = replace(model, error_sd=None)
    noisy = replace(model, error_sd=(0.5,) * model.n_continuous)
    _, x0, _ = simulate_study(exact, 200, seed=2)
    _, x1, _ = simulate_study(noisy, 200, seed=2)
    diff = (x1 - x0)[:, : model.n_continuous]
    assert 0.4 < diff.std() < 0.6
    a, _, _ = simulate_study(model, 30, seed=3)
    b, _, _ = simulate_study(model, 30, seed=3)
    assert a.equals(b)
