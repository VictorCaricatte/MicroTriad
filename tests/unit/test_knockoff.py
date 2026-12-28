from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError, DataError
from microtriad.network.knockoff import (
    KNOCKOFF_COLUMNS,
    _fixed_x,
    _node_threshold,
    e_bh,
    ggm_e_values,
    ggm_thresholds,
    knockoff_filter,
    knockoff_network,
    knockoff_statistics,
    signed_max_statistics,
    target_fdr_edges,
)


def clique_data(n: int, seed: int, b: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    p = 10
    theta = np.eye(p)
    truth = np.zeros((p, p), dtype=bool)
    for block in (range(5), range(5, 10)):
        for i in block:
            for j in block:
                if i != j:
                    theta[i, j] = -b
                    truth[i, j] = True
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p)) @ np.linalg.cholesky(np.linalg.inv(theta)).T
    return x, truth


def test_node_threshold_hand_example() -> None:
    w = np.array([3.0, -2.0, 1.0, 2.5, -0.5])
    assert _node_threshold(w, 0) == 2.5
    assert _node_threshold(w, 1) == 1.0
    assert _node_threshold(w, 2) == 0.5
    assert _node_threshold(np.array([-1.0, -2.0]), 0) == math.inf
    assert _node_threshold(np.zeros(3), 0) == math.inf


def test_thresholds_feasible_dense_positive_statistics() -> None:
    w = np.array(
        [[0, 1, 2, 3], [4, 0, 5, 6], [7, 8, 0, 9], [1.5, 2.5, 3.5, 0]],
        dtype=float,
    )
    t = ggm_thresholds(w, 0.9, "AND", 0.01)
    assert np.allclose(t, [1, 4, 7, 1.5])
    assert np.allclose(ggm_thresholds(w, 0.9, "OR", 0.01), [1, 4, 7, 1.5])


def test_thresholds_infeasible_and_fallback() -> None:
    w = np.zeros((4, 4))
    w[0, 1] = w[1, 0] = 2.0
    w[2, 3] = -1.0
    assert np.isinf(ggm_thresholds(w, 0.9, "AND", 0.01)).all()
    fallback = ggm_thresholds(w, 0.9, "AND", 0.01, fallback=True)
    assert fallback[0] == 2.0 and fallback[1] == 2.0 and np.isinf(fallback[2])


def test_thresholds_need_many_edges_at_usual_levels() -> None:
    w = np.where(np.arange(30)[None, :] < 3, 5.0, 0.0) * np.ones((30, 1))
    np.fill_diagonal(w, 0)
    assert np.isinf(ggm_thresholds(w, 0.1, "AND", 1.0)).all()


def test_e_bh_hand_example() -> None:
    e = np.array([0.1, 10.0, 2.0, 5.0])
    assert e_bh(e, 0.5).tolist() == [False, True, False, True]
    assert not e_bh(np.zeros(4), 0.5).any()


def test_e_values_and_or_rules() -> None:
    w = np.array([[0, 3, -1], [2, 0, 1], [-4, 1, 0]], dtype=float)
    t = np.array([2.0, 1.0, 5.0])
    pairs = 3.0
    e_and = ggm_e_values(w, t, "AND", 1.0)
    e_or = ggm_e_values(w, t, "OR", 1.0)
    share0, share1 = 1 / (1 + 0), 1 / (1 + 0)
    assert e_and[0, 1] == pytest.approx(2 * pairs / (1.93 * 3) * min(share0, share1))
    assert e_or[0, 1] == pytest.approx(pairs / (1.93 * 3) * (share0 + share1))
    assert e_and[1, 2] == 0.0
    assert e_or[1, 2] == pytest.approx(pairs / (1.93 * 3) * 1.0)
    assert np.allclose(e_and, e_and.T) and np.allclose(e_or, e_or.T)


def test_fixed_x_knockoff_gram_identities() -> None:
    rng = np.random.default_rng(0)
    n, k = 80, 6
    h = np.ones((n, 1)) / math.sqrt(n)
    x = rng.standard_normal((n, k)) @ rng.standard_normal((k, k))
    x -= x.mean(axis=0)
    y = x @ rng.standard_normal(k) + rng.standard_normal(n)
    y -= y.mean()
    xs, xk, _ = _fixed_x(x, y, h, rng)
    gram = xs.T @ xs
    assert np.allclose(xk.T @ xk, gram, atol=1e-8)
    off = ~np.eye(k, dtype=bool)
    assert np.allclose((xs.T @ xk)[off], gram[off], atol=1e-8)
    s = np.diag(gram - xs.T @ xk)
    assert np.allclose(s, s[0]) and 0 < s[0] <= 1
    assert np.abs(h.T @ xk).max() < 1e-8


def test_fixed_x_augmentation_when_fewer_than_2k_rows() -> None:
    rng = np.random.default_rng(1)
    n, k = 30, 19
    h = np.ones((n, 1)) / math.sqrt(n)
    x = rng.standard_normal((n, k))
    x -= x.mean(axis=0)
    y = rng.standard_normal(n)
    xs, xk, ya = _fixed_x(x, y - y.mean(), h, rng)
    assert xs.shape[0] == xk.shape[0] == ya.shape[0] >= 2 * k
    assert np.allclose(xk.T @ xk, xs.T @ xs, atol=1e-8)


def test_signed_max_is_antisymmetric_under_swap() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((100, 4))
    xk = rng.standard_normal((100, 4))
    y = x[:, 0] * 2 + rng.standard_normal(100)
    w = signed_max_statistics(x, xk, y)
    swapped = signed_max_statistics(xk, x, y)
    assert np.allclose(w, -swapped)
    assert w[0] > 0 and np.argmax(w) == 0


def test_recovers_two_cliques_and_reports_columns() -> None:
    x, truth = clique_data(1000, 0)
    res = knockoff_filter(x, target_fdr=0.5, rule="AND", offset=0.01, seed=1)
    edges = res.edges
    assert list(edges.columns) == KNOCKOFF_COLUMNS
    assert len(edges) == 45
    names = [f"x{k + 1}" for k in range(10)]
    pos = {n: k for k, n in enumerate(names)}
    chosen = edges[edges["selected"]]
    assert len(chosen) >= 15
    hits = sum(truth[pos[a], pos[b]] for a, b in zip(chosen.taxon_a, chosen.taxon_b, strict=True))
    assert hits / len(chosen) >= 0.9
    assert res.params["method"] == "fixed_x_equicorrelated"
    assert not res.params["augmented"]
    assert edges[["taxon_a", "taxon_b"]].apply(lambda r: r.iloc[0] < r.iloc[1], axis=1).all()


def test_independent_data_selects_nothing_and_warns() -> None:
    x = np.random.default_rng(3).standard_normal((200, 12))
    res = knockoff_filter(x, target_fdr=0.2, seed=0)
    assert not res.edges["selected"].any()
    assert any(n.code == "W208" and "no edge" in n.message for n in res.notices)


def test_reproducible_and_parallel_identical() -> None:
    x, _ = clique_data(300, 4)
    a = knockoff_filter(x, target_fdr=0.5, offset=0.01, seed=7)
    b = knockoff_filter(x, target_fdr=0.5, offset=0.01, seed=7, n_jobs=2)
    pd.testing.assert_frame_equal(a.edges, b.edges)
    pd.testing.assert_frame_equal(
        a.edges, knockoff_filter(x, target_fdr=0.5, offset=0.01, seed=7).edges
    )
    c = knockoff_filter(x, target_fdr=0.5, offset=0.01, seed=8)
    assert not np.allclose(a.edges["w_ab"], c.edges["w_ab"])


def test_draws_report_variability() -> None:
    x, _ = clique_data(300, 5)
    res = knockoff_filter(x, target_fdr=0.5, offset=0.01, n_draws=3, seed=0)
    assert len(res.params["edges_per_draw"]) == 3
    assert res.edges["draw_frequency"].between(0, 1).all()


def test_compositional_constraint_is_filled() -> None:
    x, _ = clique_data(400, 6)
    clr_like = x - x.mean(axis=1, keepdims=True)
    stats = knockoff_statistics(clr_like, seed=0)
    assert stats.filled_directions == 1
    assert np.isfinite(stats.draws[0]).all()


def test_constant_taxon_is_filled_and_never_selected() -> None:
    x, _ = clique_data(400, 7)
    x[:, 3] = 2.0
    res = knockoff_filter(x, target_fdr=0.5, offset=0.01, seed=0)
    assert res.params["filled_directions"] == 1
    involved = res.edges[(res.edges.taxon_a == "x4") | (res.edges.taxon_b == "x4")]
    assert not involved["selected"].any()


def test_model_x_fallback_when_few_samples() -> None:
    x = np.random.default_rng(8).standard_normal((25, 20))
    res = knockoff_filter(x, seed=0)
    assert res.params["method"] == "model_x_ledoit_wolf"
    assert any("Ledoit" in n.message for n in res.notices)


def test_augmentation_between_p_plus_10_and_2p() -> None:
    x = np.random.default_rng(9).standard_normal((31, 20))
    res = knockoff_filter(x, seed=0)
    assert res.params["method"] == "fixed_x_equicorrelated"
    assert res.params["augmented"]
    assert any("augmented" in n.message for n in res.notices)


def test_network_wrapper_removes_environment_and_factors() -> None:
    x, _ = clique_data(300, 10)
    rng = np.random.default_rng(11)
    env = rng.standard_normal((300, 2))
    z = pd.DataFrame(x + env @ rng.standard_normal((2, 10)), columns=list("abcdefghij"))
    res = knockoff_network(z, env, n_latent=1, target_fdr=0.5, offset=0.01, seed=0)
    assert res.params["residual_df"] == 300 - 1 - 2 - 1
    assert res.params["n_latent"] == 1
    assert set(res.edges["taxon_a"]) <= set("abcdefghij")


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"target_fdr": 0.0}, "C001"),
        ({"target_fdr": 1.0}, "C001"),
        ({"rule": "XOR"}, "C001"),
        ({"offset": 0.5}, "C001"),
        ({"n_draws": 0}, "C001"),
    ],
)
def test_parameter_errors(kwargs: dict, code: str) -> None:
    x = np.random.default_rng(0).standard_normal((50, 5))
    with pytest.raises(ConfigError) as err:
        knockoff_filter(x, **kwargs)
    assert err.value.code == code


def test_data_errors() -> None:
    x = np.random.default_rng(0).standard_normal((50, 5))
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(DataError, match="E002"):
        knockoff_filter(bad)
    with pytest.raises(DataError, match="E002"):
        knockoff_filter(x, taxa=["a", "b"])
    with pytest.raises(DataError, match="E004"):
        knockoff_filter(x[:3])
    with pytest.raises(DataError, match="E002"):
        knockoff_filter(x[:, :1])


def test_target_fdr_edges() -> None:
    edges = pd.DataFrame({"fdr": [0.01, 0.2, np.nan, 0.1]})
    assert target_fdr_edges(edges, 0.1).tolist() == [True, False, False, True]
    with pytest.raises(DataError):
        target_fdr_edges(pd.DataFrame({"q": [0.1]}))
    with pytest.raises(ConfigError):
        target_fdr_edges(edges, 0.0)


@pytest.mark.slow
def test_realized_fdr_on_cliques_is_controlled() -> None:
    fdp = []
    for rep in range(20):
        x, truth = clique_data(600, 100 + rep)
        res = knockoff_filter(x, target_fdr=0.5, offset=0.01, seed=rep)
        chosen = res.edges[res.edges["selected"]]
        pos = {f"x{k + 1}": k for k in range(10)}
        false = sum(
            not truth[pos[a], pos[b]] for a, b in zip(chosen.taxon_a, chosen.taxon_b, strict=True)
        )
        fdp.append(false / max(len(chosen), 1))
    assert np.mean(fdp) <= 0.5
