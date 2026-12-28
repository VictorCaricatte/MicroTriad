from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError
from microtriad.network.fragility import CURVE_COLUMNS, STRATEGIES, SUMMARY_COLUMNS, fragility


def _frame(pairs, edge_class="conditional"):
    return pd.DataFrame(
        {
            "taxon_a": [a for a, _ in pairs],
            "taxon_b": [b for _, b in pairs],
            "edge_class": edge_class,
            "freq_conditional": 1.0,
        }
    )


def _complete(n: int) -> pd.DataFrame:
    names = [f"t{i:02d}" for i in range(n)]
    return _frame([(a, b) for i, a in enumerate(names) for b in names[i + 1 :]])


def _star(n: int) -> pd.DataFrame:
    return _frame([("centre", f"leaf{i:02d}") for i in range(n - 1)])


def test_complete_graph_matches_closed_form():
    n = 12
    curves, summary = fragility(_complete(n), edge_sets=["conditional"], n_repeats=5)
    assert list(curves.columns) == CURVE_COLUMNS
    assert list(summary.columns) == SUMMARY_COLUMNS
    k = np.arange(n + 1)
    for _, run in curves.groupby(["strategy", "repeat"]):
        np.testing.assert_allclose(run["largest_component"], (n - k) / n)
        np.testing.assert_allclose(run["efficiency"], (n - k) * (n - k - 1) / (n * (n - 1)))
    np.testing.assert_allclose(summary["robustness"], (n - 1) / (2 * n))
    assert set(summary["strategy"]) == set(STRATEGIES)


def test_star_is_robust_to_random_loss_and_fragile_to_attack():
    n = 20
    _, summary = fragility(_star(n), edge_sets=["conditional"], n_repeats=200, seed=1)
    s = summary.set_index("strategy")
    assert s.loc["degree", "robustness"] == pytest.approx((n - 1) / n**2)
    assert s.loc["betweenness_recomputed", "robustness"] == pytest.approx((n - 1) / n**2)
    assert s.loc["degree", "fraction_to_halve"] == pytest.approx(1 / n)
    expected_random = sum(((n - k) / n) ** 2 + (k / n) / n for k in range(1, n)) / n
    assert s.loc["random", "robustness"] == pytest.approx(expected_random, rel=0.05)
    assert s.loc["random", "robustness"] > 5 * s.loc["degree", "robustness"]


def test_conditional_edges_only_versus_all_edges():
    cond = _frame([(f"t{i:02d}", f"t{i + 1:02d}") for i in range(9)])
    mediated = _frame(
        [(f"t{i:02d}", f"t{j:02d}") for i in range(10) for j in range(i + 2, 10)],
        "environment_mediated",
    )
    edges = pd.concat([cond, mediated], ignore_index=True)
    _, summary = fragility(edges, n_repeats=30)
    s = summary.set_index(["edge_set", "strategy"])
    assert s.loc[("all", "random"), "robustness"] > s.loc[("conditional", "random"), "robustness"]
    assert s.loc[("all", "random"), "n_edges"] == 45
    assert s.loc[("conditional", "random"), "n_edges"] == 9
    assert (summary["n_nodes"] == 10).all()


def test_isolated_taxa_count_in_the_denominator():
    curves, _ = fragility(
        _frame([("a", "b")]), edge_sets=["conditional"], strategies=["degree"], taxa=["c", "d"]
    )
    assert curves["largest_component"].iloc[0] == pytest.approx(0.5)


def test_reproducible_and_validated():
    edges = _complete(8)
    one = fragility(edges, n_repeats=10, seed=3, strategies=["random"])
    two = fragility(edges, n_repeats=10, seed=3, strategies=["random"])
    pd.testing.assert_frame_equal(one[0], two[0])
    for bad in (
        {"strategies": ["closeness"]},
        {"edge_sets": ["everything"]},
        {"n_repeats": 0},
    ):
        with pytest.raises(ConfigError) as err:
            fragility(edges, **bad)
        assert err.value.code == "C001"


def test_parallel_matches_serial():
    edges = _complete(9)
    serial = fragility(edges, n_repeats=6, strategies=["random"], n_jobs=1)[0]
    parallel = fragility(edges, n_repeats=6, strategies=["random"], n_jobs=2)[0]
    pd.testing.assert_frame_equal(serial, parallel)
