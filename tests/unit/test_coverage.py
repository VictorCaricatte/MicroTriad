from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microtriad.diversity.coverage import (
    asymptotic_hill,
    bootstrap_community,
    coverage_standardized,
    hill_at_size,
    observed_hill,
    sample_coverage,
    size_for_coverage,
)
from microtriad.errors import ConfigError

REFERENCE = Path(__file__).parents[1] / "reference" / "inext"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(REFERENCE / name, sep="\t")


COMMUNITIES = {
    name: group["count"].to_numpy(float)
    for name, group in _read("communities.tsv").groupby("community")
}


@pytest.mark.parametrize("name", sorted(COMMUNITIES))
def test_size_based_estimates_match_inext(name):
    x = COMMUNITIES[name]
    ref = _read("size_based.tsv").query("community == @name")
    for m, rows in ref.groupby("m"):
        rows = rows.sort_values("q")
        ours = hill_at_size(x, m, rows["q"].tolist())
        assert np.allclose(ours, rows["qD"], rtol=1e-8, atol=1e-10), (name, m)
        # iNEXT differences lgamma values; with n = 60000 that costs it ~5e-9 (see below)
        assert sample_coverage(x, m) == pytest.approx(rows["SC"].iloc[0], rel=1e-8, abs=1e-12)


def test_coverage_is_exact_where_inext_loses_digits():
    x = COMMUNITIES["large"].astype(int)
    n = int(x.sum())
    exact = Fraction(int(np.sum(x * (x - 1))), n * (n - 1))
    assert sample_coverage(x, 1) == pytest.approx(float(exact), rel=1e-13)


@pytest.mark.parametrize("name", sorted(COMMUNITIES))
def test_asymptotic_and_observed_match_inext(name):
    x = COMMUNITIES[name]
    ref = _read("asymptotic.tsv").query("community == @name").sort_values("q")
    q = ref["q"].tolist()
    assert np.allclose(observed_hill(x, q), ref["empirical"], rtol=1e-10)
    assert np.allclose(asymptotic_hill(x, q), ref["estimated"], rtol=1e-8)


@pytest.mark.parametrize("name", sorted(COMMUNITIES))
def test_coverage_based_estimates_match_inext(name):
    x = COMMUNITIES[name]
    ref = _read("coverage_based.tsv").query("community == @name")
    for (level, q), row in ref.set_index(["C", "Order.q"]).iterrows():
        m = size_for_coverage(x, level)
        assert sample_coverage(x, m) == pytest.approx(level, abs=1e-9), (name, level)
        if abs(row["SC"] - level) > 1e-5:
            # optimize() in iNEXT stopped on a flat stretch of the coverage curve and
            # missed the level (one_singleton at 0.99: 0.987); the exact root reaches it.
            assert m > row["m"]
            continue
        # iNEXT inverts the coverage with optimize() (tolerance about 1e-4 in m);
        # the exact root of the same piecewise-linear coverage curve is used here.
        assert m == pytest.approx(row["m"], rel=1e-4, abs=1e-3), (name, level)
        assert hill_at_size(x, m, [q])[0] == pytest.approx(row["qD"], rel=1e-5), (name, level, q)


@pytest.mark.parametrize("name", sorted(COMMUNITIES))
def test_bootstrap_community_matches_inext(name):
    ref = _read("bootstrap_community.tsv").query("community == @name")
    assert np.allclose(bootstrap_community(COMMUNITIES[name]), ref["prob"], rtol=1e-10)


def test_uniform_community_gives_k_for_every_q():
    x = np.full(12, 50.0)
    assert np.allclose(observed_hill(x, [0, 0.5, 1, 2, 3]), 12)
    # the asymptotic estimators correct the finite-sample bias: q = 0 stays 12 (no
    # singletons), q = 1 and 2 rise slightly (q = 2: n(n-1) / sum x(x-1) = 12.22)
    est = asymptotic_hill(x, [0, 1, 2])
    assert est[0] == 12 and 12 < est[1] < est[2] < 12.3


def test_standardized_table_rarefies_to_a_common_coverage():
    rng = np.random.default_rng(1)
    deep = rng.multinomial(4000, rng.dirichlet(np.ones(80) * 0.3))
    shallow = rng.multinomial(300, rng.dirichlet(np.ones(80) * 0.3))
    counts = pd.DataFrame([deep, shallow], index=["deep", "shallow"])
    res = coverage_standardized(counts, [0, 1, 2], n_bootstrap=30, seed=3)
    t = res.table
    assert set(t["sample_id"]) == {"deep", "shallow"}
    assert res.target == pytest.approx(
        min(sample_coverage(r, 2 * r.sum()) for r in [deep, shallow])
    )
    for _, row in t.iterrows():
        assert sample_coverage(counts.loc[row["sample_id"]].to_numpy(), row["m"]) == pytest.approx(
            res.target, abs=1e-6
        )
        assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
    again = coverage_standardized(counts, [0, 1, 2], n_bootstrap=30, seed=3).table
    pd.testing.assert_frame_equal(t, again)


def test_notices_for_missing_singletons_and_fractional_orders():
    counts = pd.DataFrame([[2, 3, 5, 8], [4, 2, 2, 6]], index=["a", "b"])
    res = coverage_standardized(counts, [0, 0.5, 1], n_bootstrap=0)
    codes = {n.code for n in res.notices}
    assert {"W311", "W313"} <= codes
    assert set(res.table["q"]) == {0, 1}
    assert (res.table["method"] == "observed").all()
    with pytest.raises(ConfigError, match="C001"):
        coverage_standardized(counts / 3, [0])
    with pytest.raises(ConfigError, match="C001"):
        size_for_coverage(counts.iloc[0].to_numpy(), 1.5)


def test_user_coverage_beyond_twice_the_size_is_reported():
    counts = pd.DataFrame([[1, 1, 1, 2, 5, 9], [1, 2, 3, 4, 30, 60]], index=["a", "b"])
    res = coverage_standardized(counts, [0, 1, 2], coverage=0.99, n_bootstrap=0)
    assert "W312" in {n.code for n in res.notices}
    assert (res.table["method"] == "extrapolation").any()
