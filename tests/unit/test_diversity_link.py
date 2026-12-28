from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from microtriad.diversity import hill_profile
from microtriad.errors import ConfigError, DataError
from microtriad.integrate.diversity_link import (
    CONTRIBUTION_COLUMNS,
    DIVERSITY_COLUMNS,
    ENVIRONMENT_COLUMNS,
    contributions,
    diversity_link,
    eigengene,
    module_scores,
    partial_spearman,
)


def _data(n: int = 80, p: int = 30, seed: int = 0, module_signal: float = 1.5):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    log = rng.normal(3, 1, (n, p)) * 0.5
    log[:, :6] += module_signal * latent[:, None]
    prob = np.exp(log)
    prob /= prob.sum(axis=1, keepdims=True)
    counts = np.array([rng.multinomial(20_000, q) for q in prob])
    ids = [f"S{i:03d}" for i in range(n)]
    taxa = [f"T{j:02d}" for j in range(p)]
    frame = pd.DataFrame(counts, index=ids, columns=taxa)
    modules = pd.DataFrame(
        {"taxon": taxa[:12], "module": [1] * 6 + [2] * 6, "consensus_stability": 1.0}
    )
    return frame, modules, pd.Series(latent, index=ids)


def test_eigengene_tracks_the_shared_signal_with_the_sign_of_the_mean():
    counts, modules, latent = _data()
    scores, explained = module_scores(counts, modules)
    assert list(scores.columns) == [1, 2]
    assert stats.spearmanr(scores[1], latent).statistic > 0.9
    assert explained[1] > explained[2]
    assert scores[1].std(ddof=0) == pytest.approx(1.0)
    flipped, _ = eigengene(-np.column_stack([latent, latent + 0.1]))
    assert np.corrcoef(flipped, -latent.to_numpy())[0, 1] > 0.99


def test_eigengene_of_constant_columns_is_zero():
    score, share = eigengene(np.ones((5, 3)))
    assert np.all(score == 0) and np.isnan(share)


def test_contributions_add_up_to_shannon_and_simpson():
    counts, modules, _ = _data(n=20)
    frame = contributions(counts, modules)
    assert list(frame.columns) == CONTRIBUTION_COLUMNS
    assert set(frame["module"]) == {0, 1, 2}
    totals = frame.groupby("sample")[
        ["relative_abundance", "shannon_contribution", "simpson_contribution", "shannon_share"]
    ].sum()
    hill = hill_profile(counts, (1, 2)).loc[totals.index]
    np.testing.assert_allclose(totals["relative_abundance"], 1.0)
    np.testing.assert_allclose(totals["shannon_share"], 1.0)
    np.testing.assert_allclose(np.exp(totals["shannon_contribution"]), hill["q1"])
    np.testing.assert_allclose(1 / totals["simpson_contribution"], hill["q2"])


def test_diversity_without_the_module_avoids_circularity():
    rng = np.random.default_rng(4)
    n, p = 120, 40
    log = rng.normal(0, 1, (n, p))
    bloom = rng.normal(size=n)
    log[:, :3] += 3 + 2 * bloom[:, None]
    prob = np.exp(log)
    prob /= prob.sum(axis=1, keepdims=True)
    counts = pd.DataFrame(
        [rng.multinomial(30_000, q) for q in prob],
        index=[f"S{i}" for i in range(n)],
        columns=[f"T{j:02d}" for j in range(p)],
    )
    modules = pd.DataFrame({"taxon": ["T00", "T01", "T02"], "module": 1})
    res = diversity_link(counts, modules, orders=(1,))
    row = res.module_diversity.iloc[0]
    naive = stats.spearmanr(res.module_scores[1], hill_profile(counts, (1,))["q1"]).statistic
    assert naive < -0.8
    assert abs(row["rho"]) < 0.3
    assert list(res.module_diversity.columns) == DIVERSITY_COLUMNS


def test_partial_spearman_matches_the_textbook_formula():
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    x = z + rng.normal(size=200)
    y = z + rng.normal(size=200)
    rho, _, n = partial_spearman(x, y, pd.DataFrame({"z": z}))
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    r = np.corrcoef([rx, ry, rz])
    expected = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    assert rho == pytest.approx(expected)
    assert n == 200
    plain, p_plain, _ = partial_spearman(x, y)
    ref = stats.spearmanr(x, y)
    assert plain == pytest.approx(ref.statistic)
    assert p_plain == pytest.approx(ref.pvalue, rel=1e-6)
    assert abs(rho) < abs(plain)


def test_partial_spearman_handles_missing_and_categorical_covariates():
    rng = np.random.default_rng(2)
    group = np.repeat(["a", "b"], 50)
    x = (group == "b") * 2.0 + rng.normal(size=100)
    y = (group == "b") * 2.0 + rng.normal(size=100)
    cov = pd.DataFrame({"group": group})
    rho, _, _ = partial_spearman(x, y, cov)
    assert abs(rho) < 0.3
    x[0] = np.nan
    _, _, n = partial_spearman(x, y, cov)
    assert n == 99
    rho_const, p_const, _ = partial_spearman(np.ones(10), np.arange(10.0))
    assert np.isnan(rho_const) and np.isnan(p_const)


def test_partial_spearman_type_one_error():
    rng = np.random.default_rng(11)
    hits = 0
    trials = 1000
    for _ in range(trials):
        x, y, z = rng.normal(size=(3, 40))
        _, p, _ = partial_spearman(x, y, pd.DataFrame({"z": z}))
        hits += p < 0.05
    assert 0.03 < hits / trials < 0.07


def test_environment_table_and_bh_q_values():
    counts, modules, latent = _data(seed=3)
    env = pd.DataFrame(
        {
            "ph": latent + np.random.default_rng(0).normal(0, 0.3, len(latent)),
            "noise": np.random.default_rng(1).normal(size=len(latent)),
            "site": np.where(latent > 0, "high", "low"),
        },
        index=counts.index,
    )
    res = diversity_link(counts, modules, environment=env)
    m = res.module_environment
    assert list(m.columns) == ENVIRONMENT_COLUMNS
    ph = m[(m.module == 1) & (m.variable == "ph") & (m.test == "spearman")].iloc[0]
    assert ph["effect"] > 0.8 and ph["q_value"] < 1e-6
    site = m[(m.module == 1) & (m.variable == "site")].iloc[0]
    assert site["test"] == "kruskal_epsilon2" and site["effect"] > 0.3
    marginal = m[m.controlling_for == "none"]
    np.testing.assert_allclose(
        marginal["q_value"], stats.false_discovery_control(marginal["p_value"], method="bh")
    )
    partial = m[m.test == "partial_spearman"]
    assert set(partial.loc[partial.variable == "ph", "controlling_for"]) == {"noise;site"}
    d = res.module_diversity
    assert set(d["controlling_for"]) == {"none", "ph;noise;site"}
    assert d["controlling_for"].iloc[0] == "none"


def test_errors():
    counts, modules, _ = _data(n=10)
    with pytest.raises(DataError) as err:
        diversity_link(counts, pd.DataFrame({"taxon": ["nope"], "module": [1]}))
    assert err.value.code == "E002"
    with pytest.raises(DataError):
        diversity_link(counts, modules, environment=pd.DataFrame({"ph": [1.0]}, index=["x"]))
    with pytest.raises(DataError):
        diversity_link(counts, modules.drop(columns="module"))
    bad = counts.copy()
    bad.iloc[0, 0] = -1
    with pytest.raises(DataError):
        diversity_link(bad, modules)
    with pytest.raises(DataError):
        diversity_link(counts.iloc[:2], modules)
    with pytest.raises(ConfigError) as cerr:
        diversity_link(counts, modules, min_size=0)
    assert cerr.value.code == "C001"


def test_min_size_skips_small_modules_and_zero_rows_are_handled():
    counts, modules, _ = _data(n=12)
    small = pd.concat([modules, pd.DataFrame({"taxon": ["T20"], "module": [3]})])
    scores, _ = module_scores(counts, small, min_size=2)
    assert list(scores.columns) == [1, 2]
    zero = counts.copy()
    zero.iloc[0] = 0
    frame = contributions(zero, modules)
    assert frame[frame["sample"] == zero.index[0]]["shannon_share"].isna().all()


def test_deterministic():
    counts, modules, latent = _data(n=30)
    env = pd.DataFrame({"ph": latent}, index=counts.index)
    one = diversity_link(counts, modules, environment=env)
    two = diversity_link(counts, modules, environment=env)
    pd.testing.assert_frame_equal(one.module_diversity, two.module_diversity)
    pd.testing.assert_frame_equal(one.module_scores, two.module_scores)
