from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError, DataError
from microtriad.predict import COVARIATES_MODEL, ELASTIC_NET, RANDOM_FOREST, predict_environment
from microtriad.predict.block_cv import (
    FOLD_COLUMNS,
    IMPORTANCE_COLUMNS,
    SUMMARY_COLUMNS,
    _auc,
    _balanced_accuracy,
    _r2,
    _splits,
)


def _data(
    signal: float, site_effect: float = 0.0, seed: int = 0, n_sites: int = 10, per: int = 6
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, p = n_sites * per, 40
    sites = np.repeat([f"site{i}" for i in range(n_sites)], per)
    site_index = np.repeat(np.arange(n_sites), per)
    y = rng.normal(0, 1, n) + site_effect * rng.normal(0, 1, n_sites)[site_index]
    z = rng.normal(0, 1, (n, p))
    z += site_effect * rng.normal(0, 1, (n_sites, p))[site_index]
    z[:, :4] += signal * y[:, None]
    idx = [f"s{i}" for i in range(n)]
    frame = pd.DataFrame(z, index=idx, columns=[f"t{j}" for j in range(p)])
    meta = pd.DataFrame({"y": y, "w": rng.normal(0, 1, n)}, index=idx)
    meta["group"] = np.where(y > np.median(y), "high", "low")
    return frame, meta, sites


def test_metric_helpers_match_definitions() -> None:
    y = np.array([0, 0, 1, 1, 1])
    assert _balanced_accuracy(y, np.array([0, 1, 1, 1, 0])) == pytest.approx((0.5 + 2 / 3) / 2)
    proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.7, 0.3], [0.2, 0.8], [0.1, 0.9]])
    assert _auc(y, proba) == pytest.approx(5 / 6)
    assert np.isnan(_auc(np.zeros(3, dtype=int), proba[:3]))
    yc = np.array([1.0, 2.0, 3.0, 4.0])
    assert _r2(yc, yc) == 1.0
    assert _r2(yc, np.full(4, 2.5)) == pytest.approx(0.0)


def test_outer_splits_hold_out_whole_blocks() -> None:
    groups = np.repeat(np.arange(8), 3)
    y = np.arange(24, dtype=float)
    for train, test in _splits(groups, y, False, 4, seed=1):
        assert not set(groups[train]) & set(groups[test])
    a = _splits(groups, y, False, 4, seed=1)
    b = _splits(groups, y, False, 4, seed=1)
    assert all((x[1] == w[1]).all() for x, w in zip(a, b, strict=True))


def test_signal_beats_covariates_and_tables() -> None:
    z, meta, sites = _data(signal=1.0)
    res = predict_environment(
        z, meta, "y", blocks=sites, models=[ELASTIC_NET], n_bootstrap=200, importance_repeats=2
    )
    assert list(res.summary.columns) == SUMMARY_COLUMNS
    assert list(res.folds.columns) == FOLD_COLUMNS
    assert list(res.importance.columns) == IMPORTANCE_COLUMNS
    en = res.summary[(res.summary.model == ELASTIC_NET) & (res.summary.metric == "r2")].iloc[0]
    assert en["community_adds_information"] == "yes"
    assert en["pooled"] > 0.5 and en["gain_low"] > 0
    cov = res.summary[res.summary.model == COVARIATES_MODEL]
    assert (cov["community_adds_information"] == "reference").all()
    top = set(res.importance.sort_values("rank").taxon.head(4))
    assert len(top & {"t0", "t1", "t2", "t3"}) >= 3
    assert res.params["validation_unit"] == "block"
    assert res.folds["fold"].nunique() == 5
    assert len(res.predictions) == 2 * len(z) * res.params["n_repeats"]


def test_no_signal_does_not_beat_covariates() -> None:
    z, meta, sites = _data(signal=0.0, seed=3)
    res = predict_environment(z, meta, "y", blocks=sites, models=[ELASTIC_NET], n_bootstrap=200)
    verdict = res.summary.loc[res.summary.model == ELASTIC_NET, "community_adds_information"]
    assert (verdict == "no").all()
    assert "W305" in [n.code for n in res.notices]


def test_random_cv_inflates_when_blocks_share_effects() -> None:
    z, meta, sites = _data(signal=0.0, site_effect=1.5, seed=5)
    kw = {"models": [ELASTIC_NET], "n_bootstrap": 0, "importance_repeats": 0}
    blocked = predict_environment(z, meta, "y", blocks=sites, **kw)  # type: ignore[arg-type]
    naive = predict_environment(z, meta, "y", **kw)  # type: ignore[arg-type]

    def r2(res: object) -> float:
        s = res.summary  # type: ignore[attr-defined]
        return float(s[(s.model == ELASTIC_NET) & (s.metric == "r2")]["pooled"].iloc[0])

    assert r2(naive) > r2(blocked) + 0.2


@pytest.mark.slow
def test_categorical_target_with_random_forest() -> None:
    z, meta, sites = _data(signal=1.5, seed=7)
    res = predict_environment(
        z,
        meta,
        "group",
        blocks=sites,
        models=[RANDOM_FOREST],
        n_trees=50,
        n_bootstrap=100,
        importance_repeats=1,
    )
    assert res.params["kind"] == "categorical"
    rf = res.summary[(res.summary.model == RANDOM_FOREST)].set_index("metric")
    assert rf.loc["balanced_accuracy", "pooled"] > 0.65
    assert rf.loc["auc", "pooled"] > 0.7
    cov = res.summary[(res.summary.model == COVARIATES_MODEL)].set_index("metric")
    assert cov.loc["auc", "pooled"] == pytest.approx(0.5)
    assert set(res.predictions["predicted"]) <= {"high", "low"}


def test_repeated_assignments_are_distinct_and_the_first_is_the_single_run() -> None:
    z, meta, sites = _data(signal=0.6, seed=5)
    kw = {"blocks": sites, "models": [ELASTIC_NET], "n_bootstrap": 100, "importance_repeats": 0}
    one = predict_environment(z, meta, "y", n_repeats=1, **kw)  # type: ignore[arg-type]
    five = predict_environment(z, meta, "y", n_repeats=5, **kw)  # type: ignore[arg-type]
    assert five.params["n_repeats"] == 5 and set(five.folds["repeat"]) == set(range(5))
    first = five.predictions[five.predictions["repeat"] == 0].drop(columns="repeat")
    pd.testing.assert_frame_equal(
        first.reset_index(drop=True), one.predictions.drop(columns="repeat")
    )
    tests = {
        frozenset(
            frozenset(g.groupby("fold")["sample_id"].apply(frozenset))
            for _, g in five.predictions[
                (five.predictions["repeat"] == r) & (five.predictions["model"] == ELASTIC_NET)
            ].groupby("repeat")
        )
        for r in range(5)
    }
    assert len(tests) == 5
    row = five.summary[(five.summary.model == ELASTIC_NET) & (five.summary.metric == "r2")]
    row = row.iloc[0]
    assert row["pooled_sd"] > 0
    assert row["gain_min"] <= row["gain"] <= row["gain_max"]
    assert np.isnan(one.summary["pooled_sd"]).all()


def test_leave_one_block_out_has_a_single_assignment() -> None:
    z, meta, _ = _data(signal=1.0, n_sites=4, per=10)
    four = np.repeat(np.arange(4), 10)
    res = predict_environment(
        z,
        meta,
        "y",
        blocks=four,
        models=[ELASTIC_NET],
        n_outer=4,
        n_repeats=5,
        n_bootstrap=0,
        importance_repeats=0,
    )
    assert res.params["n_repeats"] == 1 and res.params["n_repeats_requested"] == 5


def test_covariate_comparator_absorbs_proxy() -> None:
    rng = np.random.default_rng(9)
    n, p = 60, 30
    w = rng.normal(0, 1, n)
    idx = [f"s{i}" for i in range(n)]
    z = pd.DataFrame(rng.normal(0, 0.3, (n, p)), index=idx, columns=[f"t{j}" for j in range(p)])
    z["t0"] += w
    meta = pd.DataFrame({"y": 2 * w + rng.normal(0, 0.5, n), "w": w}, index=idx)
    sites = np.repeat(np.arange(12), 5)
    kw = {"blocks": sites, "models": [ELASTIC_NET], "n_bootstrap": 200, "importance_repeats": 0}
    alone = predict_environment(z, meta, "y", **kw)  # type: ignore[arg-type]
    adjusted = predict_environment(z, meta, "y", covariates=["w"], **kw)  # type: ignore[arg-type]
    pick = lambda r: r.summary.loc[r.summary.model == ELASTIC_NET].iloc[0]  # noqa: E731
    assert pick(alone)["community_adds_information"] == "yes"
    assert pick(adjusted)["community_adds_information"] == "no"


def test_reproducible() -> None:
    z, meta, sites = _data(signal=1.0, seed=2)
    kw = {"blocks": sites, "models": [ELASTIC_NET], "n_bootstrap": 50, "importance_repeats": 1}
    a = predict_environment(z, meta, "y", seed=4, **kw)  # type: ignore[arg-type]
    b = predict_environment(z, meta, "y", seed=4, **kw)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(a.summary, b.summary)
    pd.testing.assert_frame_equal(a.importance, b.importance)


def test_few_blocks_notice_and_errors() -> None:
    z, meta, _ = _data(signal=1.0, n_sites=4, per=10)
    four = np.repeat(np.arange(4), 10)
    res = predict_environment(
        z, meta, "y", blocks=four, models=[ELASTIC_NET], n_bootstrap=0, importance_repeats=0
    )
    assert any(n.code == "W305" and "only 4 blocks" in n.message for n in res.notices)
    with pytest.raises(DataError, match="E004"):
        predict_environment(z, meta, "y", blocks=np.repeat([0, 1], 20))
    with pytest.raises(DataError, match="E002"):
        predict_environment(z, meta, "y", blocks=[0, 1])
    with pytest.raises(ConfigError, match="C002"):
        predict_environment(z, meta, "absent")
    with pytest.raises(ConfigError, match="C001"):
        predict_environment(z, meta, "y", models=["svm"])
    with pytest.raises(ConfigError, match="C001"):
        predict_environment(z, meta, "y", covariates=["y"])
    with pytest.raises(ConfigError, match="C003"):
        predict_environment(z, meta, "group", kind="continuous")
    meta2 = meta.assign(one="a")
    with pytest.raises(ConfigError, match="C003"):
        predict_environment(z, meta2, "one")
    bad = z.copy()
    bad.iloc[0, 0] = np.inf
    with pytest.raises(DataError, match="E002"):
        predict_environment(bad, meta, "y")


def test_missing_target_values_are_dropped() -> None:
    z, meta, sites = _data(signal=1.0)
    meta.iloc[:3, 0] = np.nan
    res = predict_environment(
        z, meta, "y", blocks=sites, models=[ELASTIC_NET], n_bootstrap=0, importance_repeats=0
    )
    assert res.predictions["sample_id"].nunique() == len(z) - 3


def test_folds_hold_out_whole_blocks_and_do_not_depend_on_scikit_learn():
    from microtriad.predict.block_cv import _splits

    groups = np.repeat(np.arange(12), [5, 3, 4, 6, 2, 5, 3, 4, 6, 2, 5, 3])
    y = (groups % 2).astype(float)
    for categorical in (False, True):
        folds = _splits(groups, y, categorical, 5, seed=1)
        again = _splits(groups, y, categorical, 5, seed=1)
        assert [te.tolist() for _, te in folds] == [te.tolist() for _, te in again]
        tests = np.concatenate([te for _, te in folds])
        assert np.sort(tests).tolist() == list(range(len(y)))
        for train, test in folds:
            assert not set(groups[train]) & set(groups[test])
        sizes = [len(te) for _, te in folds]
        assert max(sizes) - min(sizes) <= 6
        if categorical:
            assert all(np.unique(y[te]).size == 2 for _, te in folds)
