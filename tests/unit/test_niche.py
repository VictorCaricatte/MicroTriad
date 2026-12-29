from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError, DataError
from microtriad.niche import (
    BIMODAL,
    DECREASING,
    FLAT,
    INCREASING,
    INSIDE,
    NOT_SIGNIFICANT,
    OTHER,
    OUTSIDE,
    UNIMODAL,
    classify_shape,
    fitted_curves,
    niche_curves,
    optimum_and_breadth,
)
from microtriad.niche.curves import NICHE_COLUMNS


def _gradient_data(n: int = 80, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    cols = {
        "unimodal": -((x - 5.0) ** 2) / (2 * 1.5**2) + rng.normal(0, 0.3, n),
        "increasing": 0.4 * x + rng.normal(0, 0.3, n),
        "beyond": -((x - 14.0) ** 2) / (2 * 3.0**2) + rng.normal(0, 0.3, n),
        "noise": rng.normal(0, 1, n),
    }
    idx = [f"s{i}" for i in range(n)]
    z = pd.DataFrame(cols, index=idx)
    meta = pd.DataFrame({"x": x, "cat": np.where(x > 5, "a", "b")}, index=idx)
    return z, meta


def test_optimum_and_breadth_of_gaussian_curve() -> None:
    grid = np.linspace(0, 10, 2001)
    curve = np.column_stack([-((grid - 4.0) ** 2) / (2 * 1.2**2), -((grid - 9.5) ** 2) / 2])
    optimum, breadth = optimum_and_breadth(curve, grid)
    assert optimum[0] == pytest.approx(4.0, abs=0.01)
    assert breadth[0] == pytest.approx(1.2, abs=0.01)
    assert optimum[1] == pytest.approx(9.5, abs=0.01)
    assert breadth[1] == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(
    ("values", "shape", "inside"),
    [
        (np.linspace(0, 1, 50), INCREASING, False),
        (np.linspace(1, 0, 50), DECREASING, False),
        (-((np.linspace(-1, 1, 50)) ** 2), UNIMODAL, True),
        (np.linspace(-1, 1, 50) ** 2, OTHER, False),
        (np.sin(np.linspace(0, 4 * np.pi, 200)), BIMODAL, True),
        (np.zeros(50), FLAT, False),
    ],
)
def test_classify_shape(values: np.ndarray, shape: str, inside: bool) -> None:
    assert classify_shape(values) == (shape, inside)


def test_niche_curves_recovers_shapes_and_optimum() -> None:
    z, meta = _gradient_data()
    res = niche_curves(z, meta, ["x"], n_bootstrap=60, seed=1)
    table = res.table.set_index("taxon")
    assert list(res.table.columns) == NICHE_COLUMNS
    uni = table.loc["unimodal"]
    assert uni["shape"] == UNIMODAL and uni["optimum_status"] == INSIDE
    assert uni["optimum"] == pytest.approx(5.0, abs=0.4)
    assert uni["optimum_low"] <= uni["optimum"] <= uni["optimum_high"]
    assert uni["breadth"] == pytest.approx(1.5, abs=0.4)
    assert uni["breadth_low"] <= uni["breadth"] <= uni["breadth_high"]
    for taxon in ("increasing", "beyond"):
        row = table.loc[taxon]
        assert row["shape"] == INCREASING
        assert row["optimum_status"] == OUTSIDE
        assert np.isnan(row["optimum"]) and np.isnan(row["breadth"])
    assert table.loc["noise", "optimum_status"] == NOT_SIGNIFICANT
    assert table.loc["noise", "shape"] == FLAT
    assert table.loc["increasing", "edf"] >= 0.99
    assert res.params["test"] == "f"
    assert set(res.curves.columns) == {
        "variable",
        "taxon",
        "x",
        "fitted",
        "fitted_low",
        "fitted_high",
    }


def test_reproducible_with_seed() -> None:
    z, meta = _gradient_data()
    a = niche_curves(z, meta, ["x"], n_bootstrap=20, seed=3).table
    b = niche_curves(z, meta, ["x"], n_bootstrap=20, seed=3).table
    pd.testing.assert_frame_equal(a, b)


def test_permutation_within_blocks_and_block_bootstrap() -> None:
    z, meta = _gradient_data(n=60)
    blocks = pd.Series(np.repeat(np.arange(12), 5), index=z.index)
    res = niche_curves(z, meta, ["x"], blocks=blocks, n_permutations=99, n_bootstrap=20)
    table = res.table.set_index("taxon")
    assert res.params["test"] == "permutation"
    assert res.params["bootstrap_unit"] == "block"
    assert table.loc["unimodal", "p_value"] == pytest.approx(0.01)
    assert table.loc["noise", "p_value"] > 0.05


def test_block_level_variable_permutes_whole_blocks() -> None:
    rng = np.random.default_rng(4)
    sites = np.repeat(np.arange(20), 3)
    site_x = rng.uniform(0, 10, 20)
    x = site_x[sites]
    idx = [f"s{i}" for i in range(60)]
    z = pd.DataFrame({"t": 0.5 * x + rng.normal(0, 0.5, 60)}, index=idx)
    meta = pd.DataFrame({"x": x}, index=idx)
    res = niche_curves(z, meta, ["x"], blocks=sites, n_permutations=199, n_bootstrap=0)
    assert res.table.loc[0, "p_value"] < 0.05


def test_covariate_adjustment() -> None:
    rng = np.random.default_rng(5)
    n = 100
    w = rng.normal(0, 1, n)
    x = w + rng.normal(0, 0.5, n) + 5
    idx = [f"s{i}" for i in range(n)]
    z = pd.DataFrame({"t": 2.0 * w + rng.normal(0, 0.3, n)}, index=idx)
    meta = pd.DataFrame({"x": x, "w": w}, index=idx)
    crude = niche_curves(z, meta, ["x"], n_bootstrap=0).table
    adjusted = niche_curves(z, meta, ["x"], covariates=["w"], n_bootstrap=0).table
    assert crude.loc[0, "p_value"] < 1e-6
    assert adjusted.loc[0, "p_value"] > 0.01


def test_type_one_error_near_nominal() -> None:
    rng = np.random.default_rng(11)
    n, p = 60, 400
    idx = [f"s{i}" for i in range(n)]
    z = pd.DataFrame(rng.normal(size=(n, p)), index=idx, columns=[f"t{j}" for j in range(p)])
    meta = pd.DataFrame({"x": rng.uniform(0, 1, n)}, index=idx)
    table = niche_curves(z, meta, ["x"], n_bootstrap=0).table
    assert 0.02 <= (table["p_value"] < 0.05).mean() <= 0.09


def test_few_distinct_values_gives_notice() -> None:
    z, meta = _gradient_data()
    meta["coarse"] = np.round(meta["x"] / 3)
    res = niche_curves(z, meta, ["coarse", "x"], n_bootstrap=0)
    # W316: four taxa are too few for the compositional reference, so the CLR scale is kept
    assert [n.code for n in res.notices] == ["W316", "W304"]
    assert res.params["reference"] == "clr"
    assert set(res.table["variable"]) == {"x"}


def test_missing_values_are_dropped() -> None:
    z, meta = _gradient_data()
    meta.iloc[:5, 0] = np.nan
    res = niche_curves(z, meta, ["x"], n_bootstrap=0)
    assert (res.table["n"] == len(z) - 5).all()


def test_constant_taxon_is_flat() -> None:
    z, meta = _gradient_data()
    z["constant"] = 1.0
    table = niche_curves(z, meta, ["x"], n_bootstrap=0).table.set_index("taxon")
    assert table.loc["constant", "p_value"] == 1.0
    assert table.loc["constant", "shape"] == FLAT


def test_fitted_curves_long_table() -> None:
    z, meta = _gradient_data()
    curves = fitted_curves(z, meta, "x", grid_size=30)
    assert len(curves) == 30 * z.shape[1]
    uni = curves[curves["taxon"] == "unimodal"]
    assert uni.loc[uni["fitted"].idxmax(), "x"] == pytest.approx(5.0, abs=0.7)


def test_errors() -> None:
    z, meta = _gradient_data()
    with pytest.raises(ConfigError, match="C002"):
        niche_curves(z, meta, ["absent"])
    with pytest.raises(ConfigError, match="C003"):
        niche_curves(z, meta, ["cat"])
    with pytest.raises(ConfigError, match="C001"):
        niche_curves(z, meta, ["x"], alpha=2.0)
    with pytest.raises(ConfigError, match="C001"):
        niche_curves(z, meta, ["x"], smoothing="aic")  # type: ignore[arg-type]
    bad = z.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(DataError, match="E002"):
        niche_curves(bad, meta, ["x"])
    with pytest.raises(DataError, match="E002"):
        niche_curves(z, meta, ["x"], blocks=[1, 2, 3])
    with pytest.raises(DataError, match="E004"):
        fitted_curves(z.iloc[:5], meta, "x")


def test_gcv_smoothing_uses_permutation() -> None:
    z, meta = _gradient_data()
    res = niche_curves(z, meta, ["x"], smoothing="gcv", n_permutations=99, n_bootstrap=0)
    assert res.params["test"] == "permutation"
    table = res.table.set_index("taxon")
    assert table.loc["unimodal", "shape"] == UNIMODAL


def test_same_result_for_any_n_jobs() -> None:
    z, meta = _gradient_data(n=40)
    blocks = np.repeat(np.arange(8), 5)
    kw = {"blocks": blocks, "n_permutations": 49, "n_bootstrap": 16, "seed": 2}
    a = niche_curves(z, meta, ["x"], n_jobs=1, **kw).table  # type: ignore[arg-type]
    b = niche_curves(z, meta, ["x"], n_jobs=2, **kw).table  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(a, b)


def _compositional_data(
    n: int = 120, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """40 taxa: 24 with flat absolute abundance, 16 rising together along x. On the CLR scale the
    geometric mean rises with x, so the flat taxa seem to decline."""
    from microtriad.preprocess import clr

    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    flat = [f"flat{j}" for j in range(24)]
    rising = [f"rise{j}" for j in range(16)]
    logmu = np.column_stack(
        [np.full(n, 5.0) + rng.normal(0, 0.3, n) for _ in flat]
        + [3.0 + 0.4 * x + rng.normal(0, 0.3, n) for _ in rising]
    )
    prob = np.exp(logmu) / np.exp(logmu).sum(axis=1, keepdims=True)
    counts = np.vstack([rng.multinomial(20000, row) for row in prob])
    idx = [f"s{i}" for i in range(n)]
    z = clr(pd.DataFrame(counts, index=idx, columns=flat + rising))
    return z, pd.DataFrame({"x": x}, index=idx), flat


def test_mode_reference_removes_the_compositional_shift() -> None:
    z, meta, flat = _compositional_data()
    on_clr = niche_curves(z, meta, ["x"], n_bootstrap=0, reference="clr").table.set_index("taxon")
    on_mode = niche_curves(z, meta, ["x"], n_bootstrap=0).table.set_index("taxon")
    rising = [t for t in z.columns if t not in flat]
    assert (on_clr.loc[flat, "q_value"] <= 0.05).mean() > 0.9  # the artefact
    assert (on_mode.loc[flat, "q_value"] <= 0.05).mean() <= 0.15
    assert (on_mode.loc[rising, "q_value"] <= 0.05).all()
    assert (on_mode.loc[rising, "shape"] == INCREASING).all()
    curves = fitted_curves(z, meta, "x", grid_size=20)
    spread = curves[curves["taxon"].isin(flat)].groupby("taxon")["fitted"].agg(np.ptp)
    assert spread.median() < 0.3


def test_reference_must_be_known() -> None:
    z, meta = _gradient_data()
    with pytest.raises(ConfigError, match="C001"):
        niche_curves(z, meta, ["x"], reference="alr")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="C001"):
        fitted_curves(z, meta, "x", reference="alr")  # type: ignore[arg-type]
