from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from microtriad.errors import ConfigError, DataError
from microtriad.preprocess import clr, filter_depth, filter_prevalence


def test_clr_rows_sum_to_zero():
    assert np.allclose(clr(np.array([[1, 5, 0], [9, 2, 4]])).sum(axis=1), 0)


@given(
    arrays(np.int64, (4, 6), elements=st.integers(1, 10_000)),
    st.floats(0.01, 1000, allow_nan=False),
)
def test_clr_is_scale_invariant_without_zeros(x, factor):
    scaled = x.astype(float).copy()
    scaled[0] *= factor
    assert np.allclose(clr(x, pseudocount=0), clr(scaled, pseudocount=0))


def test_clr_keeps_labels():
    df = pd.DataFrame([[1, 2], [3, 4]], index=["S1", "S2"], columns=["A", "B"])
    out = clr(df)
    assert isinstance(out, pd.DataFrame)
    assert list(out.index) == ["S1", "S2"] and list(out.columns) == ["A", "B"]


def test_clr_zero_without_pseudocount_fails():
    with pytest.raises(DataError):
        clr(np.array([[0, 1], [2, 3]]), pseudocount=0)
    with pytest.raises(ConfigError):
        clr(np.array([[1, 1]]), pseudocount=-1)


def test_prevalence_filter_records_and_adds_up(small_sim):
    counts = small_sim.counts.copy()
    counts["RARE"] = 0
    counts.iloc[0, counts.columns.get_loc("RARE")] = 5
    kept, removed = filter_prevalence(counts, 0.2)
    assert "RARE" not in kept.columns
    assert list(removed.taxon_id) == ["RARE"]
    assert kept.shape[1] + len(removed) == counts.shape[1]
    assert removed.reason.str.contains("prevalence").all()


def test_depth_filter(small_sim):
    counts = small_sim.counts.copy()
    counts.iloc[3] = 1
    kept, removed = filter_depth(counts, 1000)
    assert list(removed.sample_id) == [counts.index[3]]
    assert len(kept) + len(removed) == len(counts)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_prevalence_filter_checks_parameter(small_sim, bad):
    with pytest.raises(ConfigError, match="C001"):
        filter_prevalence(small_sim.counts, bad)


def test_depth_filter_always_drops_empty_samples(small_sim):
    counts = small_sim.counts.copy()
    counts.iloc[2] = 0
    kept, removed = filter_depth(counts, 0)
    assert list(removed.sample_id) == [counts.index[2]]
    assert list(removed.reason) == ["no reads"]
    assert counts.index[2] not in kept.index
