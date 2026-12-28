from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from microtriad.diversity import hill_number, hill_profile
from microtriad.errors import ConfigError


@pytest.mark.parametrize("k", [1, 4, 17])
@pytest.mark.parametrize("q", [0, 0.5, 1, 2, 3])
def test_even_community_returns_k(k, q):
    assert hill_number(np.full(k, 10), q) == pytest.approx(k)


def test_known_values():
    c = np.array([50, 30, 20, 0])
    p = np.array([0.5, 0.3, 0.2])
    assert hill_number(c, 0) == 3
    assert hill_number(c, 1) == pytest.approx(math.exp(-(p * np.log(p)).sum()))
    assert hill_number(c, 2) == pytest.approx(1 / (p**2).sum())


def test_decreases_with_q():
    c = np.array([100, 20, 5, 1])
    values = [hill_number(c, q) for q in (0, 1, 2, 3)]
    assert values == sorted(values, reverse=True)


def test_empty_sample_and_negative_q():
    assert math.isnan(hill_number(np.zeros(3), 1))
    with pytest.raises(ConfigError):
        hill_number(np.ones(3), -1)


def test_profile_per_sample():
    df = pd.DataFrame([[10, 10], [5, 0]], index=["S1", "S2"])
    out = hill_profile(df)
    assert list(out.columns) == ["q0", "q1", "q2"]
    assert out.loc["S1"].tolist() == pytest.approx([2, 2, 2])
    assert out.loc["S2"].tolist() == pytest.approx([1, 1, 1])
