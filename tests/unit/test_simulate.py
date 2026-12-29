from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError
from microtriad.simulate import simulate


def test_shapes_and_truth(small_sim):
    assert small_sim.counts.shape == (30, 10)
    assert list(small_sim.environment.columns) == ["ph", "temperature"]
    assert len(small_sim.true_edges) == 5
    assert len(small_sim.responders) == 4
    assert all(a < b for a, b in small_sim.true_edges | small_sim.env_pairs)
    assert not small_sim.true_edges & small_sim.env_pairs


def test_reproducible_from_seed():
    a, b = (
        simulate(n=25, p=8, edges=4, responders=3, seed=7),
        simulate(n=25, p=8, edges=4, responders=3, seed=7),
    )
    pd.testing.assert_frame_equal(a.counts, b.counts)
    assert a.true_edges == b.true_edges


def test_default_scenario_is_unchanged():
    import hashlib

    sim = simulate(seed=1)
    digest = hashlib.sha256(
        sim.counts.to_numpy().tobytes() + sim.environment.to_numpy().tobytes()
    ).hexdigest()
    # numpy does not promise the same random stream across versions: the
    # multinomial draws of numpy 2.2 (the last series for Python 3.10) differ
    # from those of numpy 2.5 and 2.6. Any change to the simulator changes both.
    known = {"e2e4813922b65107": "numpy 2.5 and 2.6", "0a0781b70a919203": "numpy 2.2"}
    assert digest[:16] in known, digest
    assert sim.hidden_pairs == frozenset() and sim.hidden_responders == ()
    pd.testing.assert_frame_equal(sim.environment, sim.true_environment)


@pytest.mark.parametrize("response", ["unimodal", "threshold"])
def test_nonlinear_response_keeps_truth_and_changes_counts(response):
    linear = simulate(n=60, p=12, edges=6, responders=4, effect=2, seed=3)
    other = simulate(n=60, p=12, edges=6, responders=4, effect=2, seed=3, response=response)
    assert other.true_edges == linear.true_edges and other.responders == linear.responders
    assert not other.counts.equals(linear.counts)
    if response == "unimodal":
        ph = other.environment["ph"]
        clr_like = np.log(other.counts[list(other.responders)] + 0.5)
        assert clr_like.corrwith(ph).abs().min() < 0.5


def test_measurement_error_only_touches_observed_ph():
    clean = simulate(n=400, p=8, edges=4, responders=3, effect=1, seed=5)
    noisy = simulate(n=400, p=8, edges=4, responders=3, effect=1, seed=5, measurement_error=1.0)
    pd.testing.assert_frame_equal(noisy.counts, clean.counts)
    pd.testing.assert_frame_equal(noisy.true_environment, clean.environment)
    r = noisy.environment["ph"].corr(noisy.true_environment["ph"])
    assert 0.6 < r < 0.8


def test_hidden_driver_has_its_own_responders():
    sim = simulate(n=50, p=20, edges=8, responders=5, effect=1, seed=2, hidden_effect=2)
    assert len(sim.hidden_responders) == 5
    assert sim.hidden_pairs and not sim.hidden_pairs & sim.true_edges
    assert list(sim.environment.columns) == ["ph", "temperature"]


def test_unknown_response_is_a_configuration_error():
    with pytest.raises(ConfigError, match="C001"):
        simulate(response="quadratic")  # type: ignore[arg-type]
