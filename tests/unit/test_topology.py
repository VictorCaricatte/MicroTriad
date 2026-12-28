from __future__ import annotations

import numpy as np
import pytest

from microtriad.design.topology import (
    TOPOLOGIES,
    precision_matrix,
    simulate_topology,
    topology_graph,
    topology_network,
)
from microtriad.errors import ConfigError


def _partial(theta: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(theta))
    out = -theta / np.outer(d, d)
    np.fill_diagonal(out, 0.0)
    return out


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_partial_correlations_equal_the_strength_on_the_support(topology):
    net = topology_network(40, topology, strength=0.15, seed=1)
    assert np.linalg.eigvalsh(net.precision).min() > 0
    pc = _partial(net.precision)
    np.testing.assert_allclose(np.abs(pc[net.adjacency]), net.strength)
    assert np.all(pc[~net.adjacency] == 0)
    np.testing.assert_allclose(np.diag(net.correlation), 1.0)
    np.testing.assert_allclose(_partial(np.linalg.inv(net.correlation)), pc, atol=1e-10)
    assert (net.adjacency == net.adjacency.T).all() and not net.adjacency.diagonal().any()


def test_edge_counts_and_structure():
    adj, blocks = topology_graph(60, "random", n_edges=75, seed=0)
    assert adj.sum() // 2 == 75 and (blocks == 0).all()
    adj, blocks = topology_graph(60, "modular", n_edges=100, n_blocks=6, within_fraction=0.9)
    same = blocks[:, None] == blocks[None, :]
    assert adj.sum() // 2 == 100
    assert (adj & same).sum() // 2 == 90
    assert np.bincount(blocks).tolist() == [10] * 6
    adj, _ = topology_graph(200, "scale_free", attachment=2, seed=3)
    m = 2
    assert adj.sum() // 2 == m * (m + 1) // 2 + (200 - m - 1) * m
    deg = adj.sum(axis=1)
    er, _ = topology_graph(200, "random", n_edges=int(adj.sum() // 2), seed=3)
    assert deg.max() > 2 * er.sum(axis=1).max()
    assert deg.min() >= m


def test_infeasible_strength_is_lowered_and_reported():
    adj, _ = topology_graph(50, "scale_free", attachment=3, seed=2)
    theta, rho = precision_matrix(adj, strength=0.6)
    assert rho < 0.6
    assert np.linalg.eigvalsh(theta).min() == pytest.approx(0.1, abs=1e-8)


def test_modular_positive_signs_inside_blocks():
    net = topology_network(40, "modular", positive_fraction=1.0, n_edges=60, seed=4)
    pc = _partial(net.precision)
    same = net.blocks[:, None] == net.blocks[None, :]
    assert (pc[net.adjacency & same] > 0).all()


def test_sample_partial_correlations_recover_the_truth():
    net = topology_network(20, "modular", n_blocks=2, n_edges=25, strength=0.25, seed=5)
    rng = np.random.default_rng(0)
    x = rng.multivariate_normal(np.zeros(20), net.correlation, 40_000)
    est = _partial(np.linalg.inv(np.cov(x, rowvar=False)))
    np.testing.assert_allclose(est, _partial(net.precision), atol=0.03)


def test_simulated_counts_and_reproducibility():
    one = simulate_topology(50, 30, "modular", n_blocks=3, responders=5, seed=9)
    two = simulate_topology(50, 30, "modular", n_blocks=3, responders=5, seed=9)
    assert one.counts.shape == (50, 30)
    assert (one.counts.to_numpy() >= 0).all()
    assert one.counts.equals(two.counts)
    assert len(one.true_edges) == one.network.adjacency.sum() // 2
    assert all(a < b for a, b in one.true_edges)
    assert one.blocks.nunique() == 3 and list(one.blocks.index) == list(one.counts.columns)
    assert len(one.responders) == 5
    assert list(one.environment.columns) == ["ph", "temperature"]
    other = simulate_topology(50, 30, "modular", n_blocks=3, responders=5, seed=10)
    assert not one.counts.equals(other.counts)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"topology": "lattice"},
        {"p": 3},
        {"n_edges": 0},
        {"topology": "modular", "n_blocks": 1},
        {"topology": "modular", "within_fraction": 1.5},
        {"topology": "scale_free", "attachment": 0},
    ],
)
def test_bad_graph_parameters(kwargs):
    args = {"p": 20, **kwargs}
    with pytest.raises(ConfigError) as err:
        topology_graph(**args)
    assert err.value.code == "C001"


def test_bad_precision_and_simulation_parameters():
    adj, _ = topology_graph(10, "random", n_edges=5)
    with pytest.raises(ConfigError):
        precision_matrix(adj, strength=0.0)
    with pytest.raises(ConfigError):
        precision_matrix(adj, positive_fraction=2.0)
    with pytest.raises(ConfigError):
        simulate_topology(2, 10)
    with pytest.raises(ConfigError):
        simulate_topology(20, 10, responders=11)
