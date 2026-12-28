from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError, DataError
from microtriad.network.differential import (
    DIFFERENTIAL_COLUMNS,
    bh_q_values,
    differential_network,
    group_subsamples,
    permute_groups,
    pooled_q_values,
)

FAST = {"n_subsamples": 6, "n_permutations": 15, "lambdas": np.geomspace(0.6, 0.1, 10)}
PRECISE = {**FAST, "n_subsamples": 10, "n_permutations": 40}


def two_groups(
    n: int, seed: int, sign_flip: bool = False, shift: float = 0.0
) -> tuple[pd.DataFrame, list[str]]:
    p = 6
    common = np.eye(p)
    common[0, 1] = common[1, 0] = -0.45
    first, second = common.copy(), common.copy()
    second[2, 3] = second[3, 2] = -0.45
    if sign_flip:
        second[0, 1] = second[1, 0] = 0.45
    rng = np.random.default_rng(seed)
    x1 = rng.multivariate_normal(np.zeros(p), np.linalg.inv(first), n)
    x2 = rng.multivariate_normal(np.zeros(p), np.linalg.inv(second), n) + shift
    z = pd.DataFrame(np.vstack([x1, x2]), columns=[f"t{k}" for k in range(p)])
    return z, ["healthy"] * n + ["sick"] * n


def row(edges: pd.DataFrame, a: str, b: str) -> pd.Series:
    hit = edges[(edges.taxon_a == a) & (edges.taxon_b == b)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_permutation_without_blocks_keeps_group_sizes() -> None:
    labels = np.array([0] * 7 + [1] * 5)
    out = permute_groups(labels, None, np.random.default_rng(0))
    assert sorted(out) == sorted(labels)
    assert not np.array_equal(out, labels)


def test_permutation_within_mixed_blocks() -> None:
    labels = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    blocks = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    rng = np.random.default_rng(1)
    for _ in range(10):
        out = permute_groups(labels, blocks, rng)
        for b in "abcd":
            assert sorted(out[blocks == b]) == sorted(labels[blocks == b])


def test_permutation_moves_whole_blocks_when_group_is_constant() -> None:
    labels = np.array([0, 0, 0, 1, 1, 0, 0, 1, 1, 1])
    blocks = np.array(["a", "a", "a", "b", "b", "c", "c", "d", "d", "d"])
    rng = np.random.default_rng(2)
    for _ in range(10):
        out = permute_groups(labels, blocks, rng)
        for b in "abcd":
            assert np.unique(out[blocks == b]).size == 1


def test_group_subsamples_stay_inside_group_and_blocks() -> None:
    members = np.arange(10, 30)
    blocks = np.repeat(np.arange(20), 2)
    rng = np.random.default_rng(3)
    for s in group_subsamples(members, None, 8, 5, rng):
        assert len(s) == 8 and set(s) <= set(members)
    for s in group_subsamples(members, blocks, 8, 5, rng):
        assert set(s) <= set(members)
        assert len(s) >= 8
        assert all((blocks[s] == b).sum() == 2 for b in np.unique(blocks[s]))


def test_bh_hand_example() -> None:
    q = bh_q_values(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


def test_pooled_q_values_ignore_edges_that_look_differential() -> None:
    null = np.zeros((4, 3))
    null[:, 0] = [0.9, 0.8, 0.9, 1.0]
    null[:, 1] = [0.1, 0.0, 0.2, 0.0]
    observed = np.array([1.0, 0.0, 0.0])
    p_value = (1 + (null >= observed).sum(axis=0)) / 5
    assert p_value[0] == pytest.approx(0.4)
    q = pooled_q_values(observed, null, p_value)
    assert q[0] == 0.0 and q[1] == 1.0 and q[2] == 1.0
    observed2 = np.array([0.15, 0.0, 0.0])
    p2 = (1 + (null >= observed2).sum(axis=0)) / 5
    q2 = pooled_q_values(observed2, null, p2)
    assert q2[0] == pytest.approx(1.0)


def test_detects_gained_edge_and_conserved_edge() -> None:
    z, groups = two_groups(100, 0, shift=1.0)
    res = differential_network(z, None, groups, seed=0, **PRECISE)
    edges = res.edges
    assert list(edges.columns) == DIFFERENTIAL_COLUMNS
    gained = row(edges, "t2", "t3")
    assert gained["change"] == "gained"
    assert gained["freq_group_2"] > 0.8 > gained["freq_group_1"]
    assert gained["difference"] < 0 and gained["q_value"] <= 0.1
    common = row(edges, "t0", "t1")
    assert common["change"] == "conserved"
    assert common["partial_corr_group_1"] > 0 and common["partial_corr_group_2"] > 0
    assert set(edges["group_1"]) == {"healthy"} and set(edges["group_2"]) == {"sick"}
    assert (edges["change"] == "gained").sum() + (edges["change"] == "lost").sum() <= 2


def test_reversed_levels_give_lost_edge() -> None:
    z, groups = two_groups(100, 0)
    res = differential_network(z, None, groups, levels=["sick", "healthy"], seed=0, **PRECISE)
    assert row(res.edges, "t2", "t3")["change"] == "lost"


def test_sign_change_is_labelled() -> None:
    z, groups = two_groups(100, 1, sign_flip=True)
    res = differential_network(z, None, groups, seed=0, **FAST)
    edge = row(res.edges, "t0", "t1")
    assert edge["change"] == "sign_change"
    assert edge["partial_corr_group_1"] * edge["partial_corr_group_2"] < 0


def test_reproducible_with_seed_and_jobs() -> None:
    z, groups = two_groups(50, 2)
    a = differential_network(z, None, groups, seed=5, **FAST)
    b = differential_network(z, None, groups, seed=5, **FAST)
    pd.testing.assert_frame_equal(a.edges, b.edges)


def test_environment_and_all_pairs() -> None:
    z, groups = two_groups(100, 3)
    env = np.random.default_rng(4).normal(size=(200, 1))
    z = z + env @ np.ones((1, 6))
    res = differential_network(z, env, groups, all_pairs=True, seed=0, **FAST)
    assert len(res.edges) == 15
    assert res.edges["p_value"].between(1 / 16, 1).all()


def test_blocks_constant_within_groups_permute_whole_blocks_and_warn() -> None:
    z, groups = two_groups(60, 5)
    blocks = np.repeat(np.arange(24), 5)
    res = differential_network(z, None, groups, blocks=blocks, seed=0, **FAST)
    assert res.params["permutation"] == "whole_blocks"
    assert not any(n.code == "W209" for n in res.notices)
    few = np.repeat(np.arange(8), 15)
    res = differential_network(z, None, groups, blocks=few, seed=0, **FAST)
    assert any(n.code == "W209" and "blocks" in n.message for n in res.notices)


def test_small_group_notice() -> None:
    z, groups = two_groups(15, 6)
    res = differential_network(z, None, groups, seed=0, **FAST)
    assert sum(n.code == "W209" for n in res.notices) == 2


def test_errors() -> None:
    z, groups = two_groups(30, 7)
    with pytest.raises(ConfigError, match="C003"):
        differential_network(z, None, [*groups[:-1], "third"], **FAST)
    with pytest.raises(DataError, match="E002"):
        differential_network(z, None, groups[:-1], **FAST)
    with pytest.raises(DataError, match="E002"):
        differential_network(z, None, [*groups[:-1], None], **FAST)
    with pytest.raises(DataError, match="E004"):
        differential_network(z, None, ["a"] * 55 + ["b"] * 5, **FAST)
    with pytest.raises(ConfigError, match="C001"):
        differential_network(z, None, groups, fdr_method="storey", **FAST)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="C001"):
        differential_network(z, None, groups, threshold=0.0, **FAST)
    with pytest.raises(ConfigError, match="C001"):
        differential_network(z, None, groups, n_permutations=0)
    with pytest.raises(ConfigError, match="C001"):
        differential_network(z.to_numpy(), None, groups, **FAST)
    bad = z.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(DataError, match="E002"):
        differential_network(bad, None, groups, **FAST)


@pytest.mark.slow
def test_no_difference_rarely_reports_changes() -> None:
    false = 0
    for rep in range(10):
        z, groups = two_groups(120, 100 + rep)
        z.loc[120:, :] = two_groups(120, 200 + rep)[0].iloc[:120].to_numpy()
        res = differential_network(z, None, groups, seed=rep, **FAST)
        false += int(res.edges["change"].isin(["gained", "lost"]).any())
    assert false <= 3
