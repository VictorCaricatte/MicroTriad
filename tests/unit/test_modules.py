from __future__ import annotations

import igraph as ig
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from microtriad.errors import ConfigError, DataError
from microtriad.network.modules import (
    CENTRALITY_COLUMNS,
    MODULARITY_COLUMNS,
    MODULE_COLUMNS,
    SUMMARY_COLUMNS,
    build_graph,
    consensus_partition,
    edge_subset,
    edge_weights,
    find_modules,
    node_roles,
)


def _frame(pairs, edge_class="conditional", freq=1.0):
    return pd.DataFrame(
        {
            "taxon_a": [a for a, _ in pairs],
            "taxon_b": [b for _, b in pairs],
            "sign": 1,
            "weight": 0.3,
            "freq_marginal": freq,
            "freq_conditional": freq,
            "freq_latent": freq,
            "edge_class": edge_class,
        }
    )


def _graph_edges(graph: ig.Graph, prefix: str = "n") -> pd.DataFrame:
    names = [f"{prefix}{i:03d}" for i in range(graph.vcount())]
    return _frame([(names[a], names[b]) for a, b in graph.get_edgelist()])


def _planted(blocks: int = 4, size: int = 15, p_in: float = 0.5, p_out: float = 0.02, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(blocks), size)
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if rng.random() < (p_in if labels[i] == labels[j] else p_out):
                pairs.append((f"t{i:03d}", f"t{j:03d}"))
    return _frame(pairs), pd.Series(labels, index=[f"t{i:03d}" for i in range(len(labels))])


def test_zachary_reaches_the_known_maximum_modularity():
    edges = _graph_edges(ig.Graph.Famous("Zachary"))
    res = find_modules(edges, weight="none", n_random=50)
    assert res.modularity["modularity"].iloc[0] == pytest.approx(0.4198, abs=1e-4)
    assert sorted(res.modules["module"].value_counts().tolist()) == [5, 6, 11, 12]
    assert res.modularity["p_value"].iloc[0] < 0.05
    assert res.notices == []
    assert list(res.modules.columns) == MODULE_COLUMNS
    assert list(res.centrality.columns) == CENTRALITY_COLUMNS
    assert list(res.summary.columns) == SUMMARY_COLUMNS
    assert list(res.modularity.columns) == MODULARITY_COLUMNS
    assert res.params["igraph_version"] == ig.__version__


def test_planted_partition_is_recovered():
    edges, truth = _planted()
    res = find_modules(edges, n_random=30)
    found = res.modules.set_index("taxon")["module"].reindex(truth.index)
    assert adjusted_rand_score(truth, found) > 0.95
    assert res.modules["consensus_stability"].min() > 0.9
    assert res.modularity["z_score"].iloc[0] > 5
    assert res.summary["n_taxa"].sum() == len(truth)


def test_roles_participation_and_betweenness_by_hand():
    a = [f"a{i}" for i in range(5)]
    b = [f"b{i}" for i in range(5)]
    pairs = [(x, y) for g in (a, b) for i, x in enumerate(g) for y in g[i + 1 :]]
    pairs.append(("a0", "b0"))
    graph = build_graph(_frame(pairs))
    membership = [0 if n.startswith("a") else 1 for n in graph.vs["name"]]
    roles = node_roles(graph, membership).set_index("taxon")
    assert roles.loc["a0", "participation"] == pytest.approx(1 - (4 / 5) ** 2 - (1 / 5) ** 2)
    assert roles.loc["a1", "participation"] == pytest.approx(0.0)
    assert roles.loc["a0", "betweenness"] == pytest.approx(20 / 36)
    assert roles.loc["a0", "degree"] == 5
    np.testing.assert_allclose(roles["within_module_z"], 0.0)
    assert set(roles["role"]) == {"peripheral"}


def test_star_centres_are_module_hubs_and_only_candidates():
    pairs = [("hubA", f"x{i:02d}") for i in range(20)] + [("hubB", f"y{i:02d}") for i in range(20)]
    pairs += [("x00", "y00")]
    res = find_modules(_frame(pairs), n_random=20)
    cent = res.centrality.set_index("taxon")
    assert cent.loc["hubA", "role"] == "module_hub"
    assert cent.loc["hubB", "role"] == "module_hub"
    assert cent.loc["hubA", "within_module_z"] >= 2.5
    assert cent.loc["hubA", "participation"] <= 0.62
    assert bool(cent.loc["hubA", "keystone_candidate"])
    assert not cent.loc[[f"x{i:02d}" for i in range(1, 20)], "keystone_candidate"].any()
    assert res.modules["module"].nunique() >= 2


def test_few_edges_return_empty_tables_with_w303():
    res = find_modules(_frame([("a", "b"), ("b", "c")]))
    assert res.modules.empty and res.centrality.empty and res.modularity.empty
    assert list(res.modules.columns) == MODULE_COLUMNS
    assert [n.code for n in res.notices] == ["W303"]


def test_random_graph_gets_w303_when_modularity_is_not_above_the_null():
    g = ig.Graph.Lattice([8, 8], circular=True)
    res = find_modules(_graph_edges(g), weight="none", n_random=30)
    if res.modularity["p_value"].iloc[0] >= 0.05:
        assert [n.code for n in res.notices] == ["W303"]
    else:
        assert res.notices == []


def test_edge_sets_and_weights():
    frame = pd.concat(
        [
            _frame([("a", "b")], "conditional", 0.9),
            _frame([("b", "c")], "indeterminate", 0.85),
            _frame([("c", "d")], "environment_mediated", 0.95),
            _frame([("d", "e")], "latent_mediated", 0.8),
        ],
        ignore_index=True,
    )
    frame.loc[1:, ["weight", "sign"]] = np.nan
    frame.loc[2, "freq_conditional"] = 0.1
    assert len(edge_subset(frame, "conditional")) == 1
    assert len(edge_subset(frame, "non_mediated")) == 2
    assert len(edge_subset(frame, "all")) == 4
    assert len(edge_subset(frame, "all", positive_only=True)) == 1
    np.testing.assert_allclose(edge_weights(frame), [0.9, 0.85, 0.95, 0.8])
    np.testing.assert_allclose(edge_weights(frame.iloc[:1], "partial_correlation"), [0.3])
    with pytest.raises(ConfigError) as err:
        edge_weights(frame, "partial_correlation")
    assert err.value.code == "C001"
    with pytest.raises(ConfigError):
        edge_subset(frame, "everything")
    with pytest.raises(ConfigError):
        edge_weights(frame, "abundance")
    with pytest.raises(DataError) as derr:
        edge_subset(frame.drop(columns="edge_class"))
    assert derr.value.code == "E002"


def test_build_graph_merges_duplicates_and_keeps_isolated_taxa():
    frame = _frame([("a", "b"), ("b", "a"), ("a", "a")])
    graph = build_graph(frame, taxa=["z"])
    assert graph.vcount() == 3 and graph.ecount() == 1
    assert graph.vs["name"] == ["a", "b", "z"]


def test_consensus_of_identical_partitions_is_that_partition():
    parts = np.tile([0, 0, 1, 1, 2], (10, 1))
    assert consensus_partition(parts).tolist() == [0, 0, 1, 1, 2]
    with pytest.raises(ConfigError):
        consensus_partition(parts, threshold=1.5)


def test_taxonomy_summary_reports_the_deepest_majority_rank():
    edges, _ = _planted(blocks=2, size=10, p_in=0.8, p_out=0.0)
    taxa = sorted(set(edges.taxon_a) | set(edges.taxon_b))
    lineage = pd.Series(
        {
            t: f"d__Bacteria; p__Firmicutes; c__Bacilli; g__{'Bacillus' if k % 10 < 7 else 'X'}"
            for k, t in enumerate(taxa)
        }
    )
    res = find_modules(edges, n_random=10, lineage=lineage)
    assert set(res.summary["dominant_taxon"]) == {"Bacillus"}
    assert set(res.summary["dominant_rank"]) == {"genus"}
    np.testing.assert_allclose(res.summary["dominant_share"], 0.7)
    assert (res.summary["internal_edges"] > 0).all()
    assert (res.summary["external_edges"] == 0).all()


def test_reproducible_with_a_seed():
    edges, _ = _planted(seed=3, p_in=0.3, p_out=0.05)
    one = find_modules(edges, n_random=10, seed=7)
    two = find_modules(edges, n_random=10, seed=7)
    pd.testing.assert_frame_equal(one.modules, two.modules)
    pd.testing.assert_frame_equal(one.modularity, two.modularity)


def test_bad_parameters():
    edges, _ = _planted()
    with pytest.raises(ConfigError):
        find_modules(edges, alpha=2)
    with pytest.raises(ConfigError):
        find_modules(edges, n_partitions=0)
    with pytest.raises(ConfigError):
        find_modules(edges, n_random=0)


@pytest.mark.slow
def test_modularity_test_type_one_error_on_random_graphs():
    rejections = 0
    trials = 40
    for k in range(trials):
        g = ig.Graph(n=60, edges=_er_edges(60, 120, k))
        res = find_modules(_graph_edges(g), weight="none", n_random=40, n_partitions=10, seed=k)
        rejections += res.modularity["p_value"].iloc[0] < 0.05
    assert rejections / trials <= 0.15


def _er_edges(n: int, m: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    iu = np.column_stack(np.triu_indices(n, 1))
    return [tuple(map(int, e)) for e in iu[rng.choice(len(iu), m, replace=False)]]
