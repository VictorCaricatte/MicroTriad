from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError, DataError
from microtriad.function import (
    ASSOCIATED,
    BOTH,
    CARRIER,
    UNCLASSIFIED,
    StratifiedTable,
    bh,
    function_layer,
    humann_taxon_label,
    map_taxa,
    naive_association,
    read_humann,
    read_stratified,
    redundancy,
    simulate_function,
    stratified_from_long,
)
from microtriad.preprocess import clr

HUMANN = """# Gene Family\tS001_Abundance-RPKs\tS002_Abundance-RPKs
UNMAPPED\t50.0\t40.0
K00370: nitrate reductase\t182.4\t96.1
K00370: nitrate reductase|g__Pseudomonas.s__Pseudomonas_putida\t120.0\t11.3
K00370: nitrate reductase|unclassified\t62.4\t84.8
K00001\t10.0\t0.0
K00001|g__Bacillus.s__Bacillus_subtilis\t10.0\t0.0
"""


def write(tmp_path: Path, text: str, name: str = "f.tsv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_read_humann_parses_strata_units_and_names(tmp_path: Path) -> None:
    t = read_humann(write(tmp_path, HUMANN))
    assert t.samples == ["S001", "S002"]
    assert t.functions == ["K00001", "K00370"]
    assert t.units == "rpk"
    assert t.function_names == {"K00370": "nitrate reductase"}
    assert t.totals.loc["S001", "K00370"] == pytest.approx(182.4)
    assert "UNMAPPED" not in t.functions
    s = t.strata.set_index(["function", "taxon", "sample"])["value"]
    assert s.loc[("K00370", UNCLASSIFIED, "S002")] == pytest.approx(84.8)
    assert s.loc[("K00370", "g__Pseudomonas.s__Pseudomonas_putida", "S002")] == pytest.approx(11.3)
    assert ("K00001", "g__Bacillus.s__Bacillus_subtilis", "S002") not in s.index


def test_read_humann_keeps_special_rows_when_asked(tmp_path: Path) -> None:
    t = read_humann(write(tmp_path, HUMANN), keep_special=True, strip_sample_suffix=False)
    assert "UNMAPPED" in t.functions
    assert t.samples == ["S001_Abundance-RPKs", "S002_Abundance-RPKs"]


@pytest.mark.parametrize(("scale", "unit"), [(1.0, "relab"), (1e6, "cpm"), (37.0, "rpk")])
def test_units_from_column_sums(tmp_path: Path, scale: float, unit: str) -> None:
    a, b = 0.25 * scale, 0.75 * scale
    text = f"# Pathway\tA\tB\nP1\t{a}\t{b}\nP1|g__X.s__Y\t{a}\t{b}\nP2\t{b}\t{a}\n"
    assert read_humann(write(tmp_path, text)).units == unit


def test_units_from_header_tag(tmp_path: Path) -> None:
    text = "# Gene Family\tA_Abundance-CPM\nK1\t3.0\n"
    t = read_humann(write(tmp_path, text))
    assert t.units == "cpm"
    assert t.samples == ["A"]


def test_reader_errors(tmp_path: Path) -> None:
    with pytest.raises(DataError) as e:
        read_humann(write(tmp_path, "# Gene Family\n"))
    assert e.value.code == "E007"
    with pytest.raises(DataError) as e:
        read_humann(write(tmp_path, "# Gene Family\tA\tB\nK1\t1.0\tabc\n"))
    assert e.value.code == "E002"
    with pytest.raises(DataError) as e:
        read_humann(write(tmp_path, "# Gene Family\tA\tB\nK1\t1.0\t-2\n"))
    assert e.value.code == "E002"
    with pytest.raises(DataError) as e:
        read_humann(write(tmp_path, "# Gene Family\tA\tA\nK1\t1.0\t2\n"))
    assert e.value.code == "E001"
    with pytest.raises(DataError) as e:
        read_humann(write(tmp_path, "# Gene Family\tA\nK1\t1.0\nK1\t2\n"))
    assert e.value.code == "E001"
    with pytest.raises(DataError) as e:
        read_humann(write(tmp_path, "# Pathway\tA\nP1: x\t1.0\nP1: y\t2\n"))
    assert e.value.code == "E001"
    with pytest.raises(FileNotFoundError):
        read_humann(tmp_path / "missing.tsv")


def test_generic_long_table(tmp_path: Path) -> None:
    text = (
        "function\ttaxon\tsample\tvalue\n"
        "F1\ttaxA\tS1\t3\nF1\ttaxB\tS1\t1\nF1\t\tS1\t5\n"
        "F1\ttaxA\tS2\t2\nF1\tunclassified\tS2\t2\n"
    )
    t = read_stratified(write(tmp_path, text))
    assert t.totals.loc["S1", "F1"] == 5.0
    assert t.totals.loc["S2", "F1"] == 4.0
    assert set(t.taxa) == {"taxA", "taxB", UNCLASSIFIED}
    dup = text + "F1\ttaxA\tS1\t9\n"
    with pytest.raises(DataError) as e:
        read_stratified(write(tmp_path, dup, "d.tsv"))
    assert e.value.code == "E001"
    with pytest.raises(DataError) as e:
        stratified_from_long(pd.DataFrame({"function": ["F"], "sample": ["S"], "value": [1]}))
    assert e.value.code == "E007"
    bad = pd.DataFrame({"function": ["F"], "taxon": ["t"], "sample": ["S"], "value": ["x"]})
    with pytest.raises(DataError) as e:
        stratified_from_long(bad)
    assert e.value.code == "E002"


def test_read_stratified_detects_humann(tmp_path: Path) -> None:
    t = read_stratified(write(tmp_path, HUMANN))
    assert t.functions == ["K00001", "K00370"]


def test_taxon_mapping_and_labels(tmp_path: Path) -> None:
    assert humann_taxon_label("g__Pseudomonas.s__Pseudomonas_putida") == "Pseudomonas putida"
    assert humann_taxon_label("g__Pseudomonas.s__Pseudomonas_putida", "genus") == "Pseudomonas"
    assert humann_taxon_label("g__Bacillus") == "Bacillus"
    assert humann_taxon_label("unclassified") == "unclassified"
    t = read_humann(write(tmp_path, HUMANN), taxon_map=lambda n: humann_taxon_label(n, "genus"))
    assert set(t.taxa) == {"Pseudomonas", "Bacillus", UNCLASSIFIED}
    long = pd.DataFrame(
        {
            "function": ["F", "F", "F"],
            "taxon": ["g__A.s__A_x", "g__A.s__A_y", "g__B.s__B_z"],
            "sample": ["S", "S", "S"],
            "value": [1.0, 2.0, 4.0],
        }
    )
    mapped = map_taxa(stratified_from_long(long), {"g__A.s__A_x": "A", "g__A.s__A_y": "A"})
    s = mapped.strata.set_index("taxon")["value"]
    assert s["A"] == 3.0
    assert s["g__B.s__B_z"] == 4.0


def test_bh_matches_reference() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = bh(p)
    expected = np.array([0.02, 0.04, 0.04, 0.02])
    assert np.allclose(q[:4], expected)
    assert np.isnan(q[4])


def _toy_table() -> StratifiedTable:
    rows = []
    for s in ("S1", "S2"):
        rows += [
            ("even", "a", s, 2.0),
            ("even", "b", s, 2.0),
            ("solo", "a", s, 5.0),
            ("mixed", "a", s, 3.0),
            ("mixed", "b", s, 1.0),
            ("mixed", UNCLASSIFIED, s, 4.0),
        ]
    return stratified_from_long(
        pd.DataFrame(rows, columns=["function", "taxon", "sample", "value"])
    )


def test_redundancy_hand_computed() -> None:
    r = redundancy(_toy_table()).set_index("function")
    assert r.loc["even", "effective_q1"] == pytest.approx(2.0)
    assert r.loc["even", "effective_q2"] == pytest.approx(2.0)
    assert not r.loc["even", "single_taxon"]
    assert r.loc["solo", "n_contributors"] == 1
    assert r.loc["solo", "single_taxon"]
    assert r.loc["solo", "top_taxon"] == "a"
    p = np.array([0.75, 0.25])
    assert r.loc["mixed", "effective_q1"] == pytest.approx(np.exp(-(p * np.log(p)).sum()))
    assert r.loc["mixed", "effective_q2"] == pytest.approx(1.0 / (p**2).sum())
    assert r.loc["mixed", "top_share"] == pytest.approx(0.75)
    assert r.loc["mixed", "unclassified_share"] == pytest.approx(0.5)
    assert r.loc["even", "unclassified_share"] == pytest.approx(0.0)


def _small_case(seed: int = 3, n: int = 30) -> tuple[pd.DataFrame, StratifiedTable, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    samples = [f"S{i:02d}" for i in range(n)]
    counts = pd.DataFrame(
        rng.poisson(50, (n, 4)) + 1, index=samples, columns=["t1", "t2", "t3", "t4"]
    )
    env = pd.DataFrame({"ph": rng.normal(size=n)}, index=samples)
    rows = []
    for i, s in enumerate(samples):
        rows += [
            ("F1", "t1", s, float(counts.iloc[i, 0]) * 2.0),
            ("F1", "t2", s, float(counts.iloc[i, 1])),
            ("F1", UNCLASSIFIED, s, 5.0 + rng.uniform()),
            ("F2", "t2", s, float(counts.iloc[i, 1]) * 3.0),
            ("F2", "t3", s, float(counts.iloc[i, 2])),
            ("F3", "t3", s, float(counts.iloc[i, 2]) + rng.uniform()),
            ("F3", "t4", s, float(counts.iloc[i, 3])),
        ]
    long = pd.DataFrame(rows, columns=["function", "taxon", "sample", "value"])
    return counts, stratified_from_long(long), env


def test_association_matches_manual_partial_correlation() -> None:
    counts, table, env = _small_case()
    res = function_layer(counts, table, env, keep_all=True, function_pseudocount=0.5)
    row = res.taxon_function.set_index(["taxon", "function"]).loc[("t1", "F2")]
    totals = table.totals.loc[counts.index]
    contrib = table.strata[(table.strata.taxon == "t1")].pivot(
        index="sample", columns="function", values="value"
    )
    rest = totals - contrib.reindex(columns=totals.columns).reindex(totals.index).fillna(0.0)
    y = np.log(rest.to_numpy() + 0.5)
    y = y - y.mean(axis=1, keepdims=True)
    x = clr(counts)["t1"].to_numpy()
    design = np.column_stack([np.ones(len(x)), env["ph"].to_numpy()])
    hat = design @ np.linalg.pinv(design)
    rx = x - hat @ x
    ry = y[:, 1] - hat @ y[:, 1]
    expected = float(rx @ ry / np.linalg.norm(rx) / np.linalg.norm(ry))
    assert row["rho"] == pytest.approx(expected, abs=1e-10)
    assert row["n_samples"] == 30
    assert bool(row["carrier"]) is False


def test_function_carried_only_by_taxon_has_no_rest() -> None:
    counts, table, env = _small_case()
    long = table.strata.copy()
    extra = pd.DataFrame(
        {
            "function": "F4",
            "taxon": "t4",
            "sample": counts.index,
            "value": counts["t4"].to_numpy(float),
        }
    )
    table = stratified_from_long(pd.concat([long, extra]))
    res = function_layer(counts, table, env, keep_all=True)
    row = res.taxon_function.set_index(["taxon", "function"]).loc[("t4", "F4")]
    assert np.isnan(row["rho"])
    assert row["outcome"] == CARRIER
    assert row["contribution_share"] == pytest.approx(1.0)
    red = res.redundancy.set_index("function")
    assert red.loc["F4", "single_taxon"]


def test_circularity_removed_in_simulation() -> None:
    sim = simulate_function(n=80, seed=5)
    res = function_layer(sim.counts, sim.table, sim.environment, keep_all=True)
    naive = naive_association(sim.counts, sim.table, sim.environment)
    tf = res.taxon_function.merge(sim.truth, on=["taxon", "function"], suffixes=("", "_true"))
    nv = naive.merge(sim.truth, on=["taxon", "function"])
    focal_carrier = tf["focal"] & tf["carrier_true"] & ~tf["associated"]
    nv_focal = nv["focal"] & nv["carrier"] & ~nv["associated"]
    assert (nv.loc[nv_focal, "q_value"] < 0.05).mean() > 0.6
    called = tf["outcome"].isin([ASSOCIATED, BOTH])
    assert called[focal_carrier].mean() < 0.1
    assert called[tf["associated"]].mean() > 0.8
    assert (tf["carrier"] == tf["carrier_true"]).all()
    assert set(tf.loc[tf["kind"].eq("both") & tf["focal"] & called, "outcome"]) <= {BOTH}


def test_unclassified_caveat_and_w309() -> None:
    sim = simulate_function(n=80, seed=7, hidden_taxa=4)
    res = function_layer(sim.counts, sim.table, sim.environment, keep_all=True)
    assert any(n.code == "W309" for n in res.notices)
    tf = res.taxon_function.merge(sim.truth, on=["taxon", "function"], suffixes=("", "_true"))
    leak = tf["focal"] & tf["hidden"] & tf["carrier_true"] & ~tf["associated"]
    assert leak.sum() >= 3
    assert (tf.loc[leak, "unclassified_share"] > 0.2).all()
    assert (tf.loc[leak, "q_value"] < 0.05).mean() > (
        tf.loc[leak, "q_value_without_unclassified"] < 0.05
    ).mean()
    assert not tf.loc[leak, "outcome"].isin([ASSOCIATED, BOTH]).any()


def test_sample_mismatch_w310_and_errors() -> None:
    counts, table, env = _small_case()
    extra = counts.copy()
    extra.loc["X99"] = 5
    res = function_layer(extra, table, env.reindex(extra.index).fillna(0.0))
    assert any(n.code == "W310" and "X99" in n.message for n in res.notices)
    with pytest.raises(DataError) as e:
        function_layer(counts.iloc[:4], table, env)
    assert e.value.code == "E004"
    with pytest.raises(DataError) as e:
        function_layer(counts, table, env.iloc[:10])
    assert e.value.code == "E002"
    renamed = counts.rename(columns=lambda c: c + "_x")
    with pytest.raises(DataError) as e:
        function_layer(renamed, table, env)
    assert e.value.code == "E007"
    with pytest.raises(ConfigError) as c:
        function_layer(counts, table, env, alpha=2.0)
    assert c.value.code == "C001"
    with pytest.raises(ConfigError):
        function_layer(counts, table, env, function_pseudocount=0.0)


def test_categorical_environment_and_no_environment() -> None:
    counts, table, env = _small_case()
    env["site"] = ["a", "b", "c"] * 10
    res = function_layer(counts, table, env, keep_all=True)
    assert res.params["n_environment_terms"] == 3
    res0 = function_layer(counts, table, None, keep_all=True)
    assert res0.params["n_environment_terms"] == 0
    assert len(res0.taxon_function) == 12


def test_permutation_agrees_with_t_test_and_is_reproducible() -> None:
    counts, table, env = _small_case()
    kw = {"keep_all": True, "n_permutations": 999}
    t = function_layer(counts, table, env, test="t", **kw).taxon_function
    p1 = function_layer(counts, table, env, test="permutation", seed=1, **kw).taxon_function
    p2 = function_layer(counts, table, env, test="permutation", seed=1, **kw).taxon_function
    pd.testing.assert_frame_equal(p1, p2)
    key = ["taxon", "function"]
    m = t.merge(p1, on=key, suffixes=("_t", "_p")).dropna(subset=["p_value_t"])
    assert np.allclose(m["rho_t"], m["rho_p"])
    assert np.abs(m["p_value_t"] - m["p_value_p"]).max() < 0.05


def test_blocks_permutation_within_blocks() -> None:
    rng = np.random.default_rng(0)
    n, reps = 60, 25
    blocks = np.repeat(np.arange(6), 10)
    p_t, p_b = [], []
    for r in range(reps):
        shift = rng.normal(0, 2.0, 6)[blocks]
        samples = [f"S{i:02d}" for i in range(n)]
        a = np.exp(shift + rng.normal(size=n))
        counts = pd.DataFrame(
            {
                "t1": rng.poisson(30 * a) + 1,
                "t2": rng.poisson(30, n) + 1,
                "t3": rng.poisson(30, n) + 1,
            },
            index=samples,
        )
        f1 = 20 * np.exp(shift + rng.normal(size=n))
        long = pd.DataFrame(
            {
                "function": ["F1"] * n + ["F2"] * n + ["F3"] * n,
                "taxon": ["t2"] * n + ["t3"] * n + ["t2"] * n,
                "sample": samples * 3,
                "value": np.concatenate([f1, rng.uniform(5, 10, n), rng.uniform(5, 10, n)]),
            }
        )
        table = stratified_from_long(long)
        kw = {"keep_all": True, "n_permutations": 199, "seed": r}
        rt = function_layer(counts, table, None, test="t", **kw).taxon_function
        rb = function_layer(counts, table, None, blocks=blocks, **kw).taxon_function
        p_t.append(rt.set_index(["taxon", "function"]).loc[("t1", "F1"), "p_value"])
        p_b.append(rb.set_index(["taxon", "function"]).loc[("t1", "F1"), "p_value"])
    assert np.mean(np.asarray(p_t) < 0.05) > 0.5
    assert np.mean(np.asarray(p_b) < 0.05) < 0.2


def test_reproducible_and_parallel_equal() -> None:
    sim = simulate_function(n=50, n_taxa=12, n_functions=20, n_carrier=4, n_associated=4, seed=2)
    a = function_layer(sim.counts, sim.table, sim.environment, keep_all=True, test="permutation")
    b = function_layer(
        sim.counts, sim.table, sim.environment, keep_all=True, n_jobs=2, test="permutation"
    )
    pd.testing.assert_frame_equal(a.taxon_function, b.taxon_function)
    pd.testing.assert_frame_equal(a.redundancy, b.redundancy)
    again = simulate_function(n=50, n_taxa=12, n_functions=20, n_carrier=4, n_associated=4, seed=2)
    pd.testing.assert_frame_equal(sim.counts, again.counts)
    filtered = function_layer(
        sim.counts, sim.table, sim.environment, test="permutation"
    ).taxon_function
    full = a.taxon_function
    kept = (
        (full["outcome"] != "none")
        | (full["q_value"].fillna(1) < 0.05)
        | (full["q_value_without_unclassified"].fillna(1) < 0.05)
    )
    pd.testing.assert_frame_equal(filtered, full[kept].reset_index(drop=True))


def test_zero_heavy_functions_are_filtered() -> None:
    counts, table, env = _small_case()
    rare = pd.DataFrame(
        {"function": ["RARE"], "taxon": ["t1"], "sample": [counts.index[0]], "value": [9.0]}
    )
    table = stratified_from_long(pd.concat([table.strata, rare]))
    res = function_layer(counts, table, env, keep_all=True, min_prevalence=0.2)
    assert "RARE" not in set(res.taxon_function["function"])


@pytest.mark.slow
def test_type_one_error_near_nominal() -> None:
    rates = []
    for seed in range(8):
        sim = simulate_function(
            n=60, n_carrier=10, n_associated=0, n_both=0, leak=0.0, seed=100 + seed
        )
        res = function_layer(sim.counts, sim.table, sim.environment, keep_all=True)
        p = res.taxon_function["p_value"].dropna()
        rates.append(float((p < 0.05).mean()))
    assert 0.03 < float(np.mean(rates)) < 0.07


def test_no_environment_is_plain_correlation() -> None:
    counts, table, _ = _small_case()
    res = function_layer(counts, table, None, keep_all=True, function_pseudocount=0.5)
    row = res.taxon_function.set_index(["taxon", "function"]).loc[("t4", "F2")]
    own = table.strata[table.strata.taxon == "t4"].pivot(
        index="sample", columns="function", values="value"
    )
    totals = table.totals.loc[counts.index]
    rest = totals - own.reindex(index=totals.index, columns=totals.columns).fillna(0.0)
    y = np.log(rest.to_numpy() + 0.5)
    y = y - y.mean(axis=1, keepdims=True)
    x = clr(counts)["t4"].to_numpy()
    assert row["rho"] == pytest.approx(np.corrcoef(x, y[:, 1])[0, 1], abs=1e-10)
