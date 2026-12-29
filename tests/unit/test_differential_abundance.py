from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from microtriad.differential import (
    CONSENSUS_COLUMNS,
    RESULT_COLUMNS,
    aldex2,
    ancombc,
    bh,
    build_design,
    consensus_table,
    differential_abundance,
    find_rscript,
    linda,
    run_r_methods,
    simulate_differential,
)
from microtriad.differential.linda import bw_nrd0, mode_meanshift, shorth
from microtriad.differential.r_methods import ancombc2_untestable
from microtriad.errors import ConfigError, DataError

TINY = [
    [411, 276, 123, 60, 47, 22, 27, 22, 7, 7],
    [441, 310, 137, 61, 57, 61, 13, 7, 4, 5],
    [150, 211, 80, 89, 73, 36, 7, 11, 12, 2],
    [221, 197, 99, 53, 72, 29, 18, 13, 5, 2],
    [395, 224, 84, 103, 84, 24, 32, 15, 6, 15],
    [566, 160, 148, 115, 52, 41, 27, 11, 15, 2],
    [1914, 201, 144, 9, 31, 27, 77, 27, 2, 0],
    [2342, 99, 123, 22, 91, 44, 49, 7, 7, 5],
    [1520, 229, 181, 24, 56, 16, 56, 16, 12, 12],
    [1812, 322, 108, 30, 59, 46, 34, 21, 3, 1],
    [1562, 158, 168, 50, 38, 31, 62, 15, 12, 7],
    [2345, 290, 97, 26, 50, 22, 56, 10, 13, 4],
]
LINDA_R = {
    "effect": [2.68162829325, 0.03535454057, 0.47839730566, -1.46292427470, -0.10906614761],
    "se": [0.2789820366, 0.3295288636, 0.2145444506, 0.2813854828, 0.2778468536],
    "p": [2.281356418e-06, 9.166823682e-01, 4.985697637e-02, 4.018745586e-04, 7.028957427e-01],
}
ANCOMBC_R = {
    "lfc": [1.73436489428, -0.10597822967, 0.20206434084, -1.13454601523, -0.20331700151],
    "se": [0.1746595095, 0.2033138063, 0.1319953954, 0.1820010680, 0.1741393468],
    "p": [3.083269668e-23, 6.021895159e-01, 1.258079863e-01, 4.554498704e-10, 2.429869216e-01],
}


@pytest.fixture
def tiny() -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = pd.DataFrame(
        TINY, index=[f"s{i + 1}" for i in range(12)], columns=[f"t{j + 1}" for j in range(10)]
    )
    meta = pd.DataFrame({"g": ["a"] * 6 + ["b"] * 6}, index=counts.index)
    return counts, meta


def test_bh_matches_scipy_and_keeps_missing_values():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.5, 0.001])
    q = bh(p)
    ok = ~np.isnan(p)
    assert np.isnan(q[2])
    assert np.allclose(q[ok], stats.false_discovery_control(p[ok], method="bh"))


def test_mode_helpers_match_r():
    assert bw_nrd0(np.arange(1.0, 6.0)) == pytest.approx(0.9735846229, abs=1e-9)
    assert shorth(np.array([1, 2, 3, 4, 10, 11.0])) == 2.0
    x = np.array([-0.3, -0.1, 0, 0.05, 0.1, 0.12, 0.2, 2.5, 3, -2])
    assert shorth(x) == pytest.approx(0.094)
    assert mode_meanshift(x) == pytest.approx(0.07427110583, abs=1e-9)


def test_linda_reproduces_microbiomestat(tiny):
    counts, meta = tiny
    design = build_design(meta, counts.index, group="g")
    out = linda(counts, design)
    assert np.allclose(out["effect"][:5], LINDA_R["effect"], atol=1e-8)
    assert np.allclose(out["se"][:5], LINDA_R["se"], atol=1e-8)
    assert np.allclose(out["p_value"][:5], LINDA_R["p"], rtol=1e-6)
    assert out["bias"].iloc[0] == pytest.approx(-0.3620817123, abs=1e-8)


def test_ancombc_reproduces_the_r_package(tiny):
    counts, meta = tiny
    design = build_design(meta, counts.index, group="g")
    out = ancombc(counts, design)
    lfc = out["effect"][:5] * np.log(2)
    assert np.allclose(lfc, ANCOMBC_R["lfc"], atol=1e-6)
    assert np.allclose(out["se"][:5] * np.log(2), ANCOMBC_R["se"], atol=1e-8)
    assert np.allclose(out["p_value"][:5], ANCOMBC_R["p"], rtol=1e-4)


def test_bias_correction_removes_the_compositional_shift():
    sim = simulate_differential(n_samples=60, n_taxa=200, prop_da=0.2, prop_up=1.0, seed=3)
    design = build_design(sim.metadata, sim.counts.index, group="group", reference="control")
    null = sim.truth.index[sim.truth == 0]
    z = np.log2(sim.counts + 0.5)
    z = z.sub(z.mean(axis=1), axis=0)
    treated = sim.metadata["group"] == "treated"
    naive = (z[treated].mean() - z[~treated].mean())[null].median()
    assert naive < -0.3
    for method in (linda, ancombc):
        out = method(sim.counts, design).set_index("taxon")
        assert abs(out.loc[null, "effect"].median()) < 0.15


def test_methods_find_the_true_taxa():
    sim = simulate_differential(n_samples=50, n_taxa=150, prop_da=0.1, log2_fc=2.5, seed=5)
    res = differential_abundance(sim.counts, sim.metadata, group="group", mc_samples=32)
    truth = set(sim.truth.index[sim.truth != 0])
    for method, sub in res.results.groupby("method"):
        found = set(sub.loc[sub["significant"], "taxon"])
        assert len(found & truth) >= 0.6 * len(truth), method
        assert len(found - truth) <= max(2, 0.2 * len(found)), method
    called = res.consensus[res.consensus["consensus"]]
    up = called.set_index("taxon")["direction"]
    for taxon, direction in up.items():
        if taxon in truth:
            assert (sim.truth[taxon] > 0) == (direction == "increased")


def test_output_tables_have_the_documented_columns():
    sim = simulate_differential(n_samples=24, n_taxa=40, seed=2)
    res = differential_abundance(sim.counts, sim.metadata, group="group", mc_samples=16)
    assert list(res.results.columns) == RESULT_COLUMNS
    assert list(res.consensus.columns) == CONSENSUS_COLUMNS
    assert sorted(res.results["method"].unique()) == ["aldex2", "ancombc", "linda"]
    assert (res.results["ci_low"] <= res.results["effect"]).all()
    assert (res.results["ci_high"] >= res.results["effect"]).all()
    assert (res.consensus["n_methods"] == 3).all()


def test_multilevel_group_continuous_and_adjustment():
    sim = simulate_differential(n_samples=36, n_taxa=40, variable="x", seed=4)
    meta = sim.metadata.copy()
    meta["site"] = np.array(["a", "b", "c"])[np.arange(36) % 3]
    res = differential_abundance(
        sim.counts,
        meta,
        group="site",
        reference="b",
        continuous=["x"],
        adjust=["group"],
        mc_samples=16,
    )
    contrasts = set(res.results["contrast"])
    assert contrasts == {"site: a vs b", "site: c vs b", "x"}
    x = res.results[res.results["contrast"] == "x"].set_index(["method", "taxon"])["effect"]
    truth = sim.truth
    for method in ("linda", "ancombc", "aldex2"):
        est = x.loc[method]
        assert np.corrcoef(est[truth.index], truth)[0, 1] > 0.8, method


def test_aldex2_uses_a_linear_model_for_a_single_continuous_variable():
    sim = simulate_differential(n_samples=30, n_taxa=40, prop_da=0.2, variable="x", seed=11)
    design = build_design(sim.metadata, sim.counts.index, continuous=["x"])
    out = aldex2(sim.counts, design, mc_samples=8).set_index("taxon")
    assert out["p_value"].notna().all()
    truth = sim.truth[sim.truth != 0].index
    assert (out.loc[truth, "p_value"] < 0.05).mean() > 0.5


def test_missing_values_and_empty_rows_are_removed_and_recorded():
    sim = simulate_differential(n_samples=30, n_taxa=30, seed=6)
    counts = sim.counts.copy()
    counts.iloc[0] = 0
    counts["empty"] = 0
    meta = sim.metadata.copy()
    meta.loc[meta.index[1], "group"] = np.nan
    meta = meta.drop(index=meta.index[2])
    res = differential_abundance(counts, meta, group="group", methods=("linda",))
    reasons = dict(zip(res.removed["id"], res.removed["reason"], strict=True))
    assert reasons[counts.index[0]] == "no reads"
    assert reasons[counts.index[1]].startswith("missing value in group")
    assert reasons[counts.index[2]] == "no metadata"
    assert reasons["empty"] == "no reads in the analysed samples"
    assert "empty" not in set(res.results["taxon"])


def test_aldex2_is_reproducible_and_independent_of_jobs():
    sim = simulate_differential(n_samples=20, n_taxa=30, seed=7)
    design = build_design(sim.metadata, sim.counts.index, group="group")
    a = aldex2(sim.counts, design, mc_samples=16, seed=1)
    b = aldex2(sim.counts, design, mc_samples=16, seed=1, n_jobs=2)
    c = aldex2(sim.counts, design, mc_samples=16, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["p_value"], c["p_value"])
    w = aldex2(sim.counts, design, mc_samples=16, test="wilcoxon")
    assert w["p_value"].between(0, 1).all()


def test_aldex2_glm_equals_welch_effect_for_two_groups():
    sim = simulate_differential(n_samples=20, n_taxa=30, seed=8)
    design = build_design(sim.metadata, sim.counts.index, group="group")
    t = aldex2(sim.counts, design, mc_samples=8, seed=3)
    blocks = np.arange(20) % 4
    g = aldex2(sim.counts, design, mc_samples=8, seed=3, clusters=blocks)
    assert np.allclose(t["effect"], g["effect"])


def test_cluster_robust_errors_control_type_one_error_with_blocks():
    rates = {"plain": [], "blocks": []}
    for seed in range(4):
        sim = simulate_differential(
            n_samples=48,
            n_taxa=60,
            prop_da=0.0,
            n_blocks=12,
            block_sd=1.0,
            group_by_block=True,
            seed=seed,
        )
        design = build_design(sim.metadata, sim.counts.index, group="group")
        codes = pd.factorize(sim.metadata["block"])[0]
        rates["plain"].append((linda(sim.counts, design)["p_value"] < 0.05).mean())
        rates["blocks"].append((linda(sim.counts, design, clusters=codes)["p_value"] < 0.05).mean())
    assert np.mean(rates["plain"]) > 0.15
    assert np.mean(rates["blocks"]) < 0.10


def test_consensus_counts_agreement_without_combining_p_values():
    rows = []
    spec = {
        "a": [(1.0, True), (0.8, True), (0.5, False)],
        "b": [(1.0, True), (-0.8, True), (0.5, False)],
        "c": [(0.2, False), (0.1, False), (-0.1, False)],
        "d": [(0.9, True), (0.1, False), (0.2, False)],
    }
    for taxon, values in spec.items():
        for method, (effect, sig) in zip(("m1", "m2", "m3"), values, strict=True):
            rows.append(
                {
                    "taxon": taxon,
                    "contrast": "g",
                    "method": method,
                    "effect": effect,
                    "p_value": 0.01 if sig else 0.5,
                    "significant": sig,
                }
            )
    table, notices = consensus_table(pd.DataFrame(rows))
    t = table.set_index("taxon")
    assert t.loc["a", "n_significant"] == 2 and t.loc["a", "consensus"]
    assert t.loc["a", "direction"] == "increased"
    assert t.loc["a", "methods_significant"] == "m1,m2"
    assert not t.loc["b", "consensus"]
    assert t.loc["b", "direction_agreement"] == pytest.approx(2 / 3)
    assert t.loc["c", "median_effect"] == pytest.approx(0.1)
    assert "p_value" not in table.columns
    assert notices == []
    rows2 = [r for r in rows if r["taxon"] in ("c", "d")]
    _, notices2 = consensus_table(pd.DataFrame(rows2))
    assert [n.code for n in notices2] == ["W307"]


def test_reference_r_linda_replaces_native_in_the_consensus():
    base = {"contrast": "g", "p_value": 0.01, "significant": True, "effect": 1.0}
    rows = [
        {**base, "taxon": "a", "method": "linda"},
        {**base, "taxon": "a", "method": "linda_r"},
        {**base, "taxon": "a", "method": "ancombc", "significant": False},
    ]
    table, _ = consensus_table(pd.DataFrame(rows))
    assert table.loc[0, "n_methods"] == 2
    assert table.loc[0, "methods_significant"] == "linda_r"


def test_missing_rscript_gives_a_notice(tiny, tmp_path):
    counts, meta = tiny
    design = build_design(meta, counts.index, group="g")
    out, notices = run_r_methods(counts, design, ["maaslin3"], rscript=tmp_path / "none.exe")
    assert out.empty and [n.code for n in notices] == ["W306"]
    res = differential_abundance(
        counts,
        meta,
        group="g",
        methods=("linda",),
        r_methods=("ancombc2",),
        rscript=str(tmp_path / "none.exe"),
    )
    assert any(n.code == "W306" for n in res.notices)
    assert set(res.results["method"]) == {"linda"}


def test_errors_and_parameter_checks(tiny):
    counts, meta = tiny
    with pytest.raises(ConfigError, match="C002"):
        differential_abundance(counts, meta, group="nope")
    with pytest.raises(ConfigError, match="C001"):
        differential_abundance(counts, meta, group="g", reference="z")
    with pytest.raises(ConfigError, match="C001"):
        differential_abundance(counts, meta)
    with pytest.raises(ConfigError, match="C003"):
        differential_abundance(counts, meta, continuous=["g"])
    with pytest.raises(ConfigError, match="C001"):
        differential_abundance(counts, meta, group="g", methods=("deseq2",))
    with pytest.raises(ConfigError, match="C001"):
        differential_abundance(counts, meta, group="g", blocks=["x", "y"] * 6)
    with pytest.raises(ConfigError, match="C001"):
        differential_abundance(
            counts, meta.assign(x=np.arange(12.0)), group="g", aldex_test="wilcoxon", adjust=["x"]
        )
    meta2 = meta.assign(h=meta["g"])
    with pytest.raises(ConfigError, match="C003"):
        differential_abundance(counts, meta2, group="g", adjust=["h"])
    with pytest.raises(DataError, match="E003"):
        differential_abundance(counts + 0.5, meta, group="g")
    with pytest.raises(DataError, match="E002"):
        differential_abundance(counts * -1, meta, group="g")
    with pytest.raises(DataError, match="E002"):
        differential_abundance(counts[["t1"]], meta, group="g")
    with pytest.raises(DataError, match="E004"):
        differential_abundance(counts.iloc[[0, 1, 6]], meta, group="g")


def test_constant_taxon_and_single_group_level(tiny):
    counts, meta = tiny
    with pytest.raises(ConfigError, match="C003"):
        differential_abundance(counts, meta.assign(g="a"), group="g")
    res = differential_abundance(
        counts.assign(t11=5), meta, group="g", methods=("linda", "aldex2"), mc_samples=8
    )
    assert "t11" in set(res.results["taxon"])


@pytest.mark.slow
def test_type_one_error_under_the_null():
    p = {"linda": [], "ancombc": [], "aldex2": []}
    for seed in range(10):
        sim = simulate_differential(n_samples=40, n_taxa=100, prop_da=0.0, seed=100 + seed)
        res = differential_abundance(sim.counts, sim.metadata, group="group", mc_samples=32)
        for method, sub in res.results.groupby("method"):
            p[method].append((sub["p_value"] < 0.05).mean())
    assert 0.02 < np.mean(p["linda"]) < 0.08
    assert 0.02 < np.mean(p["ancombc"]) < 0.09
    assert np.mean(p["aldex2"]) < 0.06


@pytest.mark.slow
@pytest.mark.skipif(find_rscript() is None, reason="R is not installed")
def test_r_methods_agree_with_native_methods(tiny):
    sim = simulate_differential(n_samples=30, n_taxa=60, prop_da=0.15, seed=9)
    res = differential_abundance(
        sim.counts, sim.metadata, group="group", r_methods=("linda_r",), mc_samples=16
    )
    if "linda_r" not in set(res.results["method"]):
        pytest.skip("MicrobiomeStat is not installed")
    wide = res.results.pivot(index="taxon", columns="method", values="effect")
    assert np.allclose(wide["linda"], wide["linda_r"], atol=1e-6)


@pytest.mark.slow
@pytest.mark.skipif(find_rscript() is None, reason="R is not installed")
def test_r_methods_are_seeded():
    sim = simulate_differential(n_samples=30, n_taxa=40, prop_da=0.15, seed=3)
    runs = [
        differential_abundance(
            sim.counts, sim.metadata, group="group", r_methods=("maaslin3",), mc_samples=8
        ).results
        for _ in range(2)
    ]
    if "maaslin3" not in set(runs[0]["method"]):
        pytest.skip("maaslin3 is not installed")
    first, second = (r[r["method"] == "maaslin3"]["p_value"].to_numpy() for r in runs)
    assert np.array_equal(first, second, equal_nan=True)


def test_ancombc2_leaves_out_taxa_it_cannot_fit(tiny):
    counts, meta = tiny
    counts = counts.copy()
    counts["only_b"] = [0] * 6 + [5, 3, 0, 8, 2, 4]  # structural zero in group a
    counts["rare"] = [0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0]  # two non-zero samples, two terms
    design = build_design(meta, counts.index, group="g")
    assert ancombc2_untestable(counts, design) == ["only_b", "rare"]
    blocks = np.repeat(np.arange(6), 2)
    left_out = ancombc2_untestable(counts, design, blocks)
    assert {"only_b", "rare"} <= set(left_out)
    # one block only, or as many blocks as samples, is refused by lmer
    assert "t1" not in left_out
    assert ancombc2_untestable(counts, design, np.zeros(12, dtype=int)) == list(counts.columns)
    assert "t1" in ancombc2_untestable(counts, design, np.arange(12))


@pytest.mark.slow
@pytest.mark.skipif(find_rscript() is None, reason="R is not installed")
def test_ancombc2_runs_with_a_taxon_found_in_one_group_and_blocks():
    sim = simulate_differential(n_samples=40, n_taxa=40, prop_da=0.15, seed=5)
    counts = sim.counts.copy()
    group = sim.metadata["group"]
    first = group == sorted(group.unique())[0]
    counts.loc[first, counts.columns[0]] = 0
    counts.loc[~first, counts.columns[0]] += 1
    blocks = pd.Series(np.arange(len(counts)) // 2, index=counts.index)
    blocks[~first] += 100
    res = differential_abundance(
        counts,
        sim.metadata,
        group="group",
        methods=("linda",),
        r_methods=("ancombc2",),
        blocks=blocks,
    )
    codes = [n.code for n in res.notices]
    if any(n.code == "W306" and "not installed" in n.message for n in res.notices):
        pytest.skip("ANCOMBC is not installed")
    assert "W306" not in codes and "W315" in codes
    tested = set(res.results.loc[res.results["method"] == "ancombc2", "taxon"])
    assert counts.columns[0] not in tested and len(tested) == counts.shape[1] - 1
    row = res.removed[res.removed["id"] == counts.columns[0]]
    assert row["reason"].str.contains("ancombc2 only").all()
