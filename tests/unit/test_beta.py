from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from microtriad.diversity.beta import beta_distance, unifrac
from microtriad.diversity.ordination import (
    WHOLE_BLOCKS,
    WITHIN_BLOCKS,
    dbrda,
    environment_vectors,
    pcoa,
    sample_permutations,
    whole_block_indices,
)
from microtriad.diversity.permanova import dispersion_test, permanova, variance_partition
from microtriad.errors import ConfigError, DataError
from microtriad.io.tree import parse_newick, read_newick
from microtriad.preprocess import clr

COUNTS = [
    [1, 10, 29, 45, 6, 7, 5, 5],
    [61, 6, 28, 70, 7, 24, 9, 33],
    [20, 29, 5, 6, 0, 26, 17, 27],
    [15, 14, 10, 18, 0, 38, 30, 1],
    [100, 197, 18, 17, 4, 27, 34, 18],
    [27, 27, 15, 41, 5, 44, 81, 5],
    [62, 22, 13, 5, 65, 3, 32, 9],
    [142, 72, 265, 2, 6, 25, 11, 55],
    [22, 6, 73, 0, 14, 24, 1, 7],
    [0, 8, 8, 8, 4, 1, 55, 21],
    [92, 110, 6, 18, 20, 2, 64, 4],
    [23, 57, 4, 11, 34, 3, 22, 13],
    [31, 22, 19, 18, 0, 32, 7, 54],
    [66, 159, 172, 20, 11, 7, 8, 1],
    [48, 84, 2, 95, 20, 19, 34, 92],
    [24, 11, 16, 17, 32, 3, 4, 38],
    [28, 21, 22, 16, 26, 1, 2, 77],
    [8, 22, 14, 7, 54, 6, 5, 5],
]
SAMPLES = [f"S{i:02d}" for i in range(18)]
META = pd.DataFrame(
    {
        "grp": ["a", "b", "c"] * 6,
        "ph": [
            7.68,
            7.13,
            6.73,
            7.76,
            6.59,
            7.51,
            6.75,
            7.23,
            6.38,
            6.58,
            7.53,
            7.09,
            7.02,
            6.78,
            7.22,
            6.3,
            6.44,
            6.92,
        ],
        "temp": [
            17.5,
            17.9,
            19.8,
            19.6,
            19.3,
            25.0,
            23.0,
            23.7,
            19.9,
            18.5,
            15.6,
            19.0,
            13.7,
            18.2,
            22.3,
            24.9,
            22.9,
            17.4,
        ],
        "day": [24, 19, 20, 28, 2, 14, 21, 15, 6, 2, 8, 11, 28, 27, 4, 3, 13, 4],
        "lat": [
            -4.67,
            -0.04,
            1.03,
            0.33,
            3.79,
            1.81,
            1.37,
            1.03,
            0.06,
            -4.25,
            -4.03,
            1.44,
            -2.88,
            -0.85,
            1.47,
            1.0,
            -2.56,
            -2.33,
        ],
        "lon": [
            1.41,
            6.63,
            7.2,
            1.32,
            2.71,
            1.49,
            6.12,
            2.96,
            8.7,
            2.66,
            6.44,
            6.36,
            9.42,
            7.23,
            9.33,
            5.84,
            0.03,
            3.26,
        ],
    },
    index=SAMPLES,
)
TREE = "((A:1,B:2):1,(C:3,D:4):2);"


@pytest.fixture
def counts() -> pd.DataFrame:
    return pd.DataFrame(COUNTS, index=SAMPLES, columns=[f"T{j}" for j in range(8)])


@pytest.fixture
def bray(counts: pd.DataFrame) -> pd.DataFrame:
    return beta_distance(counts, "bray_curtis")


@pytest.fixture
def aitchison(counts: pd.DataFrame) -> pd.DataFrame:
    return beta_distance(counts, "aitchison")


def _random_newick(rng: np.random.Generator, names: list[str]) -> str:
    nodes = [f"{n}:{rng.uniform(0.01, 1):.4f}" for n in names]
    while len(nodes) > 2:
        i, j = sorted(rng.choice(len(nodes), 2, replace=False))
        b, a = nodes.pop(j), nodes.pop(i)
        nodes.append(f"({a},{b}):{rng.uniform(0.01, 1):.4f}")
    return f"({nodes[0]},{nodes[1]});"


def test_newick_structure():
    tree = parse_newick(TREE)
    assert tree.n_nodes == 7
    assert sorted(tree.tip_names()) == ["A", "B", "C", "D"]
    depth = dict(zip(tree.names, tree.root_distance(), strict=True))
    assert depth["A"] == 2 and depth["B"] == 3 and depth["C"] == 5 and depth["D"] == 6
    assert (tree.parent[:-1] > np.arange(tree.n_nodes - 1)).all()
    assert tree.parent[tree.root] == -1


def test_newick_labels_comments_and_quotes():
    tree = parse_newick("(('ASV 1''x':0.1,ASV_2:0.2)0.95:0.3[&support=95],\n  C:0.4)root;")
    assert sorted(tree.tip_names()) == ["ASV 1'x", "ASV_2", "C"]
    assert tree.names[tree.root] == "root"
    assert "0.95" in tree.names


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("((A:1,B:1):1;", "E007"),
        ("(A:1,B:1));", "E007"),
        ("(A:1,A:1);", "E001"),
        ("(A,B:1);", "E007"),
        ("(A:-1,B:1);", "E002"),
        ("(A:x,B:1);", "E007"),
        ("", "E007"),
        ("(A:1,B:1); C", "E007"),
    ],
)
def test_newick_errors(text, code):
    with pytest.raises(DataError) as err:
        parse_newick(text)
    assert err.value.code == code


def test_read_newick(tmp_path):
    path = tmp_path / "tree.nwk"
    path.write_text(TREE, encoding="utf-8")
    assert sorted(read_newick(path).tip_names()) == ["A", "B", "C", "D"]
    with pytest.raises(DataError) as err:
        read_newick(tmp_path / "missing.nwk")
    assert err.value.code == "E007"


def test_unifrac_hand_computed():
    tree = parse_newick(TREE)
    c = pd.DataFrame([[1, 0, 1, 0], [1, 1, 0, 0]], index=["s1", "s2"], columns=list("ABCD"))
    assert beta_distance(c, "unweighted_unifrac", tree=tree).iloc[0, 1] == pytest.approx(7 / 9)
    assert beta_distance(c, "weighted_unifrac", tree=tree).iloc[0, 1] == pytest.approx(4 / 6)
    raw = unifrac(c, tree, weighted=True, normalized=False)
    assert raw.iloc[0, 1] == pytest.approx(4.0)
    same = pd.DataFrame([[2, 1, 0, 0], [4, 2, 0, 0]], index=["s1", "s2"], columns=list("ABCD"))
    assert beta_distance(same, "weighted_unifrac", tree=tree).iloc[0, 1] == pytest.approx(0)
    assert beta_distance(same, "unifrac", tree=tree).iloc[0, 1] == pytest.approx(0)


def test_unifrac_ignores_tree_tips_absent_from_table():
    tree = parse_newick(TREE)
    c = pd.DataFrame([[1, 0, 1], [1, 1, 0]], index=["s1", "s2"], columns=list("ABC"))
    assert beta_distance(c, "unweighted_unifrac", tree=tree).iloc[0, 1] == pytest.approx(7 / 9)


def test_unifrac_matches_scikit_bio():
    skbio = pytest.importorskip("skbio")
    from skbio.diversity import beta_diversity

    rng = np.random.default_rng(5)
    taxa = [f"OTU{i}" for i in range(25)]
    nwk = _random_newick(rng, taxa)
    c = pd.DataFrame(
        rng.poisson(rng.gamma(0.5, 10, size=(12, 25))) + np.eye(12, 25, dtype=int),
        index=[f"s{i}" for i in range(12)],
        columns=taxa,
    )
    sk_tree = skbio.TreeNode.read([nwk])
    tree = parse_newick(nwk)
    for ours, theirs, kw in [
        ("unweighted_unifrac", "unweighted_unifrac", {}),
        ("weighted_unifrac", "weighted_unifrac", {"normalized": True}),
    ]:
        ref = beta_diversity(theirs, c.values, ids=list(c.index), tree=sk_tree, taxa=taxa, **kw)
        got = beta_distance(c, ours, tree=tree)
        np.testing.assert_allclose(got.to_numpy(), ref.data, atol=1e-12)


def test_simple_distances(counts):
    x = counts.to_numpy(dtype=float)
    rel = x / x.sum(axis=1, keepdims=True)
    bc = beta_distance(counts, "bray-curtis")
    np.testing.assert_allclose(bc.to_numpy(), squareform(pdist(rel, "braycurtis")), atol=1e-12)
    jac = beta_distance(counts, "jaccard")
    np.testing.assert_allclose(jac.to_numpy(), squareform(pdist(x > 0, "jaccard")), atol=1e-12)
    ait = beta_distance(counts, "aitchison", pseudocount=1.0)
    z = clr(counts, pseudocount=1.0).to_numpy()
    np.testing.assert_allclose(ait.to_numpy(), squareform(pdist(z)), atol=1e-12)
    for d in (bc, jac, ait):
        assert list(d.index) == SAMPLES and list(d.columns) == SAMPLES
        np.testing.assert_array_equal(d.to_numpy(), d.to_numpy().T)
        assert (np.diag(d.to_numpy()) == 0).all()


def test_bray_and_aitchison_are_scale_invariant(counts):
    scaled = counts * 10
    pd.testing.assert_frame_equal(
        beta_distance(counts, "bray_curtis"), beta_distance(scaled, "bray_curtis")
    )
    pos = counts + 1
    np.testing.assert_allclose(
        beta_distance(pos, "aitchison", pseudocount=0).to_numpy(),
        beta_distance(pos * 7, "aitchison", pseudocount=0).to_numpy(),
        atol=1e-10,
    )


def test_distance_errors(counts):
    tree = parse_newick(TREE)
    with pytest.raises(ConfigError) as err:
        beta_distance(counts, "euclid")
    assert err.value.code == "C001"
    with pytest.raises(ConfigError):
        beta_distance(counts, "weighted_unifrac")
    with pytest.raises(DataError) as derr:
        beta_distance(counts, "unweighted_unifrac", tree=tree)
    assert derr.value.code == "E007"
    bad = counts.copy()
    bad.iloc[0] = 0
    with pytest.raises(DataError) as derr:
        beta_distance(bad, "bray_curtis")
    assert derr.value.code == "E002"
    bad = counts.astype(float)
    bad.iloc[0, 0] = np.nan
    with pytest.raises(DataError):
        beta_distance(bad)
    dup = counts.rename(index={"S01": "S00"})
    with pytest.raises(DataError) as derr:
        beta_distance(dup)
    assert derr.value.code == "E001"
    with pytest.raises(DataError) as derr:
        beta_distance(counts.iloc[:1])
    assert derr.value.code == "E004"


def test_pcoa_recovers_euclidean_configuration():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(15, 3))
    d = pd.DataFrame(squareform(pdist(pts)))
    res = pcoa(d)
    assert res.coordinates.shape == (15, 3)
    np.testing.assert_allclose(squareform(pdist(res.coordinates.to_numpy())), d, atol=1e-10)
    assert res.proportion_explained.sum() == pytest.approx(1.0)
    assert res.negative_share == pytest.approx(0, abs=1e-10)
    assert not res.notices
    assert pcoa(d, n_axes=2).coordinates.shape == (15, 2)


def test_pcoa_negative_eigenvalues_and_corrections(bray):
    raw = pcoa(bray)
    assert (raw.eigenvalues < 0).any()
    assert [n.code for n in raw.notices] == ["W301"]
    assert raw.proportion_explained.sum() == pytest.approx(1.0)
    for method, ref in [("lingoes", 0.660912008434), ("cailliez", 1.05063503968)]:
        res = pcoa(bray, correction=method)
        assert res.eigenvalues.min() >= -1e-10
        assert res.eigenvalues.iloc[0] == pytest.approx(ref, rel=1e-8)
        assert res.correction_constant > 0
        assert res.notices[0].code == "W301"
    with pytest.raises(ConfigError):
        pcoa(bray, correction="other")
    with pytest.raises(ConfigError):
        pcoa(bray, n_axes=0)


def test_distance_matrix_validation(bray):
    bad = bray.copy()
    bad.iloc[0, 1] = 5.0
    with pytest.raises(DataError):
        pcoa(bad)
    with pytest.raises(DataError):
        pcoa(-bray)
    with pytest.raises(DataError):
        pcoa(bray.iloc[:, :-1])
    shuffled = bray.loc[SAMPLES[::-1], SAMPLES]
    np.testing.assert_allclose(
        pcoa(shuffled).eigenvalues.to_numpy(), pcoa(bray).eigenvalues.to_numpy(), atol=1e-12
    )


def test_permanova_matches_vegan_sequential(bray):
    res = permanova(bray, META, ["grp", "ph", "grp:ph"], n_permutations=99)
    t = res.table.set_index("term")
    np.testing.assert_allclose(
        t.loc[["grp", "ph", "grp:ph", "residual", "total"], "sum_of_squares"],
        [0.3015815829, 0.1892860513, 0.2241788887, 1.4728202974, 2.1878668204],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        t.loc[["grp", "ph", "grp:ph"], "r2"], [0.1378427517, 0.0865162585, 0.1024645955], rtol=1e-8
    )
    np.testing.assert_allclose(
        t.loc[["grp", "ph", "grp:ph"], "pseudo_f"], [1.22859, 1.54223, 0.91326], atol=1e-5
    )
    assert list(t.loc[["grp", "ph", "grp:ph", "residual"], "df"]) == [2, 1, 2, 12]
    assert list(res.dispersion["term"]) == ["grp"]


def test_permanova_matches_vegan_marginal(aitchison):
    res = permanova(aitchison, META, ["grp", "ph", "temp"], by="margin", n_permutations=99)
    t = res.table.set_index("term")
    np.testing.assert_allclose(
        t.loc[["grp", "ph", "temp", "residual"], "sum_of_squares"],
        [17.39024124, 16.52414794, 2.14359598, 145.32894549],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        t.loc[["grp", "ph", "temp"], "pseudo_f"], [0.77780, 1.47812, 0.19175], atol=1e-5
    )
    assert (t["by"] == "margin").all()


def test_permanova_margin_respects_marginality(bray):
    res = permanova(bray, META, ["grp", "ph", "grp:ph"], by="margin", n_permutations=9)
    assert list(res.table["term"]) == ["grp:ph", "residual", "total"]


def test_dispersion_matches_vegan_betadisper(bray):
    for centroid, ref in [("median", 0.0920855081349), ("centroid", 0.159688546617)]:
        res = dispersion_test(bray, META["grp"], centroid=centroid, n_permutations=99)
        assert res.table["f"].iloc[0] == pytest.approx(ref, rel=1e-4)
        assert res.table["term"].iloc[0] == "grp"
        assert res.distances.index.tolist() == SAMPLES
        assert list(res.group_dispersion["group"]) == ["a", "b", "c"]


def test_dispersion_detects_unequal_spread():
    rng = np.random.default_rng(1)
    pts = np.vstack([rng.normal(0, 0.2, (20, 4)), rng.normal(0, 2.0, (20, 4))])
    labels = [f"s{i}" for i in range(40)]
    d = pd.DataFrame(squareform(pdist(pts)), index=labels, columns=labels)
    meta = pd.DataFrame({"g": ["x"] * 20 + ["y"] * 20}, index=labels)
    disp = dispersion_test(d, meta["g"], n_permutations=199)
    assert disp.table["p_value"].iloc[0] <= 0.01
    assert [n.code for n in disp.notices] == ["W302"]
    res = permanova(d, meta, ["g"], n_permutations=99)
    assert "W302" in [n.code for n in res.notices]
    assert len(res.dispersion) == 1


def test_permanova_detects_effect_and_reproducible():
    rng = np.random.default_rng(2)
    pts = rng.normal(size=(30, 5))
    pts[:15, 0] += 2.5
    labels = [f"s{i}" for i in range(30)]
    d = pd.DataFrame(squareform(pdist(pts)), index=labels, columns=labels)
    meta = pd.DataFrame({"g": ["x"] * 15 + ["y"] * 15, "v": rng.normal(size=30)}, index=labels)
    a = permanova(d, meta, ["g", "v"], n_permutations=199, seed=3)
    b = permanova(d, meta, ["g", "v"], n_permutations=199, seed=3)
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.table["p_value"].iloc[0] == pytest.approx(1 / 200)
    assert 1 / 200 <= a.table["p_value"].iloc[1] <= 1
    assert list(a.dispersion["term"]) == ["g"]
    assert a.table["sum_of_squares"].iloc[:3].sum() == pytest.approx(
        a.table["sum_of_squares"].iloc[3]
    )


def test_permanova_r2_equals_dbrda_r2(bray):
    perm = permanova(bray, META, ["ph", "temp"], n_permutations=0)
    db = dbrda(bray, META, ["ph", "temp"], n_permutations=0)
    r2 = db.table.set_index("component").loc["constrained", "r2"]
    assert perm.table["r2"].iloc[:2].sum() == pytest.approx(r2)
    assert np.isnan(perm.table["p_value"].iloc[0])


def test_sample_permutations_stay_within_blocks():
    codes = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 0])
    perms = sample_permutations(10, 200, np.random.default_rng(0), codes)
    assert (codes[perms] == codes).all()
    assert all(sorted(p) == list(range(10)) for p in perms)
    free = sample_permutations(10, 50, np.random.default_rng(0))
    assert not (codes[free] == codes).all()


def test_whole_block_indices_exact_enumeration():
    codes = np.array([0, 0, 1, 1, 1, 2])
    idx = whole_block_indices(codes, 999, np.random.default_rng(0))
    assert idx.shape == (5, 6)
    for rows in idx:
        assert all(len(set(codes[rows][codes == b])) == 1 for b in range(3))


def test_permanova_blocks_schemes(bray):
    meta = META.copy()
    blocks = pd.Series(np.repeat(["b1", "b2", "b3", "b4", "b5", "b6"], 3), index=SAMPLES)
    meta["block_level"] = np.repeat(["u", "v", "u", "v", "u", "v"], 3)
    res = permanova(bray, meta, ["grp", "block_level"], blocks=blocks, n_permutations=99)
    t = res.table.set_index("term")
    assert t.loc["grp", "permutation_scheme"] == WITHIN_BLOCKS
    assert t.loc["block_level", "permutation_scheme"] == WHOLE_BLOCKS
    assert t.loc["grp", "n_permutations"] == 99
    assert t.loc["block_level", "n_permutations"] == 99
    few = permanova(bray, meta, ["block_level"], blocks=blocks.str.replace("b4", "b1"), seed=1)
    assert few.table["permutation_scheme"].iloc[0] == WITHIN_BLOCKS
    disp = res.dispersion.set_index("term")
    assert disp.loc["block_level", "permutation_scheme"] == WHOLE_BLOCKS


def test_permanova_errors(bray):
    with pytest.raises(ConfigError) as err:
        permanova(bray, META, ["missing"])
    assert err.value.code == "C002"
    meta = META.assign(const=1.0, one="a")
    with pytest.raises(ConfigError) as err:
        permanova(bray, meta, ["const"])
    assert err.value.code == "C003"
    with pytest.raises(ConfigError):
        permanova(bray, meta, ["one"])
    with pytest.raises(ConfigError):
        permanova(bray, META, ["grp"], by="type3")
    with pytest.raises(ConfigError):
        permanova(bray, META, ["grp"], n_permutations=-1)
    with pytest.raises(ConfigError):
        permanova(bray, META, ["grp"], alpha=1.5)
    na = META.astype({"ph": float}).copy()
    na.iloc[0, na.columns.get_loc("ph")] = np.nan
    with pytest.raises(DataError) as derr:
        permanova(bray, na, ["ph"])
    assert derr.value.code == "E002"
    with pytest.raises(DataError) as derr:
        permanova(bray, META.iloc[:-1], ["ph"])
    assert derr.value.code == "E002"
    small = bray.iloc[:3, :3]
    with pytest.raises(DataError) as derr:
        permanova(small, META, ["grp"])
    assert derr.value.code == "E004"
    with pytest.raises(DataError):
        permanova(bray, META, ["grp"], blocks=["x"] * 5)


def test_permanova_aliased_term(bray):
    meta = META.assign(ph2=META["ph"] * 2)
    t = permanova(bray, meta, ["ph", "ph2"], n_permutations=9).table.set_index("term")
    assert t.loc["ph2", "df"] == 0
    assert t.loc["ph2", "permutation_scheme"] == "aliased"


def test_dbrda_matches_vegan_partial(bray):
    res = dbrda(bray, META, ["ph", "temp"], covariates=["grp"], n_permutations=99)
    t = res.table.set_index("component")
    assert t.loc["constrained", "sum_of_squares"] == pytest.approx(0.1928210757, rel=1e-8)
    assert t.loc["residual", "sum_of_squares"] == pytest.approx(1.6934641618, rel=1e-8)
    assert t.loc["constrained", "pseudo_f"] == pytest.approx(0.7401, abs=1e-4)
    assert t.loc["constrained", "r2"] == pytest.approx(0.0881319986685, rel=1e-8)
    assert t.loc["constrained", "adj_r2"] == pytest.approx(-0.0350753168284, rel=1e-8)
    assert list(t.index) == ["conditional", "constrained", "residual", "total"]
    assert res.site_scores.shape[1] <= 2
    assert list(res.biplot.index) == ["ph", "temp"]
    assert res.eigenvalues.sum() == pytest.approx(t.loc["constrained", "sum_of_squares"])


def test_variance_partition_matches_vegan(bray, aitchison):
    vp = variance_partition(
        bray, META[["ph", "temp"]], META[["lat", "lon"]], META["day"], n_permutations=19
    )
    frac = vp.set_index("label")
    ref = [0.00356956180671, -0.01696802740421, -0.04313727990204, -0.04447810216507]
    ref += [0.00778876891289, 0.01028066130315, -0.00285940217408, 1.08580381962266]
    labels = ["[a]", "[b]", "[c]", "[d]", "[e]", "[f]", "[g]", "[h]"]
    np.testing.assert_allclose(frac.loc[labels, "adj_r2"], ref, atol=1e-10)
    assert frac.loc[labels, "adj_r2"].sum() == pytest.approx(1.0)
    assert vp.loc[vp["testable"], "p_value"].between(0, 1).all()
    assert vp.loc[~vp["testable"], "p_value"].isna().all()
    two = variance_partition(aitchison, META[["ph", "temp"]], space=META[["lat", "lon"]])
    two_ref = [0.0502217010570, 0.0126918257514, -0.0489615232320, 0.9860479964235]
    np.testing.assert_allclose(
        two.set_index("label").loc[["[a]", "[b]", "[c]", "[d]"], "adj_r2"], two_ref, atol=1e-10
    )
    assert list(two["fraction"][:4]) == [
        "environment_only",
        "space_only",
        "environment_and_space",
        "residual",
    ]
    one = variance_partition(aitchison, META[["ph"]], n_permutations=0)
    assert list(one["fraction"]) == ["residual", "environment"]


def test_environment_vectors_match_envfit(aitchison):
    coords = pcoa(aitchison, n_axes=2).coordinates
    res = environment_vectors(coords, META[["ph", "temp"]], n_permutations=99).set_index("variable")
    np.testing.assert_allclose(res["r2"], [0.2758560260051, 0.0594897936008], rtol=1e-8)
    norms = np.hypot(res["axis_1"], res["axis_2"])
    np.testing.assert_allclose(norms, 1.0)
    with pytest.raises(ConfigError):
        environment_vectors(coords, META[["grp"]])


@pytest.mark.slow
def test_permanova_type_one_error_near_nominal():
    rng = np.random.default_rng(11)
    labels = [f"s{i}" for i in range(24)]
    meta = pd.DataFrame({"g": ["x", "y"] * 12}, index=labels)
    rejections = 0
    for rep in range(200):
        pts = rng.lognormal(size=(24, 15))
        d = pd.DataFrame(squareform(pdist(pts, "braycurtis")), index=labels, columns=labels)
        res = permanova(d, meta, ["g"], n_permutations=199, seed=rep, dispersion=False)
        rejections += res.table["p_value"].iloc[0] < 0.05
    assert 0.02 <= rejections / 200 <= 0.09
