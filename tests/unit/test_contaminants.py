from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from microtriad.errors import ConfigError, DataError
from microtriad.preprocess.contaminants import (
    COLUMNS,
    fisher_combine,
    identify_contaminants,
    mark_contaminant_edges,
    remove_contaminants,
    score_frequency,
    score_prevalence,
)

CONC = [1.219, 0.723, 2.12, 4.139, 8.466, 3.033, 1.564, 1.24, 5.747, 13.94, 3.571, 0.792]
ROWS = [
    [0, 26, 0, 58, 3],
    [554, 47, 50, 6, 5],
    [189, 29, 39, 40, 0],
    [98, 0, 33, 54, 0],
    [47, 0, 11, 3, 0],
    [135, 7, 52, 20, 0],
    [258, 0, 53, 52, 0],
    [325, 46, 42, 46, 0],
    [0, 30, 20, 26, 0],
    [31, 31, 0, 17, 30],
    [116, 0, 7, 8, 25],
    [506, 34, 26, 10, 40],
]
R_FREQ = [
    0.999545461387822,
    0.774832390423275,
    0.992275002740181,
    0.782051405474701,
    0.592766919318079,
]
R_PREV = [0.2727272727272727, 0.5090909090909091, 0.75, 0.5, 0.0227272727272728]
R_COMBINED = [
    0.6269160835984083,
    0.7614016164833824,
    0.9640723607314704,
    0.7581917933798408,
    0.0714977088314787,
]
R_FREQ_BATCH_FISHER = [
    0.998584415804068,
    0.648761883851981,
    0.99178377006483,
    0.663814932875028,
    0.596573590279973,
]


@pytest.fixture
def small() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    samples = [f"S{i:02d}" for i in range(12)]
    counts = pd.DataFrame(ROWS, index=samples, columns=[f"t{j}" for j in range(1, 6)])
    neg = pd.Series([False] * 9 + [True] * 3, index=samples)
    conc = pd.Series(CONC, index=samples)
    batch = pd.Series(["a", "b"] * 6, index=samples)
    return counts, neg, conc, batch


def test_matches_decontam_reference(small):
    counts, neg, conc, _ = small
    table, _ = identify_contaminants(counts, negative_controls=neg, dna_concentration=conc)
    assert list(table.columns) == COLUMNS
    assert (table["method"] == "combined").all()
    assert np.allclose(table["score_frequency"], R_FREQ, atol=1e-12)
    assert np.allclose(table["score_prevalence"], R_PREV, atol=1e-12)
    assert np.allclose(table["score"], R_COMBINED, atol=1e-12)
    assert table["contaminant"].tolist() == [False, False, False, False, True]
    loose, _ = identify_contaminants(
        counts, negative_controls=neg, dna_concentration=conc, threshold=0.5
    )
    assert loose["contaminant"].tolist() == [False, False, False, False, True]
    strict, _ = identify_contaminants(
        counts, negative_controls=neg, dna_concentration=conc, threshold=0.05
    )
    assert not strict["contaminant"].any()


def test_batches_fisher_match_decontam(small):
    counts, neg, conc, batch = small
    table, _ = identify_contaminants(
        counts,
        negative_controls=neg,
        dna_concentration=conc,
        batches=batch,
        method="frequency",
        batch_combine="fisher",
    )
    assert np.allclose(table["score"], R_FREQ_BATCH_FISHER, atol=1e-12)


def test_batch_minimum_is_minimum_of_batches(small):
    counts, neg, _, batch = small
    table, _ = identify_contaminants(
        counts, negative_controls=neg, batches=batch, method="prevalence", batch_combine="minimum"
    )
    per = []
    for level in ("a", "b"):
        rows = (batch == level).to_numpy()
        sub, _ = identify_contaminants(counts.loc[rows], negative_controls=neg[rows])
        per.append(sub["score"].to_numpy())
    expected = np.fmin(per[0], per[1])
    assert np.allclose(table["score"], expected, equal_nan=True)


def test_frequency_hand_computed():
    conc = np.array([1.0, 2.0, 4.0, 8.0, 3.0])
    freq = np.array([0.2, 0.11, 0.04, 0.0, 0.08])
    on = freq > 0
    y, x = np.log(freq[on]), np.log(conc[on])
    ss1 = ((y + x - (y + x).mean()) ** 2).sum()
    ss0 = ((y - y.mean()) ** 2).sum()
    expected = stats.f.cdf(ss1 / ss0, on.sum() - 1, on.sum() - 1)
    assert score_frequency(freq, conc)[0] == pytest.approx(expected, rel=1e-12)


def test_frequency_extremes():
    conc = np.array([1.0, 2.0, 4.0, 8.0])
    assert score_frequency(0.1 / conc, conc)[0] == pytest.approx(0.0)
    assert score_frequency(np.full(4, 0.1), conc)[0] == pytest.approx(1.0)
    assert np.isnan(score_frequency(np.array([0.1, 0, 0, 0]), conc)[0])


def test_prevalence_fisher_mid_p_and_chisq():
    neg = np.array([True] * 3 + [False] * 10)
    present = np.array([True, True, True] + [True, True] + [False] * 8)
    dist = stats.hypergeom(13, 5, 3)
    mid = dist.sf(2) - dist.pmf(3) / 2
    assert score_prevalence(present, neg)[0] == pytest.approx(mid, rel=1e-12)
    neg = np.array([True] * 20 + [False] * 80)
    present = np.array([True] * 15 + [False] * 5 + [True] * 30 + [False] * 50)
    observed = np.array([[15, 5], [30, 50]])
    p = observed[:, 0].sum() / 100
    expected = np.array([[20 * p, 20 * (1 - p)], [80 * p, 80 * (1 - p)]])
    stat = ((np.abs(observed - expected) - 0.5) ** 2 / expected).sum()
    assert score_prevalence(present, neg)[0] == pytest.approx(stats.norm.sf(np.sqrt(stat)))
    assert score_prevalence(present, neg, test="fisher")[0] != pytest.approx(
        score_prevalence(present, neg, test="chisq")[0]
    )


def test_prevalence_special_cases():
    neg = np.array([True, True, False, False, False])
    assert score_prevalence(np.ones(5, bool), neg)[0] == 0.5
    assert np.isnan(score_prevalence(np.array([1, 0, 0, 0, 0], bool), neg)[0])
    assert np.isnan(score_prevalence(np.ones(5, bool), np.zeros(5, bool))[0])
    with pytest.raises(ConfigError):
        score_prevalence(np.ones(5, bool), neg, test="exact")


def test_fisher_combine_known_value():
    assert fisher_combine([0.05, 0.05]) == pytest.approx(0.0025 * (1 + -np.log(0.0025)))
    assert fisher_combine([np.nan, np.nan], na_replace=0.5) == pytest.approx(
        fisher_combine([0.5, 0.5])
    )
    with pytest.raises(ConfigError):
        fisher_combine([1.5])


def test_either_and_both(small):
    counts, neg, conc, _ = small
    either, _ = identify_contaminants(
        counts, negative_controls=neg, dna_concentration=conc, method="either", threshold=(0.1, 0.3)
    )
    assert either["contaminant"].tolist() == [True, False, False, False, True]
    both, _ = identify_contaminants(
        counts, negative_controls=neg, dna_concentration=conc, method="both", threshold=(0.6, 0.3)
    )
    assert both["contaminant"].tolist() == [False, False, False, False, True]
    assert np.allclose(either["score"], np.fmin(R_FREQ, R_PREV))


def test_notices(small):
    counts, neg, conc, _ = small
    table, notices = identify_contaminants(counts)
    assert [n.code for n in notices] == ["W112"]
    assert (table["method"] == "none").all() and not table["contaminant"].any()
    _, notices = identify_contaminants(counts, negative_controls=neg, threshold=0.5)
    codes = [n.code for n in notices]
    assert codes == ["W112", "W111"]
    assert "fewer than 5 negative controls" in notices[0].message
    assert notices[1].message.startswith("2 taxa flagged") and notices[1].message.endswith(
        "flagged"
    )
    _, notices = identify_contaminants(
        counts, negative_controls=neg, threshold=0.5, action="remove"
    )
    assert notices[-1].message.endswith("removed")
    _, notices = identify_contaminants(counts, dna_concentration=conc)
    assert notices == []


def test_alignment_by_index_and_zero_samples(small):
    counts, neg, conc, _ = small
    ref, _ = identify_contaminants(counts, negative_controls=neg, dna_concentration=conc)
    shuffled = counts.sample(frac=1.0, random_state=3)
    extra = pd.concat([shuffled, pd.DataFrame([[0] * 5], index=["EMPTY"], columns=counts.columns)])
    conc2 = pd.concat([conc, pd.Series({"EMPTY": 1.0})])
    neg2 = pd.concat([neg, pd.Series({"EMPTY": False})])
    out, _ = identify_contaminants(extra, negative_controls=neg2, dna_concentration=conc2)
    assert np.allclose(out["score"], ref["score"], atol=1e-12)
    arrays, _ = identify_contaminants(
        counts, negative_controls=neg.to_numpy(), dna_concentration=conc.to_list()
    )
    assert np.allclose(arrays["score"], ref["score"])


def test_missing_concentration_is_skipped(small):
    counts, _, conc, _ = small
    conc = conc.copy()
    conc.iloc[2] = np.nan
    table, _ = identify_contaminants(counts, dna_concentration=conc)
    rows = [i for i in range(12) if i != 2]
    rel = counts.div(counts.sum(axis=1), axis=0).to_numpy()[rows]
    assert np.allclose(table["score"], score_frequency(rel, np.asarray(CONC)[rows]), equal_nan=True)


def test_errors(small):
    counts, neg, conc, batch = small
    with pytest.raises(ConfigError) as e:
        identify_contaminants(counts, negative_controls=neg, method="magic")
    assert e.value.code == "C001"
    with pytest.raises(ConfigError):
        identify_contaminants(counts, negative_controls=neg, threshold=1.5)
    with pytest.raises(ConfigError):
        identify_contaminants(counts, dna_concentration=conc, threshold=(0.1, 0.2))
    with pytest.raises(ConfigError):
        identify_contaminants(counts, negative_controls=neg, batch_combine="mean")
    with pytest.raises(ConfigError) as e:
        identify_contaminants(counts, negative_controls=neg, method="frequency")
    assert e.value.code == "C002"
    with pytest.raises(ConfigError) as e:
        identify_contaminants(counts, dna_concentration=conc, method="prevalence")
    assert e.value.code == "C002"
    bad = conc.copy()
    bad.iloc[0] = 0.0
    with pytest.raises(DataError) as d:
        identify_contaminants(counts, dna_concentration=bad)
    assert d.value.code == "E002"
    with pytest.raises(DataError):
        identify_contaminants(counts, dna_concentration=conc.astype(str).replace("1.219", "x"))
    with pytest.raises(DataError):
        identify_contaminants(counts, negative_controls=neg.iloc[:-1])
    with pytest.raises(DataError):
        identify_contaminants(counts, negative_controls=neg.astype(str).replace("True", "maybe"))
    with pytest.raises(DataError):
        identify_contaminants(counts, negative_controls=[True, False])
    negative = counts.copy()
    negative.iloc[0, 0] = -1
    with pytest.raises(DataError):
        identify_contaminants(negative, negative_controls=neg)
    lonely = pd.Series([f"b{i}" for i in range(len(batch))], index=batch.index)
    with pytest.raises(DataError) as d:
        identify_contaminants(counts, negative_controls=neg, batches=lonely)
    assert d.value.code == "E004"


def test_text_labels_for_controls(small):
    counts, neg, _, _ = small
    ref, _ = identify_contaminants(counts, negative_controls=neg)
    text, _ = identify_contaminants(counts, negative_controls=neg.map({True: "yes", False: "no"}))
    assert np.allclose(ref["score"], text["score"])


def test_edge_cases_single_sample_and_constant():
    counts = pd.DataFrame([[5, 5]], index=["S"], columns=["a", "b"])
    table, _ = identify_contaminants(counts, dna_concentration=pd.Series({"S": 2.0}))
    assert table["score"].isna().all() and not table["contaminant"].any()
    counts = pd.DataFrame([[5, 5, 0]] * 4, index=list("ABCD"), columns=["a", "b", "z"])
    table, _ = identify_contaminants(counts, dna_concentration=[1.0, 2.0, 3.0, 4.0])
    assert np.allclose(table["score"].iloc[:2], 1.0)
    assert np.isnan(table["score"].iloc[2])


def _simulated(seed: int) -> tuple[pd.DataFrame, pd.Series, pd.Series, set[str]]:
    rng = np.random.default_rng(seed)
    n, m, p, k = 40, 8, 40, 6
    q = rng.dirichlet(np.full(p, 0.5), n)
    kit = rng.dirichlet(np.full(k, 2.0))
    dna = rng.lognormal(np.log(2.0), 1.0, n)
    reagent = 0.1
    mix = np.hstack(
        [(dna / (dna + reagent))[:, None] * q, (reagent / (dna + reagent))[:, None] * kit]
    )
    ctrl = np.hstack([np.zeros((m, p)), np.tile(kit, (m, 1))])
    probs = np.vstack([mix, ctrl])
    reads = np.vstack([rng.multinomial(20_000, pr / pr.sum()) for pr in probs])
    ids = [f"S{i}" for i in range(n + m)]
    taxa = [f"T{j}" for j in range(p)] + [f"C{j}" for j in range(k)]
    conc = np.concatenate([dna + reagent, np.full(m, reagent)])
    neg = pd.Series([False] * n + [True] * m, index=ids)
    return (
        pd.DataFrame(reads, index=ids, columns=taxa),
        neg,
        pd.Series(conc, index=ids),
        {f"C{j}" for j in range(k)},
    )


def test_simulated_contaminants_recovered_and_reproducible():
    counts, neg, conc, truth = _simulated(4)
    table, notices = identify_contaminants(counts, negative_controls=neg, dna_concentration=conc)
    called = set(table.loc[table["contaminant"], "taxon"])
    assert called == truth
    assert any(n.code == "W111" for n in notices)
    again, _ = identify_contaminants(counts, negative_controls=neg, dna_concentration=conc)
    pd.testing.assert_frame_equal(table, again)


def test_remove_contaminants(small):
    counts, neg, _, _ = small
    counts = counts.assign(t6=[0] * 9 + [4, 0, 2])
    clean, report = remove_contaminants(counts, ["t5"], neg)
    assert list(clean.index) == [f"S{i:02d}" for i in range(9)]
    assert list(clean.columns) == ["t1", "t2", "t3", "t4"]
    assert report["item_type"].value_counts().to_dict() == {"sample": 3, "taxon": 2}
    assert set(report.loc[report["item_type"] == "taxon", "reason"]) == {
        "contaminant",
        "present only in negative controls",
    }
    table = pd.DataFrame({"taxon": ["t1", "t5"], "contaminant": [False, True]})
    kept, report = remove_contaminants(counts, table)
    assert "t5" not in kept.columns and len(kept) == 12 and len(report) == 1


def test_mark_contaminant_edges():
    edges = pd.DataFrame({"taxon_a": ["a", "b", "c"], "taxon_b": ["b", "c", "d"], "w": [1, 2, 3]})
    table = pd.DataFrame({"taxon": ["a", "d", "b"], "contaminant": [True, True, False]})
    out = mark_contaminant_edges(edges, table)
    assert out["contaminant"].tolist() == [True, False, True]
    assert "contaminant" not in edges.columns
    assert mark_contaminant_edges(edges, {"c"})["contaminant"].tolist() == [False, True, True]
    with pytest.raises(ConfigError):
        mark_contaminant_edges(edges.drop(columns="taxon_b"), table)
    with pytest.raises(ConfigError):
        mark_contaminant_edges(edges, pd.DataFrame({"taxon": ["a"]}))


def test_single_sample_batch_is_left_out_with_notice(small):
    counts, _, conc, batch = small
    lone = batch.copy().astype(object)
    lone.iloc[0] = "lone"
    with_lone, notices = identify_contaminants(
        counts, dna_concentration=conc, batches=lone, method="frequency", batch_combine="fisher"
    )
    without, _ = identify_contaminants(
        counts.iloc[1:],
        dna_concentration=conc.iloc[1:] if hasattr(conc, "iloc") else conc[1:],
        batches=lone.iloc[1:],
        method="frequency",
        batch_combine="fisher",
    )
    assert [n.code for n in notices if n.code == "W116"] == ["W116"]
    assert np.allclose(with_lone["score"], without["score"], equal_nan=True)
