from __future__ import annotations

import pandas as pd
import pytest

from microtriad.errors import DataError
from microtriad.io import read_metadata, read_tables


def test_reads_and_aligns_in_abundance_order(tmp_path, write_tables, small_sim):
    fa, fm = write_tables(tmp_path, small_sim.counts, small_sim.environment.iloc[::-1])
    data = read_tables(fa, fm)
    assert list(data.counts.index) == list(small_sim.counts.index)
    assert (data.counts.index == data.metadata.index).all()
    pd.testing.assert_frame_equal(data.counts, small_sim.counts, check_dtype=False)
    assert data.counts.dtypes.eq("int64").all()
    assert data.notices == [] and data.removed_samples.empty


def test_shuffling_metadata_does_not_change_result(tmp_path, write_tables, small_sim):
    meta = small_sim.environment
    fa, fm = write_tables(tmp_path, small_sim.counts, meta)
    a = read_tables(fa, fm)
    meta.sample(frac=1, random_state=3).to_csv(fm, sep="\t")
    b = read_tables(fa, fm)
    pd.testing.assert_frame_equal(a.counts, b.counts)
    pd.testing.assert_frame_equal(a.metadata, b.metadata)


def test_reads_csv(tmp_path, write_tables, small_sim):
    fa, fm = write_tables(tmp_path, small_sim.counts, small_sim.environment, suffix=".csv")
    assert read_tables(fa, fm).counts.shape == small_sim.counts.shape


def test_numeric_ids_keep_leading_zeros(tmp_path, write_tables, small_sim):
    counts = small_sim.counts.copy()
    meta = small_sim.environment.copy()
    ids = [f"{i:04d}" for i in range(len(counts))]
    counts.index = meta.index = ids
    fa, fm = write_tables(tmp_path, counts, meta)
    assert list(read_tables(fa, fm).counts.index) == ids


def test_metadata_as_text_when_types_are_not_inferred(tmp_path, write_tables, small_sim):
    _, fm = write_tables(tmp_path, small_sim.counts, small_sim.environment)
    assert pd.api.types.is_numeric_dtype(read_metadata(fm)["ph"])
    assert not pd.api.types.is_numeric_dtype(read_metadata(fm, infer_types=False)["ph"])


@pytest.mark.parametrize("where", ["taxon", "sample", "metadata"])
def test_E001_duplicated_id(tmp_path, write_tables, small_sim, where):
    counts, meta = small_sim.counts.copy(), small_sim.environment.copy()
    if where == "taxon":
        counts.columns = [counts.columns[1], *counts.columns[1:]]
    elif where == "sample":
        counts.index = [counts.index[1], *counts.index[1:]]
    else:
        meta.index = [meta.index[1], *meta.index[1:]]
    fa, fm = write_tables(tmp_path, counts, meta)
    with pytest.raises(DataError, match="E001") as err:
        read_tables(fa, fm)
    assert "S001" in str(err.value) or "T001" in str(err.value)


@pytest.mark.parametrize("bad", ["-3", "", "abc", "inf"])
def test_E002_invalid_value_points_to_row_and_column(tmp_path, write_tables, small_sim, bad):
    fa, fm = write_tables(tmp_path, small_sim.counts, small_sim.environment)
    raw = pd.read_csv(fa, sep="\t", dtype=str, index_col=0, keep_default_na=False)
    raw.loc["T002", "S005"] = bad
    raw.to_csv(fa, sep="\t")
    with pytest.raises(DataError, match="E002") as err:
        read_tables(fa, fm)
    assert "row T002, column S005" in str(err.value)


def test_E003_rejects_proportions(tmp_path, write_tables, small_sim):
    props = small_sim.counts.div(small_sim.counts.sum(axis=1), axis=0)
    fa, fm = write_tables(tmp_path, props, small_sim.environment)
    with pytest.raises(DataError, match="E003") as err:
        read_tables(fa, fm)
    assert "relative abundances" in str(err.value)


def test_E003_absolute_tolerance(tmp_path, write_tables, small_sim):
    counts = small_sim.counts.astype(float)
    counts.iloc[0, 0] = 1520.01
    fa, fm = write_tables(tmp_path, counts, small_sim.environment)
    with pytest.raises(DataError, match="E003"):
        read_tables(fa, fm)


def test_E004_too_few_shared_samples(tmp_path, write_tables, small_sim):
    fa, fm = write_tables(tmp_path, small_sim.counts, small_sim.environment.iloc[:15])
    with pytest.raises(DataError, match="E004"):
        read_tables(fa, fm)


def test_W101_records_unmatched_samples(tmp_path, write_tables, small_sim):
    meta = small_sim.environment.iloc[2:]
    extra = pd.DataFrame({"ph": [1.0], "temperature": [2.0]}, index=["X999"])
    fa, fm = write_tables(tmp_path, small_sim.counts, pd.concat([meta, extra]))
    data = read_tables(fa, fm)
    assert [n.code for n in data.notices] == ["W101"]
    assert set(data.removed_samples.sample_id) == {"S000", "S001", "X999"}
    assert (data.removed_samples.stage == "alignment").all()
    assert len(data.counts) + 2 == len(small_sim.counts)


def test_W102_very_different_depths(tmp_path, write_tables, small_sim):
    counts = small_sim.counts.copy()
    counts.iloc[0] = (counts.iloc[0] // 50).clip(lower=1)
    fa, fm = write_tables(tmp_path, counts, small_sim.environment)
    assert "W102" in [n.code for n in read_tables(fa, fm).notices]


def test_missing_file(tmp_path, write_tables, small_sim):
    _, fm = write_tables(tmp_path, small_sim.counts, small_sim.environment)
    with pytest.raises(FileNotFoundError):
        read_tables(tmp_path / "does_not_exist.tsv", fm)


def test_metadata_cells_are_stripped(tmp_path):
    path = tmp_path / "metadata.tsv"
    path.write_text("sample_id\tbatch\tph\nS1\tE \t 6.5\nS2\tE\t7\nS3\t  \t7.5\n", encoding="utf-8")
    meta = read_metadata(path)
    assert meta["batch"].tolist()[:2] == ["E", "E"]
    assert pd.isna(meta.loc["S3", "batch"])
    assert meta["ph"].dtype == float
