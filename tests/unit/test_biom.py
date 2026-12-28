from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microtriad.errors import DataError
from microtriad.io import read_counts

h5py = pytest.importorskip("h5py")

TABLE = pd.DataFrame(
    [[5, 0, 3], [0, 7, 1], [2, 2, 0], [0, 0, 9]],
    index=["t1", "t2", "t3", "t4"],
    columns=["s1", "s2", "s3"],
)


def write_hdf5(path, table=TABLE):
    m = sparse.csr_matrix(table.to_numpy(float))
    with h5py.File(path, "w") as f:
        f.attrs["shape"] = table.shape
        f["observation/ids"] = np.array(table.index, dtype="S")
        f["sample/ids"] = np.array(table.columns, dtype="S")
        f["observation/matrix/data"] = m.data
        f["observation/matrix/indices"] = m.indices
        f["observation/matrix/indptr"] = m.indptr


def expected():
    out = TABLE.T.astype("int64")
    out.index.name, out.columns.name = "sample_id", "taxon_id"
    return out


def test_hdf5_biom_matches_the_tsv(tmp_path):
    write_hdf5(tmp_path / "t.biom")
    TABLE.rename_axis("feature_id").to_csv(tmp_path / "t.tsv", sep="\t")
    pd.testing.assert_frame_equal(read_counts(tmp_path / "t.biom"), expected())
    pd.testing.assert_frame_equal(read_counts(tmp_path / "t.tsv"), expected())


@pytest.mark.parametrize("matrix_type", ["sparse", "dense"])
def test_json_biom(tmp_path, matrix_type):
    rows, cols = np.nonzero(TABLE.to_numpy())
    data = (
        [[int(r), int(c), int(TABLE.iat[r, c])] for r, c in zip(rows, cols, strict=True)]
        if matrix_type == "sparse"
        else TABLE.to_numpy().tolist()
    )
    doc = {
        "format": "Biological Observation Matrix 1.0.0",
        "rows": [{"id": t, "metadata": None} for t in TABLE.index],
        "columns": [{"id": s, "metadata": None} for s in TABLE.columns],
        "matrix_type": matrix_type,
        "shape": list(TABLE.shape),
        "data": data,
    }
    (tmp_path / "t.biom").write_text(json.dumps(doc))
    pd.testing.assert_frame_equal(read_counts(tmp_path / "t.biom"), expected())


def write_qza(path, kind="FeatureTable[Frequency]"):
    biom = path.with_suffix(".inner.biom")
    write_hdf5(biom)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "abc-123/metadata.yaml", f"uuid: abc-123\ntype: {kind}\nformat: BIOMV210DirFmt\n"
        )
        z.write(biom, "abc-123/data/feature-table.biom")


def test_qza_reads_the_feature_table_and_rejects_other_types(tmp_path):
    write_qza(tmp_path / "t.qza")
    pd.testing.assert_frame_equal(read_counts(tmp_path / "t.qza"), expected())
    write_qza(tmp_path / "r.qza", "FeatureTable[RelativeFrequency]")
    with pytest.raises(DataError, match="not a feature table of counts"):
        read_counts(tmp_path / "r.qza")
    (tmp_path / "bad.qza").write_text("not a zip")
    with pytest.raises(DataError, match="not a QIIME 2 artifact"):
        read_counts(tmp_path / "bad.qza")


def test_non_integer_biom_is_rejected(tmp_path):
    write_hdf5(tmp_path / "f.biom", TABLE / 7)
    with pytest.raises(DataError, match="E003"):
        read_counts(tmp_path / "f.biom")


def test_qiime2_metadata_directives_are_skipped(tmp_path):
    from microtriad.io import read_metadata

    (tmp_path / "m.tsv").write_text(
        "sample-id\tph\tsite\n#q2:types\tnumeric\tcategorical\n# a comment\ts1\tx\n"
        "s1\t7.1\ta\ns2\t6.5\tb\n"
    )
    meta = read_metadata(tmp_path / "m.tsv")
    assert list(meta.index) == ["s1", "s2"]
    assert meta["ph"].dtype.kind == "f"
