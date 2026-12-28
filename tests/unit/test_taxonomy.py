from __future__ import annotations

import zipfile

import pandas as pd
import pytest

from microtriad.errors import DataError
from microtriad.io import lineage_of, nested_pairs, read_taxonomy, taxon_labels

TSV = (
    "Feature ID\tTaxon\tConfidence\n"
    "asv1\tk__Bacteria; g__Bacillus\t0.9\n"
    "asv2\tk__Bacteria; g__\t0.8\n"
)


def test_tsv_and_qza_give_the_same_lineage(tmp_path):
    (tmp_path / "t.tsv").write_text(TSV)
    with zipfile.ZipFile(tmp_path / "t.qza", "w") as z:
        z.writestr("u-1/metadata.yaml", "type: FeatureData[Taxonomy]\n")
        z.writestr("u-1/data/taxonomy.tsv", TSV)
    a, b = read_taxonomy(tmp_path / "t.tsv"), read_taxonomy(tmp_path / "t.qza")
    pd.testing.assert_series_equal(a, b)
    assert a["asv1"] == "k__Bacteria; g__Bacillus"


def test_labels_use_the_deepest_named_rank_and_domain_prefixes():
    lineage = pd.Series({"asv1": "k__Bacteria; g__Bacillus", "asv2": "k__Bacteria; g__"})
    labels = taxon_labels(["asv1", "asv2", "16S:asv1"], lineage)
    assert labels == {
        "asv1": "Bacillus (asv1)",
        "asv2": "Bacteria (asv2)",
        "16S:asv1": "Bacillus (16S:asv1)",
    }
    species = pd.Series({"a": "k__Bacteria; g__Brachymonas; s__denitrificans"})
    assert taxon_labels(["a"], species) == {"a": "Brachymonas denitrificans (a)"}
    assert lineage_of(["16S:asv1", "x"], lineage) == ["k__Bacteria; g__Bacillus", ""]


def test_labels_of_binomial_species_and_readable_ids():
    lineage = pd.Series(
        {
            "Bacteroides vulgatus": "g__Bacteroides; s__Bacteroides_vulgatus",
            "Proteobacteria bacterium CAG 139": (
                "g__Proteobacteria_unclassified; s__Proteobacteria_bacterium_CAG_139"
            ),
            "f00d1234cafe5678": "g__Escherichia; s__Escherichia coli",
        }
    )
    assert taxon_labels(lineage.index, lineage) == {
        "Bacteroides vulgatus": "Bacteroides vulgatus",
        "Proteobacteria bacterium CAG 139": "Proteobacteria bacterium CAG 139",
        "f00d1234cafe5678": "Escherichia coli (f00d1234)",
    }


def test_bad_taxonomy_files(tmp_path):
    (tmp_path / "dup.tsv").write_text("id\tTaxon\na\tx\na\ty\n")
    with pytest.raises(DataError, match="repeats"):
        read_taxonomy(tmp_path / "dup.tsv")
    with zipfile.ZipFile(tmp_path / "other.qza", "w") as z:
        z.writestr("u-1/data/feature-table.biom", "")
    with pytest.raises(DataError, match="Taxonomy"):
        read_taxonomy(tmp_path / "other.qza")


def test_nested_lineages_are_found_from_ids_or_taxonomy():
    pairs = [
        ("Bacteria;SAR11 clade", "Bacteria;SAR11 clade;Surface 1"),
        ("Bacteria;SAR11 clade;Deep 1", "Bacteria;SAR11 clade;Surface 1"),
        ("Bacteria", "Bacteria;Proteobacteria"),
    ]
    assert nested_pairs(pairs) == [pairs[0]]
    lineage = pd.Series({"x": "k__Bacteria; p__Firmicutes", "y": "k__Bacteria; p__Firmicutes; g__"})
    assert nested_pairs([("x", "y")], lineage) == []
    lineage["y"] = "k__Bacteria; p__Firmicutes; g__Bacillus"
    assert nested_pairs([("x", "y")], lineage) == [("x", "y")]
