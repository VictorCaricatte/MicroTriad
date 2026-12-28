from __future__ import annotations

import importlib.util

import pandas as pd
import pytest

from microtriad.config import load_config
from microtriad.errors import ConfigError, DataError
from microtriad.io import taxon_labels
from microtriad.q2.adapter import dictionary_for, run_from_frames
from microtriad.simulate import simulate


def test_dictionary_from_column_types():
    sim = simulate(n=30, p=10, edges=5, responders=4, seed=0)
    meta = sim.environment.assign(site=["a", "b", "c"] * 10, plot=list(range(30)))
    d = dictionary_for(meta, ["ph", "site"], block="plot")
    assert d["ph"] == {"role": "environment", "type": "continuous"}
    assert d["site"] == {"role": "environment", "type": "categorical"}
    assert d["temperature"] == {"role": "environment", "type": "continuous"}
    assert d["plot"] == {"role": "block", "type": "categorical"}
    assert dictionary_for(meta, ["ph"])["site"]["role"] == "group"


def test_run_from_frames_writes_the_visualization(tmp_path):
    sim = simulate(n=60, seed=0)
    folder = run_from_frames(
        tmp_path,
        sim.counts,
        sim.environment,
        ["ph", "temperature"],
        n_subsamples=10,
        profile="quick",
    )
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / "report.html").is_file()
    assert (folder / "05_network" / "edges.tsv").is_file()
    cfg = load_config(folder / "config_used.yaml")
    assert cfg.network.condition_on == ["ph", "temperature"]
    with pytest.raises(ConfigError, match="C002"):
        run_from_frames(tmp_path / "x", sim.counts, sim.environment, ["salinity"])


@pytest.mark.skipif(importlib.util.find_spec("qiime2") is None, reason="needs QIIME 2")
def test_plugin_registers():  # pragma: no cover - only inside a QIIME 2 environment
    from microtriad.q2.plugin_setup import plugin

    assert "network" in plugin.visualizers


@pytest.mark.skipif(importlib.util.find_spec("qiime2") is None, reason="needs QIIME 2")
def test_plugin_runs_with_artifacts_and_a_tree(tmp_path):  # pragma: no cover - QIIME 2 only
    import io

    import qiime2
    import skbio
    from qiime2.plugins import microtriad as q2_microtriad

    sim = simulate(n=60, p=12, edges=6, responders=4, seed=5)
    taxa = list(sim.counts.columns)
    tree = skbio.TreeNode.read(io.StringIO("(" + ",".join(f"{t}:1.0" for t in taxa) + ");"))
    table = qiime2.Artifact.import_data("FeatureTable[Frequency]", sim.counts.astype(float))
    phylogeny = qiime2.Artifact.import_data("Phylogeny[Rooted]", tree)
    meta = sim.environment.assign(treatment=["a", "b"] * 30).rename_axis("sample-id")
    (viz,) = q2_microtriad.visualizers.network(
        tables=[table],
        phylogeny=phylogeny,
        metadata=qiime2.Metadata(meta),
        condition_on=["ph"],
        n_subsamples=10,
        profile="quick",
        beta_metrics=["weighted_unifrac"],
        differential_group="treatment",
        differential_reference="a",
    )
    viz.export_data(tmp_path)
    assert list(tmp_path.rglob("permanova_weighted_unifrac.tsv"))
    assert list(tmp_path.rglob("differential_consensus.tsv"))


def test_several_tables_become_domains_and_taxonomy_names_features(tmp_path):
    sim = simulate(n=60, p=30, edges=15, responders=6, domains=3, seed=2)
    labels = sim.domains.to_numpy()
    tables = {}
    for d in dict.fromkeys(labels):
        part = sim.counts.loc[:, labels == d]
        tables[str(d)] = part.set_axis([f"{d}_{c}" for c in part.columns], axis=1)
    lineage = pd.Series(
        {f: f"d__Bacteria; g__Genus{k}" for t in tables.values() for k, f in enumerate(t)}
    )
    folder = run_from_frames(
        tmp_path,
        tables,
        sim.environment,
        ["ph"],
        taxonomy=lineage,
        n_subsamples=10,
        profile="quick",
    )
    cfg = load_config(folder / "config_used.yaml")
    assert isinstance(cfg.inputs.abundance, dict) and len(cfg.inputs.abundance) == 3
    edges = pd.read_csv(folder / "05_network" / "edges.tsv", sep="\t")
    assert edges["label_a"].str.contains("Genus").all()
    assert edges["taxon_a"].str.contains(":").all()
    nodes = pd.read_csv(folder / "05_network" / "nodes.tsv", sep="\t")
    assert nodes["taxonomy"].str.startswith("d__Bacteria").all()
    with pytest.raises(DataError, match="E003"):
        run_from_frames(tmp_path / "y", sim.counts / 3, sim.environment, ["ph"])


def test_dates_technical_columns_and_options_reach_the_project(tmp_path):
    sim = simulate(n=40, p=12, edges=5, responders=4, seed=3)
    days = pd.date_range("2020-01-01", periods=40, freq="7D").strftime("%Y-%m-%d")
    meta = sim.environment.assign(sampled=list(days), batch=["x", "y"] * 20)
    d = dictionary_for(meta, ["ph"], technical=["batch"])
    assert d["sampled"] == {"role": "time", "type": "date"}
    assert d["batch"]["role"] == "technical"
    folder = run_from_frames(
        tmp_path,
        sim.counts,
        meta,
        ["ph"],
        n_subsamples=10,
        profile="quick",
        fdr_null_sets=0,
        technical=["batch"],
        response="spline",
        high_threshold=0.7,
        low_threshold=0.2,
    )
    cfg = load_config(folder / "config_used.yaml")
    assert cfg.network.response == "spline"
    assert (cfg.network.high_threshold, cfg.network.low_threshold) == (0.7, 0.2)
    written = pd.read_csv(tmp_path / "microtriad_project" / "data" / "metadata.tsv", sep="\t")
    assert written["sampled"].iloc[0] == "01-01-2020"
    manifest = (folder / "manifest.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in manifest and "Users" not in manifest


def test_taxon_labels_skip_uninformative_ranks():
    lineage = pd.Series({"abc123456": "d__Bacteria; p__Proteo; g__uncultured", "zz": ""})
    labels = taxon_labels(["abc123456", "zz", "missing"], lineage)
    assert labels["abc123456"] == "Proteo (abc123456)"
    assert labels["zz"].startswith("Unassigned")


def test_plugin_options_reach_every_analysis(tmp_path):
    sim = simulate(n=60, p=12, edges=6, responders=4, seed=4)
    meta = sim.environment.assign(treatment=["a", "b"] * 30)
    taxa = list(sim.counts.columns)
    newick = "(" + ",".join(f"{t}:1.0" for t in taxa) + ");"
    folder = run_from_frames(
        tmp_path,
        sim.counts,
        meta,
        ["ph"],
        n_subsamples=10,
        profile="quick",
        tree=newick,
        beta_metrics=["weighted_unifrac", "unweighted_unifrac"],
        beta_terms=["ph", "treatment"],
        coverage=0.9,
        target_fdr=0.2,
        fdr_null_sets=2,
        knockoff=True,
        differential_network_group="treatment",
        differential_group="treatment",
        differential_reference="a",
        niche_variables=["ph"],
        prediction_targets=["temperature"],
        prediction_covariates=["ph"],
    )
    cfg = load_config(folder / "config_used.yaml")
    assert cfg.inputs.tree is not None and cfg.beta.terms == ["ph", "treatment"]
    assert cfg.diversity.coverage == 0.9 and cfg.knockoff.enabled
    assert cfg.differential.group == "treatment" and cfg.prediction.targets == ["temperature"]
    for name in (
        "03_diversity/alpha_coverage.tsv",
        "03_diversity/beta/permanova_weighted_unifrac.tsv",
        "04_differential/differential_consensus.tsv",
        "05_network/knockoff_edges.tsv",
        "05_network/differential_network.tsv",
        "09_niche/niche.tsv",
        "10_prediction/prediction.tsv",
    ):
        assert (folder / name).is_file(), name
    assert not (folder / "03_diversity/beta/permanova_unweighted_unifrac.tsv").exists()
    assert "W314" in (folder / "manifest.json").read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="C002"):
        run_from_frames(tmp_path / "z", sim.counts, meta, ["ph"], differential_group="site")
