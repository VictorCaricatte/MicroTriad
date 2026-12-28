from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microtriad.config import load_config
from microtriad.errors import ConfigError
from microtriad.network import EDGE_COLUMNS
from microtriad.pipeline import run
from microtriad.report import sha256, write_results


def _write(result, config_path):
    now = datetime(2026, 12, 22, 21, 10).astimezone()
    return write_results(result, config_path=config_path, started=now, finished=now)


def test_full_run_writes_the_result_folder(project):
    cfg = load_config(project)
    result = run(cfg)
    out = _write(result, project)
    assert out.name == "22-12-2026_test"
    expected = [
        "manifest.json",
        "config_used.yaml",
        "01_validation/validation.json",
        "01_validation/removed_samples.tsv",
        "02_qc/qc_samples.tsv",
        "02_qc/qc_taxa.tsv",
        "03_diversity/alpha.tsv",
        "05_network/edges.tsv",
        "05_network/nodes.tsv",
        "05_network/stability_curve.tsv",
        "05_network/network.graphml",
        "figures/network.svg",
        "figures/frequency_scatter.svg",
        "figures/stability_curve.svg",
        "figures/edge_classes.svg",
        "figures/network.png",
        "figures/frequency_scatter.png",
        "figures/stability_curve.png",
        "figures/edge_classes.png",
        "report.html",
        "logs/run.log",
    ]
    for name in expected:
        assert (out / name).is_file(), name
    edges = pd.read_csv(out / "05_network" / "edges.tsv", sep="\t")
    assert list(edges.columns) == EDGE_COLUMNS
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    hashes = {e["file"]: e["sha256"] for e in manifest["inputs"]}
    assert hashes["data/abundance.tsv"] == sha256(cfg.inputs.abundance)
    assert all(not Path(f).is_absolute() for f in hashes)
    used = (out / "config_used.yaml").read_text(encoding="utf-8")
    assert str(project.parent) not in used
    assert manifest["seed"] == 42
    assert manifest["samples"]["in_network"] == 80
    assert set(manifest["environment"]["packages"]) >= {"numpy", "pandas", "scikit-learn"}


def test_report_follows_the_specified_order_and_graphml_matches_edges(project):
    import xml.etree.ElementTree as ET

    out = _write(run(load_config(project)), project)
    html = (out / "report.html").read_text(encoding="utf-8")
    headings = [
        "1. Key findings",
        "2. Notices that limit interpretation",
        "3. Data used and removed",
        "4. Diversity and environment",
        "5. Network and edge classes",
        "6. Function and modules",
        "7. Methods",
    ]
    positions = [html.index(h) for h in headings]
    assert positions == sorted(positions)
    assert html.index("W202") < html.index("<svg")
    assert "http://" not in html.replace("http://www.w3.org", "")
    assert html.count("interaction") == html.count("not ecological interactions") > 0
    edges = pd.read_csv(out / "05_network" / "edges.tsv", sep="\t")
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    root = ET.parse(out / "05_network" / "network.graphml").getroot()
    graph_edges = root.findall("g:graph/g:edge", ns)
    assert len(graph_edges) == len(edges)
    nodes = {n.get("id") for n in root.findall("g:graph/g:node", ns)}
    assert set(edges.taxon_a) | set(edges.taxon_b) <= nodes


def test_output_folder_is_never_overwritten(project):
    result = run(load_config(project), only="diversity")
    first, second = _write(result, project), _write(result, project)
    assert first != second and second.name == "22-12-2026_test_2"


def test_rerun_from_config_used_reproduces_tables(project):
    first = _write(run(load_config(project)), project)
    again = run(load_config(first / "config_used.yaml"))
    pd.testing.assert_frame_equal(
        pd.read_csv(first / "05_network" / "edges.tsv", sep="\t"),
        again.network.edges.round(6).astype({"sign": "float64"}),
        check_exact=False,
    )


def test_only_one_stage(project):
    cfg = load_config(project)
    div = run(cfg, only="diversity")
    assert div.alpha is not None and div.network is None
    net = run(cfg, only="network")
    assert net.alpha is None and net.network is not None


def test_alpha_uses_taxa_removed_by_the_prevalence_filter(project):
    result = run(load_config(project), only="diversity")
    richness = result.alpha["q0"]
    observed = (result.data.counts > 0).sum(axis=1)
    pd.testing.assert_series_equal(richness, observed.astype(float), check_names=False)


def test_W107_samples_without_environment_are_left_out(project):
    meta_path = project.parent / "data" / "metadata.tsv"
    meta = pd.read_csv(meta_path, sep="\t", dtype=str, index_col=0)
    meta.loc[meta.index[:3], "ph"] = np.nan
    meta.to_csv(meta_path, sep="\t")
    result = run(load_config(project), only="network")
    assert "W107" in [n.code for n in result.notices]
    removed = result.data.removed_samples
    assert set(removed.loc[removed.stage == "network", "sample_id"]) == set(meta.index[:3])
    assert result.network.params["n_samples_in_network"] == 77


def test_depth_filter_is_recorded(project, edit_yaml):
    counts = pd.read_csv(project.parent / "data" / "abundance.tsv", sep="\t", index_col=0)
    threshold = int(counts.sum(axis=0).sort_values().iloc[5])
    edit_yaml(project, lambda c: c["preprocessing"].update(min_depth=threshold))
    result = run(load_config(project), only="diversity")
    removed = result.data.removed_samples
    assert (removed.stage == "qc").sum() == 5
    assert len(result.data.counts) == 75
    assert result.qc_samples["kept"].sum() == 75


@pytest.mark.parametrize(
    ("variables", "code"),
    [(["salinity"], "C002"), (["site"], "C003"), (["treatment"], "C003")],
)
def test_conditioning_variables_are_checked(project, edit_yaml, variables, code):
    edit_yaml(project, lambda c: c["network"].update(condition_on=variables))
    with pytest.raises(ConfigError, match=code):
        run(load_config(project), only="network")


def test_spline_response_runs_and_is_recorded(project, edit_yaml):
    edit_yaml(project, lambda c: c["network"].update(response="spline", spline_df=3))
    result = run(load_config(project), only="network")
    assert result.network is not None
    params = result.network.params
    assert params["response"] == "spline" and params["spline_df"] == 3
    assert params["environment_terms"] == 2 * 3


def test_measurement_error_from_the_dictionary_reaches_the_network(project):
    dictionary = project.parent / "data" / "dictionary.yaml"
    text = dictionary.read_text(encoding="utf-8")
    assert 'unit: "pH", min: -10, max: 10}' in text
    dictionary.write_text(
        text.replace(
            'unit: "pH", min: -10, max: 10}', 'unit: "pH", min: -10, max: 10, error_sd: 0.3}'
        ),
        encoding="utf-8",
    )
    result = run(load_config(project), only="network")
    assert result.network is not None
    assert result.network.params["measurement_error_corrected"] is True
    assert result.network.params["latent_factors_requested"] == "auto"


def test_categorical_environment_is_conditioned_on(project, edit_yaml):
    dictionary = project.parent / "data" / "dictionary.yaml"
    text = dictionary.read_text(encoding="utf-8")
    dictionary.write_text(
        text.replace("site:        {role: block,", "site:        {role: environment,"),
        encoding="utf-8",
    )
    edit_yaml(project, lambda c: c["network"].update(condition_on=["ph", "temperature", "site"]))
    result = run(load_config(project), only="network")
    assert result.network is not None
    params = result.network.params
    assert params["covariate_terms"] == 3
    assert set(params["categorical_references"]) == {"site"}


def test_dates_cannot_be_conditioned_on(project, edit_yaml):
    dictionary = project.parent / "data" / "dictionary.yaml"
    with dictionary.open("a", encoding="utf-8") as fh:
        fh.write("  sampled:     {role: environment, type: date}\n")
    edit_yaml(project, lambda c: c["network"].update(condition_on=["ph", "sampled"]))
    with pytest.raises(ConfigError, match=r"C003.*sampled"):
        run(load_config(project), only="network")


def test_two_domains_end_to_end(project, edit_yaml):
    data = project.parent / "data"
    table = pd.read_csv(data / "abundance.tsv", sep="\t", index_col=0)
    half = len(table) // 2
    table.iloc[:half].to_csv(data / "16S.tsv", sep="\t")
    table.iloc[half:].to_csv(data / "ITS.tsv", sep="\t")

    def two(cfg):
        cfg["inputs"]["abundance"] = {"16S": "data/16S.tsv", "ITS": "data/ITS.tsv"}

    edit_yaml(project, two)
    result = run(load_config(project))
    out = _write(result, project)
    edges = pd.read_csv(out / "05_network" / "edges.tsv", sep="\t")
    assert {"domain_a", "domain_b"} <= set(edges.columns)
    assert edges.taxon_a.str.contains(":").all()
    alpha = pd.read_csv(out / "03_diversity" / "alpha.tsv", sep="\t", index_col=0)
    assert {"16S:q0", "ITS:q0"} <= set(alpha.columns)
    qc = pd.read_csv(out / "02_qc" / "qc_samples.tsv", sep="\t", index_col=0)
    assert {"depth_16S", "depth_ITS"} <= set(qc.columns)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["inputs"]) == 5
    assert "Edges by domain pair" in (out / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("formats", [["png"], ["svg"]])
def test_figure_formats_follow_the_config(project, edit_yaml, formats):
    edit_yaml(project, lambda c: c["report"].update(figure_formats=formats, png_dpi=100))
    out = _write(run(load_config(project)), project)
    files = {p.suffix for p in (out / "figures").iterdir()}
    assert files == {f".{formats[0]}"}
    if formats == ["png"]:
        png = (out / "figures" / "network.png").read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert "<svg" in (out / "report.html").read_text(encoding="utf-8")


def test_report_section_rejects_unknown_formats(project, edit_yaml):
    edit_yaml(project, lambda c: c["report"].update(figure_formats=["gif"]))
    with pytest.raises(ConfigError):
        load_config(project)
