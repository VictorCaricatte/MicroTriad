from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from microtriad.config import load_config
from microtriad.pipeline import run
from microtriad.report import write_results


def _write(result, config_path):
    # Same fixed time as test_pipeline.py, so the folder name is predictable.
    now = datetime(2026, 12, 22, 21, 10).astimezone()
    return write_results(result, config_path=config_path, started=now, finished=now)


def _add_controls_and_functions(project):
    data = project.parent / "data"
    counts = pd.read_csv(data / "abundance.tsv", sep="\t", index_col=0)
    meta = pd.read_csv(data / "metadata.tsv", sep="\t", index_col=0)
    rng = np.random.default_rng(3)
    taxa = counts.index
    contaminant = taxa[0]
    for k in range(6):
        column = rng.poisson(2, len(taxa))
        column[0] = 900
        counts[f"blank{k}"] = column
    counts.loc[contaminant, meta.index] = rng.poisson(30, len(meta)) * (rng.random(len(meta)) < 0.2)
    meta["is_control"] = "no"
    controls = pd.DataFrame(index=[f"blank{k}" for k in range(6)], columns=meta.columns)
    controls["is_control"] = "yes"
    meta = pd.concat([meta, controls])
    meta.index.name = "sample_id"
    counts.to_csv(data / "abundance.tsv", sep="\t")
    meta.to_csv(data / "metadata.tsv", sep="\t")
    dictionary = yaml.safe_load((data / "dictionary.yaml").read_text(encoding="utf-8"))
    dictionary["variables"]["is_control"] = {"role": "technical", "type": "categorical"}
    (data / "dictionary.yaml").write_text(yaml.safe_dump(dictionary), encoding="utf-8")

    samples = [s for s in counts.columns if not s.startswith("blank")]
    rows = []
    for f in range(6):
        carriers = taxa[1 + 2 * f : 3 + 2 * f]
        for t in carriers:
            for s in samples:
                rows.append((f"F{f}", t, s, float(counts.loc[t, s]) * (f + 1)))
        for s in samples:
            rows.append((f"F{f}", "unclassified", s, 5.0))
    pd.DataFrame(rows, columns=["function", "taxon", "sample", "value"]).to_csv(
        data / "functions.tsv", sep="\t", index=False
    )
    cfg = yaml.safe_load(project.read_text(encoding="utf-8"))
    cfg["inputs"]["functions"] = "data/functions.tsv"
    cfg["contaminants"] = {"enabled": True, "control_column": "is_control"}
    cfg["function"] = {"n_permutations": 99}
    cfg["beta"] = {"terms": ["ph", "treatment"], "permutations": 99}
    cfg["differential"] = {"group": "treatment", "reference": "control", "mc_samples": 16}
    cfg["network"]["target_fdr"] = 0.2
    cfg["knockoff"] = {"enabled": True, "target_fdr": 0.2}
    cfg["differential_network"] = {"group": "treatment", "n_subsamples": 10, "n_permutations": 20}
    cfg["niche"] = {"variables": ["ph"], "n_permutations": 99, "n_bootstrap": 20}
    cfg["prediction"] = {"targets": ["ph"], "models": ["elastic_net"], "n_bootstrap": 100}
    project.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return contaminant


def test_contaminants_modules_and_function_reach_the_results(project):
    contaminant = _add_controls_and_functions(project)
    cfg = load_config(project)
    result = run(cfg)
    removed = result.data.removed_samples
    assert (removed["reason"] == "negative control").sum() == 6
    table = result.tables["02_qc/contaminants.tsv"]
    assert table.set_index("taxon").loc[contaminant, "contaminant"]
    assert "contaminant" in result.network.edges
    out = _write(result, project)
    for name in (
        "02_qc/contaminants.tsv",
        "06_modules/modules.tsv",
        "06_modules/centrality.tsv",
        "06_modules/modularity_test.tsv",
        "06_modules/fragility_summary.tsv",
        "08_function/taxon_function.tsv",
        "08_function/redundancy.tsv",
        "04_differential/differential.tsv",
        "04_differential/differential_consensus.tsv",
        "04_differential/differential_removed.tsv",
        "03_diversity/alpha_coverage.tsv",
        "03_diversity/beta/distance_aitchison.tsv",
        "03_diversity/beta/permanova_bray_curtis.tsv",
        "03_diversity/beta/dispersion_aitchison.tsv",
        "03_diversity/beta/pcoa_aitchison.tsv",
        "03_diversity/beta/dbrda_aitchison.tsv",
        "05_network/knockoff_edges.tsv",
        "05_network/differential_network.tsv",
        "09_niche/niche.tsv",
        "09_niche/niche_curves.tsv",
        "10_prediction/prediction.tsv",
        "10_prediction/prediction_folds.tsv",
        "10_prediction/prediction_importance.tsv",
    ):
        assert (out / name).is_file(), name
    links = pd.read_csv(out / "08_function" / "taxon_function.tsv", sep="\t")
    assert links["carrier"].any()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "modules" in manifest["analyses"]
    assert any(i["file"] == "data/functions.tsv" for i in manifest["inputs"])
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Modules" in html and "Contaminants" in html and "Taxa and functions" in html
    assert "Differential abundance (consensus)" in html and "Beta diversity" in html
    assert "Niche curves" in html and "Prediction of the environment" in html
    assert "Knockoff filter" in html and "Differential network" in html
    edges = pd.read_csv(out / "05_network" / "edges.tsv", sep="\t")
    assert {"knockoff", "within_target_fdr"} <= set(edges.columns)
    assert any(n.code == "W214" for n in result.notices)
    assert "PERMANOVA (Anderson, 2001)" in html and "penalized splines" in html


def test_function_layer_leaves_out_samples_with_missing_environment(project):
    from microtriad.analyses import function_stage

    _add_controls_and_functions(project)
    data = project.parent / "data"
    meta = pd.read_csv(data / "metadata.tsv", sep="\t", index_col=0)
    real = [s for s in meta.index if not str(s).startswith("blank")]
    meta.loc[real[:3], "ph"] = np.nan
    meta.to_csv(data / "metadata.tsv", sep="\t")
    cfg = load_config(project)
    counts = pd.read_csv(data / "abundance.tsv", sep="\t", index_col=0).T[
        lambda d: d.index.isin(real)
    ]
    tables, notices, _ = function_stage(
        cfg, counts, meta, None, lambda _name, f: f(), lambda _name, f: f()
    )
    assert not tables["08_function/taxon_function.tsv"].empty
    w107 = [n for n in notices if n.code == "W107"]
    assert len(w107) == 1 and w107[0].message.startswith("function: 3 sample(s)")
    assert not [n for n in notices if n.code == "W310"]
