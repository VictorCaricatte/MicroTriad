from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Sequence
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from microtriad.config import Config
from microtriad.io import lineage_of, taxon_labels
from microtriad.network import CONDITIONAL
from microtriad.pipeline import PlanResult, RunResult
from microtriad.report.figures import figure_specs, render
from microtriad.report.graphml import to_graphml
from microtriad.report.html import render_report

PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "matplotlib",
    "pydantic",
    "pyyaml",
    "typer",
    "h5py",
    "python-igraph",
    "threadpoolctl",
]
FLOAT_FORMAT = "%.6g"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    out = {}
    for name in ["microtriad", *PACKAGES]:
        try:
            out[name] = version(name)
        except PackageNotFoundError:  # pragma: no cover
            out[name] = "not installed"
    return out


def _relative(path: Path | str, base: Path) -> str:
    try:
        return Path(os.path.relpath(Path(path), base)).as_posix()
    except ValueError:
        return Path(path).as_posix()


def portable_config(cfg: Config, base: Path) -> dict[str, Any]:
    used = cfg.model_dump(mode="json")
    for key, value in used["inputs"].items():
        if isinstance(value, dict):
            used["inputs"][key] = {k: _relative(v, base) for k, v in value.items()}
        elif isinstance(value, str) and key != "value_type" and Path(value).is_absolute():
            used["inputs"][key] = _relative(value, base)
    used["output"] = _relative(used["output"], base)
    return used


def result_dir(base: Path, project: str, when: datetime) -> Path:
    stem = f"{when:%d-%m-%Y}_{project}"
    candidate = base / stem
    n = 2
    while candidate.exists():
        candidate = base / f"{stem}_{n}"
        n += 1
    return candidate


def _tsv(df: pd.DataFrame, path: Path, *, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=index, float_format=FLOAT_FORMAT)


def _json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _abundance_files(cfg: Config) -> list[Path]:
    a = cfg.inputs.abundance
    return list(a.values()) if isinstance(a, dict) else [a]


def _input_files(cfg: Config, config_path: Path) -> list[Path]:
    files = [config_path, *_abundance_files(cfg), cfg.inputs.metadata, cfg.inputs.dictionary]
    extra = [
        p for p in (cfg.inputs.taxonomy, cfg.inputs.tree, cfg.inputs.functions) if p is not None
    ]
    return files + extra


def _with_domains(
    edges: pd.DataFrame, domains: pd.Series | None, labels: dict[str, str] | None = None
) -> pd.DataFrame:
    if domains is None and labels is None:
        return edges
    out = edges.copy()
    if domains is not None:
        out["domain_a"] = domains.reindex(out["taxon_a"]).to_numpy()
        out["domain_b"] = domains.reindex(out["taxon_b"]).to_numpy()
    if labels is not None:
        out["label_a"] = [labels.get(str(t), str(t)) for t in out["taxon_a"]]
        out["label_b"] = [labels.get(str(t), str(t)) for t in out["taxon_b"]]
    return out


def _labels(result: RunResult) -> dict[str, str] | None:
    if result.taxonomy is None:
        return None
    return taxon_labels(result.qc_taxa.index, result.taxonomy)


def _nodes(result: RunResult) -> pd.DataFrame:
    assert result.network is not None
    edges = result.network.edges
    taxa = result.qc_taxa.index[result.qc_taxa["in_network"].to_numpy(dtype=bool)]
    ends = pd.concat(
        [
            edges[["taxon_a", "edge_class"]].set_axis(["taxon", "edge_class"], axis=1),
            edges[["taxon_b", "edge_class"]].set_axis(["taxon", "edge_class"], axis=1),
        ]
    )
    degree_all = ends["taxon"].value_counts()
    degree_cond = ends.loc[ends["edge_class"] == CONDITIONAL, "taxon"].value_counts()
    nodes = pd.DataFrame(index=pd.Index(taxa, name="taxon_id"))
    nodes["prevalence"] = result.qc_taxa.loc[taxa, "prevalence"]
    nodes["degree_conditional"] = degree_cond.reindex(taxa).fillna(0).astype(int).to_numpy()
    nodes["degree_any_class"] = degree_all.reindex(taxa).fillna(0).astype(int).to_numpy()
    if result.data.domains is not None:
        nodes["domain"] = result.data.domains.reindex(taxa).to_numpy()
    if result.taxonomy is not None:
        labels = taxon_labels(taxa, result.taxonomy)
        nodes["label"] = [labels[str(t)] for t in taxa]
        nodes["taxonomy"] = lineage_of(taxa, result.taxonomy)
    return nodes


def write_results(
    result: RunResult,
    *,
    config_path: Path,
    started: datetime,
    finished: datetime,
) -> Path:
    cfg = result.config
    out = result_dir(cfg.output, cfg.project, started)
    out.mkdir(parents=True)

    val = result.validation
    variables = {
        name: {
            **spec.model_dump(exclude_none=True),
            "missing": int(val.data.metadata[name].isna().sum()),
        }
        for name, spec in val.dictionary.variables.items()
        if name in val.data.metadata.columns
    }
    _json(
        {
            "samples_read": val.n_samples_read,
            "taxa_read": val.n_taxa_read,
            "samples_aligned": len(val.data.counts),
            "variables": variables,
            "excluded_variables": val.typed.excluded,
            "blocked_contrasts": val.typed.blocked_contrasts,
            "notices": [str(n) for n in val.data.notices],
        },
        out / "01_validation" / "validation.json",
    )
    _tsv(result.data.removed_samples, out / "01_validation" / "removed_samples.tsv", index=False)

    _tsv(result.qc_samples, out / "02_qc" / "qc_samples.tsv")
    _tsv(result.qc_taxa, out / "02_qc" / "qc_taxa.tsv")

    if result.alpha is not None:
        _tsv(result.alpha, out / "03_diversity" / "alpha.tsv")

    if result.network is not None:
        net = result.network
        domains = result.data.domains
        labels = _labels(result)
        _tsv(
            _with_domains(net.edges, domains, labels),
            out / "05_network" / "edges.tsv",
            index=False,
        )
        _tsv(_nodes(result), out / "05_network" / "nodes.tsv")
        curve = pd.DataFrame(
            {
                "lambda": net.marginal.lambdas,
                "instability_marginal": net.marginal.instability,
                "instability_conditional": net.conditional.instability,
            }
        )
        if net.latent is not None:
            curve["instability_latent"] = net.latent.instability
        _tsv(curve, out / "05_network" / "stability_curve.tsv", index=False)
        if net.attribution is not None:
            _tsv(net.attribution, out / "05_network" / "attribution.tsv", index=False)
        if net.factors is not None:
            _tsv(net.factors, out / "05_network" / "latent_factors.tsv", index=False)
        if net.sensitivity is not None:
            _tsv(net.sensitivity, out / "05_network" / "sensitivity.tsv", index=False)
        if net.evidence is not None:
            evidence = _with_domains(net.evidence, domains, labels)
            _tsv(evidence, out / "05_network" / "evidence.tsv", index=False)
        if net.gradient is not None and net.gradient_frequencies is not None:
            _tsv(net.gradient, out / "05_network" / "gradient_edges.tsv", index=False)
            _tsv(
                net.gradient_frequencies,
                out / "05_network" / "gradient_frequencies.tsv",
                index=False,
            )
        graph_edges = net.evidence if net.evidence is not None else net.edges
        (out / "05_network" / "network.graphml").write_text(
            to_graphml(
                _nodes(result),
                _with_domains(graph_edges, domains, labels).drop(
                    columns=["reason"], errors="ignore"
                ),
            ),
            encoding="utf-8",
        )
        taxa = [str(t) for t in result.qc_taxa.index[result.qc_taxa["in_network"].astype(bool)]]
        specs = figure_specs(net, taxa, seed=cfg.seed, labels=labels)
        figures = {k: str(v) for k, v in render(specs, "svg").items()}
        (out / "figures").mkdir()
        _write_figures(
            out / "figures", specs, figures, cfg.report.figure_formats, cfg.report.png_dpi
        )
    else:
        figures = {}

    for relative, table in result.tables.items():
        _tsv(table, out / relative, index=not isinstance(table.index, pd.RangeIndex))

    used = portable_config(cfg, out)
    (out / "config_used.yaml").write_text(
        yaml.safe_dump(used, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    log_lines = [f"started: {started.isoformat(timespec='seconds')}", *result.log]
    log_lines += [f"notice {n}" for n in result.notices]
    log_lines.append(f"finished: {finished.isoformat(timespec='seconds')}")
    (out / "logs").mkdir()
    (out / "logs" / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    inputs = _input_files(cfg, config_path)
    network = result.network
    manifest = {
        "microtriad_version": package_versions()["microtriad"],
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "seed": cfg.seed,
        "inputs": [{"file": _relative(p, config_path.parent), "sha256": sha256(p)} for p in inputs],
        "samples": {
            "read": val.n_samples_read,
            "aligned": len(val.data.counts),
            "after_qc": len(result.data.counts),
            "in_network": None if network is None else network.params["n_samples_in_network"],
        },
        "taxa": {
            "read": val.n_taxa_read,
            "in_network": None if network is None else network.params["n_taxa_in_network"],
        },
        "network": None
        if network is None
        else {
            k: (float(v) if isinstance(v, np.floating) else v) for k, v in network.params.items()
        },
        "edge_classes": None
        if network is None
        else network.edges["edge_class"].value_counts().to_dict(),
        "analyses": result.params,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "notices": [{"code": n.code, "message": n.message} for n in result.notices],
    }
    _json(manifest, out / "manifest.json")
    (out / "report.html").write_text(
        render_report(
            result,
            manifest,
            figures,
            when=f"{started:%d-%m-%Y %H:%M}",
            labels=_labels(result),
            nodes=_nodes(result) if result.network is not None else None,
        ),
        encoding="utf-8",
    )
    return out


def _write_figures(
    folder: Path, specs: dict, svgs: dict[str, str], formats: Sequence[str], dpi: int
) -> None:
    if "svg" in formats:
        for name, text in svgs.items():
            (folder / f"{name}.svg").write_text(text, encoding="utf-8")
    if "png" in formats:
        for name, data in render(specs, "png", dpi=dpi).items():
            (folder / f"{name}.png").write_bytes(bytes(data))  # type: ignore[arg-type]


def plan_chart(summary: pd.DataFrame) -> str:
    return str(render({"plan": plan_spec(summary)}, "svg")["plan"])


def _scenario_key(depth: float, gradient: float) -> str:
    return f"plan_depth{depth:g}_gradient{gradient:g}"


def plan_specs(summary: pd.DataFrame) -> dict:
    combos = summary[["depth_factor", "gradient"]].drop_duplicates()
    specs = {}
    for k, (depth, gradient) in enumerate(combos.itertuples(index=False)):
        key = "plan" if k == 0 else _scenario_key(depth, gradient)
        specs[key] = plan_spec(summary, depth=depth, gradient=gradient)
    return specs


def plan_spec(summary: pd.DataFrame, *, depth: float | None = None, gradient: float | None = None):
    depth = summary["depth_factor"].iloc[0] if depth is None else depth
    gradient = summary["gradient"].iloc[0] if gradient is None else gradient
    part = summary[
        (summary["depth_factor"] == depth) & (summary["gradient"] == gradient)
    ].sort_values("n")
    series = {
        name: (
            part[f"{col}_mean"].tolist(),
            part[f"{col}_q05"].tolist(),
            part[f"{col}_q95"].tolist(),
        )
        for name, col in (("Precision", "precision"), ("Sensitivity", "sensitivity"))
    }
    title = "Expected recovery of the conditional network"
    if len(summary[["depth_factor", "gradient"]].drop_duplicates()) > 1:
        title += f" (depth ×{depth:g}, gradient ×{gradient:g})"
    return (
        "line_chart",
        (part["n"].tolist(), series),
        {
            "title": title,
            "subtitle": "Mean of the simulated data sets; band: 5th to 95th percentile",
            "x_label": "Samples (n)",
            "y_label": "Proportion of edges",
        },
    )


def write_plan(
    result: PlanResult,
    *,
    config_path: Path,
    started: datetime,
    finished: datetime,
) -> Path:
    cfg = result.config
    out = result_dir(cfg.output, f"{cfg.project}_design", started)
    out.mkdir(parents=True)
    _tsv(result.table, out / "plan.tsv", index=False)
    _tsv(result.summary, out / "plan_summary.tsv", index=False)
    spec = plan_specs(result.summary)
    _write_figures(
        out,
        spec,
        {k: str(v) for k, v in render(spec, "svg").items()},
        cfg.report.figure_formats,
        cfg.report.png_dpi,
    )
    model = result.model
    pilot = result.pilot.network
    assert pilot is not None
    log_lines = [f"started: {started.isoformat(timespec='seconds')}", *result.log]
    log_lines += [f"notice {n}" for n in result.notices]
    log_lines.append(f"finished: {finished.isoformat(timespec='seconds')}")
    (out / "logs").mkdir()
    (out / "logs" / "design.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    inputs = _input_files(cfg, config_path)
    manifest = {
        "microtriad_version": package_versions()["microtriad"],
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "seed": cfg.seed,
        "inputs": [{"file": _relative(p, config_path.parent), "sha256": sha256(p)} for p in inputs],
        "pilot": {
            "samples": len(model.design),
            "taxa": len(model.taxa),
            "conditional_edges": int((pilot.edges["edge_class"] == CONDITIONAL).sum()),
            "latent_factors": model.n_latent,
            "simulated_true_edges": len(model.truth),
        },
        "scenarios": {
            "sizes": sorted({int(v) for v in result.table["n"]}),
            "depth_factors": sorted({float(v) for v in result.table["depth_factor"]}),
            "gradients": sorted({float(v) for v in result.table["gradient"]}),
            "reps": int(result.table["rep"].max()) + 1,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "notices": [{"code": n.code, "message": n.message} for n in result.notices],
    }
    _json(manifest, out / "manifest.json")
    return out
