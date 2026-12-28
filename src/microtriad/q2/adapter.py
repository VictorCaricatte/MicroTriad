from __future__ import annotations

import html
import shutil
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from microtriad.config import config_template, load_config
from microtriad.errors import ConfigError, DataError
from microtriad.pipeline import run
from microtriad.report import write_results

ISO_DATE = r"\d{4}-\d{2}-\d{2}"


def _is_iso_date(values: pd.Series) -> bool:
    present = values.dropna().astype(str).str.strip()
    if present.empty or not present.str.fullmatch(ISO_DATE).all():
        return False
    return bool(pd.to_datetime(present, format="%Y-%m-%d", errors="coerce").notna().all())


def with_dates(metadata: pd.DataFrame) -> pd.DataFrame:
    out = metadata.copy()
    for name in out.columns:
        if not pd.api.types.is_numeric_dtype(out[name]) and _is_iso_date(out[name]):
            parsed = pd.to_datetime(out[name], format="%Y-%m-%d", errors="coerce")
            out[name] = parsed.dt.strftime("%d-%m-%Y").where(parsed.notna())
    return out


def dictionary_for(
    metadata: pd.DataFrame,
    condition_on: Sequence[str],
    block: str | None = None,
    technical: Sequence[str] = (),
) -> dict[str, dict[str, str]]:
    out = {}
    for name in metadata.columns:
        values = metadata[name]
        numeric = pd.api.types.is_numeric_dtype(values)
        if name == block:
            role, kind = "block", "categorical"
        elif name in technical:
            role, kind = "technical", "continuous" if numeric else "categorical"
        elif name in condition_on:
            role, kind = "environment", "continuous" if numeric else "categorical"
        elif numeric:
            role, kind = "environment", "continuous"
        elif _is_iso_date(values) or (
            values.dropna().astype(str).str.fullmatch(r"\d{2}-\d{2}-\d{4}").all()
            and values.notna().any()
        ):
            role, kind = "time", "date"
        else:
            role, kind = "group", "categorical"
        out[str(name)] = {"role": role, "type": kind}
    return out


def _as_counts(table: pd.DataFrame) -> pd.DataFrame:
    if ((table.to_numpy() % 1) != 0).any():
        raise DataError(
            "E003",
            "the feature table has non-integer values",
            "use the raw FeatureTable[Frequency], not relative frequencies or rarefied averages.",
        )
    return table.round().astype("int64")


def run_from_frames(
    output_dir: str | Path,
    counts: pd.DataFrame | Mapping[str, pd.DataFrame],
    metadata: pd.DataFrame,
    condition_on: Sequence[str],
    *,
    taxonomy: pd.Series | None = None,
    min_prevalence: float = 0.2,
    min_depth: int = 0,
    n_subsamples: int | None = None,
    subsampling: str = "stars",
    latent_factors: str | int = "auto",
    block: str | None = None,
    gradient: str | None = None,
    fdr_null_sets: int | None = None,
    sensitivity: bool | None = None,
    seed: int = 42,
    n_jobs: int = 1,
    technical: Sequence[str] = (),
    response: str = "linear",
    latent_method: str = "pca",
    high_threshold: float = 0.8,
    low_threshold: float = 0.3,
    profile: str = "standard",
    control_column: str | None = None,
    concentration_column: str | None = None,
    contaminant_action: str = "flag",
    modules: bool = True,
    time: str | None = None,
    subject: str | None = None,
    nested_lineages: str = "keep",
    tree: str | None = None,
    beta_metrics: Sequence[str] = (),
    beta_terms: Sequence[str] = (),
    coverage: float | None = None,
    target_fdr: float | None = None,
    knockoff: bool = False,
    differential_network_group: str | None = None,
    differential_group: str | None = None,
    differential_reference: str | None = None,
    differential_adjust: Sequence[str] = (),
    differential_continuous: Sequence[str] = (),
    niche_variables: Sequence[str] = (),
    prediction_targets: Sequence[str] = (),
    prediction_covariates: Sequence[str] = (),
) -> Path:
    named = [
        *condition_on,
        *technical,
        block,
        gradient,
        control_column,
        concentration_column,
        time,
        subject,
        *beta_terms,
        differential_network_group,
        differential_group,
        *differential_adjust,
        *differential_continuous,
        *niche_variables,
        *prediction_targets,
        *prediction_covariates,
    ]
    missing = [v for v in named if v and v not in metadata.columns]
    if missing:
        raise ConfigError("C002", f"variable(s) not in the metadata: {missing}")
    tables = dict(counts) if isinstance(counts, Mapping) else {"": counts}
    out = Path(output_dir)
    project = out / "microtriad_project"
    data = project / "data"
    data.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, table in tables.items():
        path = data / f"abundance{'_' + name if name else ''}.tsv"
        _as_counts(table).T.rename_axis("feature_id").to_csv(path, sep="\t")
        paths[name] = f"data/{path.name}"
    if taxonomy is not None:
        taxonomy.rename("Taxon").rename_axis("Feature ID").to_csv(data / "taxonomy.tsv", sep="\t")
    if tree is not None:
        (data / "tree.nwk").write_text(tree, encoding="utf-8")
    metadata = with_dates(metadata)
    metadata.rename_axis("sample_id").to_csv(data / "metadata.tsv", sep="\t")
    (data / "dictionary.yaml").write_text(
        yaml.safe_dump(
            {"variables": dictionary_for(metadata, condition_on, block, technical)},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    config = project / "config.yaml"
    config.write_text(config_template("qiime2"), encoding="utf-8")
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["inputs"]["abundance"] = paths[""] if list(paths) == [""] else paths
    if taxonomy is not None:
        raw["inputs"]["taxonomy"] = "data/taxonomy.tsv"
    raw["preprocessing"]["min_prevalence"] = min_prevalence
    raw["preprocessing"]["min_depth"] = min_depth
    raw["profile"] = profile
    raw["preprocessing"]["nested_lineages"] = nested_lineages
    raw["network"].update(
        condition_on=list(condition_on),
        subsampling=subsampling,
        latent_factors=latent_factors,
        subsample_by=block,
        gradient=gradient,
        response=response,
        latent_method=latent_method,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        time=time,
        subject=subject,
    )
    given = {
        "n_subsamples": n_subsamples,
        "fdr_null_sets": fdr_null_sets,
        "sensitivity": sensitivity,
    }
    raw["network"].update({k: v for k, v in given.items() if v is not None})
    if control_column or concentration_column:
        raw["contaminants"].update(
            enabled=True,
            control_column=control_column,
            concentration_column=concentration_column,
            action=contaminant_action,
        )
    raw["modules"]["enabled"] = modules
    if tree is not None:
        raw["inputs"]["tree"] = "data/tree.nwk"
    if beta_metrics:
        raw["beta"]["metrics"] = list(beta_metrics)
    if beta_terms:
        raw["beta"]["terms"] = list(beta_terms)
    if coverage is not None:
        raw["diversity"]["coverage"] = coverage
    if target_fdr is not None:
        raw["network"]["target_fdr"] = target_fdr
    if knockoff:
        raw["knockoff"]["enabled"] = True
        raw["knockoff"]["target_fdr"] = target_fdr or 0.1
    if differential_network_group:
        raw["differential_network"]["group"] = differential_network_group
    if differential_group or differential_continuous:
        raw["differential"].update(
            group=differential_group,
            reference=differential_reference,
            adjust=list(differential_adjust),
            continuous=list(differential_continuous),
        )
    if niche_variables:
        raw["niche"]["variables"] = list(niche_variables)
    if prediction_targets:
        raw["prediction"].update(
            targets=list(prediction_targets), covariates=list(prediction_covariates)
        )
    raw["seed"] = seed
    raw["resources"]["n_jobs"] = n_jobs
    raw["output"] = "results"
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg = load_config(config)
    started = datetime.now().astimezone()
    result = run(cfg)
    folder = write_results(
        result,
        config_path=config.resolve(),
        started=started,
        finished=datetime.now().astimezone(),
    )
    shutil.copyfile(folder / "report.html", out / "report.html")
    _index(out, folder)
    return folder


def _index(out: Path, folder: Path) -> None:
    files = sorted(p.relative_to(out).as_posix() for p in folder.rglob("*") if p.is_file())
    links = "\n".join(f"<li><a href='{html.escape(f)}'>{html.escape(f)}</a></li>" for f in files)
    (out / "index.html").write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>MicroTriad</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:0}"
        "iframe{width:100%;height:85vh;border:0}details{padding:12px 16px}</style>"
        "</head><body><iframe src='report.html'></iframe>"
        f"<details><summary>All result files</summary><ul>{links}</ul></details>"
        "</body></html>",
        encoding="utf-8",
    )
