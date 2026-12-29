from __future__ import annotations

import pandas as pd
import yaml
from typer.testing import CliRunner

from microtriad.cli import app

# Plain text whatever the terminal: CI services such as GitHub Actions make Rich
# (Typer's help formatter) add colour codes, which split words like "--profile".
runner = CliRunner(
    env={"NO_COLOR": "1", "FORCE_COLOR": None, "GITHUB_ACTIONS": None, "TERM": "dumb"}
)


def test_init_validate_run(tmp_path, project_data):
    folder = tmp_path / "my project"
    result = runner.invoke(app, ["init", str(folder)])
    assert result.exit_code == 0, result.output
    project_data(folder / "data")
    config = folder / "config.yaml"
    assert "project: my_project" in config.read_text(encoding="utf-8")

    result = runner.invoke(app, ["validate", str(config)])
    assert result.exit_code == 0, result.output
    assert "environment: ph, temperature" in result.output
    assert "Data are valid" in result.output

    config.write_text(
        config.read_text(encoding="utf-8").replace("profile: standard", "profile: quick"),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    assert "Edges:" in result.output
    assert any((folder / "results").iterdir())


def test_design_writes_the_plan(project):
    result = runner.invoke(app, ["design", str(project), "--n", "30,60", "--reps", "1"])
    assert result.exit_code == 0, result.output
    assert "n=30" in result.output and "n=60" in result.output
    out = next(p for p in (project.parent / "results").iterdir() if p.name.endswith("_design"))
    for name in ("plan.tsv", "plan_summary.tsv", "plan.svg", "manifest.json"):
        assert (out / name).exists(), name


def test_design_rejects_bad_sizes(project):
    result = runner.invoke(app, ["design", str(project), "--n", "50,abc"])
    assert result.exit_code == 2
    result = runner.invoke(app, ["design", str(project), "--n", "5"])
    assert result.exit_code == 2
    assert "min_samples" in result.output


def test_init_does_not_overwrite(project):
    result = runner.invoke(app, ["init", str(project.parent)])
    assert result.exit_code == 2
    assert "already exists" in result.output


def test_data_error_exits_with_1_and_writes_dictionary_template(project):
    dictionary = project.parent / "data" / "dictionary.yaml"
    text = dictionary.read_text(encoding="utf-8")
    dictionary.write_text(
        "\n".join(line for line in text.splitlines() if "site" not in line) + "\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["validate", str(project)])
    assert result.exit_code == 1
    assert "E005" in result.output
    template = project.parent / "data" / "dictionary.template.yaml"
    assert "site: {role: group, type: categorical}" in template.read_text(encoding="utf-8")


def test_configuration_error_exits_with_2(project):
    project.write_text("project: x\n", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(project)])
    assert result.exit_code == 2
    assert "C004" in result.output


def test_only_rejects_unknown_stage(project):
    result = runner.invoke(app, ["run", str(project), "--only", "figures"])
    assert result.exit_code == 2


def test_run_only_diversity(project):
    result = runner.invoke(app, ["run", str(project), "--only", "diversity"])
    assert result.exit_code == 0, result.output
    assert "Edges:" not in result.output


def test_profile_progress_and_resume(project):
    first = runner.invoke(app, ["run", str(project), "--profile", "quick", "--resume"])
    assert first.exit_code == 0, first.output
    assert "network…" in first.output
    saved = list((project.parent / "results" / ".microtriad_checkpoints").glob("network_*"))
    assert len(saved) == 1
    again = runner.invoke(app, ["run", str(project), "--profile", "quick", "--resume", "--quiet"])
    assert again.exit_code == 0, again.output
    reused = next(line for line in again.output.splitlines() if "Reused from checkpoints" in line)
    assert "network" in reused.split(":", 1)[1].split(", ")
    assert "network…" not in again.output
    other = runner.invoke(app, ["run", str(project), "--resume", "--quiet"])
    assert "Reused" not in other.output


def test_nested_ancestors_can_be_left_out(project):
    data = project.parent / "data"
    counts = pd.read_csv(data / "abundance.tsv", sep="\t", index_col=0)
    lineage = {t: f"k__Bacteria; p__P{k % 3}; c__C{k}" for k, t in enumerate(counts.index)}
    first = counts.index[0]
    lineage[first] = "k__Bacteria; p__P0"
    (data / "taxonomy.tsv").write_text(
        "Feature ID\tTaxon\n" + "".join(f"{t}\t{v}\n" for t, v in lineage.items()),
        encoding="utf-8",
    )
    cfg = yaml.safe_load(project.read_text(encoding="utf-8"))
    cfg["inputs"]["taxonomy"] = "data/taxonomy.tsv"
    cfg["preprocessing"]["nested_lineages"] = "drop_ancestors"
    project.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = runner.invoke(app, ["run", str(project), "--quiet", "--profile", "quick"])
    assert result.exit_code == 0, result.output
    assert "W211" in result.output
    out = next(p for p in (project.parent / "results").iterdir() if p.name[0].isdigit())
    qc = pd.read_csv(out / "02_qc" / "qc_taxa.tsv", sep="\t", index_col=0)
    assert qc.loc[first, "reason"].startswith("ancestor lineage of")


def test_version_and_short_help():
    from microtriad import __version__

    for flag in ("--version", "-V"):
        result = runner.invoke(app, [flag])
        assert result.exit_code == 0 and __version__ in result.output
    result = runner.invoke(app, ["-h"])
    assert result.exit_code == 0
    assert "Typical session" in result.output and "explain" in result.output
    result = runner.invoke(app, ["run", "-h"])
    assert result.exit_code == 0 and "--profile" in result.output and "Examples" in result.output


def test_explain_codes():
    result = runner.invoke(app, ["explain", "w115", "E003"])
    assert result.exit_code == 0, result.output
    assert "W115 (Data notice)" in result.output and "E003 (Data error)" in result.output
    assert "What to do:" in result.output and "`" not in result.output
    result = runner.invoke(app, ["explain"])
    assert result.exit_code == 0 and "W310" in result.output and "C005" in result.output
    result = runner.invoke(app, ["explain", "X999"])
    assert result.exit_code == 2


def test_info_reports_the_installation():
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0, result.output
    assert "Optional Python packages:" in result.output and "R:" in result.output


def test_module_entry_point():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "microtriad", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0 and "microtriad" in out.stdout


def test_design_pilot_skips_the_target_fdr(project, edit_yaml):
    edit_yaml(project, lambda c: c["network"].update(target_fdr=0.1, fdr_null_sets=2))
    result = runner.invoke(app, ["design", str(project), "--n", "30", "--reps", "1"])
    assert result.exit_code == 0, result.output
    assert "W214" not in result.output
