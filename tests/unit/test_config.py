from __future__ import annotations

import pytest

from microtriad.config import config_template, load_config, load_dictionary
from microtriad.errors import ConfigError


def test_template_loads_and_paths_are_resolved(project):
    cfg = load_config(project)
    assert cfg.project == "test"
    assert cfg.inputs.abundance == (project.parent / "data" / "abundance.tsv").resolve()
    assert cfg.output == (project.parent / "results").resolve()
    assert cfg.network.condition_on == ["ph", "temperature"]
    assert cfg.checks.min_samples == 20


def test_template_is_valid_yaml_for_any_project_name(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(config_template("soil_v1"), encoding="utf-8")
    assert "soil_v1" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["network"].update(conditon_on=["ph"]), "conditon_on"),
        (lambda c: c["preprocessing"].update(min_prevalence=1.5), "min_prevalence"),
        (lambda c: c["network"].update(low_threshold=0.9), "low_threshold"),
        (lambda c: c.update(project="has spaces"), "project"),
        (lambda c: c["network"].update(condition_on=[]), "condition_on"),
        (lambda c: c["network"].update(latent_factors=-1), "latent_factors"),
        (lambda c: c["network"].update(latent_factors="many"), "latent_factors"),
    ],
)
def test_invalid_configuration_fails_early(project, edit_yaml, change, message):
    edit_yaml(project, change)
    with pytest.raises(ConfigError, match="C004") as err:
        load_config(project)
    assert message in str(err.value)


def test_planned_options_fail_with_clear_message(project, edit_yaml):
    edit_yaml(project, lambda c: c["inputs"].update(value_type="proportions"))
    with pytest.raises(ConfigError, match=r"C005.*not"):
        load_config(project)


def test_invalid_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("project: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="C004"):
        load_config(path)


def test_missing_config(tmp_path):
    with pytest.raises(ConfigError, match="C004"):
        load_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize("jobs", [0, -2])
def test_n_jobs_must_be_minus_one_or_positive(tmp_path, jobs):
    config = tmp_path / "config.yaml"
    text = config_template().replace("n_jobs: 1 ", f"n_jobs: {jobs} ")
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="n_jobs"):
        load_config(config)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("{role: environment}", "type"),
        ("{role: habitat, type: continuous}", "role"),
        ("{role: environment, type: continuous, min: 5, max: 1}", "greater than max"),
        ("{role: group, type: continuous, reference: a}", "reference"),
        ("{role: block, type: categorical, min: 0}", "min/max"),
    ],
)
def test_invalid_dictionary(tmp_path, entry, message):
    path = tmp_path / "dictionary.yaml"
    path.write_text(f"variables:\n  x: {entry}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="C004") as err:
        load_dictionary(path)
    assert message in str(err.value)


def test_checkpoint_key_follows_the_tree_file(project, edit_yaml):
    from microtriad.checkpoint import fingerprint

    tree = project.parent / "data" / "tree.nwk"
    tree.write_text("(a:1,b:1);\n", encoding="utf-8")
    edit_yaml(project, lambda c: c["inputs"].update(tree="data/tree.nwk"))
    before = fingerprint(load_config(project))
    tree.write_text("(a:2,b:1);\n", encoding="utf-8")
    assert fingerprint(load_config(project)) != before


def test_quick_profile_with_target_fdr_says_how_to_fix(project, edit_yaml):
    def change(c):
        c["profile"] = "quick"
        c["network"]["target_fdr"] = 0.1

    edit_yaml(project, change)
    with pytest.raises(ConfigError, match="quick profile"):
        load_config(project)
