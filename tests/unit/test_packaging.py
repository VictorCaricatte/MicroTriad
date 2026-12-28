from __future__ import annotations

import re
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parents[2]


def _name(spec: str) -> str:
    return re.split(r"[ <>=!]", spec.strip(), maxsplit=1)[0].lower()


def test_recipe_run_requirements_match_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    wanted = {_name(d): d.replace(" ", "") for d in project["dependencies"]}
    recipe = (ROOT / "packaging" / "bioconda" / "meta.yaml").read_text(encoding="utf-8")
    run = recipe.split("  run:\n", 1)[1].split("\n\n", 1)[0]
    listed = {
        _name(line.strip()[2:]): line.strip()[2:].replace(" ", "") for line in run.splitlines()
    }
    listed.pop("python")
    listed["matplotlib"] = listed.pop("matplotlib-base").replace("-base", "")
    assert listed == wanted
    assert project["license"] in recipe
    assert f"python {project['requires-python']}" in recipe
