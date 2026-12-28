from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from microtriad.config import config_template
from microtriad.simulate import SimulatedData, simulate

DICTIONARY = """\
variables:
  ph:          {role: environment, type: continuous, unit: "pH", min: -10, max: 10}
  temperature: {role: environment, type: continuous, unit: "Cel"}
  site:        {role: block, type: categorical}
  treatment:   {role: group, type: categorical, reference: control}
"""


def write_project_data(data_dir: Path, seed: int = 11) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    sim = simulate(n=80, p=25, edges=15, responders=8, effect=1.5, seed=seed)
    rng = np.random.default_rng(seed)
    counts = sim.counts.T
    counts.index.name = "taxon_id"
    meta = sim.environment.round(3)
    meta["site"] = [f"{s:02d}" for s in rng.integers(1, 5, len(meta))]
    meta["treatment"] = rng.choice(["control", "treated"], len(meta))
    meta.index.name = "sample_id"
    counts.to_csv(data_dir / "abundance.tsv", sep="\t")
    meta.to_csv(data_dir / "metadata.tsv", sep="\t")
    (data_dir / "dictionary.yaml").write_text(DICTIONARY, encoding="utf-8")


@pytest.fixture
def project_data() -> Callable[[Path], None]:
    return write_project_data


@pytest.fixture(scope="session")
def small_sim() -> SimulatedData:
    return simulate(n=30, p=10, edges=5, responders=4, seed=0)


@pytest.fixture(scope="session")
def network_sim() -> SimulatedData:
    return simulate(seed=1)


def _write_tables(
    tmp_path: Path, counts: pd.DataFrame, meta: pd.DataFrame, suffix: str = ".tsv"
) -> tuple[Path, Path]:
    sep = "," if suffix == ".csv" else "\t"
    fa, fm = tmp_path / f"abundance{suffix}", tmp_path / f"metadata{suffix}"
    counts.T.to_csv(fa, sep=sep)
    meta.to_csv(fm, sep=sep)
    return fa, fm


@pytest.fixture
def write_tables() -> Callable[..., tuple[Path, Path]]:
    return _write_tables


def _edit_yaml(path: Path, change: Callable[[Any], None]) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture
def edit_yaml() -> Callable[[Path, Callable[[Any], None]], None]:
    return _edit_yaml


@pytest.fixture
def project(tmp_path: Path) -> Path:
    write_project_data(tmp_path / "data")
    config = tmp_path / "config.yaml"
    config.write_text(config_template("test"), encoding="utf-8")

    def fast(cfg: Any) -> None:
        cfg["network"]["n_subsamples"] = 10
        cfg["modules"] = {"n_partitions": 5, "n_random": 10, "fragility_repeats": 5}

    _edit_yaml(config, fast)
    return config
