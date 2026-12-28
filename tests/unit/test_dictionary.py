from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from microtriad.config import Dictionary
from microtriad.errors import DataError
from microtriad.validate.dictionary import DictionaryError, apply_dictionary

N = 30


def _dictionary(**variables: dict) -> Dictionary:
    return Dictionary.model_validate({"variables": variables})


ENV = {"role": "environment", "type": "continuous"}


@pytest.fixture
def meta() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "ph": rng.uniform(4, 8, N).round(2),
            "temperature": rng.uniform(15, 30, N).round(1),
            "station": [f"{i % 3 + 1:02d}" for i in range(N)],
            "treatment": ["control", "treated"] * (N // 2),
            "date": pd.date_range("2026-03-01", periods=N).strftime("%d-%m-%Y"),
        },
        index=pd.Index([f"S{i:03d}" for i in range(N)], name="sample_id"),
    )
    return df.astype(str)


@pytest.fixture
def full() -> Dictionary:
    return _dictionary(
        ph={**ENV, "min": 0, "max": 14},
        temperature=ENV,
        station={"role": "block", "type": "categorical"},
        treatment={"role": "group", "type": "categorical", "reference": "control"},
        date={"role": "time", "type": "date"},
    )


def test_types_follow_the_dictionary(meta, full):
    typed = apply_dictionary(meta, full)
    m = typed.metadata
    assert m["ph"].dtype == float
    assert pd.api.types.is_datetime64_any_dtype(m["date"])
    assert m["station"].iloc[0] == "01"
    assert typed.notices == [] and typed.excluded == {}


def test_E005_undefined_column_with_template(meta, full):
    partial = Dictionary(variables={k: v for k, v in full.variables.items() if k != "station"})
    meta["depth_cm"] = "10"
    with pytest.raises(DictionaryError, match="E005") as err:
        apply_dictionary(meta, partial)
    template = yaml.safe_load(err.value.template)["variables"]
    assert set(template) == {"station", "depth_cm"}
    assert template["station"]["type"] == "categorical"
    assert template["depth_cm"] == {"role": "environment", "type": "continuous"}


def test_template_guesses_dates_and_groups(meta):
    with pytest.raises(DictionaryError) as err:
        apply_dictionary(meta, _dictionary(ph=ENV))
    template = yaml.safe_load(err.value.template)["variables"]
    assert template["date"]["type"] == "date"
    assert template["treatment"] == {"role": "group", "type": "categorical"}


@pytest.mark.parametrize("bad", ["ND", "-", "6,5"])
def test_E006_non_numeric_value(meta, full, bad):
    meta.loc["S004", "ph"] = bad
    with pytest.raises(DataError, match="E006") as err:
        apply_dictionary(meta, full)
    assert "row S004, column ph" in str(err.value)


def test_E006_out_of_range(meta, full):
    meta.loc["S002", "ph"] = "15"
    with pytest.raises(DataError, match=r"E006.*outside \[0.0, 14.0\]"):
        apply_dictionary(meta, full)


def test_dates_are_day_month_year(meta, full):
    meta.loc["S000", "date"] = "02-03-2026"
    stamp = apply_dictionary(meta, full).metadata.loc["S000", "date"]
    assert (stamp.day, stamp.month, stamp.year) == (2, 3, 2026)


@pytest.mark.parametrize(
    "bad", ["02/03/2026", "2026-03-02", "2-3-2026", "31-02-2026", "13-13-2026"]
)
def test_E006_date_not_day_month_year(meta, full, bad):
    meta.loc["S001", "date"] = bad
    with pytest.raises(DataError, match=r"E006.*DD-MM-YYYY") as err:
        apply_dictionary(meta, full)
    assert "row S001, column date" in str(err.value)


def test_E006_reference_level_missing(meta, full):
    meta["treatment"] = "treated"
    with pytest.raises(DataError, match=r"E006.*reference level 'control'"):
        apply_dictionary(meta, full)


def test_empty_cell_is_missing_not_error(meta, full):
    meta.loc["S003", "ph"] = np.nan
    typed = apply_dictionary(meta, full)
    assert np.isnan(typed.metadata.loc["S003", "ph"])


def test_W103_excludes_variable_with_many_missing(meta, full):
    meta.loc[meta.index[:10], "temperature"] = np.nan
    typed = apply_dictionary(meta, full)
    assert "temperature" in typed.excluded
    assert [n.code for n in typed.notices] == ["W103"]


def test_W103_also_checks_conditioning_variables_of_other_roles(meta):
    meta["batch_dna"] = [str(v) for v in np.linspace(1, 3, N)]
    meta.loc[meta.index[:10], "batch_dna"] = np.nan
    spec = _dictionary(ph=ENV, batch_dna={"role": "technical", "type": "continuous"})
    meta = meta[["ph", "batch_dna"]]
    assert "batch_dna" not in apply_dictionary(meta, spec).excluded
    typed = apply_dictionary(meta, spec, focus=["ph", "batch_dna"])
    assert "batch_dna" in typed.excluded
    assert [n.code for n in typed.notices] == ["W103"]


def test_W104_correlated_environment(meta, full):
    meta["temperature"] = (meta["ph"].astype(float) * 3 + 1).astype(str)
    codes = [n.code for n in apply_dictionary(meta, full).notices]
    assert codes == ["W104"]
    assert [n.code for n in apply_dictionary(meta, full, focus=["ph"]).notices] == ["W104"]
    assert apply_dictionary(meta, full, focus=["other"]).notices == []


def test_W105_group_confounded_with_block(meta, full):
    meta["treatment"] = np.where(meta["station"] == "01", "control", "treated")
    typed = apply_dictionary(meta, full)
    assert [n.code for n in typed.notices] == ["W105"]
    assert typed.blocked_contrasts == ["treatment"]


def test_W115_group_nested_in_replicated_blocks_is_not_blocked(meta, full):
    meta["station"] = [f"{i % 6 + 1:02d}" for i in range(len(meta))]
    meta["treatment"] = np.where(meta["station"].isin(["01", "02", "03"]), "control", "treated")
    typed = apply_dictionary(meta, full)
    assert [n.code for n in typed.notices] == ["W115"]
    assert "3 blocks" not in typed.notices[0].message and "6 blocks" in typed.notices[0].message
    assert typed.blocked_contrasts == []


def test_W108_dictionary_variable_absent(meta, full):
    extra = Dictionary(variables={**full.variables, "salinity": full.variables["ph"]})
    assert [n.code for n in apply_dictionary(meta, extra).notices] == ["W108"]
