from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from microtriad.config import Dictionary, VariableSpec
from microtriad.errors import DataError, Notice
from microtriad.validate.tables import locate_cells, preview

DATE_FORMAT = "%d-%m-%Y"
DATE_PATTERN = r"\d{2}-\d{2}-\d{4}"


class DictionaryError(DataError):
    def __init__(self, message: str, template: str) -> None:
        super().__init__(
            "E005",
            message,
            "add these columns to the dictionary; a template with guessed roles and types "
            "was generated (review it before use).",
        )
        self.template = template


@dataclass
class TypedMetadata:
    metadata: pd.DataFrame
    excluded: dict[str, str] = field(default_factory=dict)
    blocked_contrasts: list[str] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)


def _guess(values: pd.Series) -> tuple[str, str]:
    present = values.dropna().astype(str).str.strip()
    if present.empty:
        return "technical", "categorical"
    leading_zero = present.str.fullmatch(r"0\d+").any()
    if not leading_zero and pd.to_numeric(present, errors="coerce").notna().all():
        return "environment", "continuous"
    if present.str.fullmatch(DATE_PATTERN).all() and _parse_dates(present).notna().all():
        return "time", "date"
    return "group", "categorical"


def dictionary_template(metadata: pd.DataFrame, columns: list[str]) -> str:
    lines = [
        "# Guessed by MicroTriad: review every role and type before using.",
        "# Numeric codes (station 01, 02, 03) must be `categorical`, not `continuous`.",
        "# Dates must be written DD-MM-YYYY (e.g. 02-03-2026).",
        "variables:",
    ]
    for col in columns:
        role, vtype = _guess(metadata[col])
        lines.append(f"  {col}: {{role: {role}, type: {vtype}}}")
    return "\n".join(lines) + "\n"


def _cast_continuous(raw: pd.Series, name: str, spec: VariableSpec) -> pd.Series:
    values = pd.to_numeric(raw, errors="coerce")
    bad = raw.notna() & values.isna()
    out_of_range = pd.Series(False, index=raw.index)
    if spec.min is not None:
        out_of_range |= values < spec.min
    if spec.max is not None:
        out_of_range |= values > spec.max
    for mask, what, hint in (
        (bad, "non-numeric values", "leave the cell empty for missing values (never 0, - or ND)."),
        (
            out_of_range,
            f"values outside [{spec.min}, {spec.max}]",
            "fix the values or the declared min/max.",
        ),
    ):
        if mask.any():
            where = locate_cells(mask.to_frame(name), raw.to_frame(name))
            raise DataError("E006", f"{what} in '{name}': " + "; ".join(where), hint)
    return values.astype(float)


def _parse_dates(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    parsed = pd.to_datetime(text, errors="coerce", format=DATE_FORMAT)
    return parsed.where(text.str.fullmatch(DATE_PATTERN).fillna(False).astype(bool))


def _cast_date(raw: pd.Series, name: str) -> pd.Series:
    values = _parse_dates(raw)
    bad = raw.notna() & values.isna()
    if bad.any():
        where = locate_cells(bad.to_frame(name), raw.to_frame(name))
        raise DataError(
            "E006",
            f"dates not in DD-MM-YYYY format in '{name}': " + "; ".join(where),
            "write dates as DD-MM-YYYY (e.g. 02-03-2026 for 2 March 2026); "
            "other formats (02/03/2026, 2026-03-02) are refused to avoid day/month mix-ups.",
        )
    return values


def _cast_categorical(raw: pd.Series, name: str, spec: VariableSpec) -> pd.Series:
    values = raw.str.strip()
    if spec.reference is not None:
        levels = sorted(values.dropna().unique().tolist())
        if spec.reference not in levels:
            raise DataError(
                "E006",
                f"reference level '{spec.reference}' not found in '{name}' "
                f"(levels: {preview(levels)})",
                "fix `reference` in the dictionary or the values in the metadata.",
            )
    return values


def apply_dictionary(
    metadata: pd.DataFrame,
    dictionary: Dictionary,
    *,
    max_missing_fraction: float = 0.2,
    max_env_correlation: float = 0.8,
    focus: Sequence[str] | None = None,
) -> TypedMetadata:
    undefined = [c for c in metadata.columns if c not in dictionary.variables]
    if undefined:
        raise DictionaryError(
            f"metadata column(s) without a definition in the dictionary: {preview(undefined)}",
            dictionary_template(metadata, undefined),
        )
    notices: list[Notice] = []
    absent = [v for v in dictionary.variables if v not in metadata.columns]
    if absent:
        notices.append(
            Notice("W108", f"dictionary variable(s) absent from the metadata: {preview(absent)}")
        )

    typed = pd.DataFrame(index=metadata.index)
    for name in metadata.columns:
        spec = dictionary.variables[name]
        raw = metadata[name]
        if spec.type == "continuous":
            typed[name] = _cast_continuous(raw, name, spec)
        elif spec.type == "date":
            typed[name] = _cast_date(raw, name)
        else:
            typed[name] = _cast_categorical(raw, name, spec)

    present = [v for v in dictionary.variables if v in metadata.columns]
    environment = [v for v in present if dictionary.variables[v].role == "environment"]
    checked = environment + [v for v in (focus or []) if v in present and v not in environment]

    excluded: dict[str, str] = {}
    for name in checked:
        missing = float(typed[name].isna().mean())
        if missing > max_missing_fraction:
            excluded[name] = f"{missing:.0%} missing (limit {max_missing_fraction:.0%})"
            notices.append(
                Notice(
                    "W103", f"'{name}' has {missing:.0%} missing values; excluded from the model"
                )
            )

    continuous_env = [
        v for v in environment if v not in excluded and dictionary.variables[v].type == "continuous"
    ]
    for a, b in combinations(continuous_env, 2):
        if focus is not None and a not in focus and b not in focus:
            continue
        r = typed[a].corr(typed[b])
        if np.isfinite(r) and abs(r) > max_env_correlation:
            notices.append(
                Notice(
                    "W104",
                    f"'{a}' and '{b}' are strongly correlated (r = {r:.2f}); "
                    "consider keeping one of them or using components",
                )
            )

    blocked: list[str] = []
    for group in (v for v in present if dictionary.variables[v].role == "group"):
        for block in (v for v in present if dictionary.variables[v].role == "block"):
            pair = typed[[group, block]].dropna()
            if pair[group].nunique() < 2:
                continue
            if not (pair.groupby(block)[group].nunique() == 1).all():
                continue
            per_level = pair.groupby(group)[block].nunique()
            if (per_level < 2).any():
                blocked.append(group)
                notices.append(
                    Notice(
                        "W105",
                        f"group '{group}' is fully confounded with block '{block}': level(s) "
                        f"{', '.join(map(str, per_level.index[per_level < 2]))} occur in a "
                        f"single '{block}'; its contrast is blocked",
                    )
                )
            else:
                notices.append(
                    Notice(
                        "W115",
                        f"group '{group}' varies only between '{block}' blocks: its contrast "
                        f"rests on {int(per_level.sum())} blocks "
                        f"({', '.join(f'{k}: {v}' for k, v in per_level.items())}), not on "
                        "the samples",
                    )
                )
    return TypedMetadata(typed, excluded, sorted(set(blocked)), notices)
