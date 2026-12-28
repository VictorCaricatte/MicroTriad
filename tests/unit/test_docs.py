from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_configuration_page_matches_the_template():
    spec = importlib.util.spec_from_file_location(
        "configuration_page", ROOT / "docs" / "scripts" / "configuration_page.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    page = (ROOT / "docs" / "guide" / "configuration.md").read_text(encoding="utf-8")
    assert page == module.page(), "run: python docs/scripts/configuration_page.py"


def test_every_notice_code_is_documented():
    import re

    codes = set()
    for path in (ROOT / "src" / "microtriad").rglob("*.py"):
        codes |= set(re.findall(r'"([WEC]\d{3})"', path.read_text(encoding="utf-8")))
    documented = set(
        re.findall(r"\| ([WEC]\d{3}) \|", (ROOT / "docs" / "codes.md").read_text(encoding="utf-8"))
    )
    assert not codes - documented, sorted(codes - documented)


def test_codes_page_matches_the_catalogue():
    from microtriad.codes import CODES

    spec = importlib.util.spec_from_file_location(
        "codes_page", ROOT / "docs" / "scripts" / "codes_page.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    page = (ROOT / "docs" / "codes.md").read_text(encoding="utf-8")
    assert page == module.page(), "run: python docs/scripts/codes_page.py"
    assert all(c.meaning and c.action for c in CODES.values())


def test_api_page_matches_the_exports():
    spec = importlib.util.spec_from_file_location(
        "api_page", ROOT / "docs" / "scripts" / "api_page.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    page = (ROOT / "docs" / "guide" / "python.md").read_text(encoding="utf-8")
    assert page == module.page(), "run: python docs/scripts/api_page.py"
