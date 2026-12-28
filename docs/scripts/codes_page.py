from __future__ import annotations

import sys
from pathlib import Path

from microtriad.codes import SECTIONS, SERIES

HEAD = """# Error and notice codes

Every message starts with a code. Errors stop the run and say how to fix the
problem; notices never stop it and are recorded in `manifest.json` and
`logs/run.log`. On the command line, `microtriad explain <code>` prints the
entry of a code (for example `microtriad explain W115`).

"""


def page() -> str:
    lines = [HEAD.rstrip("\n"), "", "| Series | Kind | Exit code |", "|---|---|---|"]
    lines += [f"| {series} | {kind} | {exit_code} |" for series, kind, exit_code in SERIES]
    for title, codes in SECTIONS:
        lines += ["", f"## {title}", "", "| Code | Meaning | What to do |", "|---|---|---|"]
        lines += [f"| {c.code} | {c.meaning} | {c.action} |" for c in codes]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/codes.md")
    target.write_text(page(), encoding="utf-8")
