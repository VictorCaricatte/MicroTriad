from __future__ import annotations

import sys
from pathlib import Path

from microtriad.config import PROFILES, Config, config_template

HEAD = """# Configuration

`microtriad init` writes this template. Every key has a default; a
`config.yaml` needs only `project`, `inputs` and `network.condition_on`.
Unknown keys are refused (C004), so a typo never passes silently.

## Profiles

`profile` sets the effort of the slow steps. A value written in `config.yaml`
always wins over the profile.

{profiles}

## Template

```yaml
{template}```
"""


def profiles_table() -> str:
    rows = ["| Setting | quick | standard | publication |", "|---|---|---|---|"]
    keys = sorted(
        {(section, key) for p in PROFILES.values() for section, v in p.items() for key in v}
    )
    for section, key in keys:
        model = Config.model_fields[section].annotation
        field = model.model_fields[key].default  # type: ignore[union-attr]
        values = [PROFILES[p].get(section, {}).get(key, field) for p in ("quick", "standard")]
        values.append(PROFILES["publication"].get(section, {}).get(key, field))
        rows.append(f"| `{section}.{key}` | " + " | ".join(str(v) for v in values) + " |")
    return "\n".join(rows)


def page() -> str:
    return HEAD.format(profiles=profiles_table(), template=config_template("my_project"))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/guide/configuration.md")
    target.write_text(page(), encoding="utf-8")
