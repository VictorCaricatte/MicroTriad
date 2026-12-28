from __future__ import annotations

import importlib.util
import io
import platform
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, TypeVar

import typer

from microtriad import __version__
from microtriad.checkpoint import Checkpoints
from microtriad.codes import CODES, SECTIONS, plain, series_of
from microtriad.config import Config, config_template, load_config
from microtriad.errors import MicroTriadError, Notice
from microtriad.pipeline import Stage, plan_sample_size, preflight, run, validate_inputs
from microtriad.report import write_plan, write_results
from microtriad.validate.dictionary import DictionaryError

MAIN_HELP = """Environment-aware microbial association networks.

From a count table and sample metadata, MicroTriad estimates which taxa are
associated beyond what the measured environment and hidden drivers explain,
and runs diversity, differential abundance, modules, niche, prediction and
function analyses around that network.

[bold]Typical session[/bold]

  1. microtriad init study                 (config.yaml and data/)

  2. copy the tables and dictionary.yaml to study/data/; edit config.yaml

  3. microtriad validate study/config.yaml  (checks only, takes seconds)

  4. microtriad run study/config.yaml       (writes the results folder)

  5. microtriad design study/config.yaml --n 50,100,200   (sample size)

Use [bold]microtriad COMMAND -h[/bold] for the options of a command,
[bold]microtriad explain W115[/bold] for the meaning of a message code and
[bold]microtriad info[/bold] to check the installation."""

app = typer.Typer(
    name="microtriad",
    help=MAIN_HELP,
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)

T = TypeVar("T")
ConfigArg = Annotated[Path, typer.Argument(help="Path to config.yaml.")]


class OnlyStage(str, Enum):
    diversity = "diversity"
    network = "network"


class Profile(str, Enum):
    quick = "quick"
    standard = "standard"
    publication = "publication"


def _progress(stage: str) -> None:
    typer.echo(f"[{datetime.now():%H:%M:%S}] {stage}…", err=True)


def _force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower() != "utf-8":
            stream.reconfigure(encoding="utf-8")


def _guard(action: Callable[[], T], cfg: Config | None = None) -> T:
    try:
        return action()
    except DictionaryError as err:
        typer.echo(f"Error {err}", err=True)
        if cfg is not None:
            template = cfg.inputs.dictionary.with_name("dictionary.template.yaml")
            replaced = template.exists()
            template.write_text(err.template, encoding="utf-8")
            note = " (it replaced the earlier template)" if replaced else ""
            typer.echo(f"Template written to {template}{note}", err=True)
        raise typer.Exit(err.exit_code) from err
    except MicroTriadError as err:
        typer.echo(f"Error {err}", err=True)
        raise typer.Exit(err.exit_code) from err
    except FileNotFoundError as err:
        typer.echo(
            f"Error E007: {err}\nHow to fix: check the path in config.yaml "
            "(relative paths start at the folder of config.yaml).",
            err=True,
        )
        raise typer.Exit(1) from err
    except Exception as err:
        typer.echo(f"Internal failure: {type(err).__name__}: {err}", err=True)
        raise typer.Exit(3) from err


def _notices(notices: list[Notice]) -> None:
    for notice in notices:
        typer.echo(f"Notice {notice}")


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"microtriad {__version__}")
        raise typer.Exit()


@app.callback()
def main_options(
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_show_version,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    pass


@app.command(help="Show the installed version.")
def version() -> None:
    typer.echo(__version__)


INIT_HELP = """Create a project folder with a commented config.yaml template.

Writes DIRECTORY/config.yaml (every key with its default and a comment) and an
empty DIRECTORY/data/ folder. An existing config.yaml is never overwritten."""


@app.command(
    help=INIT_HELP,
    epilog="Example: microtriad init soils_2026",
)
def init(
    directory: Annotated[Path, typer.Argument(help="Project folder to create.")],
) -> None:
    config = directory / "config.yaml"
    if config.exists():
        typer.echo(f"Error: {config} already exists; nothing was overwritten.", err=True)
        raise typer.Exit(2)
    (directory / "data").mkdir(parents=True, exist_ok=True)
    project = "".join(c if c.isalnum() or c in "_.-" else "_" for c in directory.resolve().name)
    config.write_text(config_template(project or "my_project"), encoding="utf-8")
    typer.echo(f"Created {config}")
    typer.echo(
        "Next: put abundance.tsv, metadata.tsv and dictionary.yaml in data/, "
        f"edit network.condition_on, then run: microtriad validate {config}"
    )


VALIDATE_HELP = """Check and align the data without analysing them.

Reads the tables named in config.yaml, aligns samples, checks the dictionary
(roles, types, ranges) and the configuration, and prints every notice. A
metadata column missing from the dictionary writes dictionary.template.yaml
to fill in. Run it whenever the data or the dictionary change: it takes
seconds."""


@app.command(
    help=VALIDATE_HELP,
    epilog="Example: microtriad validate soils_2026/config.yaml",
)
def validate(config: ConfigArg) -> None:
    cfg = _guard(lambda: load_config(config))
    val = _guard(lambda: validate_inputs(cfg), cfg)
    checks = _guard(lambda: preflight(cfg, val), cfg)
    n, p = val.data.counts.shape
    typer.echo(f"Samples aligned: {n} of {val.n_samples_read} | taxa: {p}")
    for role in ("environment", "group", "block", "technical", "time"):
        names = val.dictionary.by_role(role)
        if names:
            typer.echo(f"  {role}: {', '.join(names)}")
    _notices(val.data.notices + checks)
    typer.echo("Data are valid; the configuration matches them.")


RUN_HELP = """Run the full analysis and write a dated results folder.

Stages: validation, contaminants, quality control, alpha and beta diversity,
the three networks with edge classes and evidence, modules, knockoffs,
differential network, niche curves, prediction, differential abundance and
function layer (each one only when the config asks for it or its data are
present). The folder output/DD-MM-YYYY_project/ holds report.html, the
tables, figures, manifest.json and the config used; an earlier folder is
never overwritten. Exit codes: 0 done, 1 data error, 2 configuration error,
3 internal failure."""


@app.command(
    name="run",
    help=RUN_HELP,
    epilog=(
        "Examples:\n\n"
        "microtriad run soils_2026/config.yaml\n\n"
        "microtriad run soils_2026/config.yaml --profile quick --only network\n\n"
        "microtriad run soils_2026/config.yaml --resume"
    ),
)
def run_command(
    config: ConfigArg,
    only: Annotated[OnlyStage | None, typer.Option(help="Run only this stage after QC.")] = None,
    profile: Annotated[
        Profile | None,
        typer.Option(help="Override the profile in config.yaml (quick, standard, publication)."),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Reuse stages saved by an earlier run with the same data and settings.",
        ),
    ] = False,
    quiet: Annotated[bool, typer.Option(help="Do not print the stages as they start.")] = False,
) -> None:
    stage: Stage | None = None if only is None else only.value
    loaded = _guard(lambda: load_config(config))
    cfg = loaded if profile is None else _guard(lambda: loaded.with_profile(profile.value))
    saved = _guard(lambda: Checkpoints(cfg, resume=resume))
    started = datetime.now().astimezone()
    result = _guard(
        lambda: run(cfg, only=stage, progress=None if quiet else _progress, checkpoints=saved),
        cfg,
    )
    if saved.reused:
        typer.echo(f"Reused from checkpoints: {', '.join(saved.reused)}", err=True)
    finished = datetime.now().astimezone()
    out = _guard(
        lambda: write_results(
            result, config_path=config.resolve(), started=started, finished=finished
        )
    )
    _notices(result.notices)
    typer.echo(f"Samples after QC: {len(result.data.counts)}")
    if result.network is not None:
        counts = result.network.edges["edge_class"].value_counts().to_dict()
        typer.echo(f"Edges: {len(result.network.edges)} {counts}")
    typer.echo(f"Results in {out}")


def _numbers(text: str, kind: type[T], option: str) -> list[T]:
    try:
        values = [kind(v) for v in text.split(",") if v.strip()]  # type: ignore[call-arg]
    except ValueError as err:
        raise typer.BadParameter(f"{option} takes comma-separated numbers: {text!r}") from err
    if not values or any(v <= 0 for v in values):  # type: ignore[operator]
        raise typer.BadParameter(f"{option} takes positive numbers: {text!r}")
    return values


DESIGN_HELP = """Plan the sample size: expected precision and sensitivity for each n.

Fits a simulator to the project's data (environmental effects, latent
factors, a network as dense as the pilot's), simulates studies of each size
and runs the network analysis on each. Writes plan.tsv, plan_summary.tsv and
the plan chart next to the results folders."""


@app.command(
    help=DESIGN_HELP,
    epilog="Example: microtriad design soils_2026/config.yaml --n 50,100,200,400 --reps 5",
)
def design(
    config: ConfigArg,
    n: Annotated[str, typer.Option("--n", help="Sample sizes, e.g. 50,100,200,400.")],
    reps: Annotated[int, typer.Option(min=1, help="Simulations per scenario.")] = 3,
    depth: Annotated[
        str, typer.Option(help="Sequencing depth relative to the pilot, e.g. 0.5,1,2.")
    ] = "1",
    gradient: Annotated[
        str, typer.Option(help="Environmental effect relative to the pilot, e.g. 0.5,1.")
    ] = "1",
) -> None:
    sizes = _numbers(n, int, "--n")
    depths = _numbers(depth, float, "--depth")
    gradients = _numbers(gradient, float, "--gradient")
    cfg = _guard(lambda: load_config(config))
    started = datetime.now().astimezone()
    result = _guard(
        lambda: plan_sample_size(cfg, sizes, reps=reps, depth_factors=depths, gradients=gradients),
        cfg,
    )
    finished = datetime.now().astimezone()
    out = _guard(
        lambda: write_plan(result, config_path=config.resolve(), started=started, finished=finished)
    )
    _notices(result.notices)
    typer.echo(
        f"Pilot: {len(result.model.design)} samples, {len(result.model.taxa)} taxa, "
        f"{len(result.model.truth)} simulated edges, {result.model.n_latent} latent factor(s)"
    )
    for row in result.summary.itertuples(index=False):
        typer.echo(
            f"  n={row.n:<5} depth x{row.depth_factor:g} gradient x{row.gradient:g}: "
            f"precision {row.precision_mean:.2f}, sensitivity {row.sensitivity_mean:.2f}"
        )
    typer.echo(f"Results in {out}")


EXPLAIN_HELP = """Explain error and notice codes (E, C and W series).

Prints what the code means and what to do. Without a code, lists them all."""


@app.command(
    help=EXPLAIN_HELP,
    epilog="Examples:\n\nmicrotriad explain W115\n\nmicrotriad explain e003 w203",
)
def explain(
    codes: Annotated[
        list[str] | None, typer.Argument(help="One or more codes, e.g. W115 E003.")
    ] = None,
) -> None:
    if not codes:
        for title, entries in SECTIONS:
            typer.echo(title)
            for listed in entries:
                typer.echo(f"  {listed.code}  {plain(listed.meaning)}")
        return
    unknown: list[str] = []
    for raw in codes:
        entry = CODES.get(raw.strip().upper())
        if entry is None:
            unknown.append(raw)
            continue
        typer.echo(f"{entry.code} ({series_of(entry.code)})")
        typer.echo(f"  Meaning:    {plain(entry.meaning)}")
        typer.echo(f"  What to do: {plain(entry.action)}")
    if unknown:
        typer.echo(
            f"Unknown code(s): {', '.join(unknown)}. Run 'microtriad explain' for the list.",
            err=True,
        )
        raise typer.Exit(2)


OPTIONAL = [
    ("h5py", "biom", "HDF5 BIOM tables"),
    ("igraph", "core", "modules (Leiden)"),
    ("matplotlib", "core", "PNG figures"),
    ("qiime2", "QIIME 2", "the QIIME 2 plugin"),
]


def _r_packages(rscript: str) -> dict[str, bool]:
    from microtriad.differential.r_methods import R_PACKAGES

    names = sorted(set(R_PACKAGES.values()))
    quoted = ", ".join(f'"{n}"' for n in names)
    code = f"cat(sapply(c({quoted}), requireNamespace, quietly = TRUE))"
    try:
        out = subprocess.run(
            [rscript, "-e", code], capture_output=True, text=True, timeout=120, check=False
        ).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return {n: v == "TRUE" for n, v in zip(names, out, strict=False)}


@app.command(help="Check the installation: version, optional packages and R methods.")
def info() -> None:
    from microtriad.differential.r_methods import R_PACKAGES, find_rscript

    typer.echo(f"microtriad {__version__}")
    typer.echo(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    typer.echo("Optional Python packages:")
    for module, extra, use in OPTIONAL:
        found = importlib.util.find_spec(module) is not None
        typer.echo(f"  {module:<11} {'yes' if found else 'no ':<4} {use} ({extra})")
    rscript = find_rscript()
    if rscript is None:
        typer.echo("R: not found (differential.r_methods will be skipped with W306)")
        return
    typer.echo("R: found")
    available = _r_packages(rscript)
    for method, package in R_PACKAGES.items():
        present = available.get(package)
        state = "?" if present is None else ("yes" if present else "no")
        typer.echo(f"  {method:<11} {state:<4} R package {package}")


def main() -> None:  # pragma: no cover
    _force_utf8()
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
