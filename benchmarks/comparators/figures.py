from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
LIGHT_GREY = "#d9d9d9"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

METHODS = {
    "microtriad": "MicroTriad",
    "microtriad_no_latent": "MicroTriad, no latent factors",
    "flashweave": "FlashWeave (env as meta-variables)",
    "carlasso": "CAR-LASSO (env as predictors)",
    "spieceasi_slr": "SPIEC-EASI sparse + low-rank",
    "spieceasi_mb": "SPIEC-EASI MB (no env)",
    "ended": "EnDED, 3 of 3 methods",
    "ended_2of3": "EnDED, 2 of 3 methods",
    "spearman": "Spearman, FDR 5% (no env)",
}
SCENARIOS = {
    "base": "Base\n(linear, measured)",
    "unimodal": "Unimodal\nresponse",
    "measured": "Environment\nmeasured",
    "error_sd_0.5": "Measurement error\n(sd 0.5)",
    "omitted_2": "Unmeasured\ndriver",
    "unmeasured": "Unmeasured\ndriver",
}
MT_CLASSES = {
    "mt_conditional": ("conditional", BLUE),
    "mt_latent_mediated": ("latent-mediated", AQUA),
    "mt_environment_mediated": ("environment-mediated", ORANGE),
    "mt_indeterminate": ("indeterminate", GREY),
    "mt_below_threshold": ("not selected by MicroTriad", LIGHT_GREY),
}

plt.rcParams.update(
    {
        "font.size": 9.5,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.constrained_layout.use": True,
    }
)


def suptitle(fig: plt.Figure, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=11.5)


def present(frame: pd.DataFrame) -> list[str]:
    return [m for m in METHODS if m in set(frame.method)]


def dot_panels(
    scores: pd.DataFrame, metrics: dict[str, str], out: Path, title: str, limit: float | None
) -> None:
    methods = present(scores)
    scenarios = {k: v for k, v in SCENARIOS.items() if k in set(scores.scenario)}
    fig, axes = plt.subplots(
        len(metrics),
        len(scenarios),
        figsize=(3 + 2.6 * len(scenarios), 1.2 + 2.6 * len(metrics)),
        sharey=True,
        sharex="row",
        squeeze=False,
    )
    for r, (metric, label) in enumerate(metrics.items()):
        for c, (scenario, scenario_label) in enumerate(scenarios.items()):
            ax = axes[r][c]
            part = scores[scores.scenario == scenario].set_index("method")
            for y, m in enumerate(methods):
                if m not in part.index:
                    continue
                v = float(part[metric].to_dict()[m])
                color = BLUE if m.startswith("microtriad") else GREY
                ax.plot(
                    [0, v], [y, y], color=color, linewidth=2, alpha=0.35, solid_capstyle="round"
                )
                ax.plot(
                    v,
                    y,
                    "o",
                    markersize=7,
                    color=color,
                    markeredgecolor="white",
                    markeredgewidth=1.5,
                )
                top = limit if limit else float(scores[metric].max())
                ax.text(
                    v + 0.025 * top,
                    y,
                    f"{v:.2f}" if limit else f"{v:.0f}",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color=MUTED,
                )
            if limit:
                ax.set_xlim(0, limit * 1.16)
                ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            else:
                ax.set_xlim(0, max(scores[metric].max() * 1.15, 1))
            ax.grid(axis="y", visible=False)
            if r == 0:
                ax.set_title(scenario_label, loc="left", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(label)
            ax.set_yticks(range(len(methods)), [METHODS[m] for m in methods])
    axes[0][0].invert_yaxis()
    suptitle(fig, title)
    fig.savefig(out)
    plt.close(fig)


def tara_agreement(agreement: pd.DataFrame, out: Path) -> None:
    methods = [m for m in present(agreement) if m != "microtriad"]
    frame = agreement.set_index("method").loc[methods]
    fig, ax = plt.subplots(figsize=(10.5, 0.55 * len(methods) + 1.6))
    left = pd.Series(0.0, index=methods)
    for column, (label, color) in MT_CLASSES.items():
        values = frame[column]
        ax.barh(
            range(len(methods)),
            values,
            left=left,
            color=color,
            label=label,
            height=0.62,
            edgecolor="white",
            linewidth=2,
        )
        for y, (v, x0) in enumerate(zip(values, left, strict=True)):
            if v >= 0.07:
                ax.text(
                    x0 + v / 2,
                    y,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if color in (BLUE, ORANGE, AQUA) else TEXT,
                )
        left += values
    for y, n in enumerate(frame.direct):
        ax.text(1.01, y, f"{n:.0f} edges", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(methods)), [METHODS[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of the method's direct edges, by MicroTriad class")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", ncol=5, fontsize=8.5)
    suptitle(fig, "Tara Oceans: where other methods' direct edges fall in MicroTriad's triad")
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw the comparison figures from the score tables."
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--title",
        default="Simulated data (n = 200, 40 taxa, 3 replicates)",
        help="description of the simulated data, used in the first figure title",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(args.results / "scores.tsv", sep="\t")
    dot_panels(
        scores,
        {"precision": "precision of direct edges", "sensitivity": "sensitivity"},
        args.out / "1_simulated_accuracy.png",
        f"{args.title}: direct associations recovered",
        1.0,
    )
    scores = scores.assign(leak_total=scores.leak_env + scores.leak_hidden)
    dot_panels(
        scores,
        {"leak_total": "false direct edges driven by\nenvironment or unmeasured driver"},
        args.out / "2_simulated_leaks.png",
        "Simulated data: environmental pairs wrongly kept as direct associations",
        None,
    )
    agreement_file = args.results / "tara" / "agreement.tsv"
    if agreement_file.exists():
        tara_agreement(pd.read_csv(agreement_file, sep="\t"), args.out / "3_tara_agreement.png")


if __name__ == "__main__":
    main()
