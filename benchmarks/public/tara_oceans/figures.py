from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [BLUE, ORANGE, AQUA]
CLASSES = ["conditional", "indeterminate", "latent_mediated", "environment_mediated"]
CLASS_COLOR = {
    "conditional": BLUE,
    "environment_mediated": ORANGE,
    "latent_mediated": AQUA,
    "indeterminate": GREY,
}
CLASS_LABEL = {
    "conditional": "conditional",
    "environment_mediated": "environment-mediated",
    "latent_mediated": "latent-mediated",
    "indeterminate": "indeterminate",
}

plt.rcParams.update(
    {
        "font.size": 10,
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


def load(folder: Path) -> dict:
    run = next(
        p
        for p in sorted(folder.iterdir())
        if p.is_dir() and p.name != "checks" and not p.name.startswith(".")
    )
    checks = folder / "checks"
    factors = checks / "latent_factors.tsv"
    return {
        "manifest": json.loads((run / "manifest.json").read_text(encoding="utf-8")),
        "edges": pd.read_csv(run / "05_network/edges.tsv", sep="\t"),
        "stability": pd.read_csv(run / "05_network/stability_curve.tsv", sep="\t"),
        "alpha": pd.read_csv(run / "03_diversity/alpha.tsv", sep="\t", index_col=0),
        "checks": json.loads((checks / "check_summary.json").read_text(encoding="utf-8")),
        "factors": pd.read_csv(factors, sep="\t") if factors.exists() else None,
    }


def suptitle(fig: plt.Figure, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=11.5)


def edge_classes(runs: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    n = len(runs)
    height = 0.8 / n
    for ax, (title, key) in zip(
        axes,
        (("Real environment", "edges_real"), ("Placebo (environment permuted)", "edges_placebo")),
        strict=True,
    ):
        for k, (label, data) in enumerate(runs.items()):
            values = [data["checks"][key].get(c, 0) for c in CLASSES]
            ys = [i + (k - (n - 1) / 2) * height for i in range(len(CLASSES))]
            ax.barh(ys, values, height=height * 0.92, color=SERIES[k], label=label)
            for y, v in zip(ys, values, strict=True):
                ax.text(v + 8, y, str(v), va="center", fontsize=8, color=TEXT)
        ax.set_yticks(range(len(CLASSES)), [CLASS_LABEL[c] for c in CLASSES])
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("edges")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="model", loc="outside right center")
    suptitle(fig, "Edge classes: conditioning on noise must not create environment-mediated edges")
    fig.savefig(out / "1_edge_classes.png")
    plt.close(fig)


def frequencies(before: tuple[str, dict], after: tuple[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.4), sharex=True, sharey=True)
    for ax, (label, data) in zip(axes, (before, after), strict=True):
        e = data["edges"]
        net = data["manifest"]["network"]
        latent = e["freq_latent"].notna().any()
        final = e["freq_latent"] if latent else e["freq_conditional"]
        for cls in ("indeterminate", "conditional", "latent_mediated", "environment_mediated"):
            mask = e["edge_class"] == cls
            if not mask.any():
                continue
            ax.scatter(
                e.loc[mask, "freq_marginal"],
                final[mask],
                s=13,
                color=CLASS_COLOR[cls],
                edgecolors="white",
                linewidths=0.5,
                label=f"{CLASS_LABEL[cls]} ({int(mask.sum())})",
            )
        for y, name in ((net["high_threshold"], "high"), (net["low_threshold"], "low")):
            ax.axhline(y, color=MUTED, linewidth=0.8, linestyle="--")
            ax.text(
                1.03,
                y,
                f"{name}\n{y}",
                color=MUTED,
                fontsize=8,
                va="center",
                transform=ax.get_yaxis_transform(),
                clip_on=False,
            )
        ax.set_title(label, loc="left", fontsize=10.5)
        ax.set_xlabel("frequency, marginal network")
        ax.set_ylabel(
            "frequency, " + ("environment + latent factors" if latent else "conditional network")
        )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.5, handletextpad=0.2)
    suptitle(fig, "Each edge: stability before and after removing environment and latent factors")
    fig.savefig(out / "2_frequencies.png")
    plt.close(fig)


def stability(label: str, data: dict, out: Path) -> None:
    s, net = data["stability"], data["manifest"]["network"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    curves = [
        ("instability_marginal", "marginal", BLUE, net["lambda_marginal"]),
        ("instability_conditional", "environment", ORANGE, net["lambda_conditional"]),
        ("instability_latent", "environment + latent", AQUA, net.get("lambda_latent")),
    ]
    for col, name, color, chosen in curves:
        if col not in s.columns:
            continue
        ax.plot(s["lambda"], s[col], color=color, linewidth=2, label=name)
        ax.axvline(chosen, color=color, linewidth=0.8, linestyle=":")
    ax.axhline(net["stars_beta"], color=MUTED, linewidth=0.8, linestyle="--")
    ax.text(
        s["lambda"].max(),
        net["stars_beta"] + 0.002,
        f"β = {net['stars_beta']}",
        color=MUTED,
        fontsize=8,
        ha="right",
    )
    ax.set_xscale("log")
    ticks = [0.05, 0.1, 0.2, 0.4, 0.6]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("λ (log scale); dotted: chosen λ")
    ax.set_ylabel("instability D(λ)")
    ax.legend(loc="upper right")
    ax.set_title(
        f"StARS ({label}): densest network with instability ≤ β", loc="left", fontsize=11.5
    )
    fig.savefig(out / "3_stability.png")
    plt.close(fig)


def diversity(alpha: pd.DataFrame, metadata: pd.DataFrame, out: Path) -> None:
    alpha = alpha.join(metadata["layer"])
    order = ["SRF", "DCM", "MIX", "MES"]
    names = {
        "SRF": "surface",
        "DCM": "deep chlorophyll\nmaximum",
        "MIX": "mixed layer",
        "MES": "mesopelagic",
    }
    fig, ax = plt.subplots(figsize=(7, 3.9))
    groups = [alpha.loc[alpha["layer"] == g, "q1"] for g in order]
    ax.boxplot(
        groups,
        widths=0.45,
        showfliers=False,
        medianprops={"color": BLUE, "linewidth": 2},
        boxprops={"color": MUTED},
        whiskerprops={"color": MUTED},
        capprops={"color": MUTED},
    )
    for i, g in enumerate(groups, start=1):
        jitter = (pd.Series(range(len(g))) % 7 - 3) * 0.035
        ax.scatter(i + jitter.to_numpy(), g, s=12, color=BLUE, alpha=0.55, edgecolors="none")
    labels = [f"{names[g]}\n(n = {len(x)})" for g, x in zip(order, groups, strict=True)]
    ax.set_xticks(range(1, len(order) + 1), labels)
    ax.set_ylabel("Hill number q = 1 (effective genera)")
    ax.grid(axis="x", visible=False)
    ax.set_title(
        "Alpha diversity by layer: the mesopelagic is the most diverse", loc="left", fontsize=11.5
    )
    fig.savefig(out / "4_diversity_by_layer.png")
    plt.close(fig)


def latent_factors(label: str, data: dict, out: Path) -> None:
    f = data["factors"]
    kept = int(data["manifest"]["network"]["latent_factors"])
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    colors = [AQUA if c <= kept else GREY for c in f["component"]]
    ax.bar(f["component"], f["r2_unused_metadata"], color=colors, width=0.65)
    ax.plot(
        f["component"],
        f["r2_null_95"],
        color=MUTED,
        linewidth=1.2,
        linestyle="--",
        marker="o",
        markersize=3,
    )
    ax.text(
        f["component"].max() + 0.45,
        f["r2_null_95"].iloc[-1],
        "permutation\nnull 95%",
        color=MUTED,
        fontsize=8,
        va="center",
    )
    for _, row in f.iterrows():
        name = row["top_variable"].replace("size_fraction_0.22-3", "size fraction")
        name = name.replace("layer_", "layer ").replace("_", " ")
        ax.text(
            row["component"],
            row["r2_unused_metadata"] + 0.012,
            name,
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=TEXT,
        )
    ax.set_xticks(f["component"])
    ax.set_xlabel(
        f"principal component of the residual (aqua: the {kept} removed as latent factors)"
    )
    ax.set_ylabel("R² on metadata not used\nfor conditioning")
    ax.set_ylim(0, max(0.75, f["r2_unused_metadata"].max() + 0.2))
    ax.grid(axis="x", visible=False)
    ax.set_title(
        f"Latent factors ({label}) track environment measured but not conditioned on",
        loc="left",
        fontsize=11.5,
    )
    fig.savefig(out / "5_latent_factors.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the Tara Oceans result figures.")
    parser.add_argument("project", type=Path, help="prepared project (for metadata.tsv)")
    parser.add_argument("--run", action="append", required=True, help="label=result folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.run) > len(SERIES):
        parser.error(f"at most {len(SERIES)} runs (one colour each)")
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for item in args.run:
        label, folder = item.split("=", 1)
        runs[label] = load(Path(folder))
    metadata = pd.read_csv(args.project / "data/metadata.tsv", sep="\t", index_col=0)
    with_latent = [(k, v) for k, v in runs.items() if v["manifest"]["network"]["latent_factors"]]
    without = [(k, v) for k, v in runs.items() if not v["manifest"]["network"]["latent_factors"]]
    edge_classes(runs, args.out)
    if with_latent and without:
        frequencies(without[0], with_latent[0], args.out)
    main_label, main_run = with_latent[0] if with_latent else next(iter(runs.items()))
    stability(main_label, main_run, args.out)
    diversity(main_run["alpha"], metadata, args.out)
    if main_run["factors"] is not None:
        latent_factors(main_label, main_run, args.out)
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
