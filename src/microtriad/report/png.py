from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence

import numpy as np

from microtriad.report.svg import (
    AXIS,
    CLASS_COLORS,
    CONTEXT,
    GRID,
    INK,
    INK_2,
    LABEL_AVOIDS_ALL_NODES,
    NEUTRAL,
    SLOTS,
    Band,
    Edge,
    label_is_free,
    network_layout,
    use_panels,
)

LINESTYLES = ("-", (0, (6, 4)), (0, (1.5, 3.5)), (0, (8, 3, 1.5, 3)))
MARKERS = ("o", "s", "^", "D")
DPI = 200
TITLE_PT = 11
SUBTITLE_PT = 8.5
CHAR_WIDTH = 0.56


def _plt():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "text.color": INK[0],
            "axes.labelcolor": INK_2[0],
            "axes.edgecolor": AXIS[0],
            "axes.linewidth": 0.8,
            "xtick.color": INK_2[0],
            "ytick.color": INK_2[0],
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID[0],
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )
    return plt


def _color(k: int) -> str:
    return SLOTS[k][0] if k < CLASS_COLORS else NEUTRAL[0]


def _save(fig, dpi: int) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return buf.getvalue()


def _left_edge(fig) -> float:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x0 = min(ax.get_tightbbox(renderer).x0 for ax in fig.axes if ax.get_visible())
    return x0 / fig.bbox.width


def _header(fig, ax, title: str, subtitle: str | None, above: float) -> None:
    from matplotlib.transforms import blended_transform_factory

    where = blended_transform_factory(fig.transFigure, ax.transAxes)
    left = _left_edge(fig)
    if subtitle:
        ax.annotate(
            subtitle,
            (left, 1),
            xycoords=where,
            xytext=(0, above),
            textcoords="offset points",
            fontsize=SUBTITLE_PT,
            color=INK_2[0],
            va="bottom",
            annotation_clip=False,
        )
        above += 14
    ax.annotate(
        title,
        (left, 1),
        xycoords=where,
        xytext=(0, above),
        textcoords="offset points",
        fontsize=TITLE_PT,
        fontweight="bold",
        color=INK[0],
        va="bottom",
        annotation_clip=False,
    )


def _legend_row(fig, ax, handles, labels, handlelength: float = 2.2) -> None:
    from matplotlib.transforms import blended_transform_factory

    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(_left_edge(fig), 1.0),
        bbox_transform=blended_transform_factory(fig.transFigure, ax.transAxes),
        ncol=len(labels),
        fontsize=8.5,
        handlelength=handlelength,
        columnspacing=1.6,
        borderaxespad=0.2,
    )


def line_chart(
    x: Sequence[float],
    series: Mapping[str, Band],
    *,
    title: str,
    x_label: str,
    y_label: str,
    subtitle: str | None = None,
    y_range: tuple[float, float] = (0.0, 1.0),
    log_x: bool = True,
    reverse_x: bool = False,
    x_ticks: Sequence[float] | None = None,
    reference: tuple[float, str] | None = None,
    marks: Mapping[str, float] | None = None,
    markers: bool = True,
    dpi: int = DPI,
    **unused: object,
) -> bytes:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    full_x = list(x)
    handles = []
    for slot, (name, (mean, low, high)) in enumerate(series.items()):
        keep = [k for k, v in enumerate(mean) if v is not None and math.isfinite(v)]
        if not keep:
            continue
        xs = [full_x[k] for k in keep]
        ys = [mean[k] for k in keep]
        color = SLOTS[slot % 4][0]
        if low is not None and high is not None:
            ax.fill_between(
                xs, [low[k] for k in keep], [high[k] for k in keep], color=color, alpha=0.14, lw=0
            )
        (line,) = ax.plot(
            xs,
            ys,
            color=color,
            lw=2,
            ls=LINESTYLES[slot % 4],
            marker="o" if markers else None,
            ms=5,
            mec="white",
            mew=1.2,
            label=name,
            solid_capstyle="round",
        )
        handles.append(line)
        if marks and name in marks:
            k = int(np.argmin([abs(v - marks[name]) for v in xs]))
            ax.plot([xs[k]], [ys[k]], "o", ms=8, color=color, mec="white", mew=1.8, zorder=4)
    if reference is not None:
        ax.axhline(reference[0], color=INK_2[0], lw=0.9, ls=(0, (4, 4)))
        ax.annotate(
            reference[1],
            (0.995, reference[0]),
            xycoords=("axes fraction", "data"),
            xytext=(0, 4),
            textcoords="offset points",
            color=INK_2[0],
            fontsize=8,
            ha="right",
        )
    if log_x:
        ax.set_xscale("log")
    ticks = list(x) if x_ticks is None else list(x_ticks)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)
    if reverse_x:
        ax.invert_xaxis()
    ax.set_ylim(*y_range)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    legend = len(handles) > 1
    if legend:
        _legend_row(fig, ax, handles, [h.get_label() for h in handles], 3.8)
    _header(fig, ax, title, subtitle, 20 if legend else 6)
    return _save(fig, dpi)


def class_scatter(
    x: Sequence[float],
    y: Sequence[float],
    classes: Sequence[str],
    order: Sequence[str],
    tips: Sequence[str] = (),
    *,
    title: str,
    x_label: str,
    y_label: str,
    subtitle: str | None = None,
    guides: Sequence[float] = (),
    guide_labels: Sequence[str] = (),
    dpi: int = DPI,
    **unused: object,
) -> bytes:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    rng = np.random.default_rng(0)
    xa = np.asarray(x, dtype=float) + rng.uniform(-0.006, 0.006, len(x))
    ya = np.asarray(y, dtype=float) + rng.uniform(-0.006, 0.006, len(y))
    cls = np.asarray(classes)
    labels = list(guide_labels) + [""] * len(guides)
    for g, label in zip(guides, labels, strict=False):
        ax.axvline(g, color=INK_2[0], lw=0.8, ls=(0, (3, 4)), alpha=0.7)
        ax.axhline(g, color=INK_2[0], lw=0.8, ls=(0, (3, 4)), alpha=0.7)
        if label:
            ax.annotate(
                label,
                (g, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                color=INK_2[0],
            )
            ax.annotate(
                label,
                (1.0, g),
                xycoords=("axes fraction", "data"),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=INK_2[0],
            )
    counts = {name: int((cls == name).sum()) for name in order}
    shown = [(k, name) for k, name in enumerate(order) if counts[name]]
    handles = {}
    for k, name in sorted(shown, key=lambda item: -counts[item[1]]):
        sel = cls == name
        handles[name] = ax.scatter(
            xa[sel],
            ya[sel],
            s=20,
            marker=MARKERS[k % 4],
            color=_color(k),
            alpha=0.8,
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    from matplotlib.transforms import blended_transform_factory

    ax.legend(
        [handles[name] for _, name in shown],
        [f"{name} ({counts[name]:,})" for _, name in shown],
        loc="lower left",
        bbox_to_anchor=(_left_edge(fig), 1.05),
        bbox_transform=blended_transform_factory(fig.transFigure, ax.transAxes),
        ncol=2,
        fontsize=8.5,
        handletextpad=0.3,
        columnspacing=1.4,
        borderaxespad=0,
    )
    rows = math.ceil(len(shown) / 2)
    _header(fig, ax, title, subtitle, 14 + 13 * rows + 10)
    return _save(fig, dpi)


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    subtitle: str | None = None,
    keys: Sequence[str] | None = None,
    shares: bool = False,
    dpi: int = DPI,
    **unused: object,
) -> bytes:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.8, 0.35 + 0.42 * len(labels)))
    pos = np.arange(len(labels))[::-1]
    colors = [SLOTS[0][0] if keys is None else _key_color(keys[k]) for k in range(len(labels))]
    ax.barh(pos, values, color=colors, height=0.5)
    total = sum(values)
    for p, v in zip(pos, values, strict=True):
        text = f"{v:,g}" + (f" ({v / total:.0%})" if shares and total else "")
        ax.annotate(
            text, (v, p), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5
        )
    ax.set_yticks(pos, labels, color=INK[0])
    ax.grid(visible=False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, max(max(values, default=0), 1) * 1.28)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    _header(fig, ax, title, subtitle, 6)
    return _save(fig, dpi)


def _key_color(key: str) -> str:
    return NEUTRAL[0] if key == "n" else SLOTS[int(key) - 1][0]


def _place(ax, fig, cands, size: float, nodes) -> None:
    """Label placement in pixels; ``nodes`` is (x, y, radius in points) for every node."""
    from matplotlib.patheffects import withStroke

    fig.canvas.draw()
    to_px = ax.transData.transform
    scale = fig.dpi / 72
    bbox = ax.get_window_extent()
    boxes: list[tuple[float, float, float, float]] = []
    obstacles = [(*to_px((x, y)), r * scale) for x, y, r in nodes]
    centres = {(round(x, 6), round(y, 6)): k for k, (x, y, _) in enumerate(nodes)}
    for x, y, r_pt, text in cands:
        own = centres.get((round(x, 6), round(y, 6)), -1)
        cx, cy = to_px((x, y))
        w = CHAR_WIDTH * size * scale * len(text)
        h = size * scale * 1.2
        r = r_pt * scale
        gap = (r_pt + 2) * scale
        # (ha, va, offset in points, box in pixels): right, left, above, below
        options = (
            (
                "left",
                "center",
                (r_pt + 2, 0),
                (cx + gap - 2, cy - h / 2, cx + gap + w + 2, cy + h / 2),
            ),
            (
                "right",
                "center",
                (-r_pt - 2, 0),
                (cx - gap - w - 2, cy - h / 2, cx - gap + 2, cy + h / 2),
            ),
            (
                "center",
                "bottom",
                (0, r_pt + 1),
                (cx - w / 2 - 2, cy + r, cx + w / 2 + 2, cy + r + h + 2),
            ),
            (
                "center",
                "top",
                (0, -r_pt - 1),
                (cx - w / 2 - 2, cy - r - h - 2, cx + w / 2 + 2, cy - r),
            ),
        )
        for ha, va, offset, box in options:
            inside = box[0] >= bbox.x0 and box[2] <= bbox.x1 and box[1] >= bbox.y0
            inside = inside and box[3] <= bbox.y1
            if inside and label_is_free(box, boxes, obstacles, own):
                boxes.append(box)
                ax.annotate(
                    text,
                    (x, y),
                    xytext=offset,
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=size,
                    color=INK[0],
                    zorder=5,
                    path_effects=[withStroke(linewidth=2.4, foreground="white")],
                )
                break


def _panel(ax, fig, used, pairs, pos, edges, order, focus, names, labels) -> None:
    from matplotlib.collections import LineCollection

    ax.axis("off")
    rank = {c: k for k, c in enumerate(order)}
    if focus is not None:
        ctx = [pos[[i, j]] for (i, j), e in zip(pairs, edges, strict=True) if e[2] != focus]
        if ctx:
            ax.add_collection(LineCollection(ctx, colors=CONTEXT[0], linewidths=0.4, zorder=1))
    picked = [k for k, e in enumerate(edges) if focus is None or e[2] == focus]
    picked.sort(key=lambda k: -rank.get(edges[k][2], len(order)))
    for k in picked:
        i, j = pairs[k]
        slot = rank.get(edges[k][2])
        color = _color(slot) if slot is not None else NEUTRAL[0]
        style = "-" if focus is not None or slot is None else LINESTYLES[slot % 4]
        ax.plot(
            pos[[i, j], 0],
            pos[[i, j], 1],
            color=color,
            ls=style,
            lw=0.8 if focus else 1.1,
            alpha=0.85,
            zorder=2,
        )
    degree = np.zeros(len(used), dtype=int)
    for k in picked:
        i, j = pairs[k]
        degree[i] += 1
        degree[j] += 1
    radius = (1.2 if focus else 1.8) + np.minimum(degree, 12) * (0.25 if focus else 0.32)
    ax.scatter(
        pos[:, 0],
        pos[:, 1],
        s=(2 * radius) ** 2,
        color=NEUTRAL[0],
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect("equal")
    hubs = [int(k) for k in np.argsort(-degree, kind="stable")[:labels] if degree[k] > 0]
    cands = [
        (float(pos[k, 0]), float(pos[k, 1]), float(radius[k]), (names or {}).get(used[k], used[k]))
        for k in hubs
    ]
    avoid = range(len(used)) if len(used) <= LABEL_AVOIDS_ALL_NODES else hubs
    nodes = [(float(pos[k, 0]), float(pos[k, 1]), float(radius[k])) for k in avoid]
    _place(ax, fig, cands, 7.5 if focus else 8, nodes)


def network_figure(
    nodes: Sequence[str],
    edges: Sequence[Edge],
    order: Sequence[str],
    *,
    title: str,
    subtitle: str | None = None,
    names: Mapping[str, str] | None = None,
    labels: int = 12,
    seed: int = 0,
    dpi: int = DPI,
    **unused: object,
) -> bytes:
    plt = _plt()
    used, pairs, pos = network_layout(nodes, edges, seed)
    pos = pos.copy()
    pos[:, 1] = 1 - pos[:, 1]
    counts = {c: sum(1 for e in edges if e[2] == c) for c in order}
    shown = [(k, c) for k, c in enumerate(order) if counts[c]]
    if not use_panels(edges, order):
        fig, ax = plt.subplots(figsize=(7.2, 6.4))
        _panel(ax, fig, used, pairs, pos, edges, order, None, names, labels)
        handles = [
            ax.plot([], [], color=_color(k), ls=LINESTYLES[k % 4], lw=1.3)[0] for k, _ in shown
        ]
        _legend_row(fig, ax, handles, [f"{c} ({counts[c]:,})" for _, c in shown], 3.4)
        _header(fig, ax, title, subtitle, 20)
        return _save(fig, dpi)
    cols = 2
    rows = math.ceil(len(shown) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 4.7 * rows + 0.2), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.94, wspace=0.04, hspace=0.12)
    for n, ax in enumerate(axes.ravel()):
        if n >= len(shown):
            ax.axis("off")
            continue
        k, c = shown[n]
        _panel(ax, fig, used, pairs, pos, edges, order, c, names, max(labels // 2, 4))
        ax.plot([], [], color=_color(k), lw=2.2)
        ax.legend(
            [ax.lines[-1]],
            [f"{c}: {counts[c]:,} edges"],
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            handlelength=1.6,
            borderaxespad=0.1,
            prop={"weight": "bold", "size": 9.5},
        )
    _header(fig, axes[0, 0], title, subtitle, 24)
    return _save(fig, dpi)
