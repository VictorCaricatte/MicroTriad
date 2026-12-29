from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from html import escape

import numpy as np

SLOTS = (
    ("#257de0", "#338ced"),
    ("#f47230", "#e76624"),
    ("#00b894", "#00a888"),
    ("#f2a600", "#d28e05"),
)
NEUTRAL = ("#8c8c8c", "#7a7a7a")
SURFACE = ("#ffffff", "#191919")
INK = ("#191919", "#efefef")
INK_2 = ("#666666", "#9c9c9c")
GRID = ("#e7e7e7", "#303030")
AXIS = ("#c2c2c2", "#474747")
CONTEXT = ("#dedede", "#363636")
DASHES = ("", "6 4", "1.5 3.5", "8 3 1.5 3")
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
CLASS_COLORS = 3
PANEL_MIN_EDGES = 120
CHAR_WIDTH = 0.56
# Up to this many nodes, labels avoid every node; above it, only the labelled ones
# (in a dense layout every place is near some node, and most labels would be lost).
LABEL_AVOIDS_ALL_NODES = 80


def class_key(k: int) -> str:
    return str(k + 1) if k < CLASS_COLORS else "n"


def _css() -> str:
    def rules(mode: int) -> str:
        out = [
            f".mt-bg{{fill:{SURFACE[mode]}}}",
            f".mt-ink{{fill:{INK[mode]}}}",
            f".mt-ink2{{fill:{INK_2[mode]}}}",
            f".mt-grid{{stroke:{GRID[mode]}}}",
            f".mt-axis{{stroke:{AXIS[mode]}}}",
            f".mt-ref{{stroke:{INK_2[mode]}}}",
            f".mt-ring{{stroke:{SURFACE[mode]}}}",
            f".mt-ctx{{stroke:{CONTEXT[mode]}}}",
            f".mt-halo{{stroke:{SURFACE[mode]};stroke-width:3px;paint-order:stroke;"
            "stroke-linejoin:round}",
            f".mt-ln{{stroke:{NEUTRAL[mode]}}}",
            f".mt-fn{{fill:{NEUTRAL[mode]}}}",
        ]
        for k, slot in enumerate(SLOTS, start=1):
            out.append(f".mt-l{k}{{stroke:{slot[mode]}}}")
            out.append(f".mt-f{k}{{fill:{slot[mode]}}}")
        return "".join(out)

    return (
        f"text{{font-family:{FONT}}}"
        + rules(0)
        + "@media (prefers-color-scheme: dark){"
        + rules(1)
        + "}"
    )


STYLE = _css()


def _fmt(v: float) -> str:
    if v != 0 and abs(v) < 0.1:
        return f"{v:.2g}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def text_width(text: str, size: float) -> float:
    return CHAR_WIDTH * size * len(text)


def _head(subtitle: str | None) -> int:
    return 58 if subtitle else 38


def _open(width: int, height: int, title: str, subtitle: str | None) -> tuple[list[str], int]:
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' "
        f"width='{width}' height='{height}' role='img' aria-label='{escape(title)}'>",
        f"<style>{STYLE}</style>",
        f"<rect class='mt-bg' width='{width}' height='{height}'/>",
        f"<text class='mt-ink' x='16' y='26' font-size='15' font-weight='600'>"
        f"{escape(title)}</text>",
    ]
    if subtitle:
        out.append(f"<text class='mt-ink2' x='16' y='46' font-size='12'>{escape(subtitle)}</text>")
    return out, _head(subtitle)


def _tip(text: str) -> str:
    return f"<title>{escape(text)}</title>"


def _legend(items: Sequence[tuple[str, str]], x: float, y: float, width: float) -> list[str]:
    out = []
    start = x
    for label, key in items:
        step = 30 + text_width(label, 12) + 16
        if x > start and x + step > width - 8:
            x, y = start, y + 20
        out.append(f"<g transform='translate({x:.1f} {y:.1f})'>{key}</g>")
        out.append(
            f"<text class='mt-ink' x='{x + 26:.1f}' y='{y + 4:.1f}' font-size='12'>"
            f"{escape(label)}</text>"
        )
        x += step
    return out


def _legend_height(labels: Sequence[str], width: float) -> int:
    x, rows = 16.0, 1
    for label in labels:
        step = 30 + text_width(label, 12) + 16
        if x > 16 and x + step > width - 8:
            x, rows = 16.0, rows + 1
        x += step
    return 20 * rows


def _line_key(key: str, dash: str = "") -> str:
    style = f" stroke-dasharray='{dash}'" if dash else ""
    return f"<line class='mt-l{key}' x1='0' x2='20' y1='0' y2='0' stroke-width='2.5'{style}/>"


def _ticks(lo: float, hi: float, log: bool, count: int = 5) -> list[float]:
    if log:
        lo_e, hi_e = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        cand = [m * 10.0**e for e in range(lo_e, hi_e + 1) for m in (1, 2, 5)]
        ticks = [t for t in cand if lo <= t <= hi]
        while len(ticks) > count:
            ticks = ticks[::2]
        return ticks
    step = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(step)) if step > 0 else 1
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= step), default=step)
    first = math.ceil(lo / step) * step
    return [first + k * step for k in range(int((hi - first) / step + 1e-9) + 1)]


class _Frame:
    def __init__(
        self,
        width: int,
        height: int,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        log_x: bool = False,
        reverse_x: bool = False,
        margins: tuple[float, float, float, float] = (60, 24, 48, 52),
    ) -> None:
        self.left, self.right, self.top, self.bottom = margins
        self.pw = width - self.left - self.right
        self.ph = height - self.top - self.bottom
        self.log_x, self.reverse_x = log_x, reverse_x
        self.x0, self.x1 = (math.log(v) for v in x_range) if log_x else x_range
        self.y0, self.y1 = y_range

    def x(self, v: float) -> float:
        t = ((math.log(v) if self.log_x else v) - self.x0) / ((self.x1 - self.x0) or 1.0)
        return self.left + (1 - t if self.reverse_x else t) * self.pw

    def y(self, v: float) -> float:
        v = min(max(v, self.y0), self.y1)
        return self.top + (1 - (v - self.y0) / ((self.y1 - self.y0) or 1.0)) * self.ph

    def axes(
        self, x_ticks: Sequence[float], y_ticks: Sequence[float], x_label: str, y_label: str
    ) -> list[str]:
        out = []
        for v in y_ticks:
            y = self.y(v)
            out.append(
                f"<line class='mt-grid' x1='{self.left}' x2='{self.left + self.pw}' "
                f"y1='{y:.1f}' y2='{y:.1f}'/>"
            )
            out.append(
                f"<text class='mt-ink2' x='{self.left - 8}' y='{y + 4:.1f}' font-size='11' "
                f"text-anchor='end'>{_fmt(v)}</text>"
            )
        base = self.top + self.ph
        out.append(
            f"<line class='mt-axis' x1='{self.left}' x2='{self.left + self.pw}' "
            f"y1='{base}' y2='{base}'/>"
        )
        for v in x_ticks:
            out.append(
                f"<text class='mt-ink2' x='{self.x(v):.1f}' y='{base + 18}' font-size='11' "
                f"text-anchor='middle'>{_fmt(v)}</text>"
            )
        out.append(
            f"<text class='mt-ink2' x='{self.left + self.pw / 2:.1f}' y='{base + 38}' "
            f"font-size='12' text-anchor='middle'>{escape(x_label)}</text>"
        )
        out.append(
            f"<text class='mt-ink2' transform='translate(16 {self.top + self.ph / 2:.1f}) "
            f"rotate(-90)' font-size='12' text-anchor='middle'>{escape(y_label)}</text>"
        )
        return out


Band = tuple[Sequence[float], Sequence[float] | None, Sequence[float] | None]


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
    width: int = 640,
    height: int = 400,
) -> str:
    out, head = _open(width, height, title, subtitle)
    names = list(series)
    legend_h = _legend_height(names, width) if len(names) > 1 else 0
    if legend_h:
        keys = [(n, _line_key(str(k + 1), DASHES[k % 4])) for k, n in enumerate(names)]
        out += _legend(keys, 16, head + 6, width)
    top = head + legend_h + 14
    f = _Frame(
        width,
        height,
        (min(x), max(x)),
        y_range,
        log_x=log_x,
        reverse_x=reverse_x,
        margins=(64, 24, top, 52),
    )
    ticks = list(x) if x_ticks is None else list(x_ticks)
    out += f.axes(ticks, _ticks(*y_range, log=False), x_label, y_label)
    if reference is not None:
        y = f.y(reference[0])
        out.append(
            f"<line class='mt-ref' x1='{f.left}' x2='{f.left + f.pw}' y1='{y:.1f}' "
            f"y2='{y:.1f}' stroke-dasharray='4 4'/>"
        )
        out.append(
            f"<text class='mt-ink2' x='{f.left + f.pw - 4:.1f}' y='{y - 6:.1f}' font-size='11' "
            f"text-anchor='end'>{escape(reference[1])}</text>"
        )
    full_x = list(x)
    for slot, (name, (full_mean, low, high)) in enumerate(series.items(), start=1):
        keep = [k for k, v in enumerate(full_mean) if v is not None and math.isfinite(v)]
        if not keep:
            continue
        xs = [full_x[k] for k in keep]
        mean = [full_mean[k] for k in keep]
        if low is not None and high is not None:
            lo = [low[k] for k in keep]
            hi = [high[k] for k in keep]
            band = [f"{f.x(a):.1f},{f.y(b):.1f}" for a, b in zip(xs, hi, strict=True)]
            back = zip(reversed(xs), reversed(lo), strict=True)
            band += [f"{f.x(a):.1f},{f.y(b):.1f}" for a, b in back]
            out.append(
                f"<polygon class='mt-f{slot}' fill-opacity='0.14' points='{' '.join(band)}'/>"
            )
        dash = DASHES[(slot - 1) % 4]
        style = f" stroke-dasharray='{dash}'" if dash else ""
        pts = " ".join(f"{f.x(a):.1f},{f.y(b):.1f}" for a, b in zip(xs, mean, strict=True))
        out.append(
            f"<polyline class='mt-l{slot}' points='{pts}' fill='none' stroke-width='2' "
            f"stroke-linejoin='round' stroke-linecap='round'{style}/>"
        )
        if markers:
            for a, b in zip(xs, mean, strict=True):
                out.append(
                    f"<circle class='mt-f{slot} mt-ring' cx='{f.x(a):.1f}' cy='{f.y(b):.1f}' "
                    f"r='4.5' stroke-width='2'>{_tip(f'{name}: {_fmt(b)} at {_fmt(a)}')}</circle>"
                )
        if marks and name in marks:
            at = marks[name]
            k = int(np.argmin([abs(v - at) for v in xs]))
            out.append(
                f"<circle class='mt-f{slot} mt-ring' cx='{f.x(xs[k]):.1f}' "
                f"cy='{f.y(mean[k]):.1f}' r='6' stroke-width='2'>"
                f"{_tip(f'{name}: chosen at {_fmt(at)}, value {_fmt(mean[k])}')}</circle>"
            )
    out.append("</svg>")
    return "\n".join(out)


SHAPES = ("circle", "square", "triangle", "diamond")


def _marker(shape: str, cx: float, cy: float, cls: str, tip: str, r: float = 4.2) -> str:
    if shape == "circle":
        body = f"<circle class='{cls}' cx='{cx:.1f}' cy='{cy:.1f}' r='{r}'"
    elif shape == "square":
        body = f"<rect class='{cls}' x='{cx - r:.1f}' y='{cy - r:.1f}' width='{2 * r:.1f}'"
        body += f" height='{2 * r:.1f}'"
    elif shape == "triangle":
        pts = f"{cx:.1f},{cy - r * 1.2:.1f} {cx - r * 1.1:.1f},{cy + r * 0.8:.1f} "
        pts += f"{cx + r * 1.1:.1f},{cy + r * 0.8:.1f}"
        body = f"<polygon class='{cls}' points='{pts}'"
    else:
        pts = f"{cx:.1f},{cy - r * 1.3:.1f} {cx + r * 1.3:.1f},{cy:.1f} "
        pts += f"{cx:.1f},{cy + r * 1.3:.1f} {cx - r * 1.3:.1f},{cy:.1f}"
        body = f"<polygon class='{cls}' points='{pts}'"
    tag = body.split()[0][1:]
    return f"{body} stroke-width='1.2' fill-opacity='0.8'>{_tip(tip)}</{tag}>"


def class_scatter(
    x: Sequence[float],
    y: Sequence[float],
    classes: Sequence[str],
    order: Sequence[str],
    tips: Sequence[str],
    *,
    title: str,
    x_label: str,
    y_label: str,
    subtitle: str | None = None,
    guides: Sequence[float] = (),
    guide_labels: Sequence[str] = (),
    width: int = 580,
    height: int = 600,
) -> str:
    out, head = _open(width, height, title, subtitle)
    counts = {name: sum(1 for c in classes if c == name) for name in order}
    shown = [(k, name) for k, name in enumerate(order) if counts[name]]
    labels = [f"{name} ({counts[name]:,})" for _, name in shown]
    legend_h = _legend_height(labels, width)
    keys = [
        (label, _marker(SHAPES[k % 4], 10, 0, f"mt-f{class_key(k)} mt-ring", name))
        for (k, name), label in zip(shown, labels, strict=True)
    ]
    out += _legend(keys, 16, head + 6, width)
    top = head + legend_h + 22
    side = min(width - 64 - 44, height - top - 52)
    f = _Frame(
        width,
        height,
        (0.0, 1.0),
        (0.0, 1.0),
        margins=(64, width - 64 - side, top, height - top - side),
    )
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    out += f.axes(ticks, ticks, x_label, y_label)
    for g, label in zip(guides, list(guide_labels) + [""] * len(guides), strict=False):
        gx, gy = f.x(g), f.y(g)
        out.append(
            f"<line class='mt-ref' x1='{gx:.1f}' x2='{gx:.1f}' y1='{f.top}' "
            f"y2='{f.top + f.ph}' stroke-dasharray='3 4' stroke-opacity='0.7'/>"
        )
        out.append(
            f"<line class='mt-ref' x1='{f.left}' x2='{f.left + f.pw}' y1='{gy:.1f}' "
            f"y2='{gy:.1f}' stroke-dasharray='3 4' stroke-opacity='0.7'/>"
        )
        if label:
            out.append(
                f"<text class='mt-ink2' x='{gx:.1f}' y='{f.top - 6}' font-size='11' "
                f"text-anchor='middle'>{escape(label)}</text>"
            )
            out.append(
                f"<text class='mt-ink2' x='{f.left + f.pw + 4:.1f}' y='{gy + 4:.1f}' "
                f"font-size='11'>{escape(label)}</text>"
            )
    rng = np.random.default_rng(0)
    jx = rng.uniform(-0.006, 0.006, len(x))
    jy = rng.uniform(-0.006, 0.006, len(x))
    for k, name in sorted(shown, key=lambda item: -counts[item[1]]):
        cls = f"mt-f{class_key(k)} mt-ring"
        for a, b, c, t, dx, dy in zip(x, y, classes, tips, jx, jy, strict=True):
            if c == name:
                out.append(_marker(SHAPES[k % 4], f.x(a + dx), f.y(b + dy), cls, t))
    out.append("</svg>")
    return "\n".join(out)


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    subtitle: str | None = None,
    keys: Sequence[str] | None = None,
    shares: bool = False,
    width: int = 580,
    row: int = 34,
) -> str:
    label_w = 16 + text_width(max(labels, key=len, default="    "), 12) + 8
    height = _head(subtitle) + 10 + row * len(labels) + 12
    out, head = _open(width, height, title, subtitle)
    total = sum(values)
    span = max(max(values, default=0), 1)
    pw = width - label_w - 96
    bar = 16
    for k, (label, v) in enumerate(zip(labels, values, strict=True)):
        y = head + 10 + k * row
        mid = y + row / 2
        w = max(pw * v / span, 0)
        key = "1" if keys is None else keys[k]
        text = f"{v:,g}"
        if shares and total:
            text += f" ({v / total:.0%})"
        out.append(
            f"<text class='mt-ink' x='{label_w - 8:.1f}' y='{mid + 4:.1f}' font-size='12' "
            f"text-anchor='end'>{escape(label)}</text>"
        )
        if w > 0:
            r = min(4, w / 2)
            top = mid - bar / 2
            out.append(
                f"<path class='mt-f{key}' d='M{label_w:.1f},{top:.1f} h{w - r:.1f} "
                f"a{r},{r} 0 0 1 {r},{r} v{bar - 2 * r:.1f} a{r},{r} 0 0 1 {-r},{r} "
                f"h{-(w - r):.1f} z'>{_tip(f'{label}: {text}')}</path>"
            )
        out.append(
            f"<text class='mt-ink' x='{label_w + w + 6:.1f}' y='{mid + 4:.1f}' "
            f"font-size='12'>{escape(text)}</text>"
        )
    out.append(
        f"<line class='mt-axis' x1='{label_w:.1f}' x2='{label_w:.1f}' y1='{head + 8}' "
        f"y2='{head + 12 + row * len(labels)}'/>"
    )
    out.append("</svg>")
    return "\n".join(out)


def spring_layout(n: int, edges: Sequence[tuple[int, int]], *, iters: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 1, (n, 2))
    if n < 2:
        return pos
    k = math.sqrt(1.0 / n)
    e = np.asarray(edges, dtype=int).reshape(-1, 2)
    temp = 0.1
    for _ in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta**2).sum(-1)) + 1e-9
        disp = (delta * (k * k / dist**2)[:, :, None]).sum(axis=1)
        if len(e):
            d = pos[e[:, 0]] - pos[e[:, 1]]
            dl = np.sqrt((d**2).sum(-1)) + 1e-9
            pull = d * (dl / k)[:, None]
            np.add.at(disp, e[:, 0], -pull)
            np.add.at(disp, e[:, 1], pull)
        disp += (0.5 - pos) * 2.0 * math.sqrt(n)
        length = np.sqrt((disp**2).sum(-1)) + 1e-9
        pos += disp / length[:, None] * np.minimum(length, temp)[:, None]
        temp *= 0.985
    pos -= pos.min(axis=0)
    pos /= np.maximum(pos.max(axis=0), 1e-9)
    return pos


Box = tuple[float, float, float, float]


def label_is_free(
    box: Box, boxes: Sequence[Box], nodes: Sequence[tuple[float, float, float]], own: int
) -> bool:
    """True when a label box overlaps no other label and no node but its own."""
    if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes):
        return False
    for k, (nx, ny, nr) in enumerate(nodes):
        if k == own:
            continue
        dx = nx - min(max(nx, box[0]), box[2])
        dy = ny - min(max(ny, box[1]), box[3])
        if dx * dx + dy * dy < (nr + 1) ** 2:
            return False
    return True


def place_labels(
    candidates: Sequence[tuple[float, float, float, str]],
    size: float,
    bounds: Box,
    nodes: Sequence[tuple[float, float, float]] = (),
) -> list[tuple[float, float, str, str]]:
    """Greedy label placement: right of the node, left, above, then below.

    Returns (x, centre y, text-anchor, text). A label is skipped when every
    position would overlap a label already placed, a node other than its own
    (``nodes``: centre and radius of every node) or leave ``bounds``.
    """
    x0, y0, x1, y1 = bounds
    boxes: list[Box] = []
    placed = []
    centres = {(round(nx, 3), round(ny, 3)): k for k, (nx, ny, _) in enumerate(nodes)}
    for cx, cy, r, text in candidates:
        own = centres.get((round(cx, 3), round(cy, 3)), -1)
        w, h = text_width(text, size), size * 1.2
        above = cy - r - 2 - h / 2
        below = cy + r + 2 + h / 2
        options = (
            ("start", cx + r + 3, cy, cx + r + 3),
            ("end", cx - r - 3 - w, cy, cx - r - 3),
            ("middle", cx - w / 2, above, cx),
            ("middle", cx - w / 2, below, cx),
        )
        for anchor, left, ty, tx in options:
            box = (left - 2, ty - h / 2 - 1, left + w + 2, ty + h / 2 + 1)
            inside = box[0] >= x0 and box[2] <= x1 and box[1] >= y0 and box[3] <= y1
            if inside and label_is_free(box, boxes, nodes, own):
                boxes.append(box)
                placed.append((tx, ty, anchor, text))
                break
    return placed


Edge = tuple[str, str, str, str]


def network_layout(
    nodes: Sequence[str], edges: Sequence[Edge], seed: int
) -> tuple[list[str], list[tuple[int, int]], np.ndarray]:
    rank = {name: k for k, name in enumerate(nodes)}
    used = sorted({a for a, *_ in edges} | {b for _, b, *_ in edges}, key=lambda t: rank.get(t, 0))
    index = {name: k for k, name in enumerate(used)}
    pairs = [(index[a], index[b]) for a, b, *_ in edges]
    return used, pairs, spring_layout(len(used), pairs, seed=seed)


def use_panels(edges: Sequence[Edge], order: Sequence[str]) -> bool:
    shown = {c for _, _, c, _ in edges if c in order}
    return len(edges) > PANEL_MIN_EDGES and len(shown) > 1


def _node_label(names: Mapping[str, str] | None, node: str) -> str:
    return (names or {}).get(node, node)


def _network_panel(
    used: Sequence[str],
    pairs: Sequence[tuple[int, int]],
    pos: np.ndarray,
    edges: Sequence[Edge],
    order: Sequence[str],
    focus: str | None,
    box: tuple[float, float, float, float],
    names: Mapping[str, str] | None,
    labels: int,
) -> list[str]:
    x0, y0, x1, y1 = box
    pad = 10
    px = x0 + pad + pos[:, 0] * (x1 - x0 - 2 * pad)
    py = y0 + pad + pos[:, 1] * (y1 - y0 - 2 * pad)
    out = []
    rank = {c: k for k, c in enumerate(order)}
    picked = [k for k, (_, _, c, _) in enumerate(edges) if focus is None or c == focus]
    if focus is not None:
        for k, (_, _, c, _) in enumerate(edges):
            if c != focus:
                i, j = pairs[k]
                out.append(
                    f"<line class='mt-ctx' x1='{px[i]:.1f}' y1='{py[i]:.1f}' "
                    f"x2='{px[j]:.1f}' y2='{py[j]:.1f}' stroke-width='0.6'/>"
                )
    picked.sort(key=lambda k: -rank.get(edges[k][2], len(order)))
    for k in picked:
        _, _, c, tip = edges[k]
        i, j = pairs[k]
        slot = rank.get(c)
        key = class_key(slot) if slot is not None else "n"
        dash = "" if focus is not None else (DASHES[slot % 4] if slot is not None else "2 2")
        style = f" stroke-dasharray='{dash}'" if dash else ""
        out.append(
            f"<line class='mt-l{key}' x1='{px[i]:.1f}' y1='{py[i]:.1f}' x2='{px[j]:.1f}' "
            f"y2='{py[j]:.1f}' stroke-width='{1.1 if focus else 1.4}' stroke-opacity='0.85'"
            f"{style}>{_tip(tip)}</line>"
        )
    degree = np.zeros(len(used), dtype=int)
    for k in picked:
        i, j = pairs[k]
        degree[i] += 1
        degree[j] += 1
    radii = [(1.6 if focus else 2.4) + min(d, 12) * (0.3 if focus else 0.4) for d in degree]
    for k, node in enumerate(used):
        r = radii[k]
        out.append(
            f"<circle class='mt-fn mt-ring' cx='{px[k]:.1f}' cy='{py[k]:.1f}' r='{r:.1f}' "
            f"stroke-width='1'>{_tip(f'{_node_label(names, node)}: {degree[k]} edge(s)')}"
            "</circle>"
        )
    hubs = [int(k) for k in np.argsort(-degree, kind="stable")[:labels] if degree[k] > 0]
    cands = [(float(px[k]), float(py[k]), radii[k], _node_label(names, used[k])) for k in hubs]
    avoid = range(len(used)) if len(used) <= LABEL_AVOIDS_ALL_NODES else hubs
    nodes = [(float(px[k]), float(py[k]), radii[k]) for k in avoid]
    for tx, ty, anchor, text in place_labels(cands, 11, box, nodes):
        out.append(
            f"<text class='mt-ink mt-halo' x='{tx:.1f}' y='{ty + 4:.1f}' font-size='11' "
            f"text-anchor='{anchor}'>{escape(text)}</text>"
        )
    return out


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
    width: int | None = None,
    height: int | None = None,
) -> str:
    used, pairs, pos = network_layout(nodes, edges, seed)
    counts = {c: sum(1 for _, _, e, _ in edges if e == c) for c in order}
    shown = [(k, c) for k, c in enumerate(order) if counts[c]]
    if not use_panels(edges, order):
        width, height = width or 720, height or 660
        out, head = _open(width, height, title, subtitle)
        items = [f"{c} ({counts[c]:,})" for _, c in shown]
        legend_h = _legend_height(items, width)
        keys = [
            (label, _line_key(class_key(k), DASHES[k % 4]))
            for (k, _), label in zip(shown, items, strict=True)
        ]
        out += _legend(keys, 16, head + 6, width)
        box = (16.0, head + legend_h + 10.0, width - 16.0, height - 12.0)
        out += _network_panel(used, pairs, pos, edges, order, None, box, names, labels)
        out.append("</svg>")
        return "\n".join(out)
    cols = 2
    rows = math.ceil(len(shown) / cols)
    width = width or 980
    cell_w = (width - 32 - 16 * (cols - 1)) / cols
    cell_h = cell_w * 0.86
    height = height or int(_head(subtitle) + rows * (cell_h + 30) + 12)
    out, head = _open(width, height, title, subtitle)
    for n, (k, c) in enumerate(shown):
        cx = 16 + (n % cols) * (cell_w + 16)
        cy = head + (n // cols) * (cell_h + 30)
        key = _line_key(class_key(k))
        out.append(f"<g transform='translate({cx:.1f} {cy + 12:.1f})'>{key}</g>")
        out.append(
            f"<text class='mt-ink' x='{cx + 28:.1f}' y='{cy + 16:.1f}' font-size='13' "
            f"font-weight='600'>{escape(c)}</text>"
        )
        out.append(
            f"<text class='mt-ink2' x='{cx + 34 + text_width(c, 13.5):.1f}' y='{cy + 16:.1f}' "
            f"font-size='12'>{counts[c]:,} edges</text>"
        )
        box = (cx, cy + 26, cx + cell_w, cy + 26 + cell_h)
        out += _network_panel(used, pairs, pos, edges, order, c, box, names, max(labels // 2, 4))
    out.append("</svg>")
    return "\n".join(out)
