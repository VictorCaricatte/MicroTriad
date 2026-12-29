from __future__ import annotations

import numpy as np
import pytest

from microtriad.io.taxonomy import short_name
from microtriad.report import png, svg

ORDER = ["conditional", "environment mediated", "latent mediated", "indeterminate"]


def _edges(n_edges: int, n_nodes: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    nodes = [f"Bacteria;Phylum;Class;Order;Family;Genus{k}" for k in range(n_nodes)]
    edges = []
    seen = set()
    while len(edges) < n_edges:
        a, b = sorted(rng.choice(n_nodes, 2, replace=False).tolist())
        if (a, b) in seen:
            continue
        seen.add((a, b))
        edges.append((nodes[a], nodes[b], ORDER[len(edges) % 4], f"edge {a}-{b}"))
    return nodes, edges


def test_short_name_keeps_the_deepest_informative_rank_and_truncates():
    assert short_name("Bacteria;Proteobacteria;Rhodobacteraceae;uncultured") == "Rhodobacteraceae"
    assert short_name("ASV_17") == "ASV_17"
    long = short_name("x;" + "A" * 50, limit=20)
    assert len(long) == 20 and long.endswith("…")
    named = short_name("Brachymonas denitrificans (dc8a2b1f)")
    assert len(named) == 32 and named.endswith("… (dc8a2b1f)")


def test_labels_do_not_cover_other_nodes():
    # A label right of node 0 would cover node 1; it goes left instead.
    nodes = [(100.0, 100.0, 3.0), (140.0, 100.0, 3.0)]
    placed = svg.place_labels([(100.0, 100.0, 3.0, "long label")], 11, (0, 0, 400, 300), nodes)
    assert placed[0][2] == "end"
    # Nodes on both sides: the label goes above the node.
    nodes.append((60.0, 100.0, 3.0))
    placed = svg.place_labels([(100.0, 100.0, 3.0, "long label")], 11, (0, 0, 400, 300), nodes)
    assert placed[0][2] == "middle" and placed[0][1] < 100
    # Nodes all around: the label is dropped rather than drawn over a node.
    nodes += [(100.0, 85.0, 3.0), (100.0, 115.0, 3.0)]
    assert svg.place_labels([(100.0, 100.0, 3.0, "long label")], 11, (0, 0, 400, 300), nodes) == []


def test_placed_labels_never_overlap_and_stay_inside():
    cands = [(50.0 + k % 3, 50.0 + k % 2, 3.0, f"taxon number {k}") for k in range(12)]
    placed = svg.place_labels(cands, 11, (0.0, 0.0, 400.0, 300.0))
    boxes = []
    for x, y, anchor, text in placed:
        w = svg.text_width(text, 11)
        left = x if anchor == "start" else x - w
        assert 0 <= left and left + w <= 400
        boxes.append((left, y - 7, left + w, y + 7))
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
    assert 0 < len(placed) < len(cands)


def test_dense_networks_are_drawn_as_one_panel_per_class():
    nodes, few = _edges(40)
    _, many = _edges(svg.PANEL_MIN_EDGES + 20)
    assert not svg.use_panels(few, ORDER)
    assert svg.use_panels(many, ORDER)
    assert not svg.use_panels([(*e[:2], "conditional", "") for e in many], ORDER)
    names = {n: short_name(n) for n in nodes}
    one = svg.network_figure(nodes, few, ORDER, title="Net", names=names)
    four = svg.network_figure(nodes, many, ORDER, title="Net", subtitle="s", names=names)
    assert "Bacteria;" not in one and "Genus" in one
    assert one.count("font-weight='600'") == 1
    assert four.count("font-weight='600'") == 1 + 4
    assert "class='mt-ctx'" in four and "class='mt-ctx'" not in one


def test_dense_panels_still_get_labels():
    # 232 nodes: labels may cross small nodes, so most hubs keep a label.
    nodes, edges = _edges(900, n_nodes=232)
    assert len(nodes) > svg.LABEL_AVOIDS_ALL_NODES
    four = svg.network_figure(nodes, edges, ORDER, title="Net")
    assert four.count("mt-ink mt-halo") >= 4 * 3


@pytest.mark.parametrize("edges", [40, svg.PANEL_MIN_EDGES + 20])
def test_png_network_renders(edges):
    nodes, data = _edges(edges)
    out = png.network_figure(nodes, data, ORDER, title="Net", subtitle="s")
    assert out[:8] == b"\x89PNG\r\n\x1a\n"


def test_class_charts_use_neutral_grey_for_the_fourth_class():
    out = svg.bar_chart(ORDER, [5, 3, 2, 1], title="t", keys=["1", "2", "3", "n"], shares=True)
    assert "mt-fn" in out and "45%" in out
    _, data = _edges(30)
    scatter = svg.class_scatter(
        [0.5] * len(data),
        [0.5] * len(data),
        [e[2] for e in data],
        ORDER,
        [e[3] for e in data],
        title="t",
        x_label="x",
        y_label="y",
        guides=(0.3, 0.8),
        guide_labels=("low 0.3", "high 0.8"),
    )
    assert "mt-fn" in scatter and "class='mt-f4" not in scatter and "high 0.8" in scatter
    assert "indeterminate (" in scatter
    assert png.bar_chart(ORDER, [5, 3, 2, 1], title="t", keys=["1", "2", "3", "n"])[:4] == (
        b"\x89PNG"
    )
