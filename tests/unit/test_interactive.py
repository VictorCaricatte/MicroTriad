from __future__ import annotations

import json
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import ConfigError, DataError
from microtriad.report.interactive import (
    CLASS_ORDER,
    EXACT_LAYOUT_MAX,
    HEIGHT,
    PAD,
    WIDTH,
    grid_layout,
    network_explorer,
)

VOID = {"input", "br", "img", "meta", "link", "hr", "area", "base", "col", "source", "wbr"}
SVG_EMPTY = {"line", "circle", "path", "rect", "polygon", "polyline"}
HOSTILE = "</script><img src=x onerror=alert(1)><!--"


class _Checker(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.roots: list[str] = []
        self.errors: list[str] = []
        self.scripts: list[tuple[dict[str, str | None], str]] = []
        self.attrs: list[tuple[str, str, str | None]] = []
        self._script: dict[str, str | None] | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self.stack:
            self.roots.append(tag)
        self.attrs += [(tag, k, v) for k, v in attrs]
        if tag in VOID:
            return
        self.stack.append(tag)
        if tag == "script":
            self._script = dict(attrs)
            self._buf = []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self.stack:
            self.roots.append(tag)
        self.attrs += [(tag, k, v) for k, v in attrs]
        if tag not in VOID and tag not in SVG_EMPTY:
            self.errors.append(f"self-closing <{tag}/>")

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> with open {self.stack[-3:]}")
            return
        self.stack.pop()
        if tag == "script" and self._script is not None:
            self.scripts.append((self._script, "".join(self._buf)))
            self._script = None

    def handle_data(self, data: str) -> None:
        if self._script is not None:
            self._buf.append(data)


def _parse(fragment: str) -> _Checker:
    checker = _Checker()
    checker.feed(fragment)
    checker.close()
    return checker


def _payload(fragment: str) -> dict:
    checker = _parse(fragment)
    data = [body for attrs, body in checker.scripts if attrs.get("type") == "application/json"]
    assert len(data) == 1
    return json.loads(data[0])


def _network(n_edges: int = 30, n_taxa: int = 12, seed: int = 0) -> tuple[pd.DataFrame, ...]:
    rng = np.random.default_rng(seed)
    taxa = [f"t{k:02d}" for k in range(n_taxa)]
    pairs = [(a, b) for i, a in enumerate(taxa) for b in taxa[i + 1 :]]
    pick = rng.choice(len(pairs), size=n_edges, replace=False)
    rows = []
    for k, p in enumerate(sorted(pick)):
        a, b = pairs[p]
        cls = CLASS_ORDER[k % 4]
        cond = cls == CLASS_ORDER[0]
        rows.append(
            {
                "taxon_a": a,
                "taxon_b": b,
                "sign": (1.0 if k % 2 else -1.0) if cond else np.nan,
                "weight": (0.3 if k % 2 else -0.2) if cond else np.nan,
                "freq_marginal": round(float(rng.uniform(0, 1)), 2),
                "freq_conditional": round(float(rng.uniform(0, 1)), 2),
                "freq_latent": round(float(rng.uniform(0, 1)), 2),
                "edge_class": cls,
                "masked": bool(k % 3 == 0),
                "fdr": round(float(rng.uniform(0, 1)), 3),
                "explained_by": np.nan if cond else "temperature",
                "class_stability": 0.875,
                "n_scenarios": 8,
                "evidence": ("strong", "moderate", "weak")[k % 3],
                "reason": f"reason {k}",
            }
        )
    edges = pd.DataFrame(rows)
    nodes = pd.DataFrame(
        {
            "taxon_id": taxa,
            "prevalence": np.linspace(0.3, 1.0, n_taxa),
            "label": [f"Genus{k} ({t})" for k, t in enumerate(taxa)],
            "taxonomy": [f"k__Bacteria; g__Genus{k}" for k in range(n_taxa)],
        }
    )
    return nodes, edges


def test_fragment_is_valid_html_and_offline() -> None:
    nodes, edges = _network()
    frag = network_explorer(nodes, edges)
    checker = _parse(frag)
    assert checker.errors == []
    assert checker.stack == []
    assert checker.roots == ["section"]
    assert len(checker.scripts) == 2
    for tag, key, value in checker.attrs:
        assert key not in ("src", "href"), (tag, key, value)
        assert not (key.startswith("on")), (tag, key)
    assert "@import" not in frag and "url(" not in frag
    assert "https://" not in frag
    assert "innerHTML" not in frag and "insertAdjacentHTML" not in frag
    assert "document.write" not in frag
    labels = {v for t, k, v in checker.attrs if k == "aria-label"}
    assert "Network filters" in labels and "Search taxon" in labels
    assert "prefers-reduced-motion" in frag and "prefers-color-scheme: dark" in frag


def test_payload_round_trips() -> None:
    nodes, edges = _network()
    data = _payload(network_explorer(nodes, edges))
    ids = [n["id"] for n in data["nodes"]]
    assert len(data["edges"]) == len(edges)
    for rec, e in zip(edges.to_dict("records"), data["edges"], strict=True):
        assert ids[e["a"]] == rec["taxon_a"] and ids[e["b"]] == rec["taxon_b"]
        assert data["classes"][e["c"]]["key"] == rec["edge_class"]
        assert e["fm"] == pytest.approx(rec["freq_marginal"])
        assert e["fc"] == pytest.approx(rec["freq_conditional"])
        assert e["fl"] == pytest.approx(rec["freq_latent"])
        best = max(rec["freq_marginal"], rec["freq_conditional"], rec["freq_latent"])
        assert e["bf"] == pytest.approx(best)
        assert e["q"] == pytest.approx(rec["fdr"])
        assert e["ev"] == rec["evidence"] and e["rs"] == rec["reason"]
        assert e["m"] is rec["masked"]
        assert e["ns"] == 8 and e["st"] == pytest.approx(0.875)
        if rec["edge_class"] == CLASS_ORDER[0]:
            assert e["s"] == (1 if rec["sign"] > 0 else -1)
            assert e["w"] == pytest.approx(rec["weight"])
            assert e["xb"] is None
        else:
            assert e["s"] is None and e["w"] is None and e["xb"] == "temperature"
    label = dict(zip(nodes["taxon_id"], nodes["label"], strict=True))
    tax = dict(zip(nodes["taxon_id"], nodes["taxonomy"], strict=True))
    for n in data["nodes"]:
        assert n["label"] == label[n["id"]] and n["tax"] == tax[n["id"]]
        assert PAD - 1e-6 <= n["x"] <= WIDTH - PAD + 1e-6
        assert PAD - 1e-6 <= n["y"] <= HEIGHT - PAD + 1e-6
    degree = pd.concat([edges["taxon_a"], edges["taxon_b"]]).value_counts()
    assert {n["id"]: n["da"] for n in data["nodes"]} == degree.to_dict()
    assert sum(n["hub"] for n in data["nodes"]) == min(12, len(data["nodes"]))
    assert data["meta"]["truncated"] is False


def test_classes_have_fixed_slots_and_dashes() -> None:
    nodes, edges = _network()
    only_latent = edges[edges["edge_class"] == "latent_mediated"]
    data = _payload(network_explorer(nodes, only_latent))
    assert [c["key"] for c in data["classes"]] == list(CLASS_ORDER)
    assert {e["c"] for e in data["edges"]} == {CLASS_ORDER.index("latent_mediated")}
    dashes = [c["dash"] for c in data["classes"]]
    assert len(set(dashes)) == len(dashes)
    frag = network_explorer(nodes, only_latent)
    assert "data-class='1' data-empty='1' disabled" in frag
    odd = edges.assign(edge_class=["novel", *edges["edge_class"].iloc[1:]])
    data = _payload(network_explorer(nodes, odd))
    assert data["classes"][-1]["key"] == "other" and data["edges"][0]["c"] == len(CLASS_ORDER)


def test_hostile_labels_are_escaped() -> None:
    nodes, edges = _network(n_edges=6, n_taxa=5)
    hostile_id = HOSTILE + "&\u2028x"
    edges.loc[0, "taxon_a"] = hostile_id
    edges.loc[1, "reason"] = "<b onmouseover=alert(2)>bold</b>"
    nodes.loc[len(nodes)] = {
        "taxon_id": hostile_id,
        "prevalence": 0.5,
        "label": HOSTILE,
        "taxonomy": "<svg onload=alert(3)>",
    }
    frag = network_explorer(nodes, edges)
    assert "<img" not in frag and "<svg onload" not in frag and "<b " not in frag
    assert frag.count("</script") == 2
    assert "<!--" not in frag and "\u2028" not in frag
    checker = _parse(frag)
    assert checker.errors == [] and checker.roots == ["section"]
    data = _payload(frag)
    node = next(n for n in data["nodes"] if n["id"] == hostile_id)
    assert node["label"] == HOSTILE and node["tax"] == "<svg onload=alert(3)>"
    assert data["edges"][1]["rs"] == "<b onmouseover=alert(2)>bold</b>"


def test_layout_is_deterministic_with_seed() -> None:
    nodes, edges = _network()
    a = network_explorer(nodes, edges, seed=7)
    assert a == network_explorer(nodes, edges, seed=7)
    xy = [(n["x"], n["y"]) for n in _payload(a)["nodes"]]
    other = [(n["x"], n["y"]) for n in _payload(network_explorer(nodes, edges, seed=8))["nodes"]]
    assert xy != other


def test_given_positions_are_used_with_aspect_kept() -> None:
    nodes, edges = _network()
    used = sorted(set(edges["taxon_a"]) | set(edges["taxon_b"]))
    pos = {t: (float(k), 0.0) for k, t in enumerate(used)}
    data = _payload(network_explorer(nodes, edges, positions=pos))
    by_id = {n["id"]: n for n in data["nodes"]}
    xs = [by_id[t]["x"] for t in used]
    assert xs == sorted(xs)
    assert xs[0] == pytest.approx(PAD) and xs[-1] == pytest.approx(WIDTH - PAD)
    ys = [by_id[t]["y"] for t in used]
    assert ys == pytest.approx([PAD + 0.5 * (HEIGHT - 2 * PAD)] * len(used))
    with pytest.raises(DataError) as err:
        network_explorer(nodes, edges, positions={used[0]: (np.nan, 1.0)})
    assert err.value.code == "E002"


def test_max_edges_keeps_the_most_frequent() -> None:
    nodes, edges = _network(n_edges=50, n_taxa=15)
    frag = network_explorer(nodes, edges, max_edges=10)
    data = _payload(frag)
    best = edges[["freq_marginal", "freq_conditional", "freq_latent"]].max(axis=1)
    expected = sorted(best.sort_values(ascending=False, kind="stable").index[:10])
    ids = [n["id"] for n in data["nodes"]]
    got = [(ids[e["a"]], ids[e["b"]]) for e in data["edges"]]
    assert got == list(
        zip(edges.loc[expected, "taxon_a"], edges.loc[expected, "taxon_b"], strict=True)
    )
    assert min(e["bf"] for e in data["edges"]) >= best.drop(expected).max()
    assert data["meta"] == {
        "total_edges": 50,
        "shown_edges": 10,
        "truncated": True,
        "isolated_taxa": data["meta"]["isolated_taxa"],
        "seed": 42,
    }
    assert "Showing the 10 edges with the highest selection frequency out of 50" in frag
    used = set(ids)
    assert used == set(edges.loc[expected, "taxon_a"]) | set(edges.loc[expected, "taxon_b"])
    assert data["meta"]["isolated_taxa"] == 15 - len(used)


def test_empty_network() -> None:
    nodes, edges = _network()
    frag = network_explorer(nodes, edges.iloc[0:0])
    checker = _parse(frag)
    assert checker.errors == [] and checker.roots == ["section"]
    assert checker.scripts == []
    assert "No edge to display." in frag
    assert "<script" not in network_explorer(pd.DataFrame(), edges.iloc[0:0])


def test_minimal_tables_and_fallback_labels() -> None:
    edges = pd.DataFrame(
        {
            "taxon_a": ["Bacteria;Proteobacteria;SAR11 clade", "Bacteria;Firmicutes;uncultured"],
            "taxon_b": [
                "Bacteria;Bacteroidetes;uncultured",
                "Archaea;Thaumarchaeota;Nitrosopumilus",
            ],
            "edge_class": ["conditional", "indeterminate"],
        }
    )
    nodes = pd.DataFrame(index=pd.Index(["Archaea;Thaumarchaeota;Nitrosopumilus"], name="taxon"))
    data = _payload(network_explorer(nodes, edges))
    labels = {n["id"]: n["label"] for n in data["nodes"]}
    assert labels["Bacteria;Proteobacteria;SAR11 clade"] == "SAR11 clade"
    assert labels["Archaea;Thaumarchaeota;Nitrosopumilus"] == "Nitrosopumilus"
    assert labels["Bacteria;Bacteroidetes;uncultured"] == "Bacteroidetes · uncultured"
    assert labels["Bacteria;Firmicutes;uncultured"] == "Firmicutes · uncultured"
    assert all(e["bf"] == 0 and e["ev"] is None for e in data["edges"])
    assert data["nodes"][0]["id"] == "Archaea;Thaumarchaeota;Nitrosopumilus"
    frag = network_explorer(nodes, edges.assign(label_a=["Pelagibacter", "x"]))
    assert _payload(frag)["nodes"][1]["label"] == "Pelagibacter"
    assert re.search(r"<select data-role='evidence' disabled>", frag)


def test_errors() -> None:
    nodes, edges = _network()
    with pytest.raises(ConfigError) as cfg:
        network_explorer(nodes, edges, max_edges=0)
    assert cfg.value.code == "C001"
    with pytest.raises(DataError) as data:
        network_explorer(nodes, edges.drop(columns=["edge_class"]))
    assert data.value.code == "E007"
    with pytest.raises(DataError) as dup:
        network_explorer(pd.concat([nodes, nodes.iloc[:1]]), edges)
    assert dup.value.code == "E001"


def test_grid_layout_for_large_networks() -> None:
    n = EXACT_LAYOUT_MAX + 40
    pairs = [(k, (k + 1) % n) for k in range(n)]
    pos = grid_layout(n, pairs, seed=3, iters=60)
    assert pos.shape == (n, 2) and np.isfinite(pos).all()
    assert pos.min() >= 0 and pos.max() <= 1
    assert np.array_equal(pos, grid_layout(n, pairs, seed=3, iters=60))
    ring = np.mean([np.linalg.norm(pos[a] - pos[b]) for a, b in pairs])
    rng = np.random.default_rng(0)
    random_pairs = rng.integers(0, n, (500, 2))
    spread = np.mean([np.linalg.norm(pos[a] - pos[b]) for a, b in random_pairs])
    assert ring < 0.5 * spread
    edges = pd.DataFrame(
        {
            "taxon_a": [f"t{a}" for a, _ in pairs],
            "taxon_b": [f"t{b}" for _, b in pairs],
            "edge_class": "conditional",
        }
    )
    data = _payload(network_explorer(pd.DataFrame(), edges))
    assert len(data["nodes"]) == n and len(data["edges"]) == n
