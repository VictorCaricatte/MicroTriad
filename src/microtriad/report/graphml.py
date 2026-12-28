from __future__ import annotations

import math
from xml.sax.saxutils import escape, quoteattr

import pandas as pd


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "long"
    if pd.api.types.is_float_dtype(series):
        return "double"
    return "string"


def _value(v: object, kind: str) -> str | None:
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return None
    if kind == "boolean":
        return "true" if bool(v) else "false"
    if kind == "long":
        return str(int(v))  # type: ignore[call-overload]
    if kind == "double":
        return repr(float(v))  # type: ignore[arg-type]
    return escape(str(v))


def to_graphml(nodes: pd.DataFrame, edges: pd.DataFrame, *, directed: bool = False) -> str:
    node_cols = [(c, _kind(nodes[c])) for c in nodes.columns]
    edge_cols = [(c, _kind(edges[c])) for c in edges.columns if c not in ("taxon_a", "taxon_b")]
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns '
        'http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">',
    ]
    for k, (name, kind) in enumerate(node_cols):
        out.append(
            f'  <key id="n{k}" for="node" attr.name={quoteattr(str(name))} attr.type="{kind}"/>'
        )
    for k, (name, kind) in enumerate(edge_cols):
        out.append(
            f'  <key id="e{k}" for="edge" attr.name={quoteattr(str(name))} attr.type="{kind}"/>'
        )
    out.append(f'  <graph id="network" edgedefault="{"directed" if directed else "undirected"}">')
    for node_id, row in zip(nodes.index, nodes.itertuples(index=False), strict=True):
        out.append(f"    <node id={quoteattr(str(node_id))}>")
        for k, ((_, kind), v) in enumerate(zip(node_cols, row, strict=True)):
            text = _value(v, kind)
            if text is not None:
                out.append(f'      <data key="n{k}">{text}</data>')
        out.append("    </node>")
    ordered = edges[["taxon_a", "taxon_b", *(c for c, _ in edge_cols)]]
    for k, (a, b, *values) in enumerate(ordered.itertuples(index=False, name=None)):
        out.append(f'    <edge id="e{k}" source={quoteattr(str(a))} target={quoteattr(str(b))}>')
        for c, ((_, kind), v) in enumerate(zip(edge_cols, values, strict=True)):
            text = _value(v, kind)
            if text is not None:
                out.append(f'      <data key="e{c}">{text}</data>')
        out.append("    </edge>")
    out += ["  </graph>", "</graphml>", ""]
    return "\n".join(out)
