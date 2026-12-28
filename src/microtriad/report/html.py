from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

import numpy as np
import pandas as pd

from microtriad.network import CONDITIONAL, ENV_MEDIATED, INDETERMINATE, LATENT_MEDIATED
from microtriad.network.evidence import MODERATE, STRONG, WEAK
from microtriad.pipeline import RunResult
from microtriad.report.interactive import network_explorer

MAX_TABLE_ROWS = 2000
CLASS_ORDER = (CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED, INDETERMINATE)
EVIDENCE_RANK = {STRONG: 0, MODERATE: 1, WEAK: 2}

CSS = """
:root{color-scheme:light;--bg:#fafafa;--card:#ffffff;--ink:#191919;--ink2:#666666;
--line:#e5e5e5;--accent:#257de0;--warn-bg:#fff6e5;--warn:#8a5a00}
@media (prefers-color-scheme: dark){:root{color-scheme:dark;--bg:#121212;--card:#191919;
--ink:#efefef;--ink2:#9c9c9c;--line:#333333;--accent:#338ced;--warn-bg:#2b2213;--warn:#f2c46b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 20px 64px}
header h1{font-size:26px;margin:0 0 4px}
.sub{color:var(--ink2);font-size:13px}
nav{margin:16px 0 8px;font-size:13px}nav a{color:var(--accent);margin-right:14px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:18px 22px;margin:18px 0}
h2{font-size:19px;margin:0 0 12px}h3{font-size:15px;margin:18px 0 8px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.tile{border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.tile .v{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .k{font-size:12px;color:var(--ink2)}
.note{background:var(--warn-bg);color:var(--warn);border-radius:8px;padding:10px 14px;
margin:8px 0}
.note code{font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--ink2);font-weight:600;position:sticky;top:0;background:var(--card)}
td.n,th.n{text-align:right}
.scroll{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}
.figs{display:flex;flex-wrap:wrap;gap:14px}.figs svg{max-width:100%;height:auto}
.filters{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0}
.filters input,.filters select{font:inherit;padding:4px 8px;border:1px solid var(--line);
border-radius:6px;background:var(--card);color:var(--ink)}
p.methods{white-space:pre-wrap}
"""

FILTER_JS = """
(function(){
  var q=document.getElementById('f-text'),c=document.getElementById('f-class'),
      e=document.getElementById('f-evidence'),n=document.getElementById('f-count');
  var rows=[].slice.call(document.querySelectorAll('#edges tbody tr'));
  function apply(){
    var t=q.value.toLowerCase(),k=0;
    rows.forEach(function(r){
      var ok=(!t||r.dataset.pair.indexOf(t)>=0)&&(!c.value||r.dataset.cls===c.value)
             &&(!e.value||r.dataset.ev===e.value);
      r.style.display=ok?'':'none'; if(ok)k++;
    });
    n.textContent=k+' shown';
  }
  [q,c,e].forEach(function(x){x.addEventListener('input',apply)});
  apply();
})();
"""


def _num(v: object, digits: int = 2) -> str:
    if v is None or v is pd.NA:
        return ""
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return escape(str(v))
    if math.isnan(f):
        return ""
    if isinstance(v, (int, np.integer)) or (f.is_integer() and abs(f) >= 1):
        return f"{int(f):,}"
    return f"{f:.{digits}f}"


def _table(
    df: pd.DataFrame, *, numeric: Sequence[str] = (), digits: Mapping[str, int] | None = None
) -> str:
    digits = digits or {}
    head = "".join(
        f"<th class='{'n' if c in numeric else ''}'>{escape(str(c))}</th>" for c in df.columns
    )
    body = []
    for row in df.itertuples(index=False, name=None):
        cells = []
        for c, v in zip(df.columns, row, strict=True):
            if c in numeric:
                cells.append(f"<td class='n'>{_num(v, digits.get(c, 2))}</td>")
            else:
                cells.append(f"<td>{'' if v is None or v is pd.NA else escape(str(v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _tile(value: object, label: str) -> str:
    return (
        f"<div class='tile'><div class='v'>{_num(value)}</div>"
        f"<div class='k'>{escape(label)}</div></div>"
    )


def _sign(v: object) -> str:
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return ""
    return "+" if float(v) > 0 else "−"  # type: ignore[arg-type]


def _named(edges: pd.DataFrame, labels: Mapping[str, str] | None) -> pd.DataFrame:
    out = edges.copy()
    if labels:
        for col in ("taxon_a", "taxon_b"):
            out[col] = [labels.get(str(t), str(t)) for t in out[col]]
    return out


def _edge_table(edges: pd.DataFrame, labels: Mapping[str, str] | None = None) -> str:
    ids = edges[["taxon_a", "taxon_b"]].copy()
    card = _named(edges, labels)
    card["_ids"] = (ids["taxon_a"].astype(str) + " " + ids["taxon_b"].astype(str)).to_numpy()
    if "evidence" not in card:
        card["evidence"] = ""
        card["reason"] = ""
    card["_rank"] = card["evidence"].map(EVIDENCE_RANK).fillna(3)
    card["_best"] = card[["freq_conditional", "freq_marginal"]].max(axis=1)
    card = card.sort_values(["_rank", "_best"], ascending=[True, False]).head(MAX_TABLE_ROWS)
    cols = [
        ("taxon_a", "taxon a", False),
        ("taxon_b", "taxon b", False),
        ("edge_class", "class", False),
        ("sign", "sign", False),
        ("weight", "weight", True),
        ("freq_marginal", "freq. marginal", True),
        ("freq_conditional", "freq. conditional", True),
        ("freq_latent", "freq. latent", True),
        ("fdr", "q", True),
        ("explained_by", "explained by", False),
        ("evidence", "evidence", False),
        ("reason", "reason", False),
    ]
    head = "".join(f"<th class='{'n' if num else ''}'>{label}</th>" for _, label, num in cols)
    rows = []
    for rec in card.to_dict("records"):
        cells = []
        for key, _, num in cols:
            v = rec.get(key)
            if key == "sign":
                cells.append(f"<td>{_sign(v)}</td>")
            elif num:
                cells.append(f"<td class='n'>{_num(v, 3 if key == 'fdr' else 2)}</td>")
            else:
                text = "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)
                cells.append(f"<td>{escape(text)}</td>")
        pair = escape(f"{rec['taxon_a']} {rec['taxon_b']} {rec['_ids']}".lower())
        rows.append(
            f"<tr data-pair='{pair}' data-cls='{escape(str(rec['edge_class']))}' "
            f"data-ev='{escape(str(rec['evidence']))}'>{''.join(cells)}</tr>"
        )
    classes = "".join(f"<option>{c}</option>" for c in CLASS_ORDER)
    levels = "".join(f"<option>{c}</option>" for c in (STRONG, MODERATE, WEAK))
    more = (
        f"<p class='sub'>Showing the first {MAX_TABLE_ROWS} of {len(edges)} edges; "
        "05_network/edges.tsv has all of them.</p>"
        if len(edges) > MAX_TABLE_ROWS
        else ""
    )
    return (
        "<div class='filters'><input id='f-text' placeholder='Filter by taxon' size='22'>"
        f"<select id='f-class'><option value=''>all classes</option>{classes}</select>"
        f"<select id='f-evidence'><option value=''>all evidence</option>{levels}</select>"
        "<span id='f-count' class='sub'></span></div>"
        f"<div class='scroll'><table id='edges'><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>{more}"
    )


def methods_text(result: RunResult, manifest: Mapping[str, Any]) -> str:
    cfg = result.config
    net = result.network
    pk = manifest["environment"]["packages"]
    text = (
        f"Samples with fewer than {cfg.preprocessing.min_depth:,} reads were removed. "
        if cfg.preprocessing.min_depth > 0
        else "No sample was removed for its sequencing depth. "
    )
    if result.alpha is not None:
        text += (
            f"Alpha diversity was summarized by Hill numbers of order "
            f"{', '.join(str(q) for q in cfg.diversity.hill_q)} before any taxon filter. "
        )
    if net is not None:
        p: dict[str, Any] = dict(net.params)
        cond = ", ".join(str(v) for v in p.get("condition_on", []))
        block = f", drawn as whole blocks of '{p['block']}'" if p.get("block") else ""
        pairs = (
            ", drawn as complementary halves (Shah and Samworth, 2013)"
            if p.get("subsampling") == "complementary"
            else ""
        )
        error = (
            ", with a correction for the measurement error of the environmental variables"
            if p.get("measurement_error_corrected")
            else ""
        )
        if p.get("latent_method") == "joint" and p.get("latent_factors"):
            latent = (
                f" A third network also removed {p['latent_factors']} latent factor(s), "
                "estimated jointly with the sparse network as a low-rank part (latent-variable "
                "graphical model; Chandrasekaran, Parrilo and Willsky, 2012); edges they alone "
                "explain were classed latent-mediated."
            )
        elif p.get("latent_factors"):
            latent = (
                f" A third network also removed {p['latent_factors']} latent factor(s), "
                "counted by parallel analysis of the residuals; edges they alone explain were "
                "classed latent-mediated."
            )
        else:
            latent = " No latent factor was detected in the residuals."
        fdr = (
            f" The false discovery rate of conditional edges was estimated with "
            f"{p['fdr_null_sets']} null data sets in which the residuals of each taxon were "
            f"permuted independently (estimate {float(p['fdr_conditional']):.2f}); it covers "
            "sampling noise, not unmeasured confounding."
            if p.get("fdr_conditional") is not None
            else ""
        )
        transform = (
            "Counts were replaced by the latent means of a Poisson log-normal model with a "
            "diagonal covariance and log sequencing depth as offset (Chiquet, Mariadassou and "
            "Robin, 2018), centered per sample. "
            if p.get("transform") == "pln"
            else "Counts were transformed by the centered log-ratio with a pseudocount of "
            f"{p['pseudocount']}. "
        )
        if p.get("temporal"):
            transform += (
                "Each taxon's coordinates were replaced by the residuals of a first-order "
                f"autoregression on the previous sample of the same subject ({p['n_lag_pairs']} "
                "pairs), so that associations are not driven by persistence over time. "
            )
        text += (
            f"Taxa present in fewer than {float(p['min_prevalence']):.0%} of the samples were "
            f"left out of the network ({p['n_taxa_in_network']} taxa kept). {transform}"
            "Associations were estimated by neighborhood selection (Meinshausen and Bühlmann, "
            "2006) with the AND rule; the regularization was chosen by StARS (Liu, Roeder and "
            f"Wasserman, 2010; β = {p['stars_beta']}) on {p['n_subsamples']} subsamples of "
            f"about {float(p['mean_subsample_size']):.0f} samples{block}{pairs}. "
            "Two networks were fitted on the same subsamples: a marginal one and one conditioned "
            f"on {cond} ({p['response']} response{error}), the environment being removed within "
            f"each subsample.{latent} Pairs selected in at least {p['high_threshold']:.0%} of the "
            "subsamples in any network are reported; an edge is conditional when it stays above "
            f"that frequency after adjustment and mediated when it falls to "
            f"{p['low_threshold']:.0%} or less (indeterminate in between).{fdr} The sign and "
            "weight of conditional edges are partial correlations refitted without penalty on "
            "the selected support. Edges denote statistical associations, not ecological "
            "interactions. "
        )
    from microtriad.report.sections import analyses_methods

    text += analyses_methods(result)
    text += (
        f"Analyses used MicroTriad {manifest['microtriad_version']} (Python "
        f"{manifest['environment']['python']}; numpy {pk.get('numpy')}, pandas "
        f"{pk.get('pandas')}, scikit-learn {pk.get('scikit-learn')}) with seed {cfg.seed}."
    )
    return text


def render_report(
    result: RunResult,
    manifest: Mapping[str, Any],
    figures: Mapping[str, str],
    *,
    when: str,
    labels: Mapping[str, str] | None = None,
    nodes: pd.DataFrame | None = None,
) -> str:
    cfg = result.config
    net = result.network
    notes = "".join(
        f"<div class='note'><code>{escape(n.code)}</code> {escape(n.message)}</div>"
        for n in result.notices
    )
    edges = None
    if net is not None:
        edges = net.evidence if net.evidence is not None else net.edges

    tiles = [
        _tile(manifest["samples"]["in_network"] or manifest["samples"]["after_qc"], "samples"),
        _tile(manifest["taxa"]["in_network"] or manifest["taxa"]["read"], "taxa in the network"),
    ]
    findings = ""
    if net is not None and edges is not None:
        counts = edges["edge_class"].value_counts()
        tiles += [_tile(int(counts.get(c, 0)), c.replace("_", " ")) for c in CLASS_ORDER]
        p = net.params
        lines = []
        if p.get("fdr_conditional") is not None:
            lines.append(
                f"Estimated false discovery rate of conditional edges: "
                f"<b>{float(p['fdr_conditional']):.2f}</b> (sampling noise only)."  # type: ignore[arg-type]
            )
        if "evidence" in edges:
            ev = edges["evidence"].value_counts()
            lines.append(
                "Evidence: "
                + ", ".join(f"<b>{int(ev.get(k, 0))}</b> {k}" for k in (STRONG, MODERATE, WEAK))
                + "."
            )
        lines.append(
            f"{int(p['latent_factors'])} latent factor(s) estimated in the residuals."  # type: ignore[call-overload]
        )
        top = edges[edges["edge_class"] == CONDITIONAL].copy()
        if "evidence" in top:
            top["_rank"] = top["evidence"].map(EVIDENCE_RANK)
            top = top.sort_values(["_rank", "freq_conditional"], ascending=[True, False])
        else:
            top = top.sort_values("freq_conditional", ascending=False)
        top = _named(top.head(10), labels)
        best = pd.DataFrame(
            {
                "taxon a": top["taxon_a"],
                "taxon b": top["taxon_b"],
                "sign": [_sign(v) for v in top["sign"]],
                "weight": top["weight"],
                "freq. conditional": top["freq_conditional"],
                "q": top["fdr"],
                "evidence": top["evidence"] if "evidence" in top else "",
            }
        )
        findings = "<p>" + " ".join(lines) + "</p>"
        if len(best):
            findings += "<h3>Most supported conditional associations</h3>" + _table(
                best, numeric=("weight", "freq. conditional", "q"), digits={"q": 3}
            )

    s, t = manifest["samples"], manifest["taxa"]
    flow = pd.DataFrame(
        {
            "stage": ["read", "aligned with metadata", "after QC", "in the network"],
            "samples": [s["read"], s["aligned"], s["after_qc"], s["in_network"]],
        }
    )
    removed = result.data.removed_samples
    removed_html = (
        _table(
            removed.groupby(["stage", "reason"]).size().rename("samples").reset_index(),
            numeric=("samples",),
        )
        if len(removed)
        else "<p>No sample was removed.</p>"
    )
    data_html = (
        _table(flow, numeric=("samples",))
        + f"<p>Taxa read: {_num(t['read'])}; in the network: {_num(t['in_network'])}.</p>"
        + "<h3>Removed samples</h3>"
        + removed_html
    )

    div_html = "<p>Alpha diversity was not computed in this run.</p>"
    if result.alpha is not None:
        a = result.alpha
        summary = pd.DataFrame(
            {
                "Hill number": a.columns,
                "median": a.median().to_numpy(),
                "25%": a.quantile(0.25).to_numpy(),
                "75%": a.quantile(0.75).to_numpy(),
                "min": a.min().to_numpy(),
                "max": a.max().to_numpy(),
            }
        )
        div_html = _table(summary, numeric=("median", "25%", "75%", "min", "max"))
    if net is not None:
        cond = ", ".join(str(v) for v in net.params.get("condition_on", []))  # type: ignore[attr-defined]
        div_html += f"<p>The network was conditioned on: <b>{escape(cond)}</b>.</p>"
        if net.factors is not None and len(net.factors):
            f = net.factors.copy()
            f["variance_share"] = f["variance_share"] * 100
            div_html += (
                "<h3>What the latent factors resemble</h3><p class='sub'>R² of each factor on "
                "each metadata column not used for conditioning, with the 95% quantile of R² "
                "under permutation. A factor that matches no column may be an unmeasured "
                "driver.</p>"
                + _table(
                    f.rename(columns={"variance_share": "% residual variance"}),
                    numeric=("% residual variance", "n", "r2", "null_r2_95", "p_value"),
                    digits={"p_value": 3, "% residual variance": 1},
                )
            )

    net_html = "<p>The network was not computed in this run.</p>"
    if net is not None and edges is not None:
        figs = "".join(figures.get(k, "") for k in ("network", "edge_classes"))
        figs2 = "".join(figures.get(k, "") for k in ("frequency_scatter", "stability_curve"))
        net_html = (
            "<p class='sub'>An edge is a statistical association between two taxa. Classes: "
            "<b>conditional</b> is selected in the final network (environment and, when "
            "estimated, latent factors removed), even if it was absent before adjustment "
            "(column <i>masked</i>); "
            "<b>environment mediated</b> disappears once the environment is removed; "
            "<b>latent mediated</b> disappears once the latent factors are removed; "
            "<b>indeterminate</b> lies between the thresholds.</p>"
            f"<div class='figs'>{figs}</div><div class='figs'>{figs2}</div>"
            "<h3>Explore the network</h3><p class='sub'>Drag to pan, scroll to zoom, click "
            "an edge for its evidence card or a taxon for its neighbours.</p>"
        )
        net_html += network_explorer(
            nodes if nodes is not None else pd.DataFrame(), edges, seed=cfg.seed
        )
        mediated = edges[edges["edge_class"].isin([ENV_MEDIATED, LATENT_MEDIATED])]
        if "explained_by" in mediated and mediated["explained_by"].notna().any():
            by = mediated["explained_by"].value_counts().rename("edges").reset_index()
            by.columns = ["explained by", "edges"]
            net_html += (
                "<h3>What explains the mediated edges</h3><p class='sub'>The variable (or "
                "latent factor) whose removal alone brings the edge down the most; 'joint' "
                "when no single one accounts for half the drop.</p>"
                + _table(by, numeric=("edges",))
            )
        if net.sensitivity is not None and len(net.sensitivity):
            st = (
                edges.groupby("edge_class")["class_stability"]
                .agg(["mean", "min", "size"])
                .reset_index()
            )
            st.columns = ["class", "mean class stability", "lowest", "edges"]
            net_html += (
                "<h3>Sensitivity to analysis choices</h3><p class='sub'>Share of alternative "
                "scenarios (thresholds, pseudocount, latent factors, measurement error) that "
                "keep each edge in its class.</p>"
                + _table(st, numeric=("mean class stability", "lowest", "edges"))
            )
        if net.gradient is not None:
            g = net.gradient
            var = str(g["variable"].iloc[0]) if len(g) else ""
            switching = g[g["switching"]].sort_values("change", ascending=False)
            net_html += (
                f"<h3>Along the gradient of {escape(var)} (exploratory)</h3><p class='sub'>"
                "Local networks at points of the gradient, each on the same effective number "
                "of samples. An edge is flagged when its frequency changes more than in 99% "
                "of the same analysis with the gradient values shuffled. A flag can also mean "
                "that the association becomes harder to detect (e.g. a taxon turns rare), "
                f"not that it disappears. {len(switching)} of {len(g)} edges flagged.</p>"
            )
            if len(switching):
                show = _named(switching.head(30), labels)
                show["direction"] = np.where(show["trend"] > 0, "stronger up", "stronger down")
                net_html += _table(
                    show[
                        ["taxon_a", "taxon_b", "direction", "freq_min", "freq_max", "change"]
                    ].rename(columns={"taxon_a": "taxon a", "taxon_b": "taxon b"}),
                    numeric=("freq_min", "freq_max", "change"),
                )
        domains = result.data.domains
        if domains is not None and len(edges):
            da = domains.reindex(edges["taxon_a"]).to_numpy()
            db = domains.reindex(edges["taxon_b"]).to_numpy()
            pair = [" – ".join(sorted((str(x), str(y)))) for x, y in zip(da, db, strict=True)]
            by = (
                pd.DataFrame({"domains": pair, "class": edges["edge_class"].to_numpy()})
                .groupby(["domains", "class"])
                .size()
                .rename("edges")
                .reset_index()
            )
            net_html += (
                "<h3>Edges by domain pair</h3><p class='sub'>Each domain was centered on its "
                "own (CLR per domain): libraries sequenced separately are separate "
                "compositions.</p>" + _table(by, numeric=("edges",))
            )
        net_html += "<h3>All edges</h3>" + _edge_table(edges, labels)

    from microtriad.report.sections import (
        beta_html,
        contaminants_html,
        differential_html,
        differential_network_html,
        function_html,
        knockoff_html,
        modules_html,
        niche_html,
        prediction_html,
    )

    div_html += beta_html(result.tables) + differential_html(result.tables, labels)
    div_html += niche_html(result.tables, labels) + prediction_html(result.tables, labels)

    data_html += contaminants_html(result.tables, labels)
    net_html += knockoff_html(result.tables, labels)
    net_html += differential_network_html(result.tables, labels)
    func_html = function_html(result.tables, labels) + modules_html(result.tables, labels)
    if not func_html:
        func_html = "<p>The function layer and modules were not computed in this run.</p>"

    methods = escape(methods_text(result, manifest))

    sections = [
        ("findings", "1. Key findings", f"<div class='tiles'>{''.join(tiles)}</div>{findings}"),
        (
            "notices",
            "2. Notices that limit interpretation",
            notes or "<p>No notice was raised.</p>",
        ),
        ("data", "3. Data used and removed", data_html),
        ("diversity", "4. Diversity and environment", div_html),
        ("network", "5. Network and edge classes", net_html),
        ("function", "6. Function and modules", func_html),
        (
            "methods",
            "7. Methods (generated text: review before use)",
            f"<p class='methods'>{methods}</p>",
        ),
    ]
    nav = "".join(
        f"<a href='#{k}'>{escape(title.split('. ', 1)[1])}</a>" for k, title, _ in sections
    )
    body = "".join(f"<section id='{k}'><h2>{escape(t)}</h2>{h}</section>" for k, t, h in sections)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>MicroTriad report: {escape(cfg.project)}</title><style>{CSS}</style></head>"
        f"<body><main><header><h1>MicroTriad report: {escape(cfg.project)}</h1>"
        f"<div class='sub'>{escape(when)} · MicroTriad {escape(manifest['microtriad_version'])}"
        f" · seed {cfg.seed} · edges are associations, not ecological interactions</div>"
        f"</header><nav>{nav}</nav>{body}</main><script>{FILTER_JS}</script></body></html>"
    )
