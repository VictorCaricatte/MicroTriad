from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from microtriad.io.taxonomy import short_name
from microtriad.network import (
    CONDITIONAL,
    ENV_MEDIATED,
    INDETERMINATE,
    LATENT_MEDIATED,
    NetworkResult,
)
from microtriad.report import png, svg

Spec = tuple[str, tuple, dict]

CLASS_ORDER = (CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED, INDETERMINATE)
LABELS = {
    CONDITIONAL: "conditional",
    ENV_MEDIATED: "environment mediated",
    LATENT_MEDIATED: "latent mediated",
    INDETERMINATE: "indeterminate",
}


def _tip(row: pd.Series) -> str:
    parts = [f"{row['taxon_a']} – {row['taxon_b']}", str(row["edge_class"])]
    if pd.notna(row.get("weight")):
        parts.append(f"partial correlation {float(row['weight']):+.2f}")
    parts.append(f"marginal {row['freq_marginal']:.2f}, conditional {row['freq_conditional']:.2f}")
    if pd.notna(row.get("explained_by")):
        parts.append(f"explained by {row['explained_by']}")
    return "; ".join(parts)


def _names(taxa: list[str], lookup: Mapping[str, str]) -> dict[str, str]:
    names = {t: short_name(lookup.get(t, t)) for t in taxa}
    seen: dict[str, int] = {}
    for t in taxa:
        seen[names[t]] = seen.get(names[t], 0) + 1
    repeated = {n for n, c in seen.items() if c > 1}
    counter: dict[str, int] = {}
    for t in taxa:
        if names[t] in repeated:
            counter[names[t]] = counter.get(names[t], 0) + 1
            names[t] = f"{names[t]} ({counter[names[t]]})"
    return names


def figure_specs(
    net: NetworkResult,
    taxa: list[str],
    *,
    seed: int = 0,
    labels: Mapping[str, str] | None = None,
) -> dict[str, Spec]:
    edges = net.edges
    lookup = dict(labels or {})
    order = [LABELS[c] for c in CLASS_ORDER]
    tips = [_tip(r) for _, r in edges.iterrows()]
    total = len(edges)
    in_network = {str(t) for t in edges["taxon_a"]} | {str(t) for t in edges["taxon_b"]}
    figs: dict[str, Spec] = {}
    figs["edge_classes"] = _spec(
        "bar_chart",
        [LABELS[c] for c in CLASS_ORDER],
        [int((edges["edge_class"] == c).sum()) for c in CLASS_ORDER],
        title="Edges by class",
        subtitle=f"{total:,} edges among {len(in_network):,} taxa",
        keys=[svg.class_key(k) for k in range(len(CLASS_ORDER))],
        shares=True,
    )
    if total:
        low = float(net.params["low_threshold"])  # type: ignore[arg-type]
        high = float(net.params["high_threshold"])  # type: ignore[arg-type]
        panels = svg.use_panels([("", "", LABELS[c], "") for c in edges["edge_class"]], order)
        figs["network"] = _spec(
            "network_figure",
            taxa,
            [
                (str(a), str(b), LABELS[c], t)
                for a, b, c, t in zip(
                    edges["taxon_a"], edges["taxon_b"], edges["edge_class"], tips, strict=True
                )
            ],
            order,
            title="Association network",
            subtitle=(
                f"{total:,} edges among {len(in_network):,} taxa; "
                + (
                    "each panel highlights one class over the others in grey"
                    if panels
                    else "line colour and pattern give the class"
                )
            ),
            names=_names(taxa, lookup),
            seed=seed,
        )
        figs["frequency_scatter"] = _spec(
            "class_scatter",
            edges["freq_marginal"].tolist(),
            edges["freq_conditional"].tolist(),
            [LABELS[c] for c in edges["edge_class"]],
            order,
            tips,
            title="Selection frequency without and with the environment",
            subtitle="One point per edge; dashed lines are the low and high thresholds",
            x_label="Frequency in the marginal network",
            y_label="Frequency in the conditional network",
            guides=(low, high),
            guide_labels=(f"low {low:g}", f"high {high:g}"),
        )
    nets = {"marginal": net.marginal, "conditional": net.conditional}
    if net.latent is not None:
        nets["latent"] = net.latent
    series = {
        f"{name} (λ = {fit.lambda_:.3g})": (fit.instability.tolist(), None, None)
        for name, fit in nets.items()
    }
    marks = {f"{name} (λ = {fit.lambda_:.3g})": fit.lambda_ for name, fit in nets.items()}
    lambdas = net.marginal.lambdas.tolist()
    top = max(float(np.nanmax(v)) for v, *_ in series.values())
    beta = float(net.params["stars_beta"])  # type: ignore[arg-type]
    figs["stability_curve"] = _spec(
        "line_chart",
        lambdas,
        series,
        title="Stability along the regularization path (StARS)",
        subtitle="Each network keeps the smallest λ whose instability stays below β (dots)",
        x_label="λ (less regularization to the right)",
        y_label="Instability D(λ)",
        y_range=(0.0, max(top, beta) * 1.1 or 0.1),
        reverse_x=True,
        x_ticks=[v for v in (0.05, 0.1, 0.2, 0.5) if min(lambdas) <= v <= max(lambdas)],
        reference=(beta, f"β = {beta:g}"),
        marks=marks,
        markers=False,
    )
    return figs


def _spec(kind: str, *args: object, **kwargs: object) -> Spec:
    return kind, args, kwargs


def render(specs: dict[str, Spec], fmt: str, *, dpi: int = png.DPI) -> dict[str, str | bytes]:
    backend = svg if fmt == "svg" else png
    extra = {} if fmt == "svg" else {"dpi": dpi}
    return {
        name: getattr(backend, kind)(*a, **kw, **extra) for name, (kind, a, kw) in specs.items()
    }
