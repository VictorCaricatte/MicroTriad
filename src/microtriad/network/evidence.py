"""Evidence level: strong = margin ≥ 0.1, class kept in ≥ 80% of scenarios, q ≤ 0.05;
moderate = margin ≥ 0, ≥ 60%, q ≤ 0.2; weak otherwise."""

from __future__ import annotations

import numpy as np
import pandas as pd

from microtriad.network.classify import CONDITIONAL, ENV_MEDIATED, LATENT_MEDIATED

STRONG, MODERATE, WEAK = "strong", "moderate", "weak"


def _margin(edges: pd.DataFrame, high: float, low: float) -> np.ndarray:
    final = edges["freq_latent"].fillna(edges["freq_conditional"]).to_numpy()
    cls = edges["edge_class"].to_numpy()
    return np.select(
        [cls == CONDITIONAL, cls == ENV_MEDIATED, cls == LATENT_MEDIATED],
        [final - high, low - edges["freq_conditional"].to_numpy(), low - final],
        default=-1.0,
    )


def evidence_table(
    edges: pd.DataFrame,
    *,
    high: float,
    low: float,
    sensitivity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    card = edges.copy()
    if sensitivity is not None:
        stab = sensitivity.set_index(["taxon_a", "taxon_b"])[["class_stability", "n_scenarios"]]
        card = card.join(stab, on=["taxon_a", "taxon_b"])
    else:
        card["class_stability"] = np.nan
        card["n_scenarios"] = 0
    margin = _margin(card, high, low)
    stability = card["class_stability"].to_numpy(dtype=float)
    q = card["fdr"].to_numpy(dtype=float)
    conditional = (card["edge_class"] == CONDITIONAL).to_numpy()
    stab_ok = lambda t: np.isnan(stability) | (stability >= t)  # noqa: E731
    fdr_ok = lambda t: ~conditional | np.isnan(q) | (q <= t)  # noqa: E731
    strong = (margin >= 0.1) & stab_ok(0.8) & fdr_ok(0.05)
    moderate = (margin >= 0) & stab_ok(0.6) & fdr_ok(0.2)
    card["evidence"] = np.select([strong, moderate], [STRONG, MODERATE], default=WEAK)

    reasons = []
    n_scen = card["n_scenarios"].to_numpy(dtype=int)
    explained = card["explained_by"].tolist()
    masked = card["masked"].to_numpy(dtype=bool)
    for k in range(len(card)):
        parts = [f"margin {margin[k]:+.2f}" if margin[k] > -1 else "no class decided"]
        if conditional[k] and not np.isnan(q[k]):
            parts.append(f"q {q[k]:.3f}")
        if n_scen[k]:
            kept = round(float(stability[k]) * n_scen[k])
            parts.append(f"class kept in {kept}/{n_scen[k]} scenarios")
        if isinstance(explained[k], str):
            parts.append(f"explained by {explained[k]}")
        if masked[k]:
            parts.append("hidden by the environment in the marginal network")
        reasons.append("; ".join(parts))
    card["reason"] = reasons
    basis = ["frequencies"]
    if not np.isnan(q).all():
        basis.append("fdr")
    if sensitivity is not None:
        basis.append("sensitivity")
    card["basis"] = "+".join(basis)
    return card
