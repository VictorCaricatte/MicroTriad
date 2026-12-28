"""Neighborhood selection: one lasso per taxon, edge kept when both regressions select it
(AND rule; Meinshausen & Bühlmann 2006)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import lasso_path

COEF_TOLERANCE = 1e-8


def standardize(z: np.ndarray) -> np.ndarray:
    centered = z - z.mean(axis=0)
    sd = centered.std(axis=0)
    sd[sd == 0] = 1.0
    return centered / sd


State = list[tuple[np.ndarray, np.ndarray]]


def neighborhood_selection(
    z: np.ndarray, lambdas: np.ndarray, state: State | None = None
) -> np.ndarray:
    return neighborhood_path(z, lambdas, state)[0]


def neighborhood_path(
    z: np.ndarray, lambdas: np.ndarray, state: State | None = None
) -> tuple[np.ndarray, State]:
    zs = standardize(np.asarray(z, dtype=float))
    p = zs.shape[1]
    selected = np.zeros((len(lambdas), p, p), dtype=bool)
    new_state: State = []
    for j in range(p):
        others = np.delete(np.arange(p), j)
        init = None
        if state is not None:
            init = np.zeros(p - 1)
            idx, val = state[j]
            init[idx] = val
        _, coef, _ = lasso_path(
            np.asfortranarray(zs[:, others]), zs[:, j], alphas=lambdas, coef_init=init
        )
        selected[:, j, others] = np.abs(coef.T) > COEF_TOLERANCE
        last = coef[:, -1]
        nz = np.flatnonzero(last)
        new_state.append((nz.astype(np.int32), last[nz].copy()))
    return selected & selected.transpose(0, 2, 1), new_state
