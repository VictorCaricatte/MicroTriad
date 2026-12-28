"""Each mediated edge is refitted conditioning on one term at a time; the term that
causes at least half of the drop explains it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from microtriad.network.neighborhood import neighborhood_selection
from microtriad.network.stability import condition, residualize

JOINT = "joint"
SHARE_FOR_SINGLE = 0.5


def _path_to(lambdas: np.ndarray, lam: float) -> np.ndarray:
    path = np.sort(np.asarray(lambdas, float)[np.asarray(lambdas) >= lam])[::-1]
    return path if path.size and path[-1] == lam else np.append(path, lam)


def factor_scores(z: np.ndarray, env: np.ndarray, n_factors: int) -> tuple[np.ndarray, np.ndarray]:
    rc = residualize(z, env)
    rc = rc - rc.mean(axis=0)
    u, s, _ = np.linalg.svd(rc, full_matrices=False)
    return u[:, :n_factors], s**2 / (s**2).sum()


def _remove_direction(r: np.ndarray, score: np.ndarray) -> np.ndarray:
    rc = r - r.mean(axis=0)
    u = score - score.mean()
    norm = np.linalg.norm(u)
    if norm == 0:
        return rc
    u = (u / norm)[:, None]
    return rc - u @ (u.T @ rc)


def _one_subsample(
    z: np.ndarray,
    env: np.ndarray,
    columns: Sequence[np.ndarray],
    error_var: np.ndarray | None,
    path_env: np.ndarray,
    scores: np.ndarray | None,
    path_latent: np.ndarray | None,
) -> np.ndarray:
    out = []
    for cols in columns:
        ev = None if error_var is None else error_var[cols]
        data = condition(z, env[:, cols], None if ev is None or not ev.any() else ev)
        out.append(neighborhood_selection(data, path_env)[-1])
    if scores is not None:
        assert path_latent is not None
        residual = condition(z, env, error_var)
        if residual.shape[0] != scores.shape[0]:
            residual = residualize(z, env)
        for j in range(scores.shape[1]):
            data = _remove_direction(residual, scores[:, j])
            out.append(neighborhood_selection(data, path_latent)[-1])
    return np.array(out)


def term_frequencies(
    z: np.ndarray,
    env: np.ndarray,
    terms: Mapping[str, Sequence[int]],
    *,
    subsamples: Sequence[np.ndarray],
    lambdas: np.ndarray,
    lambda_conditional: float,
    scores: np.ndarray | None = None,
    lambda_latent: float | None = None,
    error_var: np.ndarray | None = None,
    n_jobs: int = 1,
) -> dict[str, np.ndarray]:
    columns = [np.asarray(c, dtype=int) for c in terms.values()]
    path_env = _path_to(lambdas, lambda_conditional)
    n_factors = 0 if scores is None else scores.shape[1]
    path_latent = None
    if n_factors:
        if lambda_latent is None:
            raise ValueError("lambda_latent is needed with factor scores")
        path_latent = _path_to(lambdas, lambda_latent)
    tasks = (
        delayed(_one_subsample)(
            z[s],
            env[s],
            columns,
            error_var,
            path_env,
            None if scores is None else scores[s],
            path_latent,
        )
        for s in subsamples
    )
    total = None
    for sel in Parallel(n_jobs=n_jobs, return_as="generator")(tasks):
        total = sel.astype(np.int32) if total is None else total + sel
    assert total is not None
    freq = total / len(subsamples)
    names = [*terms, *(f"latent_factor_{j + 1}" for j in range(n_factors))]
    return dict(zip(names, freq, strict=True))


def explain(
    base: np.ndarray, single: Mapping[str, np.ndarray], adjusted: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    names = np.array(list(single), dtype=object)
    drops = np.array([base - single[n] for n in names])
    best = drops.argmax(axis=0)
    total = base - adjusted
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total > 0, drops[best, np.arange(drops.shape[1])] / total, np.nan)
    label = np.where(share >= SHARE_FOR_SINGLE, names[best], JOINT)
    return label, np.clip(share, 0.0, None)


def _design(values: pd.Series) -> np.ndarray | None:
    if pd.api.types.is_numeric_dtype(values):
        return values.to_numpy(dtype=float)[:, None]
    if pd.api.types.is_datetime64_any_dtype(values):
        return None
    if values.nunique() > len(values) / 2:
        return None
    dummies = pd.get_dummies(values.astype(str), drop_first=True, dtype=float)
    return dummies.to_numpy() if dummies.shape[1] else None


def _r2(y: np.ndarray, x: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    tss = ((y - y.mean()) ** 2).sum()
    return float(1 - (resid**2).sum() / tss) if tss > 0 else 0.0


def explain_factors(
    scores: np.ndarray,
    variance_share: np.ndarray,
    metadata: pd.DataFrame,
    *,
    n_permutations: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_factors = scores.shape[1]
    rows = []
    for name in metadata.columns:
        values = metadata[name]
        ok = values.notna().to_numpy()
        if ok.sum() < 5:
            continue
        x = _design(values[ok])
        if x is None:
            continue
        perms = [rng.permutation(ok.sum()) for _ in range(n_permutations)]
        for j in range(n_factors):
            y = scores[ok, j]
            r2 = _r2(y, x)
            null = np.array([_r2(y, x[p]) for p in perms])
            rows.append(
                {
                    "factor": f"latent_factor_{j + 1}",
                    "variance_share": float(variance_share[j]),
                    "variable": str(name),
                    "n": int(ok.sum()),
                    "r2": r2,
                    "null_r2_95": float(np.quantile(null, 0.95)),
                    "p_value": float((1 + (null >= r2).sum()) / (1 + n_permutations)),
                }
            )
    cols = ["factor", "variance_share", "variable", "n", "r2", "null_r2_95", "p_value"]
    table = pd.DataFrame(rows, columns=cols)
    return table.sort_values(["factor", "r2"], ascending=[True, False]).reset_index(drop=True)
