"""ALDEx2-style analysis: Monte Carlo instances of each sample's composition drawn from
Dirichlet(counts + 0.5), log2 centered log-ratio per instance, a test per instance, and expected
p-values and Benjamini-Hochberg q-values averaged over instances (Fernandes A.D. et al. 2013, PLoS
ONE 8:e67019; Fernandes A.D. et al. 2014, Microbiome 2:15). As in ALDEx2 1.46 (aldex.ttest,
aldex.glm), each instance gives the two one-sided p-values doubled and capped at 1, which are
averaged separately and the smaller mean is reported. Two groups without covariates: Welch t or
Wilcoxon rank-sum; otherwise a linear model on the instance (cluster-robust with blocks). The
effect is the mean over instances of the coefficient; its standard error adds the Monte Carlo
variance of the coefficient to the mean sampling variance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from microtriad.differential.design import Design, bh, ols
from microtriad.errors import ConfigError

TESTS = ("t", "wilcoxon")
PRIOR = 0.5
TINY = np.finfo(float).tiny


def _instance_clr(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    g = np.maximum(rng.standard_gamma(alpha), TINY)
    logp = np.log2(g / g.sum(axis=1, keepdims=True))
    return logp - logp.mean(axis=1, keepdims=True)


def _one_sided(t: np.ndarray, df: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    greater = np.minimum(2 * stats.t.sf(t, df), 1.0)
    less = np.minimum(2 * stats.t.cdf(t, df), 1.0)
    return greater, less


def _welch(
    z: np.ndarray, in_b: np.ndarray, test: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a, b = z[~in_b], z[in_b]
    na, nb = len(a), len(b)
    va, vb = a.var(axis=0, ddof=1) / na, b.var(axis=0, ddof=1) / nb
    diff = b.mean(axis=0) - a.mean(axis=0)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
    if test == "t":
        greater, less = _one_sided(diff / se, df)
    else:
        one = stats.mannwhitneyu(b, a, alternative="greater", axis=0).pvalue
        greater, less = np.minimum(2 * one, 1.0), np.minimum(2 * (1 - one), 1.0)
    return diff[None, :], se[None, :], df[None, :], greater[None, :], less[None, :]


def _glm(
    z: np.ndarray, x: np.ndarray, tested: list[int], clusters: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    beta, se, _, df = ols(x, z, clusters)
    est, err = beta[tested], se[tested]
    greater, less = _one_sided(est / err, df)
    return est, err, np.full(est.shape, df), greater, less


def _chunk(
    alpha: np.ndarray,
    seeds: list[np.random.SeedSequence],
    x: np.ndarray,
    tested: list[int],
    clusters: np.ndarray | None,
    test: str,
    two_group: bool,
) -> np.ndarray:
    acc = np.zeros((8, len(tested), alpha.shape[1]))
    for s in seeds:
        z = _instance_clr(alpha, np.random.default_rng(s))
        if two_group:
            est, se, df, greater, less = _welch(z, x[:, tested[0]] == 1, test)
        else:
            est, se, df, greater, less = _glm(z, x, tested, clusters)
        bh_g = np.vstack([bh(r) for r in greater])
        bh_l = np.vstack([bh(r) for r in less])
        acc += np.stack([est, est**2, se**2, df, greater, less, bh_g, bh_l])
    return acc


def aldex2(
    counts: pd.DataFrame,
    design: Design,
    *,
    clusters: np.ndarray | None = None,
    mc_samples: int = 128,
    test: str = "t",
    seed: int = 42,
    n_jobs: int = 1,
) -> pd.DataFrame:
    if test not in TESTS:
        raise ConfigError("C001", f"test must be one of {TESTS}: {test}")
    if mc_samples < 2:
        raise ConfigError("C001", f"mc_samples must be at least 2: {mc_samples}")
    x = design.matrix
    tested = design.tested_index
    dummy = x[:, tested[0]] if len(tested) == 1 else np.zeros(0)
    binary = dummy.size > 0 and bool(np.isin(dummy, (0.0, 1.0)).all())
    sizes = (int((dummy == 1).sum()), int((dummy == 0).sum())) if binary else (0, 0)
    two_group = x.shape[1] == 2 and binary and min(sizes) >= 2 and clusters is None
    if test == "wilcoxon" and not two_group:
        raise ConfigError(
            "C001",
            "the Wilcoxon test needs exactly two groups, no covariates and no blocks",
            "use test='t', which switches to a linear model when needed.",
        )
    alpha = counts.loc[design.samples].to_numpy(dtype=float) + PRIOR
    seeds = np.random.SeedSequence(seed).spawn(mc_samples)
    n_chunks = max(1, min(n_jobs, mc_samples))
    parts = [seeds[i::n_chunks] for i in range(n_chunks)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_chunk)(alpha, part, x, tested, clusters, test, two_group) for part in parts
    )
    acc = np.sum(np.stack(results), axis=0) / mc_samples
    mean, mean2, se2, df, greater, less, bh_g, bh_l = acc
    mc_var = np.maximum(mean2 - mean**2, 0.0) * mc_samples / (mc_samples - 1)
    se = np.sqrt(se2 + mc_var)
    p = np.minimum(greater, less)
    q = np.minimum(bh_g, bh_l)
    frames = [
        pd.DataFrame(
            {
                "taxon": counts.columns.astype(str),
                "term": design.columns[j],
                "effect": mean[k],
                "se": se[k],
                "df": df[k],
                "p_value": p[k],
                "q_value": q[k],
                "bias": 0.0,
            }
        )
        for k, j in enumerate(tested)
    ]
    return pd.concat(frames, ignore_index=True)
