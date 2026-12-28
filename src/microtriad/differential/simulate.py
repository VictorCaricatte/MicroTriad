"""Simulated count tables with known differentially abundant taxa. Absolute abundances are
log-normal (taxon baseline plus biological noise); a fraction of the taxa changes by a fixed log2
fold change with the group (or per unit of a continuous variable x). Reads are Poisson draws from
the composition times the sequencing depth, so a few taxa with large changes shift the composition
of all others, the compositional effect that bias-corrected methods must undo (Lin & Peddada 2020,
Nature Communications 11:3514). Optional blocks add a random block effect to every taxon."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError

VARIABLES = ("group", "x")


@dataclass(frozen=True)
class DifferentialSimulation:
    counts: pd.DataFrame
    metadata: pd.DataFrame
    truth: pd.Series


def simulate_differential(
    n_samples: int = 40,
    n_taxa: int = 200,
    prop_da: float = 0.1,
    log2_fc: float = 2.0,
    prop_up: float = 0.5,
    depth: tuple[int, int] = (5_000, 50_000),
    baseline_sd: float = 1.5,
    bio_sd: float = 1.0,
    variable: str = "group",
    n_blocks: int = 0,
    block_sd: float = 0.0,
    group_by_block: bool = False,
    seed: int = 42,
) -> DifferentialSimulation:
    if variable not in VARIABLES:
        raise ConfigError("C001", f"variable must be one of {VARIABLES}: {variable}")
    if not (0 <= prop_da <= 1 and 0 <= prop_up <= 1):
        raise ConfigError("C001", "prop_da and prop_up must be between 0 and 1")
    if n_samples < 4 or n_taxa < 2:
        raise ConfigError("C001", "need at least 4 samples and 2 taxa")
    if group_by_block and n_blocks < 2:
        raise ConfigError("C001", "group_by_block needs at least 2 blocks")
    rng = np.random.default_rng(seed)
    samples = [f"s{i + 1:03d}" for i in range(n_samples)]
    taxa = [f"taxon_{j + 1:03d}" for j in range(n_taxa)]
    blocks = np.arange(n_samples) % n_blocks if n_blocks else np.zeros(n_samples, dtype=int)
    if group_by_block:
        g = (blocks % 2).astype(float)
    else:
        g = rng.permutation(np.arange(n_samples) % 2).astype(float)
    x = rng.normal(0.0, 1.0, n_samples)
    driver = g if variable == "group" else x
    n_da = round(prop_da * n_taxa)
    da = rng.choice(n_taxa, size=n_da, replace=False)
    n_up = round(prop_up * n_da)
    delta = np.zeros(n_taxa)
    delta[da[:n_up]] = log2_fc
    delta[da[n_up:]] = -log2_fc
    mu = rng.normal(0.0, baseline_sd, n_taxa)
    log_abs = mu + np.log(2) * np.outer(driver, delta) + rng.normal(0, bio_sd, (n_samples, n_taxa))
    if n_blocks:
        log_abs += rng.normal(0, block_sd, (n_blocks, n_taxa))[blocks]
    comp = np.exp(log_abs - log_abs.max(axis=1, keepdims=True))
    comp /= comp.sum(axis=1, keepdims=True)
    reads = rng.integers(depth[0], depth[1] + 1, n_samples)
    counts = rng.poisson(comp * reads[:, None])
    meta = pd.DataFrame(
        {"group": np.where(g == 1, "treated", "control"), "x": x},
        index=pd.Index(samples, name="sample_id"),
    )
    if n_blocks:
        meta["block"] = [f"b{b + 1}" for b in blocks]
    return DifferentialSimulation(
        counts=pd.DataFrame(
            counts, index=pd.Index(samples, name="sample_id"), columns=pd.Index(taxa)
        ),
        metadata=meta,
        truth=pd.Series(delta, index=taxa, name="log2_fold_change"),
    )
