"""Sparse Gaussian graphical models with known topology: random (Erdős & Rényi 1959),
modular (planted partition, Condon & Karp 2001) and scale-free (preferential
attachment, Barabási & Albert 1999). Precision Θ = I − ρS with S the signed adjacency,
so every edge has partial correlation ρ·sign; Θ is positive definite when
ρ·λmax(S) < 1, otherwise ρ is lowered to (1 − margin)/λmax(S) and the value used is
reported. Log-abundances N(μ, Θ⁻¹ scaled to unit variances) plus measured environmental
effects, then multinomial sequencing, as in `microtriad.simulate`. No hidden factor is
simulated, so every latent factor counted on these data is spurious."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError

TOPOLOGIES = ("random", "modular", "scale_free")
PD_MARGIN = 0.1
Pair = tuple[str, str]


@dataclass(frozen=True)
class TopologyNetwork:
    topology: str
    adjacency: np.ndarray
    precision: np.ndarray
    correlation: np.ndarray
    blocks: np.ndarray
    strength: float


@dataclass(frozen=True)
class TopologyData:
    counts: pd.DataFrame
    environment: pd.DataFrame
    network: TopologyNetwork
    true_edges: frozenset[Pair]
    blocks: pd.Series
    responders: tuple[str, ...]


def _random_graph(p: int, n_edges: int, rng: np.random.Generator) -> np.ndarray:
    iu = np.column_stack(np.triu_indices(p, 1))
    chosen = iu[rng.choice(len(iu), n_edges, replace=False)]
    adj = np.zeros((p, p), dtype=bool)
    adj[chosen[:, 0], chosen[:, 1]] = True
    return adj | adj.T


def _modular_graph(
    p: int, n_edges: int, blocks: np.ndarray, within_fraction: float, rng: np.random.Generator
) -> np.ndarray:
    iu = np.column_stack(np.triu_indices(p, 1))
    same = blocks[iu[:, 0]] == blocks[iu[:, 1]]
    inside, across = iu[same], iu[~same]
    n_in = min(round(within_fraction * n_edges), len(inside))
    n_out = min(n_edges - n_in, len(across))
    chosen = np.vstack(
        [
            inside[rng.choice(len(inside), n_in, replace=False)],
            across[rng.choice(len(across), n_out, replace=False)],
        ]
    )
    adj = np.zeros((p, p), dtype=bool)
    adj[chosen[:, 0], chosen[:, 1]] = True
    return adj | adj.T


def _scale_free_graph(p: int, m: int, rng: np.random.Generator) -> np.ndarray:
    adj = np.zeros((p, p), dtype=bool)
    start = m + 1
    for i in range(start):
        for j in range(i + 1, start):
            adj[i, j] = adj[j, i] = True
    for new in range(start, p):
        degree = adj[:new, :new].sum(axis=1).astype(float)
        targets = rng.choice(new, m, replace=False, p=degree / degree.sum())
        adj[new, targets] = adj[targets, new] = True
    return adj


def topology_graph(
    p: int,
    topology: str = "random",
    *,
    n_edges: int | None = None,
    n_blocks: int = 4,
    within_fraction: float = 0.9,
    attachment: int = 1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if topology not in TOPOLOGIES:
        raise ConfigError("C001", f"unknown topology '{topology}'", f"use one of {TOPOLOGIES}.")
    if p < 4:
        raise ConfigError("C001", f"p must be >= 4: {p}")
    edges = p if n_edges is None else n_edges
    if not 0 < edges <= p * (p - 1) // 2:
        raise ConfigError("C001", f"n_edges must be between 1 and p(p-1)/2: {edges}")
    rng = np.random.default_rng(seed)
    blocks = np.zeros(p, dtype=int)
    if topology == "random":
        adj = _random_graph(p, edges, rng)
    elif topology == "modular":
        if not 2 <= n_blocks <= p // 2:
            raise ConfigError("C001", f"n_blocks must be between 2 and p/2: {n_blocks}")
        if not 0.0 <= within_fraction <= 1.0:
            raise ConfigError("C001", f"within_fraction must be in [0, 1]: {within_fraction}")
        blocks = np.repeat(np.arange(n_blocks), int(np.ceil(p / n_blocks)))[:p]
        adj = _modular_graph(p, edges, blocks, within_fraction, rng)
    else:
        if not 1 <= attachment < p - 1:
            raise ConfigError("C001", f"attachment must be between 1 and p-2: {attachment}")
        adj = _scale_free_graph(p, attachment, rng)
    return adj, blocks


def precision_matrix(
    adjacency: np.ndarray,
    *,
    strength: float = 0.2,
    positive_fraction: float = 0.5,
    blocks: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    if not 0.0 < strength < 1.0:
        raise ConfigError("C001", f"strength must be between 0 and 1: {strength}")
    if not 0.0 <= positive_fraction <= 1.0:
        raise ConfigError("C001", f"positive_fraction must be in [0, 1]: {positive_fraction}")
    adj = np.asarray(adjacency, dtype=bool)
    p = len(adj)
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(p, 1)
    on = adj[iu]
    signs = np.where(rng.random(on.sum()) < positive_fraction, 1.0, -1.0)
    if blocks is not None:
        across = np.asarray(blocks)[iu[0][on]] != np.asarray(blocks)[iu[1][on]]
        signs[across] = np.where(rng.random(across.sum()) < 0.5, 1.0, -1.0)
    s = np.zeros((p, p))
    s[iu[0][on], iu[1][on]] = signs
    s = s + s.T
    top = float(np.linalg.eigvalsh(s).max()) if on.any() else 0.0
    rho = strength if top * strength < 1 - PD_MARGIN else (1 - PD_MARGIN) / top
    return np.eye(p) - rho * s, float(rho)


def topology_network(
    p: int,
    topology: str = "random",
    *,
    n_edges: int | None = None,
    n_blocks: int = 4,
    within_fraction: float = 0.9,
    attachment: int = 1,
    strength: float = 0.2,
    positive_fraction: float = 0.5,
    seed: int = 42,
) -> TopologyNetwork:
    adj, blocks = topology_graph(
        p,
        topology,
        n_edges=n_edges,
        n_blocks=n_blocks,
        within_fraction=within_fraction,
        attachment=attachment,
        seed=seed,
    )
    theta, rho = precision_matrix(
        adj,
        strength=strength,
        positive_fraction=positive_fraction,
        blocks=blocks if topology == "modular" else None,
        seed=seed + 1,
    )
    sigma = np.linalg.inv(theta)
    d = np.sqrt(np.diag(sigma))
    return TopologyNetwork(topology, adj, theta, sigma / np.outer(d, d), blocks, rho)


def simulate_topology(
    n: int = 200,
    p: int = 40,
    topology: str = "random",
    *,
    n_edges: int | None = None,
    n_blocks: int = 4,
    within_fraction: float = 0.9,
    attachment: int = 1,
    strength: float = 0.2,
    positive_fraction: float = 0.5,
    responders: int = 0,
    effect: float = 1.0,
    depth: tuple[int, int] = (15_000, 40_000),
    seed: int = 0,
) -> TopologyData:
    if n < 3:
        raise ConfigError("C001", f"n must be >= 3: {n}")
    if not 0 <= responders <= p:
        raise ConfigError("C001", f"responders must be between 0 and p: {responders}")
    net = topology_network(
        p,
        topology,
        n_edges=n_edges,
        n_blocks=n_blocks,
        within_fraction=within_fraction,
        attachment=attachment,
        strength=strength,
        positive_fraction=positive_fraction,
        seed=seed,
    )
    rng = np.random.default_rng([seed, 7])
    env = rng.normal(size=(n, 2))
    b = np.zeros((2, p))
    target = rng.choice(p, responders, replace=False)
    b[0, target] = effect * rng.choice([-1, 1], responders)
    base = rng.normal(2, 0.7, p)
    noise = rng.multivariate_normal(np.zeros(p), net.correlation, n, method="cholesky")
    log_abund = base + env @ b + noise
    prob = np.exp(log_abund)
    prob /= prob.sum(axis=1, keepdims=True)
    reads = rng.integers(depth[0], depth[1], n)
    x = np.array([rng.multinomial(d, q) for d, q in zip(reads, prob, strict=True)])
    ids = [f"S{i:03d}" for i in range(n)]
    tax = [f"T{j:03d}" for j in range(p)]
    counts = pd.DataFrame(
        x, index=pd.Index(ids, name="sample_id"), columns=pd.Index(tax, name="taxon_id")
    )
    iu = np.triu_indices(p, 1)
    on = net.adjacency[iu]
    truth = frozenset((tax[i], tax[j]) for i, j in zip(iu[0][on], iu[1][on], strict=True))
    return TopologyData(
        counts=counts,
        environment=pd.DataFrame(env, index=counts.index, columns=["ph", "temperature"]),
        network=net,
        true_edges=truth,
        blocks=pd.Series(net.blocks, index=pd.Index(tax, name="taxon_id"), name="block"),
        responders=tuple(sorted(tax[t] for t in target)),
    )
