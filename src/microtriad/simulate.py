"""Simulator with known truth: Gaussian graphical model on log-abundances, environmental
and hidden drivers, multinomial sequencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, SupportsIndex

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError

Pair = tuple[str, str]
Response = Literal["linear", "unimodal", "threshold"]
RESPONSES: tuple[Response, ...] = ("linear", "unimodal", "threshold")

_RESPONSE_STREAM, _ERROR_STREAM, _HIDDEN_STREAM, _SITE_STREAM, _GRADIENT_STREAM = 1, 2, 3, 4, 5
_DOMAIN_STREAM = 6


@dataclass(frozen=True)
class SimulatedData:
    counts: pd.DataFrame
    environment: pd.DataFrame
    true_edges: frozenset[Pair]
    env_pairs: frozenset[Pair]
    responders: tuple[str, ...]
    true_environment: pd.DataFrame | None = None
    hidden_pairs: frozenset[Pair] = frozenset()
    hidden_responders: tuple[str, ...] = ()
    site: pd.Series | None = None
    hidden: pd.Series | None = None
    site_pairs: frozenset[Pair] = frozenset()
    true_partial: dict[Pair, float] = field(default_factory=dict)
    gradient_pairs: frozenset[Pair] = frozenset()
    domains: pd.Series | None = None


def _zscore(values: np.ndarray) -> np.ndarray:
    sd = values.std(axis=0)
    return (values - values.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def _shape(ph: np.ndarray, response: Response, k: int, rng: np.random.Generator) -> np.ndarray:
    where = rng.uniform(-1.0, 1.0, k)
    if response == "unimodal":
        raw = -((ph[:, None] - where) ** 2)
    else:
        raw = (ph[:, None] > where).astype(float)
    return _zscore(raw)


def simulate(
    n: int = 200,
    p: int = 40,
    edges: int = 30,
    responders: int = 12,
    effect: float = 1.0,
    *,
    response: Response = "linear",
    measurement_error: float = 0.0,
    hidden_effect: float = 0.0,
    site_effect: float = 0.0,
    n_sites: int = 6,
    gradient_edges: int = 0,
    gradient_strength: float = 0.8,
    domains: int = 1,
    edge_strength: float = 0.35,
    depth: tuple[int, int] = (15_000, 40_000),
    seed: int = 0,
) -> SimulatedData:
    if response not in RESPONSES:
        raise ConfigError("C001", f"unknown response '{response}'", f"use one of {RESPONSES}.")
    if measurement_error < 0:
        raise ConfigError("C001", f"measurement_error must be ≥ 0: {measurement_error}")

    rng = np.random.default_rng(seed)
    iu = np.column_stack(np.triu_indices(p, 1))
    pairs = iu[rng.choice(len(iu), edges, replace=False)]
    theta = np.zeros((p, p))
    for i, j in pairs:
        theta[i, j] = theta[j, i] = rng.choice([-1, 1]) * edge_strength
    np.fill_diagonal(theta, np.abs(theta).sum(axis=1) + 0.3)
    sigma = np.linalg.inv(theta)
    sigma /= np.sqrt(np.outer(np.diag(sigma), np.diag(sigma)))

    env = rng.normal(size=(n, 2))
    b = np.zeros((2, p))
    target = rng.choice(p, responders, replace=False)
    b[0, target] = effect * rng.choice([-1, 1], responders)
    base = rng.normal(2, 0.7, p)
    noise = rng.multivariate_normal(np.zeros(p), sigma, n, method="cholesky")

    if response == "linear":
        env_part = env @ b
    else:
        stream = np.random.default_rng([seed, _RESPONSE_STREAM])
        env_part = np.zeros((n, p))
        env_part[:, target] = _shape(env[:, 0], response, responders, stream) * b[0, target]
    log_abund = base + env_part + noise

    hidden_target = np.array([], dtype=int)
    u = None
    if hidden_effect:
        stream = np.random.default_rng([seed, _HIDDEN_STREAM])
        hidden_target = stream.choice(p, responders, replace=False)
        u = stream.normal(size=n)
        h = np.zeros(p)
        h[hidden_target] = hidden_effect * stream.choice([-1, 1], responders)
        log_abund = log_abund + np.outer(u, h)

    site_target = np.array([], dtype=int)
    site = None
    if site_effect:
        if n_sites < 2:
            raise ConfigError("C001", f"n_sites must be ≥ 2: {n_sites}")
        stream = np.random.default_rng([seed, _SITE_STREAM])
        site_target = stream.choice(p, responders, replace=False)
        site = stream.integers(n_sites, size=n)
        means = stream.normal(size=(n_sites, responders))
        log_abund = log_abund.copy()
        log_abund[:, site_target] += site_effect * _zscore(means[site])

    gradient_idx: list[tuple[int, int]] = []
    if gradient_edges:
        stream = np.random.default_rng([seed, _GRADIENT_STREAM])
        taken = {tuple(sorted(map(int, e))) for e in pairs}
        while len(gradient_idx) < gradient_edges:
            a, c = sorted(int(v) for v in stream.choice(p, 2, replace=False))
            if (a, c) not in taken:
                taken.add((a, c))
                gradient_idx.append((a, c))
        on = env[:, 0] > 0
        log_abund = log_abund.copy()
        for a, c in gradient_idx:
            v = stream.normal(size=n) * gradient_strength * on
            sign = stream.choice([-1, 1])
            log_abund[:, a] += v
            log_abund[:, c] += sign * v

    prob = np.exp(log_abund)
    prob /= prob.sum(axis=1, keepdims=True)
    reads = rng.integers(depth[0], depth[1], n)
    x = np.array([rng.multinomial(d, q) for d, q in zip(reads, prob, strict=True)])
    domain_of = None
    if domains > 1:
        stream = np.random.default_rng([seed, _DOMAIN_STREAM])
        groups = np.array_split(np.arange(p), domains)
        x = np.zeros((n, p), dtype=x.dtype)
        domain_of = np.empty(p, dtype=object)
        for k, cols in enumerate(groups):
            sub = np.exp(log_abund[:, cols])
            sub /= sub.sum(axis=1, keepdims=True)
            lib = stream.integers(depth[0] // 4, depth[1], n)
            x[:, cols] = np.array([stream.multinomial(d, q) for d, q in zip(lib, sub, strict=True)])
            domain_of[cols] = f"d{k + 1}"

    observed = env.copy()
    if measurement_error:
        stream = np.random.default_rng([seed, _ERROR_STREAM])
        observed[:, 0] = env[:, 0] + stream.normal(0.0, measurement_error, n)

    ids = [f"S{i:03d}" for i in range(n)]
    tax = [f"T{j:03d}" for j in range(p)]

    def pair(i: SupportsIndex, j: SupportsIndex) -> Pair:
        a, c = sorted((tax[i], tax[j]))
        return a, c

    def pairs_within(group: np.ndarray) -> frozenset[Pair]:
        return frozenset(pair(i, j) for i in group for j in group if i < j) - truth

    truth = frozenset(pair(i, j) for i, j in pairs)
    counts = pd.DataFrame(
        x, index=pd.Index(ids, name="sample_id"), columns=pd.Index(tax, name="taxon_id")
    )
    columns = ["ph", "temperature"]
    return SimulatedData(
        counts=counts,
        environment=pd.DataFrame(observed, index=counts.index, columns=columns),
        true_edges=truth,
        env_pairs=pairs_within(target),
        responders=tuple(sorted(tax[t] for t in target)),
        true_environment=pd.DataFrame(env, index=counts.index, columns=columns),
        hidden_pairs=pairs_within(hidden_target),
        hidden_responders=tuple(sorted(tax[t] for t in hidden_target)),
        site=None
        if site is None
        else pd.Series([f"site{s + 1}" for s in site], index=counts.index, name="site"),
        site_pairs=pairs_within(site_target),
        hidden=None if u is None else pd.Series(u, index=counts.index, name="hidden"),
        gradient_pairs=frozenset(pair(a, c) for a, c in gradient_idx),
        domains=None
        if domain_of is None
        else pd.Series(domain_of, index=pd.Index(tax, name="taxon_id"), name="domain"),
        true_partial={
            pair(i, j): float(-theta[i, j] / np.sqrt(theta[i, i] * theta[j, j])) for i, j in pairs
        },
    )
