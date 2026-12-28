from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microtriad.errors import DataError
from microtriad.io import Dataset
from microtriad.network import infer
from microtriad.network.temporal import innovations, lag_pairs


def _series(subjects: int, times: int, taxa: int, phi: float, seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    rows, meta = [], []
    for s in range(subjects):
        x = rng.normal(0, 1, taxa)
        for t in range(times):
            x = phi * x + rng.normal(0, 1, taxa)
            rows.append(x.copy())
            meta.append({"subject": f"s{s}", "day": float(t), "ph": rng.normal()})
    index = [f"x{k}" for k in range(len(rows))]
    logits = np.asarray(rows)
    prob = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    counts = np.vstack([rng.multinomial(20000, p) for p in prob])
    order = rng.permutation(len(index))
    frame = pd.DataFrame(counts, index=index, columns=[f"t{j}" for j in range(taxa)])
    metadata = pd.DataFrame(meta, index=index)
    return Dataset(frame.iloc[order], metadata.iloc[order])


def test_lags_follow_time_within_each_subject():
    meta = pd.DataFrame(
        {"who": ["a", "a", "b", "a", "b"], "when": [3.0, 1.0, 1.0, 2.0, 2.0]},
        index=list("vwxyz"),
    )
    with pytest.raises(DataError, match="E004"):
        lag_pairs(meta, "when", "who")
    big = pd.concat([meta.assign(who=meta["who"] + str(k)) for k in range(4)])
    big.index = [f"{i}{k}" for k in range(4) for i in "vwxyz"]
    lags = lag_pairs(big, "when", "who")
    pairs = dict(zip(lags.current, lags.previous, strict=True))
    assert pairs["v0"] == "y0" and pairs["y0"] == "w0" and pairs["z0"] == "x0"
    assert len(lags.current) == 12 and (lags.gap == 1).all()


def test_two_samples_at_one_time_point_are_refused():
    meta = pd.DataFrame({"when": [1.0, 1.0, *range(2, 14)]})
    with pytest.raises(DataError, match="E001"):
        lag_pairs(meta, "when")


def test_innovations_recover_the_persistence():
    data = _series(subjects=20, times=30, taxa=5, phi=0.8, seed=0)
    z = np.log(data.counts + 0.5)
    lags = lag_pairs(data.metadata, "day", "subject")
    out, phi = innovations(z, lags)
    assert len(out) == 20 * 29
    assert phi.between(0.65, 0.9).all()
    assert abs(out.mean()).max() < 1e-10


def test_conditioning_on_the_past_removes_edges_made_by_persistence():
    data = _series(subjects=12, times=20, taxa=10, phi=0.97, seed=1)
    kwargs = {"n_subsamples": 20, "fdr_null_sets": 0, "attribution": False, "latent_factors": 0}
    plain, _ = infer(data, ["ph"], **kwargs)
    past, _ = infer(data, ["ph"], time="day", subject="subject", block="subject", **kwargs)
    assert len(past.edges) < len(plain.edges)
    assert past.params["temporal"] == "ar1" and past.params["n_lag_pairs"] == 12 * 19
    assert any(n.code == "W212" for n in past.notices)
