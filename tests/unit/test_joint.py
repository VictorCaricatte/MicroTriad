from __future__ import annotations

import numpy as np

from microtriad.network import LATENT_MEDIATED, classify_edges, residualize
from microtriad.network.joint import fit_joint, joint_scores, lvggm, removal_map
from microtriad.preprocess import clr, filter_prevalence
from microtriad.simulate import simulate


def test_admm_solution_satisfies_the_constraints():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12))
    x[:, :6] += rng.normal(size=(300, 1)) * 1.5
    x = (x - x.mean(0)) / x.std(0)
    sigma = x.T @ x / len(x)
    s_mat, l_mat, _, it = lvggm(sigma, 0.1, 0.3)
    assert it < 2000
    assert np.linalg.eigvalsh(l_mat).min() > -1e-8
    assert np.linalg.eigvalsh(s_mat - l_mat).min() > 0
    assert np.allclose(s_mat, s_mat.T)


def test_joint_fit_reaches_the_rank_and_recovers_the_driver():
    sim = simulate(n=200, effect=2, hidden_effect=2, seed=0)
    counts, _ = filter_prevalence(sim.counts)
    r = residualize(clr(counts).to_numpy(), sim.environment.to_numpy())
    fit = fit_joint(r, rank=1)
    assert fit.rank == 1
    scores, share = joint_scores(fit, r)
    assert abs(np.corrcoef(scores[:, 0], sim.hidden)[0, 1]) > 0.9
    assert 0 < share[0] < 1
    cleaned = (r - r.mean(0)) @ removal_map(fit, r)

    def link(m: np.ndarray) -> float:
        return float(np.mean([abs(np.corrcoef(c, sim.hidden)[0, 1]) for c in m.T]))

    before, after = link(r), link(cleaned)
    assert after < before / 3


def test_joint_method_in_the_classification():
    sim = simulate(n=200, effect=2, hidden_effect=2, seed=0)
    counts, _ = filter_prevalence(sim.counts)
    res = classify_edges(
        clr(counts), sim.environment, n_subsamples=20, fdr_null_sets=2, latent_method="joint"
    )
    assert res.params["latent_method"] == "joint" and res.params["latent_factors"] == 1
    latent = res.edges[res.edges.edge_class == LATENT_MEDIATED]
    pairs = list(zip(latent.taxon_a, latent.taxon_b, strict=True))
    assert len(pairs) > 0 and np.mean([p in sim.hidden_pairs for p in pairs]) > 0.7
    assert res.factor_scores is not None and res.factor_scores.shape == (200, 1)
