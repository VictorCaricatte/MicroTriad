from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from microtriad.errors import ConfigError, DataError
from microtriad.preprocess import clr
from microtriad.preprocess.pln import (
    PLNFit,
    _Objective,
    latent_coordinates,
    pln_fit,
    pln_transform,
)

PLNMODELS_LOGLIK = -1383.611001
PLNMODELS_SIGMA = np.array(
    [
        [0.724585, -0.24534, -0.654455, -0.009591, 0.055562, -0.104108],
        [-0.24534, 0.417738, 0.127059, -0.168535, -0.132388, 0.061905],
        [-0.654455, 0.127059, 1.298164, 0.144666, 0.10761, 0.611412],
        [-0.009591, -0.168535, 0.144666, 0.812404, -0.128103, -0.224857],
        [0.055562, -0.132388, 0.10761, -0.128103, 1.337276, 0.536772],
        [-0.104108, 0.061905, 0.611412, -0.224857, 0.536772, 1.38849],
    ]
)

PLNMODELS_DIAGONAL_LOGLIK = -1415.476
PLNMODELS_DIAGONAL_VARIANCES = np.array(
    [0.750469, 0.417867, 1.302147, 0.814648, 1.334539, 1.503914]
)


def reference_data() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    n, p = 40, 6
    a = rng.normal(size=(p, p)) * 0.4
    sigma = a @ a.T + 0.3 * np.eye(p)
    mu = np.log(np.array([0.3, 0.2, 0.1, 0.05, 0.02, 0.01]))
    z = mu + rng.multivariate_normal(np.zeros(p), sigma, size=n)
    depth = rng.integers(500, 3000, size=n)
    y = rng.poisson(depth[:, None] * np.exp(z))
    return pd.DataFrame(y, index=[f"s{i}" for i in range(n)], columns=[f"t{j}" for j in range(p)])


def simulate_pln(
    n: int, p: int, depth: float, seed: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    omega = np.zeros((p, p))
    for j in range(p - 1):
        omega[j, j + 1] = omega[j + 1, j] = 0.4
    np.fill_diagonal(omega, np.abs(omega).sum(axis=1) + 0.3)
    sigma = np.linalg.inv(omega)
    d = np.sqrt(np.diag(sigma))
    sigma = sigma / np.outer(d, d)
    mu = rng.normal(0, 1.0, p)
    mu = mu - np.log(np.exp(mu).sum())
    z = mu + rng.multivariate_normal(np.zeros(p), sigma, size=n)
    reads = depth * np.exp(rng.normal(0, 0.3, n))
    y = rng.poisson(reads[:, None] * np.exp(z))
    frame = pd.DataFrame(y, index=[f"s{i}" for i in range(n)], columns=[f"t{j}" for j in range(p)])
    return frame, z, sigma, np.log(reads)


@pytest.fixture(scope="module")
def reference_fit() -> PLNFit:
    return pln_fit(reference_data(), tol=1e-10)


@pytest.mark.parametrize("diagonal", [False, True])
def test_gradient_matches_finite_differences(diagonal: bool) -> None:
    rng = np.random.default_rng(1)
    n, p = 12, 5
    y = rng.poisson(4, size=(n, p)).astype(float)
    o = np.log(y.sum(axis=1) + 1)[:, None] * np.ones((1, p))
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    objective = _Objective(y, o, x, diagonal=diagonal)
    theta = np.concatenate([(np.log1p(y) - o).ravel(), rng.normal(-1, 0.3, n * p)])
    grad = objective.elbo(theta)[1]
    error = check_grad(lambda t: objective.elbo(t)[0], lambda t: objective.elbo(t)[1], theta)
    assert error / np.linalg.norm(grad) < 1e-5


def test_matches_plnmodels(reference_fit: PLNFit) -> None:
    assert reference_fit.converged
    assert reference_fit.elbo == pytest.approx(PLNMODELS_LOGLIK, abs=0.01)
    assert reference_fit.elbo >= PLNMODELS_LOGLIK - 1e-3
    sigma = reference_fit.covariance.to_numpy()
    assert np.linalg.norm(sigma - PLNMODELS_SIGMA) / np.linalg.norm(PLNMODELS_SIGMA) < 1e-3


def test_diagonal_matches_plnmodels() -> None:
    fit = pln_fit(reference_data(), covariance="diagonal", tol=1e-10)
    assert fit.converged
    assert fit.elbo == pytest.approx(PLNMODELS_DIAGONAL_LOGLIK, abs=0.01)
    sigma = fit.covariance.to_numpy()
    assert np.count_nonzero(sigma - np.diag(np.diag(sigma))) == 0
    np.testing.assert_allclose(np.diag(sigma), PLNMODELS_DIAGONAL_VARIANCES, rtol=1e-3)


def test_diagonal_means_do_not_borrow_from_other_taxa() -> None:
    counts = reference_data()
    offsets = np.log(counts.sum(axis=1).to_numpy())
    changed = counts.copy()
    changed["t5"] = changed["t5"].sample(frac=1.0, random_state=0).to_numpy()
    a = pln_fit(counts, offsets=offsets, covariance="diagonal", tol=1e-10)
    b = pln_fit(changed, offsets=offsets, covariance="diagonal", tol=1e-10)
    np.testing.assert_allclose(
        a.latent_means.iloc[:, :5].to_numpy(), b.latent_means.iloc[:, :5].to_numpy(), atol=1e-4
    )
    full_a = pln_fit(counts, offsets=offsets, tol=1e-10)
    full_b = pln_fit(changed, offsets=offsets, tol=1e-10)
    shift = np.abs(full_a.latent_means.iloc[:, :5] - full_b.latent_means.iloc[:, :5]).max().max()
    assert shift > 1e-3


def test_fit_is_a_stationary_point(reference_fit: PLNFit) -> None:
    y = reference_data().to_numpy(dtype=float)
    objective = _Objective(y, reference_fit.offsets.to_numpy(), np.ones((len(y), 1)))
    theta = np.concatenate(
        [
            reference_fit.latent_means.to_numpy().ravel(),
            np.log(reference_fit.latent_variances.to_numpy()).ravel(),
        ]
    )
    value, grad = objective.elbo(theta)
    assert value == pytest.approx(reference_fit.elbo)
    assert np.abs(grad).max() < 1e-2


def test_closed_form_parameters(reference_fit: PLNFit) -> None:
    m = reference_fit.latent_means.to_numpy()
    s2 = reference_fit.latent_variances.to_numpy()
    b = reference_fit.coefficients.to_numpy()
    assert reference_fit.coefficients.index.tolist() == ["intercept"]
    np.testing.assert_allclose(b[0], m.mean(axis=0))
    r = m - m.mean(axis=0)
    expected = (r.T @ r + np.diag(s2.sum(axis=0))) / len(m)
    np.testing.assert_allclose(reference_fit.covariance.to_numpy(), expected, atol=1e-10)
    np.testing.assert_allclose(
        reference_fit.precision.to_numpy() @ expected, np.eye(len(expected)), atol=1e-8
    )


def test_elbo_trace_is_monotone(reference_fit: PLNFit) -> None:
    trace = reference_fit.elbo_trace
    assert len(trace) >= 2
    assert np.all(np.diff(trace) >= -1e-9 * np.abs(trace[1:]))
    assert trace[-1] == pytest.approx(reference_fit.elbo)


def test_covariance_approaches_the_latent_sample_covariance_with_depth() -> None:
    errors = []
    for depth in (300, 30000):
        counts, z, sigma, offsets = simulate_pln(300, 10, depth, seed=7)
        fit = pln_fit(counts, offsets=offsets)
        assert fit.converged
        oracle = np.cov(z.T, bias=True)
        estimate = fit.covariance.to_numpy()
        errors.append(np.linalg.norm(estimate - oracle) / np.linalg.norm(sigma))
        truth_error = np.linalg.norm(estimate - sigma) / np.linalg.norm(sigma)
        assert truth_error < np.linalg.norm(oracle - sigma) / np.linalg.norm(sigma) + 0.05
    assert errors[0] < 0.1
    assert errors[1] < 0.02


def test_latent_means_beat_clr_at_low_depth() -> None:
    counts, z, _, _ = simulate_pln(300, 10, 30, seed=7)
    assert (counts.to_numpy() == 0).mean() > 0.15
    truth = z - z.mean(axis=1, keepdims=True)
    full = pln_transform(counts, covariance="full").to_numpy()
    diagonal = pln_transform(counts).to_numpy()
    ratio = clr(counts).to_numpy()

    def mean_corr(estimate: np.ndarray) -> float:
        return float(
            np.mean([np.corrcoef(estimate[:, j], truth[:, j])[0, 1] for j in range(z.shape[1])])
        )

    assert mean_corr(full) > mean_corr(diagonal) > mean_corr(ratio) + 0.01
    assert mean_corr(full) > mean_corr(ratio) + 0.02


def test_coordinates_are_centred_per_sample_and_domain(reference_fit: PLNFit) -> None:
    centred = latent_coordinates(reference_fit)
    np.testing.assert_allclose(centred.sum(axis=1), 0.0, atol=1e-10)
    raw = latent_coordinates(reference_fit, center=False)
    pd.testing.assert_frame_equal(raw, reference_fit.latent_means)
    domains = pd.Series(["a", "a", "a", "b", "b", "b"], index=reference_fit.latent_means.columns)
    by_domain = reference_fit.coordinates(domains=domains)
    np.testing.assert_allclose(by_domain.iloc[:, :3].sum(axis=1), 0.0, atol=1e-10)
    np.testing.assert_allclose(by_domain.iloc[:, 3:].sum(axis=1), 0.0, atol=1e-10)


def test_domain_offsets_use_each_domain_depth() -> None:
    counts = reference_data()
    domains = pd.Series(["a", "a", "a", "b", "b", "b"], index=counts.columns)
    fit = pln_fit(counts, domains=domains)
    o = fit.offsets.to_numpy()
    np.testing.assert_allclose(o[:, 0], np.log(counts.iloc[:, :3].sum(axis=1)))
    np.testing.assert_allclose(o[:, 5], np.log(counts.iloc[:, 3:].sum(axis=1)))


def test_offsets_none_equals_log_depth_when_depths_are_equal() -> None:
    rng = np.random.default_rng(3)
    base = rng.multinomial(2000, [0.4, 0.3, 0.2, 0.1], size=30)
    counts = pd.DataFrame(base, columns=["a", "b", "c", "d"])
    a = pln_transform(counts, offsets="log_depth", tol=1e-10)
    b = pln_transform(counts, offsets="none", tol=1e-10)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-3)
    explicit = pln_transform(counts, offsets=np.log(counts.sum(axis=1).to_numpy()), tol=1e-10)
    np.testing.assert_allclose(a.to_numpy(), explicit.to_numpy(), atol=1e-8)


def test_covariate_effect_is_recovered() -> None:
    rng = np.random.default_rng(11)
    n, p = 200, 4
    x = rng.normal(size=n)
    slope = np.array([1.0, -0.5, 0.0, 0.5])
    z = np.log([0.4, 0.3, 0.2, 0.1]) + np.outer(x, slope) + rng.normal(0, 0.5, (n, p))
    y = rng.poisson(5000 * np.exp(z))
    counts = pd.DataFrame(y, columns=["a", "b", "c", "d"])
    covariates = pd.DataFrame({"temperature": x})
    fit = pln_fit(counts, covariates, offsets=np.full(n, np.log(5000)))
    assert fit.coefficients.index.tolist() == ["intercept", "temperature"]
    np.testing.assert_allclose(fit.coefficients.loc["temperature"].to_numpy(), slope, atol=0.12)
    assert np.diag(fit.covariance.to_numpy()) == pytest.approx(np.full(p, 0.25), abs=0.08)


def test_categorical_covariates_are_dummy_coded() -> None:
    counts = reference_data()
    covariates = pd.DataFrame({"site": ["north", "south"] * 20}, index=counts.index).iloc[::-1]
    fit = pln_fit(counts, covariates)
    assert fit.coefficients.index.tolist() == ["intercept", "site_south"]


def test_reproducible_and_ndarray_input() -> None:
    counts = reference_data()
    a = pln_transform(counts)
    b = pln_transform(counts)
    pd.testing.assert_frame_equal(a, b)
    c = pln_transform(counts.to_numpy())
    assert c.columns[0] == "taxon1" and c.index[0] == "sample1"
    np.testing.assert_allclose(a.to_numpy(), c.to_numpy())


def test_constant_column_and_two_samples() -> None:
    counts = pd.DataFrame({"a": [5, 5, 5, 5], "b": [1, 0, 3, 2], "c": [10, 20, 0, 7]})
    out = pln_transform(counts)
    assert np.isfinite(out.to_numpy()).all()
    two = pln_transform(pd.DataFrame({"a": [3, 1], "b": [0, 4]}))
    assert np.isfinite(two.to_numpy()).all()


def test_non_convergence_notice() -> None:
    fit = pln_fit(reference_data(), max_iter=1)
    assert not fit.converged
    assert [n.code for n in fit.notices] == ["W308"]
    assert fit.iterations == 1


def test_converged_fit_has_no_notice(reference_fit: PLNFit) -> None:
    assert reference_fit.notices == []


@pytest.mark.parametrize(
    ("counts", "code"),
    [
        (pd.DataFrame({"a": [1, -1], "b": [2, 3]}), "E002"),
        (pd.DataFrame({"a": [1.0, np.nan], "b": [2, 3]}), "E002"),
        (pd.DataFrame({"a": [1.5, 2], "b": [2, 3]}), "E003"),
        (pd.DataFrame({"a": [0, 0, 0], "b": [2, 3, 1]}), "E002"),
        (pd.DataFrame({"a": [0, 4, 1], "b": [0, 3, 1]}), "E002"),
        (pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"]), "E001"),
    ],
)
def test_data_errors(counts: pd.DataFrame, code: str) -> None:
    with pytest.raises(DataError) as err:
        pln_fit(counts)
    assert err.value.code == code


def test_parameter_and_input_errors() -> None:
    counts = reference_data()
    with pytest.raises(ConfigError, match="C001"):
        pln_fit(counts, offsets="tss")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="C001"):
        pln_fit(counts, max_iter=0)
    with pytest.raises(ConfigError, match="C001"):
        pln_fit(counts, tol=0.0)
    with pytest.raises(ConfigError, match="C001"):
        pln_fit(counts, n_jobs=0)
    with pytest.raises(ConfigError, match="C001"):
        pln_fit(counts, covariance="sparse")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="C001"):
        pln_fit(counts.iloc[:1])
    x = np.arange(len(counts), dtype=float)
    with pytest.raises(ConfigError, match="C001"):
        pln_fit(counts, np.column_stack([x, 2 * x]))
    with pytest.raises(DataError, match="E002"):
        pln_fit(counts, offsets=np.zeros(3))
    with pytest.raises(DataError, match="E002"):
        pln_fit(counts, offsets=np.full(len(counts), np.nan))
    with pytest.raises(DataError, match="E002"):
        pln_fit(counts, np.ones(3))
    with pytest.raises(DataError, match="E002"):
        pln_fit(counts, pd.DataFrame({"t": x}, index=counts.index).iloc[1:])
    with pytest.raises(DataError, match="E002"):
        pln_fit(counts, pd.DataFrame({"t": np.where(x > 3, x, np.nan)}, index=counts.index))
    with pytest.raises(DataError, match="E002"):
        pln_fit(counts, domains=pd.Series(["a"], index=counts.columns[:1]))
