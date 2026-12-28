"""Coverage-based rarefaction and extrapolation of Hill numbers.

Chao and Jost (2012), Chao et al. (2014), following the formulas of iNEXT 3.0.2
(Hsieh, Ma and Chao 2016) for abundance data, checked against it in
tests/reference/inext.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import integrate, special, stats

from microtriad.errors import ConfigError, Notice

COLUMNS = [
    "sample_id",
    "q",
    "n",
    "singletons",
    "doubletons",
    "coverage_observed",
    "target_coverage",
    "m",
    "method",
    "estimate",
    "ci_low",
    "ci_high",
    "observed",
    "asymptotic",
    "asymptotic_ci_low",
    "asymptotic_ci_high",
]


LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _stirling_remainder(x: np.ndarray) -> np.ndarray:
    inv = 1.0 / x
    inv2 = inv * inv
    series = 1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260 - inv2 * (1 / 1680 - inv2 / 1188)))
    return np.asarray(series * inv)


def _lbeta(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    p = np.minimum(a, b)
    q = np.maximum(a, b)
    out = np.empty(np.broadcast(p, q).shape)
    p, q = np.broadcast_arrays(p, q)
    big = p >= 10
    mid = (~big) & (q >= 10)
    small = ~(big | mid)
    if big.any():
        pb, qb = p[big], q[big]
        corr = _stirling_remainder(pb) + _stirling_remainder(qb) - _stirling_remainder(pb + qb)
        out[big] = (
            -0.5 * np.log(qb)
            + LOG_SQRT_2PI
            + corr
            + (pb - 0.5) * np.log(pb / (pb + qb))
            + qb * np.log1p(-pb / (pb + qb))
        )
    if mid.any():
        pm, qm = p[mid], q[mid]
        corr = _stirling_remainder(qm) - _stirling_remainder(pm + qm)
        out[mid] = (
            special.gammaln(pm)
            + corr
            + pm
            - pm * np.log(pm + qm)
            + (qm - 0.5) * np.log1p(-pm / (pm + qm))
        )
    if small.any():
        out[small] = special.betaln(p[small], q[small])
    return out


def _lchoose(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    # As R's lchoose (nmath): exact for b < 2, otherwise through an accurate lbeta.
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    out = np.zeros(a.shape)
    one = b == 1
    out[one] = np.log(a[one])
    rest = b >= 2
    if rest.any():
        out[rest] = -np.log1p(a[rest]) - _lbeta(a[rest] - b[rest] + 1, b[rest] + 1)
    return out


def _positive(x: np.ndarray | Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[a > 0]


def _singletons(x: np.ndarray) -> tuple[float, float, float]:
    return float(x.sum()), float(np.sum(x == 1)), float(np.sum(x == 2))


def _f0_hat(n: float, f1: float, f2: float) -> float:
    if f2 > 0:
        return (n - 1) / n * f1**2 / 2 / f2
    return (n - 1) / n * f1 * (f1 - 1) / 2


def _coverage_a(n: float, f1: float, f2: float) -> float:
    f0 = _f0_hat(n, f1, f2)
    return n * f0 / (n * f0 + f1) if f1 > 0 else 1.0


def _coverage_at(x: np.ndarray, n: float, f1: float, a: float, k: int) -> float:
    if k >= n:
        return 1.0 - f1 / n * a
    xx = x[(n - x) >= k]
    terms = _lchoose(n - xx, k) - _lchoose(n - 1, k)
    return float(1.0 - np.sum(xx / n * np.exp(terms)))


def sample_coverage(counts: np.ndarray | Sequence[float], m: float | None = None) -> float:
    x = _positive(counts)
    if x.size == 0:
        return float("nan")
    n, f1, f2 = _singletons(x)
    a = _coverage_a(n, f1, f2)
    size = n if m is None else float(m)
    if size > n:
        return float(1.0 - f1 / n * a ** (size - n + 1))
    if size == n:
        return float(1.0 - f1 / n * a)
    low, high = int(np.floor(size)), int(np.ceil(size))
    if low == high:
        return _coverage_at(x, n, f1, a, low)
    c_low = _coverage_at(x, n, f1, a, low)
    c_high = _coverage_at(x, n, f1, a, high)
    return float((high - size) * c_low + (size - low) * c_high)


def size_for_coverage(counts: np.ndarray | Sequence[float], coverage: float) -> float:
    if not 0 < coverage <= 1:
        raise ConfigError("C001", f"coverage must be in (0, 1]: {coverage}")
    x = _positive(counts)
    n, f1, f2 = _singletons(x)
    a = _coverage_a(n, f1, f2)
    observed = 1.0 - f1 / n * a
    if np.isclose(observed, coverage, rtol=0, atol=1e-12):
        size = n
    elif observed > coverage:
        lo, hi = 0, int(n)
        c_lo = 0.0
        while hi - lo > 1:
            mid = (lo + hi) // 2
            c_mid = _coverage_at(x, n, f1, a, mid)
            if c_mid <= coverage:
                lo, c_lo = mid, c_mid
            else:
                hi = mid
        c_hi = _coverage_at(x, n, f1, a, hi)
        size = lo + (coverage - c_lo) / (c_hi - c_lo) if c_hi > c_lo else float(hi)
    else:
        if f1 > 0 and f2 > 0:
            base = (n - 1) * f1 / ((n - 1) * f1 + 2 * f2)
        elif f1 > 1 and f2 == 0:
            base = (n - 1) * (f1 - 1) / ((n - 1) * (f1 - 1) + 2)
        else:
            base = 0.0
        if base == 0.0 or coverage >= 1:
            size = n
        else:
            size = n + (np.log(n / f1) + np.log(1 - coverage)) / np.log(base) - 1
    return float(max(size, 1.0))


def observed_hill(counts: np.ndarray | Sequence[float], qs: Sequence[float]) -> np.ndarray:
    x = _positive(counts)
    p = x / x.sum()
    out = []
    for q in qs:
        if q == 0:
            out.append(float(p.size))
        elif q == 1:
            out.append(float(np.exp(-np.sum(p * np.log(p)))))
        else:
            out.append(float(np.exp(np.log(np.sum(p**q)) / (1 - q))))
    return np.asarray(out)


def _entropy_tail(n: float, a: float) -> float:
    y = 1.0 - a
    top = 60.0 / n

    def integrand(w: float) -> float:
        u = np.exp(w) - a
        denominator = -np.expm1(-u) + a * np.exp(-u)
        return float(np.exp(-n * u) / denominator * np.exp(w))

    value, _ = integrate.quad(integrand, np.log(a), np.log(top + a), limit=200)
    return float(y * value)


def _entropy_correction(n: float, f1: float, f2: float) -> float:
    if f2 > 0:
        a = 2 * f2 / ((n - 1) * f1 + 2 * f2)
    elif f1 != 0:
        a = 2 / ((n - 1) * (f1 - 1) + 2)
    else:
        a = 1.0
    if a == 1 or f1 == 0:
        return 0.0
    return f1 / n * _entropy_tail(n, a)


def asymptotic_hill(counts: np.ndarray | Sequence[float], qs: Sequence[float]) -> np.ndarray:
    x = _positive(counts)
    n, f1, f2 = _singletons(x)
    values, freq = np.unique(x, return_counts=True)
    out = []
    for q in qs:
        if q == 0:
            out.append(x.size + _f0_hat(n, f1, f2))
        elif q == 1:
            first = np.sum(freq * values / n * (special.digamma(n) - special.digamma(values)))
            out.append(float(np.exp(first + _entropy_correction(n, f1, f2))))
        elif float(q).is_integer():
            keep = values >= q
            log_terms = _lchoose(values[keep], q) - _lchoose(n, q)
            total = np.sum(freq[keep] * np.exp(log_terms))
            out.append(float(total ** (1 / (1 - q))))
        else:
            out.append(float("nan"))
    return np.asarray(out)


def _expected_terms(values: np.ndarray, freq: np.ndarray, n: int, m: int, q: float) -> float:
    total = 0.0
    p = values / n
    mean = m * p
    sd = np.sqrt(m * p * (1 - p) * (n - m) / max(n - 1, 1))
    lo = np.maximum(np.maximum(1, m - (n - values)), np.floor(mean - 15 * sd - 5)).astype(np.int64)
    hi = np.minimum(np.minimum(values, m), np.ceil(mean + 15 * sd + 5)).astype(np.int64)
    width = np.maximum(hi - lo + 1, 0)
    if width.sum() == 0:
        return 0.0
    owner = np.repeat(np.arange(values.size), width)
    start = np.repeat(lo - np.concatenate([[0], np.cumsum(width)[:-1]]), width)
    k = (np.arange(width.sum()) + start).astype(float)
    z = values[owner]
    log_pmf = _lchoose(z, k) + _lchoose(n - z, m - k) - _lchoose(n, m)
    share = k / m
    g = -share * np.log(share) if q == 1 else share**q
    total = float(np.sum(freq[owner] * np.exp(log_pmf) * g))
    return total


def _rarefied_integer(x: np.ndarray, m: int, qs: Sequence[float]) -> np.ndarray:
    n = round(float(x.sum()))
    values, freq = np.unique(x, return_counts=True)
    out = []
    for q in qs:
        if q == 0:
            fits = (n - values) >= m
            absent = np.zeros(values.size)
            absent[fits] = np.exp(_lchoose(n - values[fits], m) - _lchoose(n, m))
            out.append(float(np.sum(freq * (1 - absent))))
            continue
        if q == 2:
            p = values / n
            mean = m * p
            var = m * p * (1 - p) * (n - m) / max(n - 1, 1)
            total = float(np.sum(freq * (var + mean**2))) / m**2
        else:
            total = _expected_terms(values.astype(float), freq, n, m, q)
        if q == 1:
            out.append(float(np.exp(total)))
        elif q == 2:
            out.append(1.0 / total)
        else:
            out.append(float(total ** (1 / (1 - q))))
    return np.asarray(out)


def hill_at_size(
    counts: np.ndarray | Sequence[float], m: float, qs: Sequence[float] = (0, 1, 2)
) -> np.ndarray:
    x = _positive(counts)
    n = x.sum()
    qs = list(qs)
    if m == n:
        return observed_hill(x, qs)
    if m < n:
        low, high = int(np.floor(m)), int(np.ceil(m))
        if low == high:
            return _rarefied_integer(x, low, qs)
        return (high - m) * _rarefied_integer(x, low, qs) + (m - low) * _rarefied_integer(
            x, high, qs
        )
    observed = observed_hill(x, qs)
    asymptotic = asymptotic_hill(x, qs)
    before = _rarefied_integer(x, int(n) - 1, qs) if n > 1 else observed
    extra = m - n
    pair_share = float(np.sum(x * (x - 1))) / (n * (n - 1)) if n > 1 else 1.0
    out = []
    for i, q in enumerate(qs):
        if q == 2:
            out.append(1.0 / (1.0 / m + (1.0 - 1.0 / m) * pair_share))
            continue
        gap = asymptotic[i] - before[i]
        beta = (observed[i] - before[i]) / gap if gap != 0 else 0.0
        with np.errstate(invalid="ignore"):
            out.append(
                float(observed[i] + (asymptotic[i] - observed[i]) * (1 - (1 - beta) ** extra))
            )
    return np.asarray(out)


def bootstrap_community(counts: np.ndarray | Sequence[float]) -> np.ndarray:
    x = _positive(counts)
    n, f1, f2 = _singletons(x)
    f0 = _f0_hat(n, f1, f2)
    a_cov = n * f0 / (n * f0 + f1) if f1 > 0 else 1.0
    a = f1 / n * a_cov
    b = float(np.sum(x / n * (1 - x / n) ** n))
    w = 0.0 if f0 == 0 else a / b
    seen = x / n * (1 - w * (1 - x / n) ** n)
    unseen = np.full(int(np.ceil(f0)), a / np.ceil(f0)) if f0 > 0 else np.zeros(0)
    return np.sort(np.concatenate([seen, unseen]))[::-1]


def _one_sample(
    sample: str,
    x: np.ndarray,
    qs: Sequence[float],
    target: float,
    n_bootstrap: int,
    z: float,
    seed: int,
) -> list[dict[str, object]]:
    x = _positive(x)
    if x.size == 0:
        return [
            {"sample_id": sample, "q": q, "n": 0.0, "method": "empty", "estimate": np.nan}
            for q in qs
        ]
    n, f1, f2 = _singletons(x)
    size = size_for_coverage(x, target)
    estimate = hill_at_size(x, size, qs)
    observed = observed_hill(x, qs)
    asymptotic = asymptotic_hill(x, qs)
    se = np.full(len(qs), np.nan)
    se_asy = np.full(len(qs), np.nan)
    if n_bootstrap > 1 and x.size > 1:
        rng = np.random.default_rng(seed)
        probs = bootstrap_community(x)
        draws = rng.multinomial(int(n), probs / probs.sum(), size=n_bootstrap)
        boot = []
        boot_asy = []
        for draw in draws:
            xb = draw[draw > 0].astype(float)
            boot.append(hill_at_size(xb, size_for_coverage(xb, target), qs))
            boot_asy.append(asymptotic_hill(xb, qs))
        se = np.nanstd(np.asarray(boot), axis=0, ddof=1)
        se_asy = np.nanstd(np.asarray(boot_asy), axis=0, ddof=1)
    method = "observed" if size == n else ("rarefaction" if size < n else "extrapolation")
    rows = []
    for i, q in enumerate(qs):
        rows.append(
            {
                "sample_id": sample,
                "q": q,
                "n": n,
                "singletons": f1,
                "doubletons": f2,
                "coverage_observed": sample_coverage(x),
                "target_coverage": target,
                "m": size,
                "method": method,
                "estimate": estimate[i],
                "ci_low": max(estimate[i] - z * se[i], 0.0),
                "ci_high": estimate[i] + z * se[i],
                "observed": observed[i],
                "asymptotic": asymptotic[i],
                "asymptotic_ci_low": max(asymptotic[i] - z * se_asy[i], 0.0),
                "asymptotic_ci_high": asymptotic[i] + z * se_asy[i],
            }
        )
    return rows


@dataclass(frozen=True)
class CoverageResult:
    table: pd.DataFrame
    target: float
    notices: list[Notice]


def coverage_standardized(
    counts: pd.DataFrame,
    qs: Sequence[float] = (0, 1, 2),
    *,
    coverage: float | None = None,
    n_bootstrap: int = 50,
    conf: float = 0.95,
    seed: int = 42,
    n_jobs: int = 1,
) -> CoverageResult:
    if not 0 < conf < 1:
        raise ConfigError("C001", f"conf must be in (0, 1): {conf}")
    integer = [q for q in qs if float(q).is_integer() and q >= 0]
    notices: list[Notice] = []
    skipped = [q for q in qs if q not in integer]
    if skipped:
        notices.append(
            Notice(
                "W313",
                "coverage-standardized Hill numbers need integer orders; skipped q = "
                + ", ".join(f"{q:g}" for q in skipped),
            )
        )
    arr = counts.to_numpy(dtype=float)
    if (arr % 1 != 0).any():
        raise ConfigError("C001", "coverage-based estimates need integer counts")
    present = [i for i in range(arr.shape[0]) if arr[i].sum() > 0]
    doubled = [sample_coverage(arr[i], 2 * arr[i].sum()) for i in present]
    target = float(min(doubled)) if coverage is None else float(coverage)
    if coverage is not None:
        beyond = sum(c < target for c in doubled)
        if beyond:
            notices.append(
                Notice(
                    "W312",
                    f"{beyond} sample(s) reach coverage {target:g} only beyond twice their "
                    "size: their extrapolated q = 0 may be strongly biased",
                )
            )
    no_singletons = sum(np.sum(arr[i] == 1) == 0 for i in present)
    if no_singletons:
        notices.append(
            Notice(
                "W311",
                f"{no_singletons} of {len(present)} sample(s) have no singletons: their "
                "coverage is 1 and richness estimates cannot see unseen taxa (denoised or "
                "estimated counts); prefer q = 1 and 2",
            )
        )
    z = float(stats.norm.ppf(1 - (1 - conf) / 2))
    seeds = np.random.SeedSequence(seed).spawn(arr.shape[0])
    jobs = Parallel(n_jobs=n_jobs)(
        delayed(_one_sample)(
            str(counts.index[i]),
            arr[i],
            integer,
            target,
            n_bootstrap,
            z,
            int(seeds[i].generate_state(1)[0]),
        )
        for i in range(arr.shape[0])
    )
    rows = [row for part in jobs for row in part]
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    return CoverageResult(table, target, notices)
