"""Principal coordinates analysis (Gower 1966, Biometrika) with Lingoes and Cailliez corrections
for negative eigenvalues (Legendre & Legendre 2012, Numerical Ecology), distance-based
redundancy analysis (Legendre & Anderson 1999, Ecol Monogr; McArdle & Anderson 2001, Ecology)
tested by permutation of residuals under the reduced model (Freedman & Lane 1983; Anderson &
Legendre 1999, J Stat Comput Simul), and environmental vectors fitted onto an ordination
(envfit; Oksanen et al., vegan). Permutations stay within blocks, or move whole blocks when the
tested variables are constant within blocks (Anderson & ter Braak 2003, J Stat Comput Simul)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microtriad.errors import ConfigError, DataError, Notice

FREE = "free"
WITHIN_BLOCKS = "within_blocks"
WHOLE_BLOCKS = "whole_blocks"
NEGATIVE_SHARE_NOTICE = 0.01
_CORRECTIONS = ("none", "lingoes", "cailliez")


def check_distance(dist: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, pd.Index]:
    if isinstance(dist, pd.DataFrame):
        if dist.index.has_duplicates:
            raise DataError("E001", "duplicate sample IDs in the distance matrix")
        if set(dist.index) != set(dist.columns) or len(dist.columns) != len(dist.index):
            raise DataError(
                "E002", "the distance matrix needs the same samples in rows and columns"
            )
        labels = pd.Index(dist.index)
        try:
            d = dist.loc[labels, labels].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise DataError("E002", "the distance matrix has non-numeric values") from exc
    else:
        d = np.asarray(dist, dtype=float)
        if d.ndim != 2 or d.shape[0] != d.shape[1]:
            raise DataError("E002", "the distance matrix must be square")
        labels = pd.Index([f"s{i}" for i in range(d.shape[0])])
    if d.shape[0] < 2:
        raise DataError("E004", f"at least 2 samples are needed, got {d.shape[0]}")
    if not np.isfinite(d).all() or (d < 0).any():
        raise DataError("E002", "the distance matrix has negative, missing or infinite values")
    scale = max(float(np.abs(d).max()), 1.0)
    if not np.allclose(d, d.T, atol=1e-8 * scale, rtol=0.0):
        raise DataError("E002", "the distance matrix is not symmetric")
    if np.abs(np.diag(d)).max() > 1e-8 * scale:
        raise DataError("E002", "the distance matrix has a non-zero diagonal")
    d = (d + d.T) / 2.0
    np.fill_diagonal(d, 0.0)
    return d, labels


def gower_matrix(d: np.ndarray, squared: bool = True) -> np.ndarray:
    a = -0.5 * (d**2 if squared else d)
    return a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()


def sorted_eigh(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh((g + g.T) / 2.0)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    tol = max(1e-12, 1e-9 * float(np.abs(values).max()))
    values = np.where(np.abs(values) < tol, 0.0, values)
    for k in range(vectors.shape[1]):
        j = int(np.argmax(np.abs(vectors[:, k])))
        if vectors[j, k] < 0:
            vectors[:, k] = -vectors[:, k]
    return values, vectors


@dataclass(frozen=True)
class PCoAResult:
    coordinates: pd.DataFrame
    eigenvalues: pd.Series
    proportion_explained: pd.Series
    correction: str
    correction_constant: float
    negative_share: float
    notices: list[Notice] = field(default_factory=list)


def correct_distance(d: np.ndarray, correction: str) -> tuple[np.ndarray, float]:
    if correction not in _CORRECTIONS:
        raise ConfigError(
            "C001", f"unknown correction: {correction!r}", f"use one of {_CORRECTIONS}."
        )
    if correction == "none":
        return d, 0.0
    n = d.shape[0]
    off = ~np.eye(n, dtype=bool)
    if correction == "lingoes":
        values = np.linalg.eigvalsh(gower_matrix(d))
        c = max(-float(values.min()), 0.0)
        out = d.copy()
        out[off] = np.sqrt(d[off] ** 2 + 2.0 * c)
        return out, c
    g1 = gower_matrix(d)
    g2 = gower_matrix(d, squared=False)
    block = np.block([[np.zeros((n, n)), 2.0 * g1], [-np.eye(n), -4.0 * g2]])
    c = max(float(np.linalg.eigvals(block).real.max()), 0.0)
    out = d.copy()
    out[off] = d[off] + c
    return out, c


def pcoa(
    dist: pd.DataFrame | np.ndarray, n_axes: int | None = None, correction: str = "none"
) -> PCoAResult:
    d, labels = check_distance(dist)
    if n_axes is not None and n_axes < 1:
        raise ConfigError("C001", f"n_axes must be >= 1: {n_axes}")
    d_used, constant = correct_distance(d, correction)
    values, vectors = sorted_eigh(gower_matrix(d_used))
    positive = values > 0
    pos_sum = float(values[positive].sum())
    neg_share = float(-values[values < 0].sum() / pos_sum) if pos_sum > 0 else 0.0
    notices: list[Notice] = []
    if correction != "none":
        notices.append(
            Notice(
                "W301",
                f"{correction} correction added the constant {constant:.4g} to make the "
                "distances Euclidean",
            )
        )
    elif neg_share > NEGATIVE_SHARE_NOTICE:
        notices.append(
            Notice(
                "W301",
                f"negative eigenvalues hold {100 * neg_share:.1f}% of the positive variance; the "
                "distance is not Euclidean (use correction='lingoes' or 'cailliez' if needed)",
            )
        )
    keep = int(positive.sum()) if n_axes is None else min(n_axes, int(positive.sum()))
    names = [f"axis_{k + 1}" for k in range(len(values))]
    coords = vectors[:, :keep] * np.sqrt(values[:keep])
    return PCoAResult(
        coordinates=pd.DataFrame(coords, index=labels, columns=names[:keep]),
        eigenvalues=pd.Series(values, index=names, name="eigenvalue"),
        proportion_explained=pd.Series(
            values[:keep] / pos_sum if pos_sum > 0 else np.zeros(keep),
            index=names[:keep],
            name="proportion_explained",
        ),
        correction=correction,
        correction_constant=constant,
        negative_share=neg_share,
        notices=notices,
    )


@dataclass(frozen=True)
class Design:
    matrix: np.ndarray
    columns: list[str]
    term_columns: dict[str, list[int]]
    kinds: dict[str, str]
    groups: dict[str, np.ndarray]


def align_frame(frame: pd.DataFrame | pd.Series, labels: pd.Index, what: str) -> pd.DataFrame:
    df = frame.to_frame() if isinstance(frame, pd.Series) else frame
    if not isinstance(df, pd.DataFrame):
        raise DataError("E002", f"{what} must be a DataFrame indexed by sample")
    if df.index.has_duplicates:
        raise DataError("E001", f"duplicate sample IDs in {what}")
    missing = labels.difference(df.index)
    if len(missing):
        raise DataError(
            "E002",
            f"{len(missing)} samples of the distance matrix are missing from {what}: "
            f"{list(missing[:5])}",
        )
    return df.loc[labels]


def _is_categorical(s: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)


def _factor(s: pd.Series, name: str) -> tuple[np.ndarray, list[str], str, np.ndarray | None]:
    if s.isna().any():
        bad = s.index[s.isna()].tolist()
        raise DataError(
            "E002",
            f"variable {name!r} has {len(bad)} missing values: {bad[:5]}",
            "remove those samples or impute the values before the test.",
        )
    if _is_categorical(s):
        if isinstance(s.dtype, pd.CategoricalDtype):
            levels = [str(c) for c in s.cat.categories if (s == c).any()]
        else:
            levels = sorted({str(v) for v in s})
        labels = s.astype(str).to_numpy()
        if len(levels) < 2:
            raise ConfigError("C003", f"variable {name!r} has a single level")
        cols = np.column_stack([(labels == lv).astype(float) for lv in levels[1:]])
        return cols, [f"{name}[{lv}]" for lv in levels[1:]], "categorical", labels
    values = s.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DataError("E002", f"variable {name!r} has infinite values")
    if np.ptp(values) == 0:
        raise ConfigError("C003", f"variable {name!r} is constant")
    return values[:, None], [name], "continuous", None


def design_matrix(frame: pd.DataFrame, terms: Sequence[str], labels: pd.Index) -> Design:
    if isinstance(terms, str):
        terms = [terms]
    if not terms:
        raise ConfigError("C001", "at least one term is needed")
    if len(set(terms)) < len(terms):
        raise ConfigError("C001", f"repeated terms: {list(terms)}")
    df = align_frame(frame, labels, "the metadata")
    blocks: list[np.ndarray] = []
    columns: list[str] = []
    term_columns: dict[str, list[int]] = {}
    kinds: dict[str, str] = {}
    groups: dict[str, np.ndarray] = {}
    cache: dict[str, tuple[np.ndarray, list[str], str, np.ndarray | None]] = {}
    for term in terms:
        factors = [f.strip() for f in str(term).split(":")]
        for f in factors:
            if f not in df.columns:
                raise ConfigError("C002", f"variable {f!r} is not in the metadata")
            if f not in cache:
                cache[f] = _factor(df[f], f)
        mat, names, kind, grp = cache[factors[0]]
        for f in factors[1:]:
            m2, n2, _, g2 = cache[f]
            mat = np.column_stack([a * b for a in mat.T for b in m2.T])
            names = [f"{a}:{b}" for a in names for b in n2]
            kind = "interaction"
            if grp is not None and g2 is not None:
                grp = np.array([f"{a}:{b}" for a, b in zip(grp, g2, strict=True)], dtype=object)
            else:
                grp = None
        start = len(columns)
        blocks.append(mat)
        columns.extend(names)
        term_columns[term] = list(range(start, len(columns)))
        kinds[term] = kind
        if grp is not None:
            groups[term] = grp
    return Design(np.column_stack(blocks), columns, term_columns, kinds, groups)


def basis(x: np.ndarray | None, n: int) -> np.ndarray:
    parts = [np.ones((n, 1))]
    if x is not None and x.size:
        parts.append(x)
    m = np.column_stack(parts)
    u, s, _ = np.linalg.svd(m, full_matrices=False)
    tol = s.max() * max(m.shape) * np.finfo(float).eps
    return u[:, s > tol]


def projected_trace(u: np.ndarray, g: np.ndarray) -> float:
    return float(np.einsum("ij,ij->", u, g @ u))


def block_codes(
    blocks: pd.Series | Sequence[object] | np.ndarray | None, labels: pd.Index
) -> np.ndarray | None:
    if blocks is None:
        return None
    if isinstance(blocks, pd.Series):
        if set(labels).issubset(set(blocks.index)):
            values = blocks.loc[labels]
        elif len(blocks) == len(labels):
            values = blocks.reset_index(drop=True)
        else:
            raise DataError("E002", "blocks must cover every sample of the distance matrix")
    else:
        arr = np.asarray(blocks, dtype=object)
        if arr.ndim != 1 or len(arr) != len(labels):
            raise DataError("E002", f"blocks must have one label per sample ({len(labels)})")
        values = pd.Series(arr)
    if values.isna().any():
        raise DataError("E002", "blocks have missing labels")
    codes, _ = pd.factorize(values.astype(str), sort=True)
    return codes.astype(int)


def constant_within(x: np.ndarray, codes: np.ndarray) -> bool:
    x2 = x.reshape(len(codes), -1)
    for b in np.unique(codes):
        rows = x2[codes == b]
        if not np.allclose(rows, rows[0]):
            return False
    return True


def sample_permutations(
    n: int, n_permutations: int, rng: np.random.Generator, codes: np.ndarray | None = None
) -> np.ndarray:
    keys = rng.random((n_permutations, n))
    if codes is None:
        return np.argsort(keys, axis=1)
    order = np.lexsort((keys, np.broadcast_to(codes, keys.shape)), axis=-1)
    out = np.empty_like(order)
    out[:, np.argsort(codes, kind="stable")] = order
    return out


def whole_block_indices(
    codes: np.ndarray, n_permutations: int, rng: np.random.Generator
) -> np.ndarray:
    n_blocks = int(codes.max()) + 1
    if math.factorial(n_blocks) - 1 <= n_permutations:
        identity = tuple(range(n_blocks))
        perms = [p for p in itertools.permutations(range(n_blocks)) if p != identity]
        bperms = np.array(perms, dtype=int).reshape(-1, n_blocks)
    else:
        bperms = np.argsort(rng.random((n_permutations, n_blocks)), axis=1)
    first = np.array([np.flatnonzero(codes == b)[0] for b in range(n_blocks)])
    return first[bperms[:, codes]]


def fitted_trace(x: np.ndarray | None, g: np.ndarray) -> float:
    if x is None or x.size == 0:
        return 0.0
    return float(fitted_traces(x[None], g)[0])


def fitted_traces(xs: np.ndarray, g: np.ndarray) -> np.ndarray:
    xc = xs - xs.mean(axis=1, keepdims=True)
    xt = np.swapaxes(xc, 1, 2)
    a = xt @ np.matmul(g, xc)
    b = xt @ xc
    return np.einsum("kii->k", np.linalg.pinv(b, hermitian=True) @ a)


def stacked(parts: Sequence[np.ndarray | None], n_stack: int) -> np.ndarray:
    blocks = [
        p if p.ndim == 3 else np.broadcast_to(p, (n_stack, *p.shape))
        for p in parts
        if p is not None
    ]
    return np.concatenate(blocks, axis=2)


def p_value(observed: float, null: np.ndarray) -> float:
    if null.size == 0 or not np.isfinite(observed):
        return float("nan")
    eps = 1e-9 * max(1.0, abs(observed))
    return float((1 + np.sum(null >= observed - eps)) / (1 + null.size))


def check_permutations(n_permutations: int) -> None:
    if int(n_permutations) != n_permutations or n_permutations < 0:
        raise ConfigError("C001", f"n_permutations must be an integer >= 0: {n_permutations}")


def scheme_for(x: np.ndarray, codes: np.ndarray | None) -> str:
    if codes is None:
        return FREE
    return WHOLE_BLOCKS if constant_within(x, codes) else WITHIN_BLOCKS


def range_basis(h: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((h + h.T) / 2.0)
    return vectors[:, values > 0.5]


def residual_null(
    r: np.ndarray,
    h_num: np.ndarray,
    h_full: np.ndarray,
    df_num: int,
    df_res: int,
    perms: np.ndarray,
) -> np.ndarray:
    trace_r = float(np.trace(r))
    u_num, u_full = range_basis(h_num), range_basis(h_full)
    width = u_num.shape[1]
    u = np.column_stack([u_num, u_full])
    inverse = np.argsort(perms, axis=1)
    out = np.empty(len(perms))
    chunk = max(1, int(4e6 // (r.shape[0] * u.shape[1])))
    for start in range(0, len(perms), chunk):
        v = u[inverse[start : start + chunk]]
        prod = v * np.matmul(r, v)
        num = prod[:, :, :width].sum(axis=(1, 2))
        den = trace_r - prod[:, :, width:].sum(axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[start : start + chunk] = np.where(den > 0, (num / df_num) / (den / df_res), np.inf)
    return out


@dataclass(frozen=True)
class DbRDAResult:
    table: pd.DataFrame
    site_scores: pd.DataFrame
    eigenvalues: pd.Series
    residual_scores: pd.DataFrame
    residual_eigenvalues: pd.Series
    biplot: pd.DataFrame
    notices: list[Notice] = field(default_factory=list)


def _adjusted(r2: float, n: int, m: int) -> float:
    return 1.0 - (1.0 - r2) * (n - 1) / (n - m - 1) if n - m - 1 > 0 else float("nan")


def _axes(g: np.ndarray, prefix: str, labels: pd.Index) -> tuple[pd.DataFrame, pd.Series]:
    values, vectors = sorted_eigh(g)
    keep = values > 0
    names = [f"{prefix}_{k + 1}" for k in range(int(keep.sum()))]
    scores = pd.DataFrame(vectors[:, keep] * np.sqrt(values[keep]), index=labels, columns=names)
    return scores, pd.Series(values[keep], index=names, name="eigenvalue")


@dataclass(frozen=True)
class ConstrainedFit:
    df_model: int
    df_condition: int
    df_residual: int
    total: float
    conditional: float
    constrained: float
    residual: float
    pseudo_f: float
    p_value: float
    n_permutations: int
    permutation_scheme: str
    projection: np.ndarray
    full_projection: np.ndarray
    partial_gower: np.ndarray


def constrained_test(
    g: np.ndarray,
    x: np.ndarray,
    z: np.ndarray | None,
    codes: np.ndarray | None,
    n_permutations: int,
    seed: int,
) -> ConstrainedFit:
    n = g.shape[0]
    total = float(np.trace(g))
    uz = basis(z, n)
    uf = basis(x if z is None else np.column_stack([z, x]), n)
    q = uz.shape[1] - 1
    m = uf.shape[1] - uz.shape[1]
    df_res = n - uf.shape[1]
    if m < 1:
        raise ConfigError("C003", "the terms add nothing beyond the covariates (collinear)")
    if df_res < 1:
        raise DataError("E004", f"too few samples ({n}) for {m + q} explanatory columns")
    hz = uz @ uz.T
    hf = uf @ uf.T
    iz = np.eye(n) - hz
    r = iz @ g @ iz
    h_num = hf - hz
    conditional = total - float(np.trace(r))
    constrained = float(np.vdot(h_num, r))
    residual = float(np.trace(r)) - constrained
    f_obs = (constrained / m) / (residual / df_res) if residual > 0 else float("inf")
    scheme = scheme_for(x, codes)
    rng = np.random.default_rng(seed)
    if n_permutations == 0:
        null = np.empty(0)
    elif scheme == WHOLE_BLOCKS and codes is not None:
        idx = whole_block_indices(codes, n_permutations, rng)
        fitted = fitted_traces(stacked([z, x[idx]], len(idx)), g)
        den = total - fitted
        with np.errstate(divide="ignore", invalid="ignore"):
            null = np.where(den > 0, ((fitted - fitted_trace(z, g)) / m) / (den / df_res), np.inf)
    else:
        perms = sample_permutations(n, n_permutations, rng, codes)
        null = residual_null(r, h_num, hf, m, df_res, perms)
    return ConstrainedFit(
        df_model=m,
        df_condition=q,
        df_residual=df_res,
        total=total,
        conditional=conditional,
        constrained=constrained,
        residual=residual,
        pseudo_f=f_obs,
        p_value=p_value(f_obs, null),
        n_permutations=int(null.size),
        permutation_scheme=scheme,
        projection=h_num,
        full_projection=hf,
        partial_gower=r,
    )


def adjusted_r2(fit: ConstrainedFit, n: int) -> float:
    full = _adjusted(
        (fit.constrained + fit.conditional) / fit.total, n, fit.df_model + fit.df_condition
    )
    if fit.df_condition == 0:
        return full
    return full - _adjusted(fit.conditional / fit.total, n, fit.df_condition)


def dbrda(
    dist: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
    terms: Sequence[str],
    covariates: Sequence[str] | None = None,
    blocks: pd.Series | Sequence[object] | np.ndarray | None = None,
    n_permutations: int = 999,
    seed: int = 42,
) -> DbRDAResult:
    check_permutations(n_permutations)
    d, labels = check_distance(dist)
    n = len(labels)
    design = design_matrix(metadata, terms, labels)
    x = design.matrix
    z = design_matrix(metadata, covariates, labels).matrix if covariates else None
    g = gower_matrix(d)
    fit = constrained_test(g, x, z, block_codes(blocks, labels), n_permutations, seed)
    m, q, total = fit.df_model, fit.df_condition, fit.total
    conditional, constrained, residual = fit.conditional, fit.constrained, fit.residual
    h_num, hf, r = fit.projection, fit.full_projection, fit.partial_gower
    r2 = constrained / total
    r2_adj = adjusted_r2(fit, n)
    rows = []
    if q > 0:
        rows.append(("conditional", q, conditional, conditional / total, np.nan, np.nan, np.nan))
    rows.append(("constrained", m, constrained, r2, r2_adj, fit.pseudo_f, fit.p_value))
    rows.append(("residual", fit.df_residual, residual, residual / total, np.nan, np.nan, np.nan))
    rows.append(("total", n - 1, total, 1.0, np.nan, np.nan, np.nan))
    table = pd.DataFrame(
        rows,
        columns=["component", "df", "sum_of_squares", "r2", "adj_r2", "pseudo_f", "p_value"],
    )
    table["n_permutations"] = fit.n_permutations
    table["permutation_scheme"] = fit.permutation_scheme
    fitted = h_num @ r @ h_num
    site_scores, eig = _axes(fitted, "dbrda", labels)
    ires = np.eye(n) - hf
    residual_scores, res_eig = _axes(ires @ g @ ires, "mds", labels)
    biplot = pd.DataFrame(
        np.zeros((x.shape[1], site_scores.shape[1])), index=design.columns, columns=eig.index
    )
    for j in range(x.shape[1]):
        for k in range(site_scores.shape[1]):
            biplot.iloc[j, k] = float(np.corrcoef(x[:, j], site_scores.iloc[:, k])[0, 1])
    pc = pcoa(pd.DataFrame(d, index=labels, columns=labels))
    return DbRDAResult(
        table=table,
        site_scores=site_scores,
        eigenvalues=eig,
        residual_scores=residual_scores,
        residual_eigenvalues=res_eig,
        biplot=biplot,
        notices=list(pc.notices),
    )


def environment_vectors(
    coordinates: pd.DataFrame,
    environment: pd.DataFrame,
    blocks: pd.Series | Sequence[object] | np.ndarray | None = None,
    n_permutations: int = 999,
    seed: int = 42,
) -> pd.DataFrame:
    check_permutations(n_permutations)
    labels = pd.Index(coordinates.index)
    env = align_frame(environment, labels, "the environmental table")
    axes = coordinates.to_numpy(dtype=float)
    axes = axes - axes.mean(axis=0)
    n = len(labels)
    if n < axes.shape[1] + 2:
        raise DataError("E004", f"too few samples ({n}) for {axes.shape[1]} axes")
    q, _ = np.linalg.qr(axes)
    codes = block_codes(blocks, labels)
    rows = []
    for var in env.columns:
        s = env[var]
        if _is_categorical(s):
            raise ConfigError("C003", f"variable {var!r} is not continuous")
        _factor(s, str(var))
        v = s.to_numpy(dtype=float)
        v = v - v.mean()
        tss = float(v @ v)
        coef, *_ = np.linalg.lstsq(axes, v, rcond=None)
        r2 = float(np.sum((q.T @ v) ** 2) / tss)
        norm = float(np.linalg.norm(coef))
        direction = coef / norm if norm > 0 else coef
        rng = np.random.default_rng(seed)
        scheme = scheme_for(v, codes)
        if n_permutations == 0:
            null = np.empty(0)
        elif scheme == WHOLE_BLOCKS and codes is not None:
            vs = v[whole_block_indices(codes, n_permutations, rng)]
            null = np.sum((vs @ q) ** 2, axis=1) / tss
        else:
            perms = sample_permutations(n, n_permutations, rng, codes)
            null = np.sum((v[perms] @ q) ** 2, axis=1) / tss
        rows.append([str(var), *direction.tolist(), r2, p_value(r2, null), null.size, scheme])
    cols = ["variable", *coordinates.columns, "r2", "p_value", "n_permutations"]
    return pd.DataFrame(rows, columns=[*cols, "permutation_scheme"])
