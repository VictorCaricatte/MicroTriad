"""Permutational multivariate analysis of variance (PERMANOVA; Anderson 2001, Austral Ecol;
McArdle & Anderson 2001, Ecology) with sequential and marginal sums of squares as in vegan
adonis2, permutation of residuals under the reduced model (Freedman & Lane 1983; Anderson &
Legendre 1999), permutations within blocks or of whole blocks (Anderson & ter Braak 2003); the
homogeneity-of-dispersion test PERMDISP (Anderson 2006, Biometrics; Anderson, Ellingsen &
McArdle 2006, Ecol Lett) on distances to the group centroid or spatial median in PCoA space; and
variation partitioning among environment, space and time (Borcard, Legendre & Drapeau 1992,
Ecology) with adjusted R² (Peres-Neto et al. 2006, Ecology)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from microtriad.diversity.ordination import (
    FREE,
    WHOLE_BLOCKS,
    WITHIN_BLOCKS,
    Design,
    align_frame,
    basis,
    block_codes,
    check_distance,
    check_permutations,
    constrained_test,
    design_matrix,
    fitted_trace,
    fitted_traces,
    gower_matrix,
    p_value,
    projected_trace,
    residual_null,
    sample_permutations,
    scheme_for,
    sorted_eigh,
    stacked,
    whole_block_indices,
)
from microtriad.errors import ConfigError, DataError, Notice

BlockLike = pd.Series | Sequence[object] | np.ndarray | None
_CENTROIDS = ("median", "centroid")
_FRACTION_LABELS: dict[int, dict[tuple[int, ...], str]] = {
    1: {(0,): "[a]"},
    2: {(0,): "[a]", (1,): "[b]", (0, 1): "[c]"},
    3: {
        (0,): "[a]",
        (1,): "[b]",
        (2,): "[c]",
        (0, 1): "[d]",
        (1, 2): "[e]",
        (0, 2): "[f]",
        (0, 1, 2): "[g]",
    },
}
_RESIDUAL_LABEL = {1: "[b]", 2: "[d]", 3: "[h]"}


@dataclass(frozen=True)
class DispersionResult:
    table: pd.DataFrame
    distances: pd.Series
    group_dispersion: pd.DataFrame
    notices: list[Notice] = field(default_factory=list)


@dataclass(frozen=True)
class PermanovaResult:
    table: pd.DataFrame
    dispersion: pd.DataFrame
    group_dispersion: pd.DataFrame
    notices: list[Notice] = field(default_factory=list)


DISPERSION_COLUMNS = [
    "term",
    "n_groups",
    "df_groups",
    "df_residual",
    "sum_of_squares_groups",
    "sum_of_squares_residual",
    "f",
    "p_value",
    "p_value_parametric",
    "n_permutations",
    "permutation_scheme",
    "centroid",
]


def _pcoa_vectors(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = sorted_eigh(g)
    keep = values != 0
    return vectors[:, keep] * np.sqrt(np.abs(values[keep])), values[keep] > 0


def _spatial_median(x: np.ndarray) -> np.ndarray:
    if x.shape[1] == 0 or x.shape[0] == 1:
        return x.mean(axis=0)
    y = np.median(x, axis=0)
    for _ in range(5000):
        dist = np.linalg.norm(x - y, axis=1)
        w = 1.0 / np.maximum(dist, 1e-12)
        new = (w[:, None] * x).sum(axis=0) / w.sum()
        if np.linalg.norm(new - y) <= 1e-12 * (1.0 + np.linalg.norm(y)):
            return new
        y = new
    return y


def _distances_to_centre(
    vectors: np.ndarray, positive: np.ndarray, codes: np.ndarray, centroid: str
) -> np.ndarray:
    out = np.empty(len(codes))
    for gcode in np.unique(codes):
        idx = codes == gcode
        sq = np.zeros(int(idx.sum()))
        for mask, sign in ((positive, 1.0), (~positive, -1.0)):
            pts = vectors[idx][:, mask]
            if pts.shape[1] == 0:
                continue
            centre = pts.mean(axis=0) if centroid == "centroid" else _spatial_median(pts)
            sq += sign * ((pts - centre) ** 2).sum(axis=1)
        out[idx] = np.sqrt(np.maximum(sq, 0.0))
    return out


def _batched_centres(x: np.ndarray, onehot: np.ndarray, centroid: str) -> np.ndarray:
    sizes = onehot.sum(axis=1)
    centre = np.einsum("bnk,na->bka", onehot, x) / sizes[:, :, None]
    if centroid == "centroid":
        return centre
    labels = onehot.argmax(axis=2)
    rows = np.arange(len(onehot))[:, None]
    for _ in range(1000):
        dist = np.linalg.norm(x[None] - centre[rows, labels], axis=2)
        w = onehot / np.maximum(dist, 1e-12)[:, :, None]
        new = np.einsum("bnk,na->bka", w, x) / w.sum(axis=1)[:, :, None]
        step = np.linalg.norm(new - centre, axis=2).max()
        centre = new
        if step <= 1e-7 * (1.0 + np.abs(centre).max()):
            break
    return centre


def _batched_distances(
    vectors: np.ndarray,
    positive: np.ndarray,
    labels: np.ndarray,
    k: int,
    centroid: str,
    bias_adjust: bool,
) -> np.ndarray:
    onehot = np.eye(k)[labels]
    rows = np.arange(len(labels))[:, None]
    sq = np.zeros(labels.shape)
    for mask, sign in ((positive, 1.0), (~positive, -1.0)):
        pts = vectors[:, mask]
        if pts.shape[1] == 0:
            continue
        centre = _batched_centres(pts, onehot, centroid)
        sq += sign * ((pts[None] - centre[rows, labels]) ** 2).sum(axis=2)
    z = np.sqrt(np.maximum(sq, 0.0))
    if bias_adjust:
        sizes = onehot.sum(axis=1)
        factor = np.where(sizes > 1, np.sqrt(sizes / np.maximum(sizes - 1, 1)), 1.0)
        z = z * np.take_along_axis(factor, labels, axis=1)
    return z


def _anova_rows(z: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    onehot = np.eye(k)[labels]
    counts = onehot.sum(axis=1)
    grand = z.mean(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.einsum("bnk,bn->bk", onehot, z) / counts
        ssb = np.nansum(counts * (means - grand) ** 2, axis=1)
        ssw = ((z - grand) ** 2).sum(axis=1) - ssb
        return np.where(ssw > 0, (ssb / (k - 1)) / (ssw / (z.shape[1] - k)), np.inf)


def _anova(z: np.ndarray, codes: np.ndarray, k: int) -> tuple[float, float, float]:
    counts = np.bincount(codes, minlength=k).astype(float)
    means = np.bincount(codes, weights=z, minlength=k) / counts
    ssb = float((counts * (means - z.mean()) ** 2).sum())
    ssw = float(((z - means[codes]) ** 2).sum())
    df_w = len(z) - k
    f = (ssb / (k - 1)) / (ssw / df_w) if ssw > 0 and df_w > 0 else float("nan")
    return ssb, ssw, f


def _anova_null(res: np.ndarray, codes: np.ndarray, k: int, perms: np.ndarray) -> np.ndarray:
    zp = res[perms]
    onehot = np.eye(k)[codes]
    counts = onehot.sum(axis=0)
    means = (zp @ onehot) / counts
    grand = zp.mean(axis=1, keepdims=True)
    ssb = (counts * (means - grand) ** 2).sum(axis=1)
    ssw = ((zp - grand) ** 2).sum(axis=1) - ssb
    df_w = len(codes) - k
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ssw > 0, (ssb / (k - 1)) / (ssw / df_w), np.inf)


def _centre_distances(
    vectors: np.ndarray,
    positive: np.ndarray,
    codes: np.ndarray,
    k: int,
    centroid: str,
    bias_adjust: bool,
) -> np.ndarray:
    z = _distances_to_centre(vectors, positive, codes, centroid)
    if bias_adjust:
        sizes = np.bincount(codes, minlength=k)
        factor = np.where(sizes > 1, np.sqrt(sizes / np.maximum(sizes - 1, 1)), 1.0)
        z = z * factor[codes]
    return z


def _group_labels(groups: pd.Series | Sequence[object] | np.ndarray, labels: pd.Index) -> pd.Series:
    if isinstance(groups, pd.Series):
        if set(labels).issubset(set(groups.index)):
            values = groups.loc[labels]
        elif len(groups) == len(labels):
            values = pd.Series(groups.to_numpy(), index=labels, name=groups.name)
        else:
            raise DataError("E002", "groups must cover every sample of the distance matrix")
    else:
        arr = np.asarray(groups, dtype=object)
        if arr.ndim != 1 or len(arr) != len(labels):
            raise DataError("E002", f"groups must have one label per sample ({len(labels)})")
        values = pd.Series(arr, index=labels)
    if values.isna().any():
        raise DataError("E002", "groups have missing labels")
    return pd.Series(values.astype(str).to_numpy(), index=labels, name=values.name)


def _dispersion(
    vectors: np.ndarray,
    positive: np.ndarray,
    labels: pd.Index,
    groups: pd.Series,
    term: str,
    codes_blocks: np.ndarray | None,
    n_permutations: int,
    seed: int,
    centroid: str,
    bias_adjust: bool,
    alpha: float,
) -> DispersionResult:
    gcodes, levels = pd.factorize(groups, sort=True)
    k = len(levels)
    n = len(labels)
    if k < 2:
        raise ConfigError("C003", f"the dispersion test of {term!r} needs at least 2 groups")
    if n - k < 1:
        raise DataError("E004", f"too few samples ({n}) for {k} groups")
    z = _centre_distances(vectors, positive, gcodes, k, centroid, bias_adjust)
    sizes = np.bincount(gcodes, minlength=k)
    ssb, ssw, f_obs = _anova(z, gcodes, k)
    scheme = scheme_for(gcodes.astype(float), codes_blocks)
    rng = np.random.default_rng(seed)
    if n_permutations == 0:
        null = np.empty(0)
    elif codes_blocks is None:
        means = np.bincount(gcodes, weights=z, minlength=k) / sizes
        perms = sample_permutations(n, n_permutations, rng, None)
        null = _anova_null(z - means[gcodes], gcodes, k, perms)
    else:
        if scheme == WHOLE_BLOCKS:
            relabels = gcodes[whole_block_indices(codes_blocks, n_permutations, rng)]
        else:
            relabels = gcodes[sample_permutations(n, n_permutations, rng, codes_blocks)]
        chunk = max(1, int(2e6 // (n * max(vectors.shape[1], 1))))
        null = np.concatenate(
            [
                _anova_rows(
                    _batched_distances(
                        vectors, positive, relabels[i : i + chunk], k, centroid, bias_adjust
                    ),
                    relabels[i : i + chunk],
                    k,
                )
                for i in range(0, len(relabels), chunk)
            ]
        )
    p_perm = p_value(f_obs, null)
    p_par = float(stats.f.sf(f_obs, k - 1, n - k)) if np.isfinite(f_obs) else float("nan")
    table = pd.DataFrame(
        [
            {
                "term": term,
                "n_groups": k,
                "df_groups": k - 1,
                "df_residual": n - k,
                "sum_of_squares_groups": ssb,
                "sum_of_squares_residual": ssw,
                "f": f_obs,
                "p_value": p_perm,
                "p_value_parametric": p_par,
                "n_permutations": int(null.size),
                "permutation_scheme": scheme,
                "centroid": centroid,
            }
        ]
    )
    group_table = pd.DataFrame(
        {
            "term": term,
            "group": [str(v) for v in levels],
            "n": sizes,
            "mean_distance_to_centre": np.bincount(gcodes, weights=z, minlength=k) / sizes,
        }
    )
    notices: list[Notice] = []
    if np.isfinite(p_perm) and p_perm < alpha:
        notices.append(
            Notice(
                "W302",
                f"dispersion differs between the groups of {term!r} (p = {p_perm:.3g}); a "
                "PERMANOVA difference may reflect spread and not location",
            )
        )
    return DispersionResult(
        table=table,
        distances=pd.Series(z, index=labels, name="distance_to_centre"),
        group_dispersion=group_table,
        notices=notices,
    )


def _check_options(centroid: str, alpha: float) -> None:
    if centroid not in _CENTROIDS:
        raise ConfigError("C001", f"unknown centroid: {centroid!r}", f"use one of {_CENTROIDS}.")
    if not 0 < alpha < 1:
        raise ConfigError("C001", f"alpha must be in (0, 1): {alpha}")


def dispersion_test(
    dist: pd.DataFrame | np.ndarray,
    groups: pd.Series | Sequence[object] | np.ndarray,
    blocks: BlockLike = None,
    n_permutations: int = 999,
    seed: int = 42,
    centroid: str = "median",
    bias_adjust: bool = False,
    alpha: float = 0.05,
) -> DispersionResult:
    check_permutations(n_permutations)
    _check_options(centroid, alpha)
    d, labels = check_distance(dist)
    grp = _group_labels(groups, labels)
    vectors, positive = _pcoa_vectors(gower_matrix(d))
    term = str(grp.name) if grp.name is not None else "group"
    return _dispersion(
        vectors,
        positive,
        labels,
        grp,
        term,
        block_codes(blocks, labels),
        n_permutations,
        seed,
        centroid,
        bias_adjust,
        alpha,
    )


def _factors(term: str) -> set[str]:
    return {f.strip() for f in term.split(":")}


def _columns(design: Design, terms: Sequence[str]) -> np.ndarray | None:
    idx = [c for t in terms for c in design.term_columns[t]]
    return design.matrix[:, idx] if idx else None


def _term_null(
    g: np.ndarray,
    design: Design,
    reduced: list[str],
    term: str,
    rest: list[str],
    codes: np.ndarray | None,
    n_permutations: int,
    rng: np.random.Generator,
    df: int,
    df_res: int,
    perms: np.ndarray | None,
) -> tuple[np.ndarray, str]:
    n = g.shape[0]
    x_term = _columns(design, [term])
    assert x_term is not None
    scheme = scheme_for(x_term, codes)
    if n_permutations == 0:
        return np.empty(0), scheme
    x_red = _columns(design, reduced)
    x_rest = _columns(design, rest)
    if scheme == WHOLE_BLOCKS and codes is not None:
        total = float(np.trace(g))
        base = fitted_trace(x_red, g)
        idx = whole_block_indices(codes, n_permutations, rng)
        model = fitted_traces(stacked([x_red, x_term[idx]], len(idx)), g)
        full = (
            model
            if x_rest is None
            else fitted_traces(stacked([x_red, x_term[idx], x_rest], len(idx)), g)
        )
        den = total - full
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(den > 0, ((model - base) / df) / (den / df_res), np.inf)
        return out, scheme
    assert perms is not None
    u_red = basis(x_red, n)
    h_red = u_red @ u_red.T
    model_parts = [p for p in (x_red, x_term) if p is not None]
    u_model = basis(np.column_stack(model_parts), n)
    full_parts = [*model_parts, x_rest] if x_rest is not None else model_parts
    u_full = basis(np.column_stack(full_parts), n)
    i_red = np.eye(n) - h_red
    r = i_red @ g @ i_red
    return residual_null(r, u_model @ u_model.T - h_red, u_full @ u_full.T, df, df_res, perms), (
        scheme
    )


def permanova(
    dist: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
    terms: Sequence[str],
    blocks: BlockLike = None,
    n_permutations: int = 999,
    by: str = "terms",
    seed: int = 42,
    dispersion: bool = True,
    centroid: str = "median",
    alpha: float = 0.05,
) -> PermanovaResult:
    check_permutations(n_permutations)
    _check_options(centroid, alpha)
    if by not in ("terms", "margin"):
        raise ConfigError("C001", f"by must be 'terms' or 'margin': {by!r}")
    d, labels = check_distance(dist)
    n = len(labels)
    terms = [terms] if isinstance(terms, str) else list(terms)
    design = design_matrix(metadata, terms, labels)
    codes = block_codes(blocks, labels)
    g = gower_matrix(d)
    total = float(np.trace(g))
    u_full = basis(design.matrix, n)
    df_res = n - u_full.shape[1]
    if df_res < 1:
        raise DataError("E004", f"too few samples ({n}) for {u_full.shape[1] - 1} model columns")
    ss_res = total - projected_trace(u_full, g)
    rng = np.random.default_rng(seed)
    perms = sample_permutations(n, n_permutations, rng, codes) if n_permutations else None
    rows = []
    for j, term in enumerate(terms):
        if by == "terms":
            reduced, rest = terms[:j], terms[j + 1 :]
        else:
            others = [t for t in terms if t != term]
            if any(_factors(term) < _factors(t) for t in others):
                continue
            reduced, rest = others, []
        u_red = basis(_columns(design, reduced), n)
        u_model = basis(_columns(design, [*reduced, term]), n)
        df = u_model.shape[1] - u_red.shape[1]
        ss = projected_trace(u_model, g) - projected_trace(u_red, g)
        if df == 0:
            rows.append([term, 0, 0.0, 0.0, np.nan, np.nan, 0, "aliased"])
            continue
        f_obs = (ss / df) / (ss_res / df_res) if ss_res > 0 else float("inf")
        null, scheme = _term_null(
            g, design, reduced, term, rest, codes, n_permutations, rng, df, df_res, perms
        )
        rows.append([term, df, ss, ss / total, f_obs, p_value(f_obs, null), null.size, scheme])
    none_scheme = FREE if codes is None else WITHIN_BLOCKS
    rows.append(["residual", df_res, ss_res, ss_res / total, np.nan, np.nan, 0, none_scheme])
    rows.append(["total", n - 1, total, 1.0, np.nan, np.nan, 0, none_scheme])
    table = pd.DataFrame(
        rows,
        columns=[
            "term",
            "df",
            "sum_of_squares",
            "r2",
            "pseudo_f",
            "p_value",
            "n_permutations",
            "permutation_scheme",
        ],
    )
    table["by"] = by
    disp_tables, group_tables, notices = [], [], []
    if dispersion and design.groups:
        vectors, positive = _pcoa_vectors(g)
        for term, grp in design.groups.items():
            res = _dispersion(
                vectors,
                positive,
                labels,
                pd.Series(grp, index=labels),
                term,
                codes,
                n_permutations,
                seed,
                centroid,
                False,
                alpha,
            )
            disp_tables.append(res.table)
            group_tables.append(res.group_dispersion)
            notices.extend(res.notices)
    disp = (
        pd.concat(disp_tables, ignore_index=True)
        if disp_tables
        else pd.DataFrame(columns=DISPERSION_COLUMNS)
    )
    grp_df = (
        pd.concat(group_tables, ignore_index=True)
        if group_tables
        else pd.DataFrame(columns=["term", "group", "n", "mean_distance_to_centre"])
    )
    return PermanovaResult(table=table, dispersion=disp, group_dispersion=grp_df, notices=notices)


def _group_design(frame: pd.DataFrame | pd.Series, labels: pd.Index, name: str) -> np.ndarray:
    df = align_frame(frame, labels, f"the {name} table")
    if df.shape[1] == 0:
        raise ConfigError("C001", f"the {name} table has no columns")
    return design_matrix(df, [str(c) for c in df.columns], labels).matrix


def _adj_r2(g: np.ndarray, x: np.ndarray, total: float) -> tuple[float, int]:
    n = g.shape[0]
    u = basis(x, n)
    m = u.shape[1] - 1
    r2 = projected_trace(u, g) / total
    if n - m - 1 <= 0:
        raise DataError("E004", f"too few samples ({n}) for {m} explanatory columns")
    return 1.0 - (1.0 - r2) * (n - 1) / (n - m - 1), m


def variance_partition(
    dist: pd.DataFrame | np.ndarray,
    environment: pd.DataFrame,
    space: pd.DataFrame | None = None,
    time: pd.DataFrame | pd.Series | None = None,
    blocks: BlockLike = None,
    n_permutations: int = 999,
    seed: int = 42,
) -> pd.DataFrame:
    check_permutations(n_permutations)
    d, labels = check_distance(dist)
    groups: dict[str, np.ndarray] = {
        "environment": _group_design(environment, labels, "environment")
    }
    if space is not None:
        groups["space"] = _group_design(space, labels, "space")
    if time is not None:
        groups["time"] = _group_design(time, labels, "time")
    return _partition(d, labels, groups, block_codes(blocks, labels), n_permutations, seed)


def _partition(
    d: np.ndarray,
    labels: pd.Index,
    groups: Mapping[str, np.ndarray],
    codes: np.ndarray | None,
    n_permutations: int,
    seed: int,
) -> pd.DataFrame:
    names = list(groups)
    k = len(names)
    g = gower_matrix(d)
    total = float(np.trace(g))
    if total <= 0:
        raise DataError("E002", "all distances are zero")
    adj: dict[tuple[int, ...], float] = {(): 0.0}
    for size in range(1, k + 1):
        for subset in combinations(range(k), size):
            adj[subset], _ = _adj_r2(g, np.column_stack([groups[names[i]] for i in subset]), total)
    everything = tuple(range(k))

    def unique_of(subset: tuple[int, ...]) -> float:
        rest = tuple(i for i in everything if i not in subset)
        return adj[everything] - adj[rest]

    rows = []
    for subset, label in _FRACTION_LABELS[k].items():
        value = sum(
            (-1) ** (len(subset) - len(s)) * unique_of(s)
            for size in range(1, len(subset) + 1)
            for s in combinations(subset, size)
        )
        if len(subset) == 1:
            fname = f"{names[subset[0]]}_only" if k > 1 else names[subset[0]]
        elif len(subset) == k and k > 2:
            fname = "all_shared"
        else:
            fname = "_and_".join(names[i] for i in subset)
        testable = len(subset) == 1 and k > 1
        rows.append(
            {
                "fraction": fname,
                "label": label,
                "kind": "fraction",
                "components": "+".join(names[i] for i in subset),
                "adj_r2": value,
                "testable": testable,
                "conditioned_on": "+".join(names[i] for i in everything if i not in subset)
                if testable
                else "",
            }
        )
    rows.append(
        {
            "fraction": "residual",
            "label": _RESIDUAL_LABEL[k],
            "kind": "residual",
            "components": "",
            "adj_r2": 1.0 - adj[everything],
            "testable": False,
            "conditioned_on": "",
        }
    )
    for i, name in enumerate(names):
        parts = [lab for sub, lab in _FRACTION_LABELS[k].items() if i in sub]
        rows.append(
            {
                "fraction": f"{name}_total" if k > 1 else name,
                "label": "[" + "+".join(p.strip("[]") for p in parts) + "]",
                "kind": "total",
                "components": name,
                "adj_r2": adj[(i,)],
                "testable": True,
                "conditioned_on": "",
            }
        )
    if k > 1:
        rows.append(
            {
                "fraction": "all",
                "label": "[" + "+".join(p.strip("[]") for p in _FRACTION_LABELS[k].values()) + "]",
                "kind": "total",
                "components": "+".join(names),
                "adj_r2": adj[everything],
                "testable": True,
                "conditioned_on": "",
            }
        )
    table = pd.DataFrame(rows)
    if k == 1:
        table = table[table["kind"] != "fraction"].reset_index(drop=True)
    df_col, f_col, p_col, nperm_col, scheme_col = [], [], [], [], []
    for row in table.itertuples(index=False):
        if not row.testable:
            df_col.append(np.nan)
            f_col.append(np.nan)
            p_col.append(np.nan)
            nperm_col.append(0)
            scheme_col.append("")
            continue
        x = np.column_stack([groups[c] for c in str(row.components).split("+")])
        cond = [c for c in str(row.conditioned_on).split("+") if c]
        z = np.column_stack([groups[c] for c in cond]) if cond else None
        fit = constrained_test(g, x, z, codes, n_permutations, seed)
        df_col.append(fit.df_model)
        f_col.append(fit.pseudo_f)
        p_col.append(fit.p_value)
        nperm_col.append(fit.n_permutations)
        scheme_col.append(fit.permutation_scheme)
    table["df"] = df_col
    table["pseudo_f"] = f_col
    table["p_value"] = p_col
    table["n_permutations"] = nperm_col
    table["permutation_scheme"] = scheme_col
    return table


__all__ = [
    "DispersionResult",
    "PermanovaResult",
    "dispersion_test",
    "permanova",
    "variance_partition",
]
