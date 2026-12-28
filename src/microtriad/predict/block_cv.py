"""Prediction of an environmental variable from the community (CLR) with nested cross-validation
that holds out whole blocks (sites, studies; Roberts et al. 2017, Ecography; nested tuning after
Varma & Simon 2006, BMC Bioinformatics): Elastic Net (Zou & Hastie 2005) and random forest
(Breiman 2001), with every learned step (variance filter, scaling, tuning) refitted inside each
fold. The mandatory comparator uses only the covariates, or the intercept when none is given;
the community adds information only when the lower bound of the block bootstrap interval of the
out-of-fold gain is above zero. The outer cross-validation is repeated over several seeded
assignments of blocks to folds (repeated k-fold; Kuhn & Johnson 2013), so that the estimate and
its interval do not hang on one assignment. Importance is the drop in held-out performance when
one taxon is permuted (Breiman 2001; Fisher, Rudin & Dominici 2019, JMLR)."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, enet_path
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from microtriad.errors import ConfigError, DataError, Notice

COVARIATES_MODEL = "covariates"
ELASTIC_NET = "elastic_net"
RANDOM_FOREST = "random_forest"
MODELS = (ELASTIC_NET, RANDOM_FOREST)
CONTINUOUS_METRICS = ("r2", "rmse")
CATEGORICAL_METRICS = ("balanced_accuracy", "auc")
LOWER_IS_BETTER = {"rmse"}
MIN_BLOCKS = 5
MIN_GROUPS = 3
MAX_CLASSES_AUTO = 10
SUMMARY_COLUMNS = [
    "target",
    "model",
    "metric",
    "mean",
    "sd",
    "pooled",
    "pooled_sd",
    "gain",
    "gain_low",
    "gain_high",
    "gain_min",
    "gain_max",
    "community_adds_information",
]
FOLD_COLUMNS = ["target", "model", "metric", "repeat", "fold", "value", "n_test", "blocks_test"]
PREDICTION_COLUMNS = ["sample_id", "target", "model", "repeat", "fold", "observed", "predicted"]
IMPORTANCE_COLUMNS = ["target", "model", "taxon", "importance_mean", "importance_sd", "rank"]
NEW_LOGISTIC = "alpha" in inspect.signature(LogisticRegression).parameters
EN_ALPHAS = np.geomspace(1e-3, 10.0, 15)
LOGISTIC_ALPHAS = np.geomspace(1e-2, 1e3, 11)
L1_RATIOS = [0.1, 0.5, 0.9]
IMPORTANCE_CHUNK = 200_000
REPEAT_SEED_STEP = 1009

Kind = Literal["auto", "continuous", "categorical"]


@dataclass
class PredictionResult:
    summary: pd.DataFrame
    folds: pd.DataFrame
    predictions: pd.DataFrame
    importance: pd.DataFrame
    notices: list[Notice] = field(default_factory=list)
    params: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class _Data:
    community: np.ndarray
    covariates: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    samples: list[str]
    taxa: list[str]
    classes: list[Any]
    categorical: bool


@dataclass
class _Run:
    fold_of: np.ndarray
    oof: dict[str, np.ndarray] = field(default_factory=dict)
    probas: dict[str, np.ndarray | None] = field(default_factory=dict)
    pooled: dict[str, dict[str, float]] = field(default_factory=dict)


def _logistic(seed: int) -> tuple[LogisticRegression, dict[str, list[float]]]:
    if NEW_LOGISTIC:
        model = LogisticRegression(l1_ratio=0.5, max_iter=5000, random_state=seed)
        return model, {"model__alpha": list(LOGISTIC_ALPHAS), "model__l1_ratio": L1_RATIOS}
    model = LogisticRegression(
        penalty="elasticnet", solver="saga", l1_ratio=0.5, max_iter=5000, random_state=seed
    )
    return model, {"model__C": list(1.0 / LOGISTIC_ALPHAS), "model__l1_ratio": L1_RATIOS}


def _strength(alpha: float) -> dict[str, float]:
    return {"alpha": alpha} if NEW_LOGISTIC else {"C": 1.0 / alpha}


def _tune_logistic(
    x: np.ndarray, y: np.ndarray, inner: list[tuple[np.ndarray, np.ndarray]], seed: int
) -> tuple[float, float]:
    alphas = np.sort(LOGISTIC_ALPHAS)[::-1]
    score = np.zeros((len(L1_RATIOS), alphas.size))
    for train, valid in inner:
        if np.unique(y[train]).size < 2:
            continue
        prep = Pipeline([("filter", VarianceThreshold()), ("scale", StandardScaler())])
        xt = prep.fit_transform(x[train])
        xv = prep.transform(x[valid])
        for r, ratio in enumerate(L1_RATIOS):
            model, _ = _logistic(seed)
            model.set_params(l1_ratio=ratio, warm_start=True)
            for a, alpha in enumerate(alphas):
                model.set_params(**_strength(float(alpha))).fit(xt, y[train])
                score[r, a] += _balanced_accuracy(y[valid], model.predict(xv))
    best = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(alphas[int(best[1])]), float(L1_RATIOS[int(best[0])])


def _estimator(
    name: str, categorical: bool, has_covariates: bool, n_trees: int, seed: int
) -> tuple[BaseEstimator, dict[str, list[Any]]]:
    if name == COVARIATES_MODEL:
        if not has_covariates:
            dummy = DummyClassifier(strategy="prior") if categorical else DummyRegressor()
            return dummy, {}
        simple = LogisticRegression(max_iter=5000) if categorical else LinearRegression()
        return Pipeline([("scale", StandardScaler()), ("model", simple)]), {}
    steps: list[tuple[str, Any]] = [("filter", VarianceThreshold())]
    if name == ELASTIC_NET:
        if categorical:
            model, grid = _logistic(seed)
            return Pipeline([*steps, ("scale", StandardScaler()), ("model", model)]), grid
        net = TransformedTargetRegressor(
            regressor=ElasticNet(max_iter=20000), transformer=StandardScaler()
        )
        grid = {"model__regressor__alpha": list(EN_ALPHAS), "model__regressor__l1_ratio": L1_RATIOS}
        return Pipeline([*steps, ("scale", StandardScaler()), ("model", net)]), grid
    forest_class = RandomForestClassifier if categorical else RandomForestRegressor
    forest = forest_class(
        n_estimators=n_trees, max_features="sqrt" if categorical else 0.33, random_state=seed
    )
    forest_grid: dict[str, list[Any]] = {"model__min_samples_leaf": [1, 5]}
    return Pipeline([*steps, ("model", forest)]), forest_grid


def _splits(
    groups: np.ndarray, y: np.ndarray, categorical: bool, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    codes = pd.factorize(pd.Series(groups))[0]
    n_groups = int(codes.max()) + 1
    k = min(n_splits, n_groups)
    order = rng.permutation(n_groups)
    labels = y.astype(int) if categorical else np.zeros(len(y), dtype=int)
    classes = np.unique(labels)
    stratify = categorical and min(np.bincount(labels)[classes]) >= 2
    per_group = np.zeros((n_groups, classes.size))
    np.add.at(per_group, (codes, np.searchsorted(classes, labels)), 1)
    if stratify:
        order = order[np.argsort(-per_group[order].std(axis=1), kind="stable")]
    else:
        order = order[np.argsort(-per_group[order].sum(axis=1), kind="stable")]
    totals = per_group.sum(axis=0)
    per_fold = np.zeros((k, classes.size))
    fold_of = np.empty(n_groups, dtype=int)
    for g in order:
        if stratify:
            trial = per_fold[None, :, :] + np.eye(k)[:, :, None] * per_group[g][None, None, :]
            spread = (trial / totals).std(axis=1).mean(axis=1)
            cost = np.lexsort((np.arange(k), per_fold.sum(axis=1), spread))
            best = int(cost[0])
        else:
            best = int(np.argmin(per_fold.sum(axis=1)))
        per_fold[best] += per_group[g]
        fold_of[g] = best
    assigned = fold_of[codes]
    idx = np.arange(len(y))
    return [(idx[assigned != f], idx[assigned == f]) for f in range(k) if (assigned == f).any()]


Split = list[tuple[np.ndarray, np.ndarray]]


def _assignments(
    groups: np.ndarray, y: np.ndarray, categorical: bool, n_splits: int, seed: int, repeats: int
) -> list[Split]:
    found: list[Split] = []
    seen: set[frozenset[frozenset[str]]] = set()
    for attempt in range(10 * repeats):
        if len(found) == repeats:
            break
        split = _splits(groups, y, categorical, n_splits, seed + REPEAT_SEED_STEP * attempt)
        key = frozenset(frozenset(groups[test].astype(str).tolist()) for _, test in split)
        if key not in seen:
            seen.add(key)
            found.append(split)
    return found


def _scorer(categorical: bool) -> str:
    return "balanced_accuracy" if categorical else "neg_mean_squared_error"


def _proba(model: Any, x: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((x.shape[0], n_classes))
    out[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(x)
    return out


def _binary_auc(positive: np.ndarray, score: np.ndarray) -> float:
    n1 = int(positive.sum())
    n0 = positive.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _auc(y: np.ndarray, proba: np.ndarray) -> float:
    present = np.unique(y)
    if present.size < 2:
        return float("nan")
    if present.size == 2:
        return _binary_auc(y == present[1], proba[:, present[1]] - proba[:, present[0]])
    return float(np.mean([_binary_auc(y == c, proba[:, c]) for c in present]))


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    total = float(((y - y.mean()) ** 2).sum())
    if len(y) < 2 or total <= 0:
        return float("nan")
    return 1.0 - float(((y - pred) ** 2).sum()) / total


def _metrics(
    categorical: bool, y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None
) -> dict[str, float]:
    if categorical:
        assert proba is not None
        return {"balanced_accuracy": _balanced_accuracy(y, pred), "auc": _auc(y, proba)}
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return {"r2": _r2(y, pred), "rmse": rmse}


def _pooled(
    categorical: bool,
    y: np.ndarray,
    pred: np.ndarray,
    proba: np.ndarray | None,
    fold_of: np.ndarray,
) -> dict[str, float]:
    out = _metrics(categorical, y, pred, proba)
    if categorical and proba is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["auc"] = float(
                np.nanmean([_auc(y[fold_of == f], proba[fold_of == f]) for f in np.unique(fold_of)])
            )
    return out


def _primary(categorical: bool) -> str:
    return "balanced_accuracy" if categorical else "r2"


def _score_function(categorical: bool) -> Callable[[np.ndarray, np.ndarray], float]:
    return _balanced_accuracy if categorical else _r2


def _tune_elastic_net(
    x: np.ndarray, y: np.ndarray, inner: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[float, float]:
    alphas = np.sort(EN_ALPHAS)[::-1]
    loss = np.zeros((len(L1_RATIOS), alphas.size))
    for train, valid in inner:
        prep = Pipeline([("filter", VarianceThreshold()), ("scale", StandardScaler())])
        xt = prep.fit_transform(x[train])
        xv = prep.transform(x[valid])
        mean, sd = y[train].mean(), y[train].std()
        sd = sd if sd > 0 else 1.0
        yt = (y[train] - mean) / sd
        for r, ratio in enumerate(L1_RATIOS):
            _, coefs, _ = enet_path(xt, yt, l1_ratio=ratio, alphas=alphas, max_iter=20000)
            pred = mean + sd * (xv @ coefs)
            loss[r] += ((pred - y[valid][:, None]) ** 2).sum(axis=0)
    best = np.unravel_index(int(np.argmin(loss)), loss.shape)
    r, a = int(best[0]), int(best[1])
    return float(alphas[a]), float(L1_RATIOS[r])


def _taxon_importance(
    model: Any,
    x: np.ndarray,
    y: np.ndarray,
    taxa_columns: int,
    categorical: bool,
    repeats: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    score = _score_function(categorical)
    base = score(y, model.predict(x))
    n = x.shape[0]
    drops = np.zeros(taxa_columns)
    per_chunk = max(1, IMPORTANCE_CHUNK // max(n * x.shape[1], 1))
    jobs = [(j, r) for j in range(taxa_columns) for r in range(repeats)]
    orders = [rng.permutation(n) for _ in jobs]
    for start in range(0, len(jobs), per_chunk):
        batch = jobs[start : start + per_chunk]
        stacked = np.tile(x, (len(batch), 1))
        for b, (j, _) in enumerate(batch):
            stacked[b * n : (b + 1) * n, j] = x[orders[start + b], j]
        pred = model.predict(stacked)
        for b, (j, _) in enumerate(batch):
            drops[j] += base - score(y, pred[b * n : (b + 1) * n])
    return drops / repeats


def _fit_fold(
    name: str,
    data: _Data,
    train: np.ndarray,
    test: np.ndarray,
    n_inner: int,
    n_trees: int,
    importance_repeats: int,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    has_cov = data.covariates.shape[1] > 0
    if name == COVARIATES_MODEL:
        x = data.covariates if has_cov else np.zeros((len(data.y), 1))
    else:
        x = np.hstack([data.community, data.covariates])
    estimator, grid = _estimator(name, data.categorical, has_cov, n_trees, seed)
    model: Any
    y_train = data.y[train]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        inner = _splits(data.groups[train], y_train, data.categorical, n_inner, seed + 1)
        if name == ELASTIC_NET and not data.categorical and len(inner) >= 2:
            alpha, ratio = _tune_elastic_net(x[train], y_train, inner)
            model = clone(estimator).set_params(
                model__regressor__alpha=alpha, model__regressor__l1_ratio=ratio
            )
            model.fit(x[train], y_train)
        elif name == ELASTIC_NET and len(inner) >= 2:
            alpha, ratio = _tune_logistic(x[train], y_train, inner, seed)
            params = {f"model__{k}": v for k, v in _strength(alpha).items()}
            model = clone(estimator).set_params(model__l1_ratio=ratio, **params)
            model.fit(x[train], y_train)
        elif grid and len(inner) >= 2:
            search = GridSearchCV(
                estimator, grid, scoring=_scorer(data.categorical), cv=inner, n_jobs=n_jobs
            )
            model = search.fit(x[train], y_train).best_estimator_
        else:
            model = clone(estimator).fit(x[train], y_train)
        pred = model.predict(x[test])
        proba = _proba(model, x[test], len(data.classes)) if data.categorical else None
        importance = None
        if name != COVARIATES_MODEL and importance_repeats > 0 and len(test) >= 2:
            importance = _taxon_importance(
                model,
                x[test],
                data.y[test],
                data.community.shape[1],
                data.categorical,
                importance_repeats,
                seed + 2,
            )
    return pred, proba, importance


def _bootstrap_gain(
    data: _Data,
    runs: Sequence[_Run],
    model: str,
    n_bootstrap: int,
    ci: float,
    seed: int,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    codes = pd.factorize(pd.Series(data.groups))[0]
    members = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    names = CATEGORICAL_METRICS if data.categorical else CONTINUOUS_METRICS
    diffs: dict[str, list[float]] = {m: [] for m in names}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_bootstrap):
            chosen = rng.integers(0, len(members), size=len(members))
            idx = np.concatenate([members[c] for c in chosen])
            y = data.y[idx]
            per_run: dict[str, list[float]] = {m: [] for m in names}
            for run in runs:
                pc, pm = run.probas[COVARIATES_MODEL], run.probas[model]
                folds = run.fold_of[idx]
                cov = _pooled(
                    data.categorical,
                    y,
                    run.oof[COVARIATES_MODEL][idx],
                    pc[idx] if pc is not None else None,
                    folds,
                )
                com = _pooled(
                    data.categorical,
                    y,
                    run.oof[model][idx],
                    pm[idx] if pm is not None else None,
                    folds,
                )
                for m in names:
                    per_run[m].append(_signed_gain(m, com[m], cov[m]))
            for m in names:
                diffs[m].append(float(np.nanmean(per_run[m])))
    half = 50 * (1 - ci)
    out = {}
    for m in names:
        values = np.asarray(diffs[m], dtype=float)
        values = values[np.isfinite(values)]
        out[m] = (
            (float(np.percentile(values, half)), float(np.percentile(values, 100 - half)))
            if values.size
            else (float("nan"), float("nan"))
        )
    return out


def _signed_gain(metric: str, community: float, covariates: float) -> float:
    return covariates - community if metric in LOWER_IS_BETTER else community - covariates


def _prepare(
    z: pd.DataFrame,
    metadata: pd.DataFrame,
    target: str,
    covariates: Sequence[str],
    blocks: pd.Series | Sequence[object] | np.ndarray | None,
    kind: Kind,
) -> _Data:
    missing = [v for v in [target, *covariates] if v not in metadata.columns]
    if missing:
        raise ConfigError(
            "C002",
            f"variable(s) missing from the metadata: {', '.join(missing)}",
            "check the column names in the metadata file.",
        )
    if target in covariates:
        raise ConfigError("C001", f"'{target}' cannot be both the target and a covariate")
    if not np.isfinite(z.to_numpy(dtype=float)).all():
        raise DataError("E002", "the CLR table has missing or infinite values")
    common = z.index.intersection(metadata.index)
    frame = metadata.loc[common, [target, *covariates]].copy()
    if blocks is not None:
        if isinstance(blocks, pd.Series) and blocks.index.isin(z.index).any():
            frame["__block__"] = blocks.reindex(common)
        else:
            values = np.asarray(blocks, dtype=object)
            if values.shape[0] != len(z.index):
                raise DataError(
                    "E002",
                    f"blocks has {values.shape[0]} labels for {len(z.index)} samples",
                    "give one block label per sample, in the order of the CLR table.",
                )
            frame["__block__"] = pd.Series(values, index=z.index).reindex(common)
    frame = frame.dropna()
    raw = frame[target]
    numeric = pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw)
    categorical = kind == "categorical" or (
        kind == "auto" and (not numeric or raw.nunique() <= MAX_CLASSES_AUTO)
    )
    if kind == "continuous" and not numeric:
        raise ConfigError(
            "C003", f"'{target}' is not numeric and cannot be predicted as continuous"
        )
    if categorical:
        codes, uniques = pd.factorize(raw, sort=True)
        if len(uniques) < 2:
            raise ConfigError("C003", f"'{target}' has fewer than two classes")
        y = codes.astype(int)
        classes = list(uniques)
    else:
        y = raw.to_numpy(dtype=float)
        classes = []
    cov = (
        pd.get_dummies(frame[list(covariates)], drop_first=True, dtype=float)
        if covariates
        else pd.DataFrame(index=frame.index)
    )
    groups = (
        frame["__block__"].astype(str).to_numpy()
        if blocks is not None
        else np.asarray(frame.index.astype(str))
    )
    if np.unique(groups).size < MIN_GROUPS:
        raise DataError(
            "E004",
            f"block validation of '{target}' needs at least {MIN_GROUPS} blocks with complete "
            f"data, got {np.unique(groups).size}",
            "add samples from more sites or studies.",
        )
    return _Data(
        z.loc[frame.index].to_numpy(dtype=float),
        cov.to_numpy(dtype=float).reshape(len(frame), -1),
        y,
        groups,
        [str(s) for s in frame.index],
        [str(t) for t in z.columns],
        classes,
        categorical,
    )


def _validate(
    models: Sequence[str],
    kind: str,
    n_outer: int,
    n_inner: int,
    n_trees: int,
    n_bootstrap: int,
    ci: float,
    importance_repeats: int,
    top_taxa: int,
    n_repeats: int = 1,
) -> None:
    checks = [
        (n_repeats >= 1, f"n_repeats must be >= 1: {n_repeats}"),
        (len(models) > 0, "give at least one community model"),
        (
            all(m in MODELS for m in models),
            f"unknown model(s): {[m for m in models if m not in MODELS]}; use {list(MODELS)}",
        ),
        (
            kind in ("auto", "continuous", "categorical"),
            "kind must be auto/continuous/categorical",
        ),
        (n_outer >= 2, f"n_outer must be >= 2: {n_outer}"),
        (n_inner >= 2, f"n_inner must be >= 2: {n_inner}"),
        (n_trees >= 10, f"n_trees must be >= 10: {n_trees}"),
        (n_bootstrap >= 0, f"n_bootstrap cannot be negative: {n_bootstrap}"),
        (0 < ci < 1, f"ci must be between 0 and 1: {ci}"),
        (importance_repeats >= 0, f"importance_repeats cannot be negative: {importance_repeats}"),
        (top_taxa >= 1, f"top_taxa must be >= 1: {top_taxa}"),
    ]
    for ok, message in checks:
        if not ok:
            raise ConfigError("C001", message)


def predict_environment(
    z: pd.DataFrame,
    metadata: pd.DataFrame,
    target: str,
    *,
    covariates: Sequence[str] = (),
    blocks: pd.Series | Sequence[object] | np.ndarray | None = None,
    models: Sequence[str] = MODELS,
    kind: Kind = "auto",
    n_outer: int = 5,
    n_inner: int = 3,
    n_repeats: int = 5,
    n_trees: int = 300,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    importance_repeats: int = 5,
    top_taxa: int = 20,
    seed: int = 42,
    n_jobs: int = 1,
) -> PredictionResult:
    _validate(
        models,
        kind,
        n_outer,
        n_inner,
        n_trees,
        n_bootstrap,
        ci,
        importance_repeats,
        top_taxa,
        n_repeats,
    )
    data = _prepare(z, metadata, target, covariates, blocks, kind)
    notices: list[Notice] = []
    n_groups = int(np.unique(data.groups).size)
    if blocks is not None and n_groups < MIN_BLOCKS:
        notices.append(
            Notice(
                "W305",
                f"'{target}': only {n_groups} blocks for block validation (at least {MIN_BLOCKS} "
                "are advised); performance estimates are unstable",
            )
        )
    splits = _assignments(data.groups, data.y, data.categorical, n_outer, seed, n_repeats)
    names = [COVARIATES_MODEL, *models]
    metric_names = CATEGORICAL_METRICS if data.categorical else CONTINUOUS_METRICS
    fold_rows: list[dict[str, object]] = []
    pred_rows: list[pd.DataFrame] = []
    importance_rows: list[dict[str, object]] = []
    imps: dict[str, list[np.ndarray]] = {name: [] for name in names}
    runs: list[_Run] = []
    for r, outer in enumerate(splits):
        fold_of = np.empty(len(data.y), dtype=int)
        for f, (_, test) in enumerate(outer):
            fold_of[test] = f
        run = _Run(fold_of)
        for name in names:
            pred_all = np.empty(len(data.y), dtype=float)
            proba_all = np.zeros((len(data.y), len(data.classes))) if data.categorical else None
            for f, (train, test) in enumerate(outer):
                pred, proba, imp = _fit_fold(
                    name,
                    data,
                    train,
                    test,
                    n_inner,
                    n_trees,
                    importance_repeats,
                    seed + 7 * f + REPEAT_SEED_STEP * r,
                    n_jobs,
                )
                pred_all[test] = pred
                if proba_all is not None and proba is not None:
                    proba_all[test] = proba
                if imp is not None:
                    imps[name].append(imp)
                values = _metrics(data.categorical, data.y[test], pred, proba)
                for m in metric_names:
                    fold_rows.append(
                        {
                            "target": target,
                            "model": name,
                            "metric": m,
                            "repeat": r,
                            "fold": f,
                            "value": values[m],
                            "n_test": len(test),
                            "blocks_test": int(np.unique(data.groups[test]).size),
                        }
                    )
            run.oof[name], run.probas[name] = pred_all, proba_all
            run.pooled[name] = _pooled(data.categorical, data.y, pred_all, proba_all, fold_of)
            observed: Any = data.y
            predicted: Any = pred_all
            if data.categorical:
                observed = [data.classes[i] for i in data.y]
                predicted = [data.classes[int(i)] for i in pred_all]
            pred_rows.append(
                pd.DataFrame(
                    {
                        "sample_id": data.samples,
                        "target": target,
                        "model": name,
                        "repeat": r,
                        "fold": fold_of,
                        "observed": observed,
                        "predicted": predicted,
                    },
                    columns=PREDICTION_COLUMNS,
                )
            )
        runs.append(run)
    for name in names:
        if not imps[name]:
            continue
        stack = np.vstack(imps[name])
        mean = stack.mean(axis=0)
        sd = stack.std(axis=0, ddof=1) if len(stack) > 1 else np.full(mean.size, np.nan)
        order = np.argsort(-mean, kind="mergesort")[:top_taxa]
        for rank, j in enumerate(order, start=1):
            importance_rows.append(
                {
                    "target": target,
                    "model": name,
                    "taxon": data.taxa[j],
                    "importance_mean": float(mean[j]),
                    "importance_sd": float(sd[j]),
                    "rank": rank,
                }
            )
    folds = pd.DataFrame(fold_rows, columns=FOLD_COLUMNS)
    primary = _primary(data.categorical)
    summary_rows: list[dict[str, object]] = []
    adds_any = False
    for i, name in enumerate(names):
        gains = (
            _bootstrap_gain(data, runs, name, n_bootstrap, ci, seed + 1000 + i)
            if name != COVARIATES_MODEL and n_bootstrap > 0
            else {}
        )
        verdict = "reference"
        if name != COVARIATES_MODEL:
            low = gains.get(primary, (np.nan, np.nan))[0]
            verdict = "yes" if np.isfinite(low) and low > 0 else "no"
            adds_any = adds_any or verdict == "yes"
        for m in metric_names:
            values = folds.loc[(folds["model"] == name) & (folds["metric"] == m), "value"]
            pooled = np.array([run.pooled[name][m] for run in runs], dtype=float)
            per_run = (
                np.array(
                    [
                        _signed_gain(m, run.pooled[name][m], run.pooled[COVARIATES_MODEL][m])
                        for run in runs
                    ],
                    dtype=float,
                )
                if name != COVARIATES_MODEL
                else np.full(len(runs), np.nan)
            )
            low, high = gains.get(m, (np.nan, np.nan))
            summary_rows.append(
                {
                    "target": target,
                    "model": name,
                    "metric": m,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "pooled": float(np.nanmean(pooled)),
                    "pooled_sd": float(np.nanstd(pooled, ddof=1)) if len(runs) > 1 else np.nan,
                    "gain": _nan_stat(np.nanmean, per_run),
                    "gain_low": low,
                    "gain_high": high,
                    "gain_min": _nan_stat(np.nanmin, per_run),
                    "gain_max": _nan_stat(np.nanmax, per_run),
                    "community_adds_information": verdict,
                }
            )
    if not adds_any:
        notices.append(
            Notice(
                "W305",
                f"'{target}': no community model beats the covariate-only model; the community "
                "adds no detectable information",
            )
        )
    importance = pd.DataFrame(importance_rows, columns=IMPORTANCE_COLUMNS)
    params: dict[str, object] = {
        "kind": "categorical" if data.categorical else "continuous",
        "primary_metric": primary,
        "n_outer": len(splits[0]),
        "n_inner": n_inner,
        "n_repeats": len(splits),
        "n_repeats_requested": n_repeats,
        "n_blocks": n_groups,
        "validation_unit": "block" if blocks is not None else "sample",
        "covariates": list(covariates),
        "classes": [str(c) for c in data.classes],
        "n_bootstrap": n_bootstrap,
    }
    return PredictionResult(
        pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS),
        folds,
        pd.concat(pred_rows, ignore_index=True),
        importance,
        notices,
        params,
    )


def _nan_stat(fn: Callable[[np.ndarray], Any], values: np.ndarray) -> float:
    return float(fn(values)) if np.isfinite(values).any() else float("nan")
