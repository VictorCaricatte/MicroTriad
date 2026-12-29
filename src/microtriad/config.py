from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from microtriad.errors import ConfigError

Role = Literal["environment", "group", "block", "technical", "time"]
VarType = Literal["continuous", "categorical", "date"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VariableSpec(_Strict):
    role: Role
    type: VarType
    unit: str | None = None
    min: float | None = None
    max: float | None = None
    reference: str | None = None
    error_sd: float | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _check(self) -> VariableSpec:
        if (self.min is not None or self.max is not None) and self.type != "continuous":
            raise ValueError("min/max only apply to continuous variables")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min}) is greater than max ({self.max})")
        if self.reference is not None and self.type != "categorical":
            raise ValueError("reference only applies to categorical variables")
        if self.error_sd is not None and self.type != "continuous":
            raise ValueError("error_sd only applies to continuous variables")
        return self


class Dictionary(_Strict):
    variables: dict[str, VariableSpec]

    def by_role(self, role: Role) -> list[str]:
        return [name for name, spec in self.variables.items() if spec.role == role]


class Inputs(_Strict):
    abundance: Path | dict[str, Path]

    @model_validator(mode="after")
    def _domains(self) -> Inputs:
        if isinstance(self.abundance, dict):
            if len(self.abundance) < 2:
                raise ValueError("abundance per domain needs at least two tables")
            bad = [k for k in self.abundance if not k or ":" in k]
            if bad:
                raise ValueError(f"domain names cannot be empty or contain ':': {bad}")
        return self

    metadata: Path
    dictionary: Path
    taxonomy: Path | None = None
    functions: Path | None = None
    tree: Path | None = None
    function_source: Literal["measured", "predicted"] = "measured"
    value_type: Literal["counts", "proportions"] = "counts"


class Preprocessing(_Strict):
    min_prevalence: float = Field(0.2, ge=0, le=1)
    min_depth: int = Field(0, ge=0)
    transform: Literal["clr", "pln"] = "clr"
    pseudocount: float = Field(0.5, gt=0)
    nested_lineages: Literal["keep", "drop_ancestors"] = "keep"


class Diversity(_Strict):
    hill_q: list[float] = Field(default_factory=lambda: [0.0, 1.0, 2.0])
    coverage: Literal["auto"] | float | None = "auto"
    n_bootstrap: int = Field(50, ge=0)
    conf: float = Field(0.95, gt=0, lt=1)

    @model_validator(mode="after")
    def _check(self) -> Diversity:
        if isinstance(self.coverage, float) and not 0 < self.coverage < 1:
            raise ValueError("diversity.coverage must be 'auto', null or a value in (0, 1)")
        if any(q < 0 for q in self.hill_q):
            raise ValueError("diversity.hill_q must be >= 0")
        return self


class Network(_Strict):
    condition_on: list[str] = Field(min_length=1)
    response: Literal["linear", "spline"] = "linear"
    spline_df: int = Field(4, ge=3, le=10)
    latent_factors: int | Literal["auto"] = "auto"
    latent_method: Literal["pca", "joint"] = "pca"
    subsample_by: str | None = None
    n_subsamples: int = Field(100, ge=10)
    subsampling: Literal["stars", "complementary"] = "stars"
    fdr_null_sets: int = Field(5, ge=0, le=100)
    attribution: bool = True
    sensitivity: bool = False
    gradient: str | None = None
    gradient_points: int = Field(3, ge=2, le=9)
    time: str | None = None
    subject: str | None = None
    target_fdr: float | None = Field(None, gt=0, lt=1)
    stars_beta: float = Field(0.05, gt=0, lt=0.5)
    high_threshold: float = Field(0.8, gt=0, le=1)
    low_threshold: float = Field(0.3, ge=0, lt=1)

    @model_validator(mode="after")
    def _check(self) -> Network:
        if self.low_threshold >= self.high_threshold:
            raise ValueError("low_threshold must be smaller than high_threshold")
        if isinstance(self.latent_factors, int) and self.latent_factors < 0:
            raise ValueError("latent_factors must be 'auto' or a number ≥ 0")
        if self.subject is not None and self.time is None:
            raise ValueError("subject needs time (conditioning on the past)")
        if self.target_fdr is not None and self.fdr_null_sets == 0:
            raise ValueError(
                "target_fdr needs fdr_null_sets > 0 (the q-values come from them); the quick "
                "profile sets it to 0: set network.fdr_null_sets (e.g. 5) or use the standard "
                "profile"
            )
        return self


class Contaminants(_Strict):
    enabled: bool = False
    control_column: str | None = None
    concentration_column: str | None = None
    batch_column: str | None = None
    method: Literal["auto", "frequency", "prevalence", "combined", "minimum", "either", "both"] = (
        "auto"
    )
    threshold: float = Field(0.1, gt=0, lt=1)
    batch_combine: Literal["minimum", "product", "fisher"] = "minimum"
    action: Literal["flag", "remove"] = "flag"

    @model_validator(mode="after")
    def _check(self) -> Contaminants:
        if self.enabled and not (self.control_column or self.concentration_column):
            raise ValueError("contaminants need control_column, concentration_column or both")
        return self


class Modules(_Strict):
    enabled: bool = True
    edge_set: Literal["conditional", "non_mediated", "all"] = "non_mediated"
    weight: Literal["frequency", "partial_correlation", "none"] = "frequency"
    n_partitions: int = Field(50, ge=5)
    n_random: int = Field(100, ge=10)
    resolution: float = Field(1.0, gt=0)
    consensus_threshold: float = Field(0.5, gt=0, lt=1)
    fragility: bool = True
    fragility_repeats: int = Field(100, ge=1)
    diversity_link: bool = True


BetaMetric = Literal[
    "aitchison", "bray_curtis", "jaccard", "unweighted_unifrac", "weighted_unifrac"
]
DifferentialMethod = Literal["linda", "ancombc", "aldex2"]


def _beta_metrics() -> list[BetaMetric]:
    return ["aitchison", "bray_curtis"]


def _differential_methods() -> list[DifferentialMethod]:
    return ["linda", "ancombc", "aldex2"]


class Beta(_Strict):
    enabled: bool = True
    metrics: list[BetaMetric] = Field(default_factory=_beta_metrics, min_length=1)
    terms: list[str] = Field(default_factory=list)
    permutations: int = Field(999, ge=99)
    by: Literal["terms", "margin"] = "terms"
    space: list[str] = Field(default_factory=list)
    time: str | None = None
    pcoa_correction: Literal["none", "lingoes", "cailliez"] = "none"


PredictionModel = Literal["elastic_net", "random_forest"]


def _prediction_models() -> list[PredictionModel]:
    return ["elastic_net", "random_forest"]


class Knockoff(_Strict):
    enabled: bool = False
    target_fdr: float = Field(0.1, gt=0, lt=1)
    rule: Literal["AND", "OR"] = "AND"
    offset: float = Field(0.01, gt=0, le=1)
    draws: int = Field(1, ge=1)


class DifferentialNetwork(_Strict):
    group: str | None = None
    levels: list[str] = Field(default_factory=list)
    n_subsamples: int = Field(50, ge=10)
    n_permutations: int = Field(100, ge=20)
    target_fdr: float = Field(0.1, gt=0, lt=1)
    fdr_method: Literal["pooled", "bh"] = "pooled"

    @model_validator(mode="after")
    def _check(self) -> DifferentialNetwork:
        if self.levels and len(self.levels) != 2:
            raise ValueError("differential_network.levels needs exactly two levels")
        return self

    @property
    def enabled(self) -> bool:
        return self.group is not None


class Niche(_Strict):
    enabled: bool = True
    variables: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
    smoothing: Literal["reml", "gcv"] = "reml"
    test: Literal["auto", "f", "permutation"] = "auto"
    n_permutations: int = Field(499, ge=99)
    n_bootstrap: int = Field(200, ge=0)
    alpha: float = Field(0.05, gt=0, lt=1)
    reference: Literal["mode", "clr"] = "mode"


class Prediction(_Strict):
    targets: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
    models: list[PredictionModel] = Field(default_factory=_prediction_models, min_length=1)
    n_outer: int = Field(5, ge=3)
    n_inner: int = Field(3, ge=2)
    n_repeats: int = Field(5, ge=1)
    n_trees: int = Field(300, ge=50)
    n_bootstrap: int = Field(1000, ge=100)

    @property
    def enabled(self) -> bool:
        return bool(self.targets)


class Differential(_Strict):
    group: str | None = None
    reference: str | None = None
    continuous: list[str] = Field(default_factory=list)
    adjust: list[str] = Field(default_factory=list)
    methods: list[DifferentialMethod] = Field(default_factory=_differential_methods, min_length=1)
    r_methods: list[Literal["ancombc2", "maaslin3", "linda_r"]] = Field(default_factory=list)
    alpha: float = Field(0.05, gt=0, lt=1)
    min_agree: int = Field(2, ge=1)
    mc_samples: int = Field(128, ge=16)

    @property
    def enabled(self) -> bool:
        return self.group is not None or bool(self.continuous)


class Function(_Strict):
    taxon_map: Literal["none", "species", "genus"] = "none"
    min_prevalence: float = Field(0.2, ge=0, le=1)
    carrier_min_share: float = Field(0.01, gt=0, lt=1)
    carrier_min_fraction: float = Field(0.1, gt=0, le=1)
    alpha: float = Field(0.05, gt=0, lt=1)
    max_unclassified: float = Field(0.3, gt=0, le=1)
    test: Literal["auto", "t", "permutation"] = "auto"
    n_permutations: int = Field(999, ge=99)


class Checks(_Strict):
    min_samples: int = Field(20, ge=3)
    max_missing_fraction: float = Field(0.2, ge=0, le=1)
    max_env_correlation: float = Field(0.8, gt=0, le=1)
    depth_ratio_warning: float = Field(10.0, gt=1)


class Resources(_Strict):
    n_jobs: int = 1

    @model_validator(mode="after")
    def _check(self) -> Resources:
        if self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError("n_jobs must be -1 (every core) or a positive number")
        return self


class Report(_Strict):
    figure_formats: list[Literal["svg", "png"]] = Field(["svg", "png"], min_length=1)
    png_dpi: int = Field(200, ge=72, le=600)


PROFILES: dict[str, dict[str, dict[str, object]]] = {
    "quick": {
        "network": {
            "n_subsamples": 30,
            "fdr_null_sets": 0,
            "attribution": False,
            "sensitivity": False,
        },
        "modules": {"n_partitions": 10, "n_random": 20, "fragility_repeats": 20},
        "diversity": {"n_bootstrap": 0},
        "beta": {"permutations": 199},
        "niche": {"n_permutations": 199, "n_bootstrap": 50},
        "differential_network": {"n_subsamples": 20, "n_permutations": 50},
        "prediction": {"n_trees": 100, "n_bootstrap": 200, "n_repeats": 2},
    },
    "standard": {},
    "publication": {
        "network": {
            "n_subsamples": 200,
            "fdr_null_sets": 20,
            "attribution": True,
            "sensitivity": True,
        },
        "modules": {"n_partitions": 100, "n_random": 500, "fragility_repeats": 200},
        "diversity": {"n_bootstrap": 200},
        "beta": {"permutations": 4999},
        "niche": {"n_permutations": 1999, "n_bootstrap": 500},
        "differential_network": {"n_subsamples": 100, "n_permutations": 500},
        "prediction": {"n_trees": 500, "n_bootstrap": 2000, "n_repeats": 10},
    },
}


class Config(_Strict):
    project: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    profile: Literal["quick", "standard", "publication"] = "standard"
    seed: int = 42
    inputs: Inputs
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)
    diversity: Diversity = Field(default_factory=Diversity)
    network: Network
    contaminants: Contaminants = Field(default_factory=Contaminants)
    beta: Beta = Field(default_factory=Beta)
    differential: Differential = Field(default_factory=Differential)
    knockoff: Knockoff = Field(default_factory=Knockoff)
    differential_network: DifferentialNetwork = Field(default_factory=DifferentialNetwork)
    niche: Niche = Field(default_factory=Niche)
    prediction: Prediction = Field(default_factory=Prediction)
    modules: Modules = Field(default_factory=Modules)
    function: Function = Field(default_factory=Function)
    checks: Checks = Field(default_factory=Checks)
    resources: Resources = Field(default_factory=Resources)
    report: Report = Field(default_factory=Report)
    output: Path = Path("results")

    @model_validator(mode="before")
    @classmethod
    def _profile(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        out = dict(raw)
        for section, defaults in PROFILES.get(str(raw.get("profile", "standard")), {}).items():
            given = raw.get(section) or {}
            if isinstance(given, dict):
                out[section] = {**defaults, **given}
        return out

    @model_validator(mode="after")
    def _tree(self) -> Config:
        unifrac = [m for m in self.beta.metrics if "unifrac" in m]
        if self.beta.enabled and unifrac and self.inputs.tree is None:
            raise ValueError(f"beta metrics {', '.join(unifrac)} need inputs.tree (a Newick tree)")
        return self

    def with_profile(self, profile: str) -> Config:
        raw = self.model_dump(exclude_unset=True)
        for section, current in PROFILES[self.profile].items():
            raw[section] = {
                k: v
                for k, v in raw.get(section, {}).items()
                if not (k in current and current[k] == v)
            }
        raw["profile"] = profile
        return Config.model_validate(raw)

    def resolve_paths(self, base: Path) -> Config:

        def absolute(v: Path) -> Path:
            return v if v.is_absolute() else (base / v).resolve()

        relative: dict[str, object] = {
            k: absolute(v) for k, v in self.inputs if isinstance(v, Path) and not v.is_absolute()
        }
        if isinstance(self.inputs.abundance, dict):
            relative["abundance"] = {k: absolute(v) for k, v in self.inputs.abundance.items()}
        inputs = self.inputs.model_copy(update=relative)
        output = self.output if self.output.is_absolute() else (base / self.output).resolve()
        return self.model_copy(update={"inputs": inputs, "output": output})


_NOT_IMPLEMENTED = {
    ("inputs", "value_type", "proportions"): "proportions mode (section 5.2)",
}


def _format_validation(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        where = ".".join(str(x) for x in e["loc"]) or "(root)"
        parts.append(f"{where}: {e['msg']}")
    return "; ".join(parts)


def _load_yaml(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise ConfigError("C004", f"{path.name} is not valid YAML: {err}") from err


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(
            "C004",
            f"configuration file not found: {path}",
            "create one with `microtriad init <folder>` or check the path.",
        )
    raw = _load_yaml(path)
    try:
        cfg = Config.model_validate(raw)
    except ValidationError as err:
        raise ConfigError(
            "C004",
            f"invalid configuration in {path.name}: {_format_validation(err)}",
            "compare with the template created by `microtriad init`.",
        ) from err
    for (section, key, value), what in _NOT_IMPLEMENTED.items():
        if getattr(getattr(cfg, section), key) == value:
            raise ConfigError("C005", f"{section}.{key}: {value} — {what} is not implemented yet")
    return cfg.resolve_paths(path.parent.resolve())


def load_dictionary(path: str | Path) -> Dictionary:
    path = Path(path)
    raw = _load_yaml(path)
    try:
        return Dictionary.model_validate(raw)
    except ValidationError as err:
        raise ConfigError(
            "C004",
            f"invalid variable dictionary in {path.name}: {_format_validation(err)}",
            "each variable needs `role` (environment, group, block, technical, time) and "
            "`type` (continuous, categorical, date).",
        ) from err


def config_template(project: str = "my_project") -> str:
    return f"""\
# MicroTriad configuration. Relative paths are relative to this file.
project: {project}
profile: standard                    # quick (30 subsamples, no FDR/attribution) | standard |
                                     #   publication (200 subsamples, 20 null sets, sensitivity)
seed: 42

inputs:
  abundance: data/abundance.tsv      # taxa x samples raw counts: .tsv, .csv, .biom or .qza
                                     # several domains: {{16S: data/16S.tsv, ITS: data/ITS.tsv}}
  metadata: data/metadata.tsv        # one row per sample; empty cell = missing
  dictionary: data/dictionary.yaml   # role, type and unit of each metadata column
  taxonomy: null                     # optional: feature ID + Taxon (.tsv or .qza) to name taxa
  tree: null                         # optional: Newick tree of the taxa (UniFrac distances)
  functions: null                    # optional: stratified functions (HUMAnN or long table)
  function_source: measured          # measured | predicted (PICRUSt2 and the like)
  value_type: counts                 # counts (proportions: not implemented yet)

preprocessing:
  min_prevalence: 0.20               # network only; alpha diversity uses all taxa
  min_depth: 0                       # minimum reads per sample
  transform: clr                     # clr | pln (Poisson log-normal; better at low depth)
  pseudocount: 0.5                   # clr only
  nested_lineages: keep              # keep | drop_ancestors (taxa whose lineage is a
                                     #   prefix of another taxon's; see notice W207)

diversity:
  hill_q: [0, 1, 2]
  coverage: auto                     # samples compared at equal coverage (Chao et al. 2014, as
                                     #   iNEXT): auto (smallest coverage at twice each sample's
                                     #   size) | a value such as 0.95 | null (off)
  # n_bootstrap: 50                  # intervals: 0 / 50 / 200 by profile
  conf: 0.95

beta:                                # distances, PCoA, PERMANOVA + dispersion, dbRDA
  enabled: true
  metrics: [aitchison, bray_curtis]  # also jaccard; unweighted/weighted_unifrac need inputs.tree
  terms: []                          # PERMANOVA and dbRDA terms (default: network.condition_on)
  # permutations: 999                # 199 / 999 / 4999 by profile; blocks restrict them
  space: []                          # coordinates for variance partitioning (e.g. [lat, lon])
  time: null                         # time variable for variance partitioning

network:
  condition_on: [ph, temperature]    # environment/technical variables (continuous or categorical)
  response: linear                   # linear | spline (humps and thresholds; needs more samples)
  spline_df: 4                       # spline columns per variable (response: spline)
  latent_factors: auto               # unmeasured drivers: auto | 0 (off) | a number
  latent_method: pca                 # pca | joint (sparse + low-rank, up to 600 taxa)
  subsample_by: null                 # block variable for repeated measures (>= 10 blocks)
  subsampling: stars                 # stars | complementary (halves: fewer false edges, less power)
  # Set by the profile (quick / standard / publication); uncomment to override:
  # n_subsamples: 100                # 30 / 100 / 200
  # fdr_null_sets: 5                 # null data sets for the FDR: 0 / 5 / 20 (0 = off)
  # attribution: true                # name the variable that explains each edge: off / on / on
  # sensitivity: false               # class stability under other choices: off / off / on
  gradient: null                     # continuous variable for networks along it (exploratory)
  gradient_points: 3
  time: null                         # time variable: condition each taxon on its value at
                                     #   the previous time point (AR(1)); repeated samples
  subject: null                      # subject (e.g. patient, plot) whose samples form a series
  target_fdr: null                   # e.g. 0.1: mark edges with q <= target (within_target_fdr)
  stars_beta: 0.05
  high_threshold: 0.8
  low_threshold: 0.3

knockoff:                            # GGM knockoff filter (Li and Maathuis 2021): FDR control
  enabled: false                     #   with a finite-sample guarantee; needs dense networks
  target_fdr: 0.1                    #   or many samples (selects nothing in sparse small ones)
  rule: AND                          # AND | OR
  draws: 1                           # knockoff draws combined by e-values

differential_network:                # does an edge differ between two groups?
  group: null                        # categorical variable with two levels (or give levels)
  levels: []                         # the two levels to compare, if the group has more
  # n_subsamples: 50                 # 20 / 50 / 100 by profile
  # n_permutations: 100              # group-label permutations: 50 / 100 / 500
  target_fdr: 0.1

contaminants:                        # reagent contaminants (decontam method; Davis et al. 2018)
  enabled: false
  control_column: null               # metadata column marking negative controls (yes/no, true)
  concentration_column: null         # DNA concentration per sample (frequency method)
  batch_column: null                 # extraction or sequencing batch
  method: auto                       # auto | frequency | prevalence | combined | minimum | ...
                                     #   either | both
  threshold: 0.1
  action: flag                       # flag (column in edges.tsv) | remove (before the network)

differential:                        # differential abundance by consensus (never a combined p)
  group: null                        # group variable to compare (e.g. treatment)
  reference: null                    # reference level of the group
  continuous: []                     # continuous variables to test (log2 fold change per unit)
  adjust: []                         # covariates to adjust for
  methods: [linda, ancombc, aldex2]  # native methods (checked against the R packages)
  r_methods: []                      # optional, need R: ancombc2 | maaslin3 | linda_r
  min_agree: 2                       # methods that must agree (same sign, q < alpha)

niche:                               # response curve of each network taxon along gradients
  enabled: true
  variables: []                      # default: the continuous variables of condition_on
  covariates: []                     # adjusted for linearly
  smoothing: reml                    # reml | gcv
  test: auto                         # auto (F; permutation with blocks) | f | permutation
  reference: mode                    # mode (remove the compositional shift) | clr
  # n_permutations: 499              # 199 / 499 / 1999 by profile
  # n_bootstrap: 200                 # intervals of optimum and breadth: 50 / 200 / 500

prediction:                          # does the community predict a variable beyond covariates?
  targets: []                        # variables to predict (off when empty)
  covariates: []                     # the comparison model uses only these
  models: [elastic_net, random_forest]
  n_outer: 5                         # outer folds; folds never split a block
  # n_repeats: 5                     # fold assignments averaged: 2 / 5 / 10 by profile

modules:                             # modules, hubs and fragility of the network
  enabled: true
  edge_set: non_mediated             # conditional | non_mediated (+ indeterminate) | all
  weight: frequency                  # frequency | partial_correlation | none
  # n_partitions: 50                 # Leiden runs: 10 / 50 / 100 by profile
  # n_random: 100                    # rewired networks for the modularity test: 20 / 100 / 500
  fragility: true
  diversity_link: true               # module scores against Hill numbers and the environment

function:                            # taxon-function layer (needs inputs.functions)
  taxon_map: none                    # none | species | genus (HUMAnN names to taxon IDs)
  alpha: 0.05
  test: auto                         # auto (permutation within blocks when there are blocks) | t

checks:                              # limits of the data checks (section 5.6)
  min_samples: 20
  max_missing_fraction: 0.2
  max_env_correlation: 0.8
  depth_ratio_warning: 10

resources:
  n_jobs: 1                          # -1 uses every core

report:
  figure_formats: [svg, png]         # svg, png or both
  png_dpi: 200

output: results/
"""
