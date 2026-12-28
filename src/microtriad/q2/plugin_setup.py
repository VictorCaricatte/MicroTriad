import io

import pandas as pd
import skbio
from q2_types.feature_data import FeatureData, Taxonomy
from q2_types.feature_table import FeatureTable, Frequency
from q2_types.tree import Phylogeny, Rooted
from qiime2.plugin import Bool, Choices, Float, Int, List, Metadata, Plugin, Range, Str

from microtriad import __version__
from microtriad.errors import ConfigError
from microtriad.q2.adapter import run_from_frames


def network(
    output_dir: str,
    tables: pd.DataFrame,
    metadata: Metadata,
    condition_on: list[str],
    taxonomy: pd.DataFrame = None,  # type: ignore[assignment]
    phylogeny: skbio.TreeNode = None,
    domains: list[str] | None = None,
    block: str | None = None,
    gradient: str | None = None,
    min_prevalence: float = 0.2,
    min_depth: int = 0,
    n_subsamples: int | None = None,
    subsampling: str = "stars",
    latent_factors: str = "auto",
    fdr_null_sets: int | None = None,
    sensitivity: bool | None = None,
    seed: int = 42,
    n_jobs: int = 1,
    technical: list[str] | None = None,
    response: str = "linear",
    latent_method: str = "pca",
    high_threshold: float = 0.8,
    low_threshold: float = 0.3,
    profile: str = "standard",
    control_column: str | None = None,
    concentration_column: str | None = None,
    contaminant_action: str = "flag",
    modules: bool = True,
    time: str | None = None,
    subject: str | None = None,
    nested_lineages: str = "keep",
    beta_metrics: list[str] | None = None,
    beta_terms: list[str] | None = None,
    coverage: float | None = None,
    target_fdr: float | None = None,
    knockoff: bool = False,
    differential_network_group: str | None = None,
    differential_group: str | None = None,
    differential_reference: str | None = None,
    differential_adjust: list[str] | None = None,
    differential_continuous: list[str] | None = None,
    niche_variables: list[str] | None = None,
    prediction_targets: list[str] | None = None,
    prediction_covariates: list[str] | None = None,
) -> None:
    frames: list[pd.DataFrame] = list(tables)  # type: ignore[arg-type]
    if len(frames) > 1:
        names = domains or [f"domain{k + 1}" for k in range(len(frames))]
        if len(names) != len(frames) or len(set(names)) != len(names):
            raise ConfigError("C001", "give one distinct --p-domains name per table")
        counts: pd.DataFrame | dict[str, pd.DataFrame] = dict(zip(names, frames, strict=True))
    else:
        counts = frames[0]
    lineage = None if taxonomy is None else taxonomy["Taxon"]
    newick = None
    if phylogeny is not None:
        buffer = io.StringIO()
        phylogeny.write(buffer, format="newick")
        newick = buffer.getvalue()
    run_from_frames(
        output_dir,
        counts,
        metadata.to_dataframe(),
        condition_on,
        taxonomy=lineage,
        block=block,
        gradient=gradient,
        min_prevalence=min_prevalence,
        min_depth=min_depth,
        n_subsamples=n_subsamples,
        subsampling=subsampling,
        latent_factors=int(latent_factors) if latent_factors.isdigit() else latent_factors,
        fdr_null_sets=fdr_null_sets,
        sensitivity=sensitivity,
        seed=seed,
        n_jobs=n_jobs,
        technical=technical or (),
        response=response,
        latent_method=latent_method,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        profile=profile,
        control_column=control_column,
        concentration_column=concentration_column,
        contaminant_action=contaminant_action,
        modules=modules,
        time=time,
        subject=subject,
        nested_lineages=nested_lineages,
        tree=newick,
        beta_metrics=beta_metrics or (),
        beta_terms=beta_terms or (),
        coverage=coverage,
        target_fdr=target_fdr,
        knockoff=knockoff,
        differential_network_group=differential_network_group,
        differential_group=differential_group,
        differential_reference=differential_reference,
        differential_adjust=differential_adjust or (),
        differential_continuous=differential_continuous or (),
        niche_variables=niche_variables or (),
        prediction_targets=prediction_targets or (),
        prediction_covariates=prediction_covariates or (),
    )


plugin = Plugin(
    name="microtriad",
    version=__version__,
    website="https://github.com/REPLACE_WITH_THE_REPOSITORY",
    package="microtriad.q2",
    description="Environment-aware microbial association networks.",
    short_description="Associations that persist after the environment.",
)

plugin.visualizers.register_function(
    function=network,
    inputs={
        "tables": List[FeatureTable[Frequency]],
        "taxonomy": FeatureData[Taxonomy],
        "phylogeny": Phylogeny[Rooted],
    },
    parameters={
        "metadata": Metadata,
        "condition_on": List[Str],
        "domains": List[Str],
        "block": Str,
        "gradient": Str,
        "min_prevalence": Float % Range(0, 1, inclusive_end=True),
        "min_depth": Int % Range(0, None),
        "n_subsamples": Int % Range(10, None),
        "subsampling": Str % Choices(["stars", "complementary"]),
        "latent_factors": Str % Choices(["auto", *[str(k) for k in range(11)]]),
        "fdr_null_sets": Int % Range(0, 100, inclusive_end=True),
        "sensitivity": Bool,
        "seed": Int,
        "n_jobs": Int % Range(-1, None),
        "technical": List[Str],
        "response": Str % Choices(["linear", "spline"]),
        "latent_method": Str % Choices(["pca", "joint"]),
        "high_threshold": Float % Range(0, 1, inclusive_start=False, inclusive_end=True),
        "low_threshold": Float % Range(0, 1),
        "profile": Str % Choices(["quick", "standard", "publication"]),
        "control_column": Str,
        "concentration_column": Str,
        "contaminant_action": Str % Choices(["flag", "remove"]),
        "modules": Bool,
        "time": Str,
        "subject": Str,
        "nested_lineages": Str % Choices(["keep", "drop_ancestors"]),
        "beta_metrics": List[
            Str
            % Choices(
                ["aitchison", "bray_curtis", "jaccard", "unweighted_unifrac", "weighted_unifrac"]
            )
        ],
        "beta_terms": List[Str],
        "coverage": Float % Range(0, 1, inclusive_start=False, inclusive_end=False),
        "target_fdr": Float % Range(0, 1, inclusive_start=False, inclusive_end=False),
        "knockoff": Bool,
        "differential_network_group": Str,
        "differential_group": Str,
        "differential_reference": Str,
        "differential_adjust": List[Str],
        "differential_continuous": List[Str],
        "niche_variables": List[Str],
        "prediction_targets": List[Str],
        "prediction_covariates": List[Str],
    },
    input_descriptions={
        "tables": "Raw feature counts; one table per domain (e.g. 16S and ITS).",
        "taxonomy": "Optional taxonomy, used to label the features in the network.",
        "phylogeny": "Optional rooted tree of the features, for UniFrac distances.",
    },
    parameter_descriptions={
        "metadata": "Sample metadata with the environmental variables.",
        "condition_on": "Metadata columns to condition the network on.",
        "domains": "Name of each table, in the same order (several tables only).",
        "block": "Column of repeated-measure blocks (subsampled together).",
        "gradient": "Continuous column for networks along a gradient.",
        "min_prevalence": "Minimum fraction of samples where a feature is present.",
        "min_depth": "Minimum reads per sample (per table with several tables).",
        "subsampling": "stars, or complementary halves (fewer false edges, less power).",
        "latent_factors": "Unmeasured drivers: auto, or a count.",
        "seed": "Random seed.",
        "n_jobs": "Parallel jobs (-1 = every core).",
        "technical": "Technical columns (e.g. extraction batch): kept out of the environment.",
        "response": "linear, or spline for humps and thresholds (needs more samples).",
        "latent_method": "pca (parallel analysis) or joint (sparse + low-rank model).",
        "high_threshold": "Selection frequency that makes an edge (default 0.8).",
        "low_threshold": "Frequency at or below which an edge counts as gone (default 0.3).",
        "profile": "quick (exploration), standard, or publication (more subsamples and nulls).",
        "control_column": "Column marking negative controls (yes/no): contaminant check.",
        "concentration_column": "DNA concentration per sample: contaminant check.",
        "contaminant_action": "flag contaminants in the edge table, or remove them first.",
        "modules": "Modules, hubs and fragility of the network.",
        "time": "Time column (date or number): condition each taxon on its previous value.",
        "subject": "Subject whose samples form a time series (with time).",
        "nested_lineages": "keep, or leave out taxa whose lineage is another taxon's ancestor.",
        "n_subsamples": "Subsamples for stability selection (default: from the profile).",
        "fdr_null_sets": "Null data sets for the false discovery rate (default: from the profile).",
        "sensitivity": "Recompute the classes under other choices (default: from the profile).",
        "beta_metrics": "Beta-diversity distances (default aitchison and bray_curtis; "
        "UniFrac needs the phylogeny; weighted_unifrac is normalized, as QIIME 2's "
        "weighted_normalized_unifrac).",
        "beta_terms": "PERMANOVA and dbRDA terms (default: condition_on).",
        "coverage": "Coverage at which samples are compared (default: the smallest "
        "coverage at twice each sample's size, as iNEXT).",
        "target_fdr": "Mark edges with q at or below this value; also the knockoff target.",
        "knockoff": "GGM knockoff filter: edges with a finite-sample FDR guarantee.",
        "differential_network_group": "Two-level column: does each edge differ between groups?",
        "differential_group": "Column to compare in differential abundance (consensus "
        "of ALDEx2, ANCOM-BC and LinDA).",
        "differential_reference": "Reference level of differential_group.",
        "differential_adjust": "Covariates of the differential-abundance models.",
        "differential_continuous": "Continuous columns tested for differential abundance.",
        "niche_variables": "Gradients for niche curves (default: continuous condition_on).",
        "prediction_targets": "Columns to predict from the community (block cross-validation).",
        "prediction_covariates": "Covariates of the comparison model for prediction.",
    },
    name="Environment-aware association network",
    description=(
        "Marginal, environment-conditioned and latent-adjusted networks on the same "
        "subsamples; each edge is classed as conditional or mediated. The report is "
        "the visualization."
    ),
)
