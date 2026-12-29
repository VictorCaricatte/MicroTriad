from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Code:
    code: str
    meaning: str
    action: str


SERIES = [
    ("`E0xx`", "Data error", "1"),
    ("`C0xx`", "Configuration or parameter error", "2"),
    ("`W1xx`", "Data notice", "0"),
    ("`W2xx`", "Network notice", "0"),
    (
        "`W3xx`",
        "Notice of an additional analysis (diversity, modules, niche, prediction, "
        "differential abundance, function, PLN)",
        "0",
    ),
    ("(none)", "Internal failure", "3"),
]

SECTIONS: list[tuple[str, list[Code]]] = [
    (
        "Data errors",
        [
            Code(
                "E001",
                "Duplicate sample, taxon or feature ID",
                "Make every ID unique; for repeated sequencing of one sample keep one "
                "(or sum them) before the run.",
            ),
            Code(
                "E002",
                "Negative, missing, non-numeric or infinite value where a number is required",
                "Use 0 for no reads; fill or remove the missing values; check the column types.",
            ),
            Code(
                "E003",
                "Non-integer values in a count table (rarefied or relative data)",
                "Give raw counts: not rarefied, not relative abundances.",
            ),
            Code(
                "E004",
                "Too few samples: fewer in common than `checks.min_samples`, or too few for an "
                "analysis (a contaminant batch, beta diversity, differential abundance, niche, "
                "prediction, knockoffs, differential network, time series, function layer)",
                "Check that sample IDs match between the tables, or lower `checks.min_samples` "
                "knowingly; for an analysis, use fewer terms or variables, or turn it off.",
            ),
            Code(
                "E005",
                "Metadata column missing from the dictionary (a template is written)",
                "Fill in `dictionary.template.yaml` next to the dictionary and copy the entries "
                "into `dictionary.yaml`.",
            ),
            Code(
                "E006",
                "Value outside the range declared in the dictionary, or of the wrong type",
                "Correct the value or the range/type in `dictionary.yaml`.",
            ),
            Code(
                "E007",
                "Missing or unreadable input file: wrong path, invalid BIOM, a `.qza` of the "
                "wrong type, a taxonomy without a lineage column, `h5py` missing for HDF5 BIOM, "
                "or a function table whose taxa match none of the abundance table",
                "Check the path (relative paths start at the folder of `config.yaml`) and the "
                "file format; install the `biom` extra for HDF5 BIOM.",
            ),
        ],
    ),
    (
        "Configuration errors",
        [
            Code(
                "C001",
                "Parameter value outside its domain",
                "Use a value in the range given in the message; `microtriad init` writes a "
                "commented template.",
            ),
            Code(
                "C002",
                "Requested variable missing from the metadata",
                "Check the spelling in `config.yaml` against the metadata columns.",
            ),
            Code(
                "C003",
                "Variable of the wrong kind (for example, a gradient that is not continuous)",
                "Choose a variable of the kind the option needs, or fix its role and type in "
                "the dictionary.",
            ),
            Code(
                "C004",
                "Configuration file missing, unreadable or invalid",
                "Fix the key named in the message; unknown keys (typos) are refused.",
            ),
            Code(
                "C005",
                "Option in the specification that is not implemented yet (proportions mode)",
                "Use the alternative given in the message.",
            ),
        ],
    ),
    (
        "Data notices",
        [
            Code(
                "W101",
                "Samples without a match between abundance and metadata were removed",
                "Check the sample names if the number is unexpected.",
            ),
            Code(
                "W102",
                "Sequencing depths differ more than `checks.depth_ratio_warning` times",
                "Consider `preprocessing.min_depth` to drop very shallow samples.",
            ),
            Code(
                "W103",
                "A conditioning variable was left out (too many missing values)",
                "Complete the variable or accept its exclusion.",
            ),
            Code(
                "W104",
                "Two environmental variables are strongly correlated",
                "Condition on one of them, or on a summary of both.",
            ),
            Code(
                "W105",
                "A group is fully confounded with a block (a level occurs in a single block); "
                "its contrast is blocked",
                "The contrast cannot be separated from the block; more blocks per level are "
                "needed.",
            ),
            Code(
                "W106",
                "The function table was predicted from marker genes (`function_source: "
                "predicted`): taxon–function links restate the reference genomes",
                "Read the function layer as a restatement of the references, or use measured "
                "metagenomes.",
            ),
            Code(
                "W107",
                "Samples without values for the network variables were left out of the network "
                "(or of beta diversity or the function layer, named in the message)",
                "Fill the values or accept the smaller sample; the network's removals are in "
                "`01_validation/removed_samples.tsv`.",
            ),
            Code(
                "W108",
                "Dictionary variables absent from the metadata",
                "Remove them from the dictionary or add the columns.",
            ),
            Code(
                "W109",
                "Samples missing from at least one domain table were removed",
                "Check the sample names across the domain tables.",
            ),
            Code(
                "W110",
                "Taxa without a lineage in the taxonomy file",
                "Check that the taxonomy covers the feature IDs of the abundance table.",
            ),
            Code(
                "W111",
                "Taxa flagged as contaminants (and removed, with `action: remove`)",
                "See `02_qc/contaminants.tsv`; flagged taxa are marked in the edge tables.",
            ),
            Code(
                "W112",
                "Contaminant check with little power: no negative controls nor DNA "
                "concentration, or fewer than 5 controls",
                "Sequence negative controls (at least 5) or record the DNA concentration.",
            ),
            Code(
                "W113",
                "`network.subsample_by` names a variable whose dictionary role is not `block`",
                "Give the variable the role `block` in the dictionary.",
            ),
            Code(
                "W114",
                "DNA concentration follows a conditioning variable (\\|ρ\\| > 0.5): "
                "frequency-method contaminant calls are unreliable",
                "Prefer negative controls (prevalence method); keep `action: flag`.",
            ),
            Code(
                "W115",
                "A group varies only between blocks (nested, replicated): its contrast rests on "
                "the number of blocks, not of samples",
                "Informative: tests of that group permute whole blocks; power depends on the "
                "number of blocks.",
            ),
            Code(
                "W116",
                "Contaminants: batches with a single sample with reads were left out of the "
                "batch-wise test (decontam stops instead)",
                "Informative; merge tiny batches in the metadata if they belong together.",
            ),
        ],
    ),
    (
        "Network notices",
        [
            Code(
                "W201",
                "No regularization reached the requested stability (StARS); the sparsest one "
                "was used",
                "More samples or fewer taxa (raise `preprocessing.min_prevalence`).",
            ),
            Code(
                "W202",
                "Number of latent factors estimated (`latent_factors: auto`)",
                "Informative; see `05_network/latent_factors.tsv` for what each factor tracks.",
            ),
            Code(
                "W203",
                "Estimated false discovery rate of the conditional edges",
                "If high: more samples, fewer taxa, or `subsampling: complementary`; read the "
                "conditional edges with caution.",
            ),
            Code(
                "W204",
                "Sensitivity scenarios that could not be run",
                "Informative.",
            ),
            Code(
                "W205",
                "Small pilot for the sample size planner",
                "Read the plan as rough.",
            ),
            Code(
                "W206",
                "Joint latent model above its taxon limit; PCA used",
                "Informative; filter taxa if the joint model is needed.",
            ),
            Code(
                "W207",
                "Conditional edges that link a taxon to its own ancestor lineage (one clade "
                "split across ranks)",
                "Do not interpret those edges; consider `nested_lineages: drop_ancestors`.",
            ),
            Code(
                "W208",
                "Knockoff filter: few residual degrees of freedom (rows augmented, or model-X "
                "knockoffs with approximate control), or no edge selected (the minimum number "
                "of edges it needs is given)",
                "Expected in sparse or small networks; knockoffs need dense networks or many "
                "samples.",
            ),
            Code(
                "W209",
                "Differential network: a group has fewer than 20 samples or fewer than 10 "
                "blocks; power is low",
                "Read the differential network as exploratory.",
            ),
            Code(
                "W210",
                "Gradient networks do not apply the measurement-error correction (no "
                "per-sample residuals)",
                "Informative.",
            ),
            Code(
                "W211",
                "Taxa whose lineage is the ancestor of another taxon's were left out of the "
                "network (`nested_lineages: drop_ancestors`)",
                "Informative.",
            ),
            Code(
                "W212",
                "Conditioning on the past (AR(1)): persistence and the samples used only as lags",
                "Informative: the edges describe changes between consecutive samples.",
            ),
            Code(
                "W213",
                "A latent factor loads mainly on the taxa of one module: a dense module can "
                "look like a hidden driver",
                "Check that module with `latent_factors: 0`.",
            ),
            Code(
                "W214",
                "`network.target_fdr`: the q-values of the stability selection are a ranking on "
                "compositional data, not an FDR guarantee",
                "Read `within_target_fdr` as a priority; use knockoffs for a guarantee.",
            ),
            Code(
                "W215",
                "Measurement-error correction with a reliability below 0.7 (error variance above "
                "30% of the variable's variance): part of the variable's effect remains, and the "
                "empirical FDR does not count it",
                "Read conditional edges between taxa that respond to that variable with caution; "
                "measure the variable better or replicate the measurement.",
            ),
        ],
    ),
    (
        "Notices of the additional analyses",
        [
            Code(
                "W301",
                "Negative eigenvalues in the PCoA hold a noticeable share of the variance "
                "(non-Euclidean distance), or a Lingoes/Cailliez correction was applied",
                "Informative; set `beta.pcoa_correction` if the ordination needs it.",
            ),
            Code(
                "W302",
                "Dispersion differs between groups: a significant PERMANOVA may reflect spread, "
                "not location",
                "Read the PERMANOVA of that term together with `dispersion_<metric>.tsv`.",
            ),
            Code(
                "W303",
                "Modules not computed (fewer than 10 edges) or modularity not above that of "
                "rewired networks",
                "Do not interpret modules for that edge set.",
            ),
            Code(
                "W304",
                "Niche variable skipped: fewer than 10 distinct values or fewer than 20 samples",
                "Use a variable with more distinct values.",
            ),
            Code(
                "W305",
                "Prediction: fewer than 5 blocks for block validation, or no community model "
                "beats the covariate-only model",
                "Informative: the community adds no detectable information on that target.",
            ),
            Code(
                "W306",
                "A differential abundance method failed or was skipped (for example R not found)",
                "Run `microtriad info` to see which R packages are available.",
            ),
            Code(
                "W307",
                "Less than half of the taxa called by any method were called by at least two "
                "(weak agreement)",
                "Read single-method calls with caution.",
            ),
            Code(
                "W308",
                "The Poisson log-normal fit did not converge within the iteration limit; "
                "results come from the last iterate",
                "Use `transform: clr`, or fewer taxa.",
            ),
            Code(
                "W309",
                "Functions with more than 30% of their abundance outside the classified strata",
                "Informative: associations are also required without the unclassified stratum.",
            ),
            Code(
                "W310",
                "Samples without a match between the function table and the abundance table "
                "were dropped",
                "Check the sample names of the function table.",
            ),
            Code(
                "W311",
                "Samples without singletons: their coverage is 1 and richness estimates cannot "
                "see unseen taxa",
                "Expected with denoised (DADA2) or estimated counts; read q = 1 and 2 rather "
                "than q = 0.",
            ),
            Code(
                "W312",
                "A given coverage is reached only beyond twice the size of some samples",
                "Extrapolated q = 0 may be strongly biased there; lower `diversity.coverage` "
                "or use `auto`.",
            ),
            Code(
                "W313",
                "Coverage-standardized Hill numbers skipped for non-integer orders",
                "Use integer orders (0, 1, 2) in `diversity.hill_q` for those estimates.",
            ),
            Code(
                "W314",
                "A beta-diversity distance is zero between every pair of samples; that metric "
                "was skipped",
                "Expected for presence-absence distances (Jaccard, unweighted UniFrac) when "
                "every sample has every taxon; use an abundance-based metric.",
            ),
            Code(
                "W315",
                "Taxa left out of ANCOM-BC2 only: their non-zero samples cannot fit its model "
                "(for example reads in one group only, a structural zero)",
                "Informative: the other methods still test them; read them in "
                "`differential_removed.tsv` and check their prevalence per group.",
            ),
            Code(
                "W316",
                "Niche curves stay on the CLR scale: too few taxa (fewer than 20) to estimate "
                "the compositional shift along the gradient",
                "Read a curve as relative to the other taxa; a flat taxon can look responsive "
                "when many taxa respond.",
            ),
        ],
    ),
]

CODES = {c.code: c for _, codes in SECTIONS for c in codes}


def plain(text: str) -> str:
    return re.sub(r"`([^`]*)`", r"\1", text).replace("\\|", "|")


def series_of(code: str) -> str:
    kind = {"E": "Data error", "C": "Configuration error"}.get(code[0])
    if kind:
        return kind
    return {"1": "Data notice", "2": "Network notice"}.get(
        code[1], "Notice of an additional analysis"
    )
