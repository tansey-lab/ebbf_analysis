"""Static registry: samples, cohorts, platforms, display labels, and methods.

Nothing here touches the filesystem. Sample ids ("cancers" throughout the
codebase) are the keys every other module uses.
"""
from __future__ import annotations

from typing import Optional

# =============================================================================
# Cohorts
# =============================================================================
SPATCH_CANCERS = ["coad", "hcc", "ov"]
LINGHUA_CANCERS = [
    "P4_AAH", "P4_LUAD",
    "P11_AAH", "P11_LUAD",
    "P17_AIS", "P17_LUAD",
    "P19_AIS", "P19_LUAD",
    "P21_AIS", "P21_LUAD",
    "P24_AAH", "P24_LUAD",
]
PUBLIC_10x_CANCERS = ["cervical_atera", "cervical_xenium"]
SPATCH_COSMX_CANCERS = ["coad_cosmx", "ov_cosmx", "hcc_cosmx"]
PUBLIC_COSMX_CANCERS = ["breast_cosmx", "kidney_cosmx", "pancreas_cosmx"]
PUBLIC_MERFISH_CANCERS = ["breast_merfish", "colon_merfish"]
ALL_CANCERS = (SPATCH_CANCERS + LINGHUA_CANCERS + PUBLIC_10x_CANCERS
               + SPATCH_COSMX_CANCERS + PUBLIC_COSMX_CANCERS
               + PUBLIC_MERFISH_CANCERS)

_DATASET_MEMBERS = {
    "spatch": SPATCH_CANCERS,
    "linghua": LINGHUA_CANCERS,
    "public_10x": PUBLIC_10x_CANCERS,
    "spatch_cosmx": SPATCH_COSMX_CANCERS,
    "public_cosmx": PUBLIC_COSMX_CANCERS,
    "public_merfish": PUBLIC_MERFISH_CANCERS,
}
_CANCER_DATASET = {c: d for d, members in _DATASET_MEMBERS.items() for c in members}


def cancer2dataset(cancer: str) -> str:
    """Dataset (cohort directory name) a sample belongs to."""
    try:
        return _CANCER_DATASET[cancer]
    except KeyError:
        raise ValueError(f"Unknown cancer: {cancer}") from None


# Raw Xenium output folder per lung-cohort sample (P19 was re-run, hence "_repeat").
LINGHUA_CANCER2RAW_FOLDER = {
    "P4_AAH": "P4_AAH_Xenium", "P4_LUAD": "P4_LUAD_Xenium",
    "P11_AAH": "P11_AAH_Xenium", "P11_LUAD": "P11_LUAD_Xenium",
    "P17_AIS": "P17_AIS_Xenium", "P17_LUAD": "P17_LUAD_Xenium",
    "P19_AIS": "P19_AIS_Xenium_repeat", "P19_LUAD": "P19_LUAD_Xenium_repeat",
    "P21_AIS": "P21_AIS_Xenium", "P21_LUAD": "P21_LUAD_Xenium",
    "P24_AAH": "P24_AAH_Xenium", "P24_LUAD": "P24_LUAD_Xenium",
}

# =============================================================================
# Platforms
# =============================================================================
# Finer than vendor: CosMx 6K and CosMx WTx have very different transcript
# budgets, so they are separate platforms.
PLATFORM_XENIUM_5K = "xenium_5k"
PLATFORM_COSMX_6K = "cosmx_6k"
PLATFORM_COSMX_WTX = "cosmx_wtx"
PLATFORM_MERFISH_2 = "merfish_2"
PLATFORM_ATERA = "atera"

PLATFORM_ORDER = (
    PLATFORM_XENIUM_5K,
    PLATFORM_COSMX_6K,
    PLATFORM_COSMX_WTX,
    PLATFORM_MERFISH_2,
    PLATFORM_ATERA,
)

PLATFORM_DISPLAY_NAMES = {
    PLATFORM_XENIUM_5K: "Xenium 5K",
    PLATFORM_COSMX_6K: "CosMx 6K",
    PLATFORM_COSMX_WTX: "CosMx WTx",
    PLATFORM_MERFISH_2: "MERFISH 2.0",
    PLATFORM_ATERA: "Atera",
}

_PLATFORM_MEMBERS = {
    PLATFORM_XENIUM_5K: set(SPATCH_CANCERS) | set(LINGHUA_CANCERS) | {"cervical_xenium"},
    PLATFORM_COSMX_6K: set(SPATCH_COSMX_CANCERS),
    PLATFORM_COSMX_WTX: set(PUBLIC_COSMX_CANCERS),
    PLATFORM_MERFISH_2: set(PUBLIC_MERFISH_CANCERS),
    PLATFORM_ATERA: {"cervical_atera"},
}
_CANCER_PLATFORM = {c: p for p, members in _PLATFORM_MEMBERS.items() for c in members}
assert len(_CANCER_PLATFORM) == sum(map(len, _PLATFORM_MEMBERS.values())), \
    "a sample is assigned to more than one platform"
assert set(_CANCER_PLATFORM) == set(ALL_CANCERS), \
    f"samples without a platform: {sorted(set(ALL_CANCERS) - set(_CANCER_PLATFORM))}"


def cancer2platform(cancer: str) -> str:
    try:
        return _CANCER_PLATFORM[cancer]
    except KeyError:
        raise ValueError(f"No platform mapping for cancer={cancer!r}") from None


def sort_cancers_by_platform(cancers, platform_order=PLATFORM_ORDER):
    """Stable sort so same-platform samples are contiguous, in platform order."""
    rank = {p: i for i, p in enumerate(platform_order)}
    return sorted(cancers, key=lambda c: rank.get(cancer2platform(c), len(rank)))


# =============================================================================
# Publication labels
# =============================================================================
# TCGA-style tumor codes; the same tumor on several platforms shares a label.
# pancreas_cosmx is NORMAL pancreas, so it keeps a tissue label.
TECH_SUFFIXES = ("_cosmx", "_atera", "_xenium", "_merfish")
DATASET_LABEL_OVERRIDES = {
    "coad": "COAD", "hcc": "HCC", "ov": "OV", "cervical_xenium": "CESC",
    "coad_cosmx": "COAD", "hcc_cosmx": "HCC", "ov_cosmx": "OV",
    "breast_cosmx": "BRCA", "kidney_cosmx": "ccRCC", "pancreas_cosmx": "Pancreas",
    "breast_merfish": "BRCA", "colon_merfish": "COAD",
    "cervical_atera": "CESC",
}


def prettify_cancer(code: str) -> str:
    """Publication label: the override table, else a suffix-strip heuristic
    that leaves mixed-case patient ids (P17_LUAD) alone."""
    if code in DATASET_LABEL_OVERRIDES:
        return DATASET_LABEL_OVERRIDES[code]
    s = code
    for suf in TECH_SUFFIXES:
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
            break
    s = s.replace("_", " ")
    if s.islower():
        s = s.upper() if len(s) <= 5 else s.title()
    return s


# =============================================================================
# Methods
# =============================================================================
NUCLEAR = "Nuclear"
MM_SEGMENTATION = "MM Segmentation"
PROSEG = "Proseg"
SEGGER = "Segger"
EBBF = "EBB&Flow"
EBBF_CROSS = "EBB&Flow (cross)"
SCRNASEQ = "scRNAseq"  # reference rows / caches, not a spatial method

BASELINE_METHODS = (NUCLEAR, MM_SEGMENTATION, PROSEG, SEGGER)
EBBF_METHODS = (EBBF, EBBF_CROSS)
SPATIAL_METHODS = BASELINE_METHODS + EBBF_METHODS

# The released EBB&Flow models and their outputs. EBB&Flow results are keyed by this
# tag (results/<sample>/v7/, cache folders ebb_flow/<sample>/v7/); a cross-application
# run of the model trained on sample M is "v7/from_M". Every other method is unversioned.
RELEASE = "v7"
VERSIONED_METHODS = frozenset(EBBF_METHODS)


def cross_version(model_cancer: str) -> str:
    """Version of the EBB&Flow (cross) run of the model trained on `model_cancer`."""
    return f"{RELEASE}/from_{model_cancer}"


def normalize_version(method: str, version: Optional[str]) -> Optional[str]:
    """Version used for paths and cache keys: as given for versioned methods,
    None otherwise (so stray version kwargs never fragment a cache)."""
    return version if method in VERSIONED_METHODS else None


# Cross-application: every model is applied to every other sample of its cohort
# (one platform, one panel).
CROSS_COHORTS = ("spatch", "spatch_cosmx", "linghua")


def cross_pairs() -> list[tuple[str, str]]:
    """Every (model sample, target sample) cross-application pair, model != target."""
    return [(model, target) for cohort in CROSS_COHORTS
            for target in _DATASET_MEMBERS[cohort]
            for model in _DATASET_MEMBERS[cohort] if model != target]


def split_cross_version(version: str) -> tuple[str, str]:
    """'<base>/from_<model_cancer>' -> (base, model_cancer)."""
    base, _, from_part = version.partition("/")
    if not from_part.startswith("from_"):
        raise ValueError(
            f"{EBBF_CROSS} version must be '<base>/from_<model_cancer>', got {version!r}")
    return base, from_part[len("from_"):]
