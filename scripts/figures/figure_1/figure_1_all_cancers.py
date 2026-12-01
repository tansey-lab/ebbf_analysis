# %% [markdown]
# # Combined benchmark figures
#
# The benchmark figures (Fig. 2 and Supp. Fig. 5f) in one script, in four sections:
# **benchmark** (Section 1), **lung-cohort transfer** (Section 2), **SPATCH transfer**
# (Section 2b), and **bleed** (Section 3). Each section keeps its own metric registry and
# dataset cohort. Every value is read from the analysis cache (`ebbf-analysis
# contamination`); panels are written through `ebbf_analysis.figures.save`, which places
# each one in its figure folder.

# %% [markdown]
# ## Setup — shared imports, style, and PDF output router

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, page_pt, save, show_figures, tables_dir
from ebbf_analysis.figures import page_type as _page_type_rc
configure()

# %%
# =============================================================================
# Shared setup for the benchmark figures
# =============================================================================
#
# One imports block, one font-resolution strategy, one Nature Biotech rcParams
# block, and one `_save` router shared across all three figure sections.
#
# Bleed functions (bleed_cumulative / bleed_at_radius / bleed_null_comparison)
# live in ebbf_analysis.analyses.contamination.

import os
import warnings
from contextlib import nullcontext
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.transforms as mtransforms
from matplotlib.patches import Rectangle
from scipy import stats

from ebbf_analysis.analyses.contamination import (contamination_enrichment, contamination_to_marker_ratio, de_concordance, marker_specificity, bleed_cumulative, bleed_at_radius, bleed_null_comparison)
from ebbf_analysis.registry import (SPATCH_CANCERS, LINGHUA_CANCERS, SPATCH_COSMX_CANCERS, PUBLIC_10x_CANCERS, PUBLIC_COSMX_CANCERS, PUBLIC_MERFISH_CANCERS, ALL_CANCERS)

# The released EBB&Flow models the panels are drawn for.
from ebbf_analysis.registry import RELEASE
FIGURE_VERSION = RELEASE

# -----------------------------------------------------------------------------
# Font: prefer Arial, fall back through metric-compatible / bundled options.
# Identical resolution strategy across all figure scripts so font metrics match
# exactly when figures are laid out side-by-side in a manuscript.
# -----------------------------------------------------------------------------
_available = {f.name for f in fm.fontManager.ttflist}
for candidate in ('Arial', 'Liberation Sans', 'DejaVu Sans'):
    if candidate in _available:
        _FONT = candidate
        break
else:
    _FONT = mpl.rcParams['font.family'][0]
print(f"Using font: {_FONT}")
warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# Nature Biotech rcParams, shared by every figure script.
# -----------------------------------------------------------------------------
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [_FONT, 'Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8.5,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
})

# =============================================================================
# Output routing: PDF only, split into main vs supplemental
# =============================================================================
#
# MAIN_FIGURES is the authoritative list of main-text panel names (no
# extension). `_save` writes <name>.pdf into figures/main if the name is in
# this set, else figures/supplemental. Every section calls this same `_save`.

FIG_ROOT = Path(tables_dir("figure_1_all_cancers"))
MAIN_DIR = Path(tables_dir("figure_1_all_cancers"))
SUPP_DIR = Path(tables_dir("figure_1_all_cancers"))
MAIN_DIR.mkdir(parents=True, exist_ok=True)
SUPP_DIR.mkdir(parents=True, exist_ok=True)

MAIN_FIGURES = {
    # Fig. 2a,c: normalized contamination bars
    "fig_bar_enrichment_normalized",
    "fig_bar_ratio_normalized",
    # Fig. 2g,h: rank bars (DE + specificity)
    "fig_rankbar_de",
    "fig_rankbar_specificity",
    # four-metric heatmaps (enrichment, ratio = Fig. 2b,d)
    "fig_heatmap_enrichment",
    "fig_heatmap_ratio",
    "fig_heatmap_de",
    "fig_heatmap_specificity",
    # Fig. 2i: gain-vs-difficulty overlays (combined 2-row panel)
    "fig_gain_vs_difficulty_combined",
    # lung cohort: source x target contamination heatmaps (ratio = Fig. 2j)
    "fig_st_enrichment_linghua",
    "fig_st_ratio_linghua",
    # spatch: within-platform source x target grid (Xenium | CosMx)
    "fig_st_ratio_spatch",
    # lung cohort: four-method boxplots
    "fig_box_4method_enrichment_linghua",
    "fig_box_4method_ratio_linghua",
    # bleed: per-dataset cumulative + r=20um heatmap
    "fig1_per_dataset_cumulative",
    "fig2_heatmap_r20um",
}


def _layout_key(name):
    """The LAYOUT / EXACT_SIZES_PT entry for panel `name` (names carry no version)."""
    return name


def _save(fig, name):
    """Write panel `name` into its paper figure folder(s)."""
    save(fig, name, layout_key=_layout_key(name))



# =============================================================================
# Exact-size PDF output
# =============================================================================
#
# `_save` uses bbox_inches="tight", which crops the PDF to its content and so
# does NOT honor a requested figure size. For manuscript panels that must land
# at an exact width x height (in points), use `_save_exact`: it locks the
# figure to the requested size and saves WITHOUT the tight bbox, so the output
# PDF media box is exactly (w_pt x h_pt). Layout must therefore be handled by
# constrained_layout / tight_layout on a figure already at the target size so
# nothing is clipped. Routing (main vs supplemental) is identical to `_save`.

PT_PER_IN = 72.0


def _save_exact(fig, name, w_pt, h_pt):
    """Exact (w_pt x h_pt) page; see ebbf_analysis.figures.output."""
    save(fig, name, size_pt=(w_pt, h_pt), layout_key=_layout_key(name))


# Exact target sizes (points) for the manuscript panels. Keyed by the figure
# name passed to _save_exact. Panels not listed here fall back to `_save`.
EXACT_SIZES_PT = {
    "fig_bar_enrichment_normalized": (338, 130),
    "fig_bar_ratio_normalized":      (338, 130),
    "fig_bar_enrichment":            (338, 130),
    "fig_bar_ratio":                 (338, 130),
    "fig_heatmap_enrichment":        (264, 150),
    "fig_heatmap_ratio":             (264, 150),
    "fig_heatmap_de":                (264, 150),
    "fig_heatmap_specificity":       (264, 150),
    "fig2_heatmap_r20um":               (264, 150),
    "fig_rankbar_de":                (306, 140),
    "fig_rankbar_specificity":       (306, 140),
    "fig1_per_dataset_cumulative":      (338, 170),
    "fig_st_ratio_linghua":          (440, 170),
    "fig_st_enrichment_linghua":     (440, 170),
    "fig_gain_vs_difficulty_combined": (170, 176),
}


def _save_maybe_exact(fig, name):
    """Route to _save_exact when `name` has a registered exact size,
    else fall back to the tight-bbox `_save`. Lets loop bodies stay simple
    while still honoring exact sizes for the listed panels.
    """
    if _layout_key(name) in EXACT_SIZES_PT:
        w_pt, h_pt = EXACT_SIZES_PT[_layout_key(name)]
        _save_exact(fig, name, w_pt, h_pt)
    else:
        _save(fig, name)


# An exact-size panel is drawn on a wider native canvas and scaled down to its
# EXACT_SIZES_PT box; `page_type` sets the text rcParams so tick labels, axis
# labels, titles and legends print at the shared TYPE_PT sizes
# (ebbf_analysis.figures.output). Text drawn with an explicit fontsize (bar and
# cell values, stars) is unchanged.
def page_type(name, native_w_pt):
    """rc context for building panel `name` on a `native_w_pt`-wide canvas.
    Panels without an exact size are saved unscaled and get no change."""
    if _layout_key(name) not in EXACT_SIZES_PT:
        return nullcontext()
    return _page_type_rc(native_w_pt / EXACT_SIZES_PT[_layout_key(name)][0])


# -----------------------------------------------------------------------------
# Method-matching helpers, shared across sections. Both the benchmark and
# the lung-cohort sections key off these to filter long-form frames by (method,
# version).
# -----------------------------------------------------------------------------

def _method_version_mask(df, method, version):
    """Boolean mask for (method, version) rows. Handles None/NaN in version
    correctly -- pandas `col == None` is always False, and parquet may
    round-trip None to NaN, so neither naive equality nor `pd.isna` alone
    is sufficient when method has no version.
    """
    m = (df['method'] == method)
    if version is None:
        m = m & df['version'].isna()
    else:
        m = m & (df['version'] == version)
    return m


# -----------------------------------------------------------------------------
# Colorbar-label -> heatmap-title helpers.
# For the heatmap panels we move what would have been the colorbar label up
# onto the heatmap as its title. Raw (left) panels use the metric name as-is
# on a single line. Delta (right) panels use a two-line title of the form
#   Metric
#   (platform segmentation - Method)   or   (Method - platform segmentation)
# where the direction parenthetical is lifted straight from the registry's
# `cbar_delta` string so the two stay in sync.
# -----------------------------------------------------------------------------
import re as _re


def _delta_direction(cbar_delta):
    """Extract the trailing '(A - B)' direction parenthetical from a
    registry `cbar_delta` label (e.g. 'Δ DE concordance (Plat-Seg − Method)'
    -> '(Plat-Seg − Method)'). Returns '' if no parenthetical is present.
    """
    if not cbar_delta:
        return ''
    m = _re.search(r'\([^()]*\)\s*$', str(cbar_delta))
    return m.group(0).strip() if m else ''


def _delta_title(metric_title, cbar_delta):
    """Two-line delta-panel title: 'Metric\n(direction)'. Falls back to the
    metric title alone when no direction parenthetical is found.
    """
    direction = _delta_direction(cbar_delta)
    return f"{metric_title}\n{direction}" if direction else str(metric_title)


METHOD_DISPLAY_NAMES = {
    # Display-only remap. Canonical method keys -- METHODS, METHOD_COLORS,
    # data loaders, baseline lookups, and paired-test pivots -- are
    # UNCHANGED; only the rendered label is swapped. 'MM Segmentation' is
    # the platform's native segmentation baseline in the data.
    "MM Segmentation": "Platform segmentation",
}


def _method_label(method, version):
    """Display string for a method. The version is intentionally dropped from
    the display for benchmark figures -- the manuscript text is the right
    place to identify the version, not the legend.
    """
    return METHOD_DISPLAY_NAMES.get(method, method)

# %% [markdown]
# # Section 1 — Benchmark figures (Fig. 2a-d, g-i)

# %% [markdown]
# # Benchmark figures — combined
#
# Four metrics, drawn in several views (the panels in the paper are the normalized
# contamination bars, Fig. 2a,c; the enrichment and ratio heatmaps, Fig. 2b,d; the rank
# bars, Fig. 2g,h; and the combined gain-vs-difficulty panel, Fig. 2i):
#
# - **Bar plots** (contamination_enrichment, contamination_to_marker_ratio): one group per dataset, bars colored by method, mean across cell types.
# - **Box plots** (de_concordance, marker_specificity): one group per dataset, boxes colored by method, full per-unit distribution shown, with paired Wilcoxon brackets EBB&Flow vs each baseline.
# - **Heatmaps** (all four metrics): cell-type × method, averaged across datasets, two-panel (raw + Δ vs platform segmentation). **Heatmaps are computed only on datasets where every method has data** so the per-cell-type breakdown is on equal footing across methods. With Segger absent on CosMx, this means heatmaps exclude the CosMx cohort by construction (bar/box plots still show all datasets).
# - **Gain-vs-difficulty** (de_concordance, marker_specificity): per-method LOWESS panels of (method − platform segmentation) vs platform segmentation, with a pointwise cross-dataset mean curve.
#
# **Cohort scope.** Lung-cohort datasets are excluded from this analysis.
#
# **Style.** Nature Biotech rcParams (8 pt Arial fallback chain, thin spines). Identical `METHODS`, `METHOD_COLORS`, and technology-axis machinery across all figure sets so the panels typeset uniformly. Method legends sit inside the plot at the most-empty corner (matplotlib `loc='best'`); the technology axis is annotated via background bands + a labeled bracket strip below the x-axis, not in the legend.
#
# **Cell layout:**
# - Setup: imports + font + rcParams
# - Config: `METHODS`, `DATASETS`, dataset-name prettification, technology axis, save helper
# - Metric registries: contamination metrics + DE/specificity metrics
# - Data loading: one long-form DataFrame per metric
# - Bar plots (contamination)
# - Normalized bar plots (contamination / platform segmentation)
# - Box plots (DE + specificity, with paired Wilcoxon)
# - Heatmaps (all four metrics, filtered to complete-method datasets)
# - Gain-vs-difficulty (DE + specificity)
#
# Re-running plotting cells does not re-hit disk — tweak colors, sizes, or layout without re-loading data.

# %% [markdown]
# ## Config
#
# `HEADLINE_VERSION` is the EBB&Flow release tag (`'v7'`); the other methods are unversioned.
#
# **Cohort exclusion.** `EXCLUDED` is set to all `LINGHUA_CANCERS` (the lung cohort); the remaining 13 datasets span Xenium 5K, CosMx 6K, CosMx WTx, MERFISH 2.0 and Atera.
#
# **Dataset labels.** `prettify_cancer` produces publication-ready labels by stripping the technology suffix (`_cosmx`, `_atera`, `_xenium`), replacing underscores with spaces, and uppercasing short codes (so `coad` → `COAD`, `coad_cosmx` → `COAD`, `P17_LUAD` → `P17 LUAD`). The technology is encoded separately on the x-axis via the bracket strip, so dropping it from the dataset label avoids redundancy.
#
# **Cohort & platform axis.** The cohort is `ALL_CANCERS` minus the lung cohort (set `INCLUDE_LINGHUA` in the config cell to add its 12 datasets). The technology axis is a fine-grained *platform* taxonomy defined in the config cell (`cancer2platform` / `PLATFORM_ORDER`): **Xenium 5K, CosMx 6K, CosMx WTx, MERFISH 2.0, Atera**.

# %%
# =============================================================================
# (0) Config
# =============================================================================

# Methods and their canonical versions for the benchmark. Platform segmentation and Proseg are
# version-less; Segger and EBB&Flow share a version axis because Segger is
# parameterized to match EBB&Flow's transcript counts (see
# analyses.contamination._VERSIONED_METHODS).
#
# Note: the version number is intentionally stripped from EBB&Flow's display
# label in `_method_label` below -- the figures should read as a
# method comparison, not a version sweep. The version is still tracked in
# the data ('version' column) and the cache keys so the underlying analysis
# is unambiguous.
HEADLINE_VERSION = FIGURE_VERSION
METHODS = [
    ("MM Segmentation", None),
    ("Proseg",          None),
    ("Segger",          None),
    ("EBB&Flow",        HEADLINE_VERSION),
]
METHOD_COLORS = {
    "MM Segmentation": "#d62728",
    "Proseg":          "#1f77b4",
    "Segger":          "#2ca02c",
    "Segger (Old)":    "#2ca0ff",
    "EBB&Flow":        "#9467bd",
}
BASELINE_METHOD = "MM Segmentation"

# Minimum number of datasets a cell type must appear in to be shown in the
# per-cell-type x method heatmaps (Section 1 + Section 3 bleed).
# Rows for cell types present in fewer than this many distinct datasets are
# dropped, so every heatmap row is backed by >= this many datasets and the
# cross-method comparison isn't driven by one-off cell types. Set to 1 to
# disable the filter.
MIN_CELLTYPE_DATASETS = 3

# =============================================================================
# Platform (technology) taxonomy  --  finer-grained than the vendor level
# =============================================================================
#
# The figures need a *platform* axis that is finer than the vendor
# (xenium / cosmx / merfish / atera) and distinguishes panels
# on the same vendor -- CosMx 6K vs CosMx WTx are different chemistries with
# very different transcript budgets, so collapsing them into one "CosMx" band
# would hide the comparison the figure is meant to make.
#
# The same taxonomy is in `ebbf_analysis.registry` (`cancer2platform`,
# `PLATFORM_ORDER`); this local copy matches it.
#
# Assignment (per the cohort spec):
#   Xenium 5K   : SPATCH (coad, hcc, ov) + the lung cohort + cervical_xenium
#   CosMx 6K    : SPATCH_COSMX (coad_cosmx, hcc_cosmx, ov_cosmx)
#   CosMx WTx   : PUBLIC_COSMX (breast_cosmx, kidney_cosmx, pancreas_cosmx)
#   MERFISH 2.0 : PUBLIC_MERFISH (breast_merfish, colon_merfish)
#   Atera       : cervical_atera
#
# Ordering keeps the two CosMx variants adjacent so the eye groups them; edit
# PLATFORM_ORDER to reorder the bands (e.g. put Atera next to Xenium).

PLATFORM_XENIUM_5K = "xenium_5k"
PLATFORM_COSMX_6K  = "cosmx_6k"
PLATFORM_COSMX_WTX = "cosmx_wtx"
PLATFORM_MERFISH_2 = "merfish_2"
PLATFORM_ATERA     = "atera"

PLATFORM_ORDER = (
    PLATFORM_XENIUM_5K,
    PLATFORM_COSMX_6K,
    PLATFORM_COSMX_WTX,
    PLATFORM_MERFISH_2,
    PLATFORM_ATERA,
)

# Membership is derived from the registry's cohort lists (not hard-coded per
# cancer) so that adding a cancer to one of those lists flows through
# automatically. The two cervical public_10x cancers are the only ones that
# must be named explicitly.
_PLATFORM_MEMBERS = {
    PLATFORM_XENIUM_5K: set(SPATCH_CANCERS) | set(LINGHUA_CANCERS) | {"cervical_xenium"},
    PLATFORM_COSMX_6K:  set(SPATCH_COSMX_CANCERS),
    PLATFORM_COSMX_WTX: set(PUBLIC_COSMX_CANCERS),
    PLATFORM_MERFISH_2: set(PUBLIC_MERFISH_CANCERS),
    PLATFORM_ATERA:     {"cervical_atera"},
}

# Invert to a cancer -> platform lookup, validating that the partition is
# exact against ALL_CANCERS. This fails loudly
# if a cancer is unmapped or double-mapped, rather than silently mis-coloring.
_CANCER_PLATFORM = {}
_dupes = []
for _plat, _members in _PLATFORM_MEMBERS.items():
    for _c in _members:
        if _c in _CANCER_PLATFORM:
            _dupes.append(_c)
        _CANCER_PLATFORM[_c] = _plat
if _dupes:
    raise ValueError(f"cancer(s) assigned to >1 platform: {sorted(set(_dupes))}")
_unmapped = [c for c in ALL_CANCERS if c not in _CANCER_PLATFORM]
if _unmapped:
    raise ValueError(
        f"No platform mapping for {_unmapped}. Add them to _PLATFORM_MEMBERS "
        f"(and, if a new public_10x cancer, name it explicitly)."
    )


def cancer2platform(cancer: str) -> str:
    """Fine-grained platform label for a cancer (see PLATFORM_ORDER)."""
    try:
        return _CANCER_PLATFORM[cancer]
    except KeyError:
        raise ValueError(
            f"No platform mapping for cancer={cancer!r}. "
            f"Add it to _PLATFORM_MEMBERS in this cell."
        )


def sort_cancers_by_platform(cancers, platform_order=PLATFORM_ORDER):
    """Stable-sort cancers so same-platform entries are contiguous, in
    PLATFORM_ORDER. Within a platform block the original relative order is
    preserved (so the ALL_CANCERS ordering carries through)."""
    rank = {p: i for i, p in enumerate(platform_order)}
    return sorted(cancers, key=lambda c: rank.get(cancer2platform(c), len(rank)))


# -----------------------------------------------------------------------------
# Cohort: ALL_CANCERS minus the lung cohort. Set INCLUDE_LINGHUA to True to
# add the 12 lung-cohort datasets to the grouped bar/box panels. They are
# excluded by default because they have their own Section 2, and including all
# 12 makes the x-axis wide (25 groups vs 13). Sorted by
# platform so the band strip below the x-axis reads as contiguous
# Xenium 5K / CosMx 6K / CosMx WTx / MERFISH 2.0 / Atera blocks.
INCLUDE_LINGHUA = False
_EXCLUDED = set() if INCLUDE_LINGHUA else set(LINGHUA_CANCERS)
DATASETS = [c for c in ALL_CANCERS if c not in _EXCLUDED]
DATASETS = sort_cancers_by_platform(DATASETS)

# -----------------------------------------------------------------------------
# Dataset label prettification.
#
# The figures need publication-ready dataset labels. Three transforms:
#   1. Strip technology suffix (_cosmx, _atera, _xenium, _merfish): the
#      platform is encoded separately via the bracket strip below the x-axis,
#      so repeating it in the dataset label is redundant.
#   2. Replace underscores with spaces.
#   3. Uppercase short all-lowercase codes (<=5 chars after suffix stripping)
#      and title-case longer all-lowercase codes. So `coad` -> `COAD`
#      (TCGA-style abbreviation) and `cervical` -> `Cervical` (English word).
#      Mixed-case PUBLIC_10x patient labels (`P17_LUAD` -> `P17 LUAD`)
#      pass through unchanged because they're not all-lowercase.
#
# DATASET_LABEL_OVERRIDES is the authoritative per-dataset label table for the
# benchmark cohort (everything but the lung cohort): every dataset is listed explicitly so the manuscript
# label for each panel is auditable in one place rather than inferred from the
# <=5-char casing heuristic below. The heuristic still runs as a fallback for
# any code not listed here (e.g. lung-cohort patient IDs when INCLUDE_LINGHUA=True),
# but for the benchmark cohort the mapping is not left to chance.
#
# Convention: tumors get their TCGA-style abbreviation (COAD, HCC, OV, BRCA,
# CESC) or the standard clinical code (ccRCC). The same tumor type profiled on
# more than one platform (e.g. breast on CosMx WTx and MERFISH 2.0) shares one
# label so the reader groups them by biology, not by assay. `pancreas_cosmx` is
# the one exception: it is NORMAL pancreas (healthy tissue, not a tumor), so it
# keeps a plain-tissue label ("Pancreas") rather than a cancer code -- do not
# "correct" it to PAAD/PDAC.
#
# Keep this in sync with `ebbf_analysis.registry.DATASET_LABEL_OVERRIDES`; the bleed section
# (Section 3) reuses this exact table via `prettify_cancer`, so both figure
# families label identically.
# -----------------------------------------------------------------------------

TECH_SUFFIXES = ('_cosmx', '_atera', '_xenium', '_merfish')

# Explicit label overrides, applied (raw-code keyed) before prettify_cancer's
# suffix-strip/casing rules. Grouped by platform, in PLATFORM_ORDER.
DATASET_LABEL_OVERRIDES = {
    # --- Xenium 5K ---
    "coad":            "COAD",     # colon adenocarcinoma
    "hcc":             "HCC",      # hepatocellular carcinoma
    "ov":              "OV",       # (high-grade serous) ovarian cancer
    "cervical_xenium": "CESC",     # cervical squamous cell carcinoma
    # --- CosMx 6K (same three SPATCH tumors, CosMx chemistry) ---
    "coad_cosmx":      "COAD",
    "hcc_cosmx":       "HCC",
    "ov_cosmx":        "OV",
    # --- CosMx WTx (public Bruker cohorts) ---
    "breast_cosmx":    "BRCA",     # breast invasive carcinoma
    "kidney_cosmx":    "ccRCC",    # clear cell renal cell carcinoma
    "pancreas_cosmx":  "Pancreas", # NORMAL pancreas -- healthy tissue, not a
                                   # tumor; keeps a tissue label, not a code.
    # --- MERFISH 2.0 (public Vizgen cohorts) ---
    "breast_merfish":  "BRCA",     # shares the breast label with breast_cosmx
    "colon_merfish":   "COAD",     # colon adenocarcinoma; matches the coad label
    # --- Atera ---
    "cervical_atera":  "CESC",     # cervical squamous cell carcinoma
}

def prettify_cancer(code):
    """Publication-ready label for a cancer dataset code.

    Examples
    --------
    >>> prettify_cancer('coad')
    'COAD'
    >>> prettify_cancer('coad_cosmx')
    'COAD'
    >>> prettify_cancer('cervical_atera')
    'Cervical'
    >>> prettify_cancer('breast_merfish')
    'Breast'
    >>> prettify_cancer('P17_LUAD')
    'P17 LUAD'
    """
    if code in DATASET_LABEL_OVERRIDES:
        return DATASET_LABEL_OVERRIDES[code]
    s = code
    for suf in TECH_SUFFIXES:
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
            break
    s = s.replace('_', ' ')
    # Casing rules: only act on all-lowercase strings, to avoid clobbering
    # mixed-case patient IDs in PUBLIC_10x (P17 LUAD, etc.).
    #   - short all-lowercase (<=5 chars): uppercase  (coad -> COAD, hcc -> HCC)
    #     These are typically TCGA-style abbreviations.
    #   - longer all-lowercase: title-case            (cervical -> Cervical)
    # The 5-char threshold is the empirical cutoff between abbreviations
    # and full English words in the dataset codes used by this pipeline.
    if s.islower():
        s = s.upper() if len(s) <= 5 else s.title()
    return s

# Precompute the mapping so plotting helpers can do a cheap dict lookup and
# any per-cancer override is local to one place.
DATASET_LABELS = {c: prettify_cancer(c) for c in DATASETS}

# -----------------------------------------------------------------------------
# Platform axis: colors, ordering, and on-axes helpers used by all plot
# variants. Defined once and consumed by `_draw_technology_bands` so changing
# a platform color only touches one place.
# -----------------------------------------------------------------------------

# Platform fill colors. Chosen to be visually distinct from METHOD_COLORS
# while still being readable at very low alpha (the bands sit BEHIND the
# bars at alpha ~0.10). The two CosMx variants use adjacent warm tones so
# they read as a family; MERFISH gets a distinct magenta.
#   xenium 5k  -> teal      (cool, "default platform")
#   cosmx 6k   -> amber     (warm)
#   cosmx wtx  -> orange    (warm, CosMx family)
#   merfish 2  -> magenta   (distinct; avoids the method-purple of EBB&Flow)
#   atera      -> green     (neutral)
PLATFORM_COLORS = {
    PLATFORM_XENIUM_5K: "#1b9e9c",
    PLATFORM_COSMX_6K:  "#e6ab02",
    PLATFORM_COSMX_WTX: "#d95f02",
    PLATFORM_MERFISH_2: "#e7298a",
    PLATFORM_ATERA:     "#66a61e",
}
# Pretty-print labels for the bracket strip below the x-axis.
PLATFORM_DISPLAY_NAMES = {
    PLATFORM_XENIUM_5K: "Xenium 5K",
    PLATFORM_COSMX_6K:  "CosMx 6K",
    PLATFORM_COSMX_WTX: "CosMx WTx",
    PLATFORM_MERFISH_2: "MERFISH 2.0",
    PLATFORM_ATERA:     "Atera",
}

# The bleed small-multiples helpers (Section 3) read TECH_COLORS /
# TECH_DISPLAY_NAMES; point those names at the platform dicts.
TECH_COLORS = PLATFORM_COLORS
TECH_DISPLAY_NAMES = PLATFORM_DISPLAY_NAMES

# Background-band alpha. 0.10 is the sweet spot empirically; pushing past
# 0.18 starts to bleed into the bar colors at the saturated end.
TECH_BAND_ALPHA = 0.10

# Inter-platform spacing multiplier between same-platform and platform-boundary
# group gaps. 2.0 is enough spacing for the eye to register the boundary
# without the figure expanding much in width.
TECH_BLOCK_GAP_SCALE = 1.25

# Within-platform-block spacing between adjacent datasets, in x-data units.
# 1.0 packs groups so bars nearly touch; >1.0 opens a gap between
# datasets. The inter-platform gap is DATASET_STEP * TECH_BLOCK_GAP_SCALE.
DATASET_STEP = 1.28

# Fixed outer x-padding (x-data units) beyond the outermost bar edges.
# Replaces matplotlib's default data margins so widening DATASET_STEP
# eats the far-left/far-right whitespace instead of re-inflating it.
OUTER_PAD = 0.12

# X-tick label padding, in points. Default matplotlib value is 4, which puts
# the top of a rotated label flush against the axis spine. 8 pt gives a
# clean visual gap below the spine without wasting vertical space.
# Applied uniformly across all single- and multi-panel plots so the tick
# label clearance matches when figures are placed side-by-side in a panel.
# Note: the platform bracket strip is positioned by measuring the
# rendered bbox of the tick labels (see _draw_technology_bands), so
# increasing this value automatically pushes the bracket strip down too --
# no separate adjustment needed there.
TICK_LABEL_PAD_PT = 8

def _technology_blocks(datasets_order):
    """Group a dataset order list into contiguous platform runs.

    Returns a list of (platform, [datasets_in_block]) tuples preserving
    the order of `datasets_order`.
    """
    blocks = []
    cur_tech, cur_block = None, []
    for ds in datasets_order:
        tech = cancer2platform(ds)
        if tech != cur_tech:
            if cur_block:
                blocks.append((cur_tech, cur_block))
            cur_tech, cur_block = tech, [ds]
        else:
            cur_block.append(ds)
    if cur_block:
        blocks.append((cur_tech, cur_block))
    return blocks

def _draw_technology_bands(ax, x_centers, datasets_order,
                            band_alpha=TECH_BAND_ALPHA,
                            draw_bracket=True,
                            bracket_thickness_pt=3.0,
                            bracket_label_pad_pt=2.5,
                            tick_label_clearance_pt=4.0):
    """Render the platform-band background and labeled bracket strip.

    The bracket is positioned dynamically by measuring the rendered extent
    of the rotated x-tick labels (necessary because rotation angle and label
    lengths vary, so a fixed offset would clip on long names or float
    far above short ones).
    """
    x_centers = np.asarray(x_centers, dtype=float)
    blocks = _technology_blocks(datasets_order)
    n_total = len(datasets_order)

    # --- background bands ------------------------------------------------
    ymin, ymax = ax.get_ylim()
    cursor = 0
    for tech, block_datasets in blocks:
        block_size = len(block_datasets)
        block_centers = x_centers[cursor:cursor + block_size]
        if block_size > 1:
            inner_step = float(np.diff(block_centers).mean())
        elif n_total > 1:
            inner_step = float(np.diff(x_centers).mean())
        else:
            inner_step = 1.0
        left = block_centers[0] - inner_step / 2
        right = block_centers[-1] + inner_step / 2
        ax.axvspan(left, right, facecolor=PLATFORM_COLORS[tech],
                   alpha=band_alpha, zorder=0, lw=0)
        cursor += block_size

    # Re-assert ylim because axvspan can occasionally nudge it.
    ax.set_ylim(ymin, ymax)

    # --- bracket strip + label -------------------------------------------
    if not draw_bracket:
        return

    fig = ax.figure
    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()
    # Walk every tick label and take the most-bottom display-y so the bracket
    # clears the descenders on the longest rotated label.
    label_y_displays = []
    for tick_label in ax.get_xticklabels():
        if not tick_label.get_visible():
            continue
        bbox = tick_label.get_window_extent(renderer=renderer)
        label_y_displays.append(bbox.y0)
    if label_y_displays:
        lowest_label_y_display = min(label_y_displays)
    else:
        lowest_label_y_display = ax.transAxes.transform((0.5, 0.0))[1]

    # The strip is placed in points below the axes bottom (x in data units), so
    # it keeps its distance from the tick labels when tight_layout resizes the
    # axes or _save_exact reflows the figure height afterwards.
    ax_bottom = ax.get_window_extent(renderer=renderer).y0
    drop_pt = (ax_bottom - lowest_label_y_display) * 72.0 / fig.dpi
    bracket_y_pt = drop_pt + tick_label_clearance_pt + bracket_thickness_pt / 2
    label_y_pt = bracket_y_pt + bracket_thickness_pt / 2 + bracket_label_pad_pt

    def _below_axes(pt):
        return ax.get_xaxis_transform() + mtransforms.ScaledTranslation(
            0, -pt / 72.0, fig.dpi_scale_trans)

    cursor = 0
    labels = []
    for tech, block_datasets in blocks:
        block_size = len(block_datasets)
        block_centers = x_centers[cursor:cursor + block_size]
        if block_size > 1:
            inner_step = float(np.diff(block_centers).mean())
        elif len(x_centers) > 1:
            inner_step = float(np.diff(x_centers).mean())
        else:
            inner_step = 1.0
        left = block_centers[0] - inner_step * 0.35
        right = block_centers[-1] + inner_step * 0.35
        ax.plot([left, right], [0, 0], transform=_below_axes(bracket_y_pt),
                color=PLATFORM_COLORS[tech], lw=bracket_thickness_pt,
                solid_capstyle='butt', clip_on=False, zorder=5)
        labels.append(ax.text((left + right) / 2, 0,
                              PLATFORM_DISPLAY_NAMES[tech],
                              transform=_below_axes(label_y_pt),
                              ha='center', va='top',
                              color=PLATFORM_COLORS[tech],
                              fontsize=mpl.rcParams['axes.labelsize'],
                              fontweight='bold',
                              clip_on=False))
        cursor += block_size

    # Of two neighboring names that would touch (e.g. "MERFISH 2.0" next to
    # "Atera" on the narrower rank-bar axis), the wider one is broken at its
    # last space. Callers lay the axes out before this, so widths are final.
    gap_px = 0.5 * mpl.rcParams['axes.labelsize'] * fig.dpi / 72.0
    for a, b in zip(labels, labels[1:]):
        if (a.get_window_extent(renderer=renderer).x1 + gap_px
                > b.get_window_extent(renderer=renderer).x0):
            wrappable = [t for t in (a, b)
                         if ' ' in t.get_text() and '\n' not in t.get_text()]
            if wrappable:
                t = max(wrappable, key=lambda t: t.get_window_extent(renderer=renderer).width)
                t.set_text('\n'.join(t.get_text().rsplit(' ', 1)))

def _x_positions_with_tech_gaps(datasets_order, base_step=1.0,
                                 tech_gap_scale=TECH_BLOCK_GAP_SCALE):
    """Return x-positions for `datasets_order` with enlarged gaps between
    platform blocks. Within a platform block, datasets are spaced by
    `base_step`; between blocks the spacing is `base_step * tech_gap_scale`.
    """
    positions = []
    x = 0.0
    prev_tech = None
    for ds in datasets_order:
        tech = cancer2platform(ds)
        if prev_tech is None:
            positions.append(x)
        elif tech != prev_tech:
            x += base_step * tech_gap_scale
            positions.append(x)
        else:
            x += base_step
            positions.append(x)
        prev_tech = tech
    return np.asarray(positions, dtype=float)

def _method_version_mask(df, method, version):
    """Boolean mask for (method, version) rows. Handles None/NaN in version
    correctly -- pandas `col == None` is always False, and parquet may
    round-trip None to NaN, so neither naive equality nor `pd.isna` alone
    is sufficient when method has no version.
    """
    m = (df['method'] == method)
    if version is None:
        m = m & df['version'].isna()
    else:
        m = m & (df['version'] == version)
    return m

METHOD_DISPLAY_NAMES = {
    # Display-only remap. Canonical method keys -- METHODS, METHOD_COLORS,
    # data loaders, baseline lookups, and paired-test pivots -- are
    # UNCHANGED; only the rendered label is swapped. 'MM Segmentation' is
    # the platform's native segmentation baseline in the data.
    "MM Segmentation": "Platform segmentation",
}


def _method_label(method, version):
    """Display string for a method (the version is not shown; it is still
    tracked in the frame's 'version' column and in `_method_version_mask`)."""
    return METHOD_DISPLAY_NAMES.get(method, method)

# %% [markdown]
# ## Metric registries
#
# Two registries:
#
# - `CONT_METRICS` (contamination_enrichment, contamination_to_marker_ratio): lower-is-better, raw heatmap panel uses `Reds`. Bar plot view.
# - `DE_METRICS` (de_concordance, marker_specificity): higher-is-better, raw heatmap panel uses `Blues`. Box plot view with paired Wilcoxon.
#
# Both registries feed the same heatmap renderer, which reads `higher_is_better` and `raw_cmap` to drive the colormap and sign convention. **Universal rule across panels: red = worse, blue = better** on the Δ panel of every heatmap, regardless of which way the underlying metric points.

# %%
# =============================================================================
# Metric registries
# =============================================================================
#
# Two separate registries because the contamination and DE/specificity
# metrics differ in three ways:
#   - direction (lower-is-better vs higher-is-better) -> different raw cmap
#     and different delta sign convention
#   - default view (bar plot of per-dataset means vs per-unit box plot with paired
#     Wilcoxon) -> different plotting helper
#   - heatmap aggregation (per-cell-type only for contamination; per-cell-type
#     or per-pair for DE) -> different `row_col` / `heatmap_aggregation`
#
# Keeping them separate keeps each render loop short and avoids a flag-soup
# config block. The heatmap helper (`_plot_heatmap_with_delta`) is shared and
# parameterized off these registries.

# Contamination metrics: lower-is-better, bar plot view.
CONT_METRICS = {
    'contamination_enrichment': {
        'value_col':           'enrichment_rate',
        'loader':              contamination_enrichment,
        'row_col':             'cell_type',
        'heatmap_aggregation': 'identity',
        'higher_is_better':    False,
        'unit':                'contamination rate',
        'title':               'Contamination enrichment',
        'raw_cmap':            'Reds',
        'cbar_raw':            'Contamination enrichment',
        'cbar_delta':          'Δ contamination enrichment (Method − Plat-Seg)',
    },
    'contamination_to_marker_ratio': {
        'value_col':           'ratio',
        'loader':              contamination_to_marker_ratio,
        'row_col':             'cell_type',
        'heatmap_aggregation': 'identity',
        'higher_is_better':    False,
        'unit':                'contamination-to-marker ratio',
        'title':               'Contamination-to-marker ratio',
        'raw_cmap':            'Reds',
        'cbar_raw':            'Contamination-to-marker ratio',
        'cbar_delta':          'Δ contamination-to-marker ratio (Method − Plat-Seg)',
    },
}

# DE / specificity metrics: higher-is-better, box plot view with paired
# Wilcoxon. heatmap_aggregation = 'pair_marginal' for DE collapses ~100
# pair-rows into ~14 cell-type marginal rows so the heatmap fits on a page.
# 'identity' for marker specificity because rows are already cell types.
# pair_cols is the unit for paired Wilcoxon (pair for DE; (cell_type, marker)
# for specificity).
DE_METRICS = {
    'de_concordance': {
        'value_col':           'spearman',
        'loader':              de_concordance,
        'row_col':             'pair',
        'heatmap_aggregation': 'pair_marginal',
        'pair_cols':           ['pair'],
        'higher_is_better':    True,
        'unit':                'DE concordance',
        'title':               'DE concordance',
        'raw_cmap':            'Blues',
        'cbar_raw':            'DE concordance (Spearman ρ)',
        'cbar_delta':          'Δ DE concordance (Plat-Seg − Method)',
    },
    'marker_specificity': {
        'value_col':           'specificity',
        'loader':              marker_specificity,
        'row_col':             'cell_type',
        'heatmap_aggregation': 'identity',
        'pair_cols':           ['cell_type', 'marker'],
        'higher_is_better':    True,
        'unit':                'marker specificity',
        'title':               'Marker specificity',
        'raw_cmap':            'Blues',
        'cbar_raw':            'Marker specificity',
        'cbar_delta':          'Δ marker specificity (Plat-Seg − Method)',
    },
}

# Union for any code that wants to iterate across all four metrics.
ALL_METRICS = {**CONT_METRICS, **DE_METRICS}

# %% [markdown]
# ## Load long-form data
#
# One concatenated frame per metric, across all `(cancer, method, version)` combinations in `DATASETS × METHODS`. All four caches are read through here — if any are missing, the call triggers the full `compute_all_metrics` pass for that cancer/method/version.
#
# **Loader contract.** `de_concordance` doesn't take `include_scrna` (it *is* a comparison against scRNAseq). The other three accept it; we pass `include_scrna=False` so the figures are spatial-methods-only.

# %%
# =============================================================================
# (1) Load long-form data across all (dataset, method, metric)
# =============================================================================
#
# Per-(cancer, method, version) frames are concatenated. The `cancer`,
# `method`, `version` columns are re-asserted on each frame to guard against
# future schema drift in the cache layer.

def _loader_kwargs(metric_key):
    """Per-metric loader kwargs. de_concordance doesn't take include_scrna
    (it's a scRNAseq-comparison metric by construction); the other three do,
    and we want spatial methods only.
    """
    if metric_key == 'de_concordance':
        return {}
    return {'include_scrna': False}


def load_metric(metric_key, datasets, methods, recompute=False):
    """Concatenate per-(cancer, method) dataframes for one metric.

    Returns a long-form DataFrame with columns including at minimum
    {cancer, method, version, <row_col>, <value_col>}. Rows where the cache
    / load failed are logged to stderr and dropped.
    """
    meta = ALL_METRICS[metric_key]
    loader = meta['loader']
    extra_kwargs = _loader_kwargs(metric_key)
    frames = []
    for cancer in datasets:
        for (method, version) in methods:
            try:
                df = loader(
                    cancer=cancer, method=method, version=version,
                    recompute=recompute, **extra_kwargs,
                )
                if df is not None and not df.empty:
                    df = df.copy()
                    df['cancer'] = cancer
                    df['method'] = method
                    df['version'] = version
                    frames.append(df)
            except Exception as e:
                print(f"  !! {metric_key} {cancer} / {method} / {version}: {e}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


print("Loading data...")
data_by_metric = {}
for metric_key in ALL_METRICS:
    data_by_metric[metric_key] = load_metric(metric_key, DATASETS, METHODS)
    n = len(data_by_metric[metric_key])
    print(f"  {metric_key}: {n:,} rows")

# %% [markdown]
# ## Complete-method datasets
#
# Datasets where *every* method in `METHODS` produced data for *every* metric. With Segger absent on CosMx (the only method-platform gap in this benchmark), this set is exactly the non-CosMx datasets.
#
# Heatmaps use `HEATMAP_DATASETS` so the per-cell-type breakdown averages across the same datasets for every method. Bar / box plots use the full `DATASETS` so CosMx coverage stays visible (missing-method bars render as gaps).

# %%
# =============================================================================
# Complete-method datasets
# =============================================================================
#
# The per-cell-type heatmaps average across datasets. If a method is missing
# on a subset of datasets, the row mean for that method comes from a strictly
# different set of datasets than its peers -- so the per-cell-type comparison
# is confounded by dataset composition. We restrict the heatmap input to
# datasets where every method produced data for every metric, which makes
# the cross-method comparison apples-to-apples.
#
# With Segger absent on the CosMx cohort (cache files don't exist; see the
# `!! ... new_segger/<cancer>/adata.h5ad / No such file or directory` errors
# in the load step), this filter drops all CosMx datasets from the heatmaps.
# Bar and box plots are not affected and continue to show the CosMx cohort
# with missing-method bars rendered as gaps -- that's the right call for
# those views because the per-dataset comparison is already self-contained
# within a column / box group.

def complete_method_datasets(data_by_metric, methods, datasets):
    """Return the subset of `datasets` for which every (metric, method)
    pair has at least one row.

    A dataset is 'complete' iff, for every metric in `data_by_metric` and
    every (method, version) tuple in `methods`, the metric's long-form
    frame contains at least one row for that (cancer, method, version).
    Empty frames (failed metric loads) flag every dataset as incomplete
    for that metric, which propagates correctly.
    """
    complete = set(datasets)
    for metric_key, df in data_by_metric.items():
        if df.empty:
            return []
        for (method, version) in methods:
            mask = _method_version_mask(df, method, version)
            cancers_with_data = set(df.loc[mask, 'cancer'].unique())
            complete &= cancers_with_data
    # Preserve technology-sorted order from the original list.
    return [c for c in datasets if c in complete]


HEATMAP_DATASETS = complete_method_datasets(data_by_metric, METHODS, DATASETS)
print(f"Heatmap dataset set (all methods complete): {len(HEATMAP_DATASETS)} / "
      f"{len(DATASETS)} datasets")
print("  included: ", [DATASET_LABELS[c] for c in HEATMAP_DATASETS])
print("  excluded: ", [DATASET_LABELS[c] for c in DATASETS
                       if c not in HEATMAP_DATASETS])

# %% [markdown]
# ## Grouped bar plots — contamination
#
# One group per dataset, bars colored by method, mean across cell types. No common/rare split, no significance markers.
#
# **Technology annotation.** Datasets are sorted by imaging technology so the bracket strip below the x-axis reads as contiguous Xenium / CosMx / Atera blocks. Background bands behind the bars and a labeled colored bracket below the tick labels encode the platform; the legend stays method-only and sits inside the plot at the most-empty corner.

# %%
# =============================================================================
# (2-3) Grouped bar plot: contamination metrics
# =============================================================================
#
# Per-bar value: mean across cell types within a (cancer, method).
#
# Technology axis: datasets are pre-sorted by technology (see DATASETS
# construction above), background bands and a labeled bracket strip below
# the tick labels encode the platform. Group spacing is enlarged between
# tech blocks so boundaries pop on monochrome printouts.
#
# Legend: method-only (no technology entries), inside the plot at the
# best-fit corner via matplotlib's `loc='best'`.

def _dataset_method_aggregate(df, value_col):
    """Mean across cell types per (cancer, method, version). Mean (not median).
    """
    if df.empty:
        return pd.DataFrame()
    return (df.groupby(['cancer', 'method', 'version'], dropna=False)
              [value_col].mean().reset_index())


def grouped_bar_plot(df, metric_key, datasets_order=None,
                     methods_order=None, figsize=None,
                     annotate_technology=True):
    """Grouped bar plot, one group per dataset, bars colored by method.

    Mean across cell types per (dataset, method). No significance markers.

    Legend: method-only, placed inside the plot at the best-empty corner via
    matplotlib `loc='best'`. The technology axis is encoded on the x-axis
    via the bracket strip; the legend does NOT include technology entries.
    """
    meta = CONT_METRICS[metric_key]
    value_col = meta['value_col']
    if methods_order is None:
        methods_order = list(METHODS)
    if datasets_order is None:
        datasets_order = list(DATASETS)

    agg = _dataset_method_aggregate(df, value_col)
    if agg.empty:
        print(f"  !! no data for {metric_key} bar plot")
        return None

    if annotate_technology:
        x_centers = _x_positions_with_tech_gaps(datasets_order,
                                                base_step=DATASET_STEP)
    else:
        x_centers = np.arange(len(datasets_order), dtype=float)

    n_ds = len(datasets_order)
    span = float(x_centers[-1] - x_centers[0]) if n_ds > 1 else 1.0
    if figsize is None:
        # Native working size at the target bar AR (338x144 pt) scaled to the
        # reference font proportion; _save_exact vector-scales to the box.
        figsize = (723 / 72.0, 308 / 72.0)
    fig, ax = plt.subplots(figsize=figsize)

    n_methods = len(methods_order)
    group_width = 0.92
    bar_width = group_width / n_methods

    for k, (method, version) in enumerate(methods_order):
        offset = (k - (n_methods - 1) / 2) * bar_width
        heights = []
        for ds in datasets_order:
            row = agg[(agg['cancer'] == ds)
                      & _method_version_mask(agg, method, version)]
            heights.append(float(row[value_col].iloc[0])
                           if not row.empty else np.nan)
        label = _method_label(method, version)
        ax.bar(x_centers + offset, heights, bar_width,
               color=METHOD_COLORS[method],
               edgecolor='black', linewidth=0.4,
               label=label, zorder=3)

    ax.set_xticks(x_centers)
    # Clip the far-left/far-right whitespace to a small fixed pad (in x-data
    # units) beyond the outermost bar edges, rather than matplotlib's default
    # data margins. Widening DATASET_STEP spreads the datasets; this keeps the
    # reclaimed space from re-inflating the outer margins.
    _half_group = group_width / 2.0
    ax.set_xlim(x_centers[0] - _half_group - OUTER_PAD,
                x_centers[-1] + _half_group + OUTER_PAD)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets_order],
                       rotation=35, ha='center', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    ax.set_ylabel(f"Mean {meta['unit']}")
    # No title: single-panel plots get their identity from the y-axis label;
    # the manuscript caption identifies the metric.
    ax.grid(axis='y', alpha=0.25, lw=0.4, zorder=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Tech bands + bracket strip. Drawn AFTER tick setup so the bracket
    # positioning can measure the rendered tick label extents.
    if annotate_technology:
        _draw_technology_bands(ax, x_centers, datasets_order)

    # Method-only legend, placed inside the plot at the best-fit corner.
    # `loc='best'` lets matplotlib pick the corner with the fewest data
    # collisions on a per-figure basis; with the bar plot's typical
    # right-side gap above the highest dataset bar, that usually resolves
    # to upper-right. Frame on (with a slight alpha) so the legend stays
    # legible if it overlaps any bars or bands.
    method_handles = [
        mpatches.Patch(facecolor=METHOD_COLORS[m], edgecolor='black',
                       label=_method_label(m, v))
        for (m, v) in methods_order
    ]
    ax.legend(handles=method_handles, loc='best',
              frameon=True, framealpha=0.9, fontsize=7,
              edgecolor='0.7', borderpad=0.4, handlelength=1.5)

    fig.tight_layout()
    return fig


for metric_key in CONT_METRICS:
    fig = grouped_bar_plot(data_by_metric[metric_key], metric_key,
                           datasets_order=DATASETS,
                           methods_order=METHODS)
    if fig is not None:
        short = ('enrichment' if metric_key == 'contamination_enrichment'
                 else 'ratio')
        _save_maybe_exact(fig, f"fig_bar_{short}")
        show_figures()

# %% [markdown]
# ## Normalized grouped bar plots (relative to platform segmentation)
#
# Same aggregation as the raw bar plots above, but each method's per-dataset value is divided by platform segmentation's value on the same dataset. Platform segmentation is therefore identically 1.0 across all datasets and serves as the visual baseline (dashed reference line at y=1). Datasets where platform segmentation's value is 0 or missing produce NaN ratios and render as gaps.

# %%
# =============================================================================
# (2b-3b) Normalized grouped bar plot: each method / platform segmentation per dataset
# =============================================================================

# Value-label styling for the normalized bars. Fontsize is in the NATIVE
# (pre-scale) units used throughout this script -- _save_exact scales the
# whole page uniformly, so this tracks the axis/tick fonts.
BAR_VALUE_FONTSIZE = 6.0
BAR_VALUE_FMT = '{:.2f}'
# Truncate the normalized-bar y-axis at this value to zoom into the ~1 region.
BAR_Y_CAP = 1.2
# Lower y-axis bound for the normalized bars. Together with BAR_Y_CAP this zooms
# into the [floor, cap] window around the y=1 reference. A bar whose top falls
# below the floor is clipped out of view; its value label is tucked just above
# the bottom spine (mirroring the top-cap handling) so no number is lost.
BAR_Y_FLOOR = 0.5
# Data-unit room reserved above a bar for its vertical value label. A bar
# taller than (BAR_Y_CAP - BAR_LABEL_RESERVE) has its label tucked just under
# the top spine instead of above the bar, so no label ever spills past the cap
# (or off the top of the axes when the bar itself is clipped by the cap).
BAR_LABEL_RESERVE = 0.09

def _normalize_to_baseline(agg, value_col, baseline_method):
    """Return a copy of `agg` with `value_col` divided by the baseline's value
    on the same dataset. Baseline rows themselves become exactly 1.0.
    Cancers without a baseline row map to NaN. Platform segmentation == 0 is replaced with NaN
    rather than producing inf, so the bar renders as a gap.
    """
    if agg.empty:
        return agg
    base = (agg[agg['method'] == baseline_method]
            .set_index('cancer')[value_col])
    out = agg.copy()
    base_per_row = out['cancer'].map(base)
    base_per_row = base_per_row.where(base_per_row != 0, np.nan)
    out[value_col] = out[value_col] / base_per_row
    return out


# Native canvas (pt) of the normalized bar panels; _save_exact scales it to
# EXACT_SIZES_PT, and page_type sizes the text for that scale.
BAR_NATIVE_PT = (723, 308)

# Method legend strip at the top of the bar and rank-bar panels: anchored just
# under the top edge, with tight_layout keeping the axes below
# LEGEND_RESERVE_TOP (figure fractions).
LEGEND_ANCHOR_Y = 0.99
LEGEND_RESERVE_TOP = 0.87


def grouped_bar_plot_normalized(df, metric_key, datasets_order=None,
                                methods_order=None, figsize=None,
                                annotate_technology=True):
    """Grouped bar plot in units of `method / BASELINE_METHOD` per dataset.
    Identical layout to `grouped_bar_plot`; only the y-values, y-axis label,
    and a dashed y=1 reference line differ.
    """
    meta = CONT_METRICS[metric_key]
    value_col = meta['value_col']
    if methods_order is None:
        methods_order = list(METHODS)
    if datasets_order is None:
        datasets_order = list(DATASETS)

    agg = _dataset_method_aggregate(df, value_col)
    if agg.empty:
        print(f"  !! no data for {metric_key} normalized bar plot")
        return None
    agg = _normalize_to_baseline(agg, value_col, BASELINE_METHOD)

    if annotate_technology:
        x_centers = _x_positions_with_tech_gaps(datasets_order,
                                                base_step=DATASET_STEP)
    else:
        x_centers = np.arange(len(datasets_order), dtype=float)

    n_ds = len(datasets_order)
    span = float(x_centers[-1] - x_centers[0]) if n_ds > 1 else 1.0
    if figsize is None:
        # Native working size at the TARGET aspect ratio (338x144 pt), scaled
        # up so fonts/lines sit in the reference proportion. _save_exact then
        # vector-scales this uniformly down to the 338x144 target box, so the
        # look is preserved exactly with no stretch.
        figsize = (BAR_NATIVE_PT[0] / 72.0, BAR_NATIVE_PT[1] / 72.0)
    fig, ax = plt.subplots(figsize=figsize)

    n_methods = len(methods_order)
    group_width = 0.92
    bar_width = group_width / n_methods

    for k, (method, version) in enumerate(methods_order):
        offset = (k - (n_methods - 1) / 2) * bar_width
        heights = []
        for ds in datasets_order:
            row = agg[(agg['cancer'] == ds)
                      & _method_version_mask(agg, method, version)]
            heights.append(float(row[value_col].iloc[0])
                           if not row.empty else np.nan)
        label = _method_label(method, version)
        bars = ax.bar(x_centers + offset, heights, bar_width,
                      color=METHOD_COLORS[method],
                      edgecolor='black', linewidth=0.4,
                      label=label, zorder=3)
        # Annotate each bar with its normalized value, EXCEPT the baseline
        # (platform segmentation): it is pinned to exactly 1.0 by construction and so
        # carries no information worth labeling. Labels are vertical
        # (rotation=90, default rotation_mode + ha='center' so they sit
        # centered just above the bar); NaN gaps (a method with no data on a
        # dataset) are left
        # unlabeled. Because the y-axis is truncated at BAR_Y_CAP, a bar whose
        # top (plus label) would exceed the cap gets its value tucked just
        # under the top spine -- with a light halo for contrast against the
        # bar -- so the number is never clipped or lost off the top.
        if method != BASELINE_METHOD:
            for _xc, _h in zip(np.asarray(x_centers) + offset, heights):
                if not np.isfinite(_h):
                    continue
                _txt = BAR_VALUE_FMT.format(_h)
                if _h > BAR_Y_CAP - BAR_LABEL_RESERVE:
                    # Bar clipped by the top cap: tuck the label just under the
                    # top spine so it is never clipped or lost off the top.
                    ax.annotate(_txt, xy=(_xc, BAR_Y_CAP), xytext=(0, -1.5),
                                textcoords='offset points',
                                rotation=90, ha='center', va='top',
                                fontsize=BAR_VALUE_FONTSIZE, zorder=5,
                                clip_on=False,
                                bbox=dict(boxstyle='round,pad=0.1',
                                          facecolor='white', alpha=0.7,
                                          edgecolor='none'))
                elif _h < BAR_Y_FLOOR:
                    # Bar top is below the y-floor, so the bar is clipped out of
                    # view. Anchor the label at the floor (just above the bottom
                    # spine, with a halo) so the value is still readable.
                    ax.annotate(_txt, xy=(_xc, BAR_Y_FLOOR), xytext=(0, 1.5),
                                textcoords='offset points',
                                rotation=90, ha='center', va='bottom',
                                fontsize=BAR_VALUE_FONTSIZE, zorder=5,
                                clip_on=False,
                                bbox=dict(boxstyle='round,pad=0.1',
                                          facecolor='white', alpha=0.7,
                                          edgecolor='none'))
                else:
                    # Normal case: label sits just above the bar top.
                    ax.annotate(_txt, xy=(_xc, _h), xytext=(0, 1.5),
                                textcoords='offset points',
                                rotation=90, ha='center', va='bottom',
                                fontsize=BAR_VALUE_FONTSIZE, zorder=4,
                                clip_on=False)

    # Truncate the y-axis to [BAR_Y_FLOOR, BAR_Y_CAP]. Normalized values
    # cluster near 1, so this window zooms into the region of interest; any bar
    # that exceeds the cap or falls below the floor is clipped but keeps its
    # value label (tucked under the top spine / above the bottom spine by the
    # labeling code above), so no information is lost.
    ax.set_ylim(BAR_Y_FLOOR, BAR_Y_CAP)

    # y=1 baseline reference at zorder=2 so it sits between tech bands and bars.
    ax.axhline(1.0, color='black', lw=0.6, ls='--', alpha=0.6, zorder=2)

    ax.set_xticks(x_centers)
    # Clip the far-left/far-right whitespace to a small fixed pad (in x-data
    # units) beyond the outermost bar edges, rather than matplotlib's default
    # data margins. Widening DATASET_STEP spreads the datasets; this keeps the
    # reclaimed space from re-inflating the outer margins.
    _half_group = group_width / 2.0
    ax.set_xlim(x_centers[0] - _half_group - OUTER_PAD,
                x_centers[-1] + _half_group + OUTER_PAD)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets_order],
                       rotation=35, ha='center', rotation_mode='default')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    # Y-label reads as a self-contained metric name (e.g. "Normalized
    # contamination enrichment") so a reader can interpret the plot without
    # a title.
    ax.set_ylabel(f"Normalized\n{meta['title'].lower()}")
    # No title: single-panel plot. The y-axis label and the y=1 reference
    # line together communicate the normalization; the caption documents
    # the baseline method.
    ax.grid(axis='y', alpha=0.25, lw=0.4, zorder=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if annotate_technology:
        # Final axes width first, so the strip's labels are checked for
        # collisions at the size they print.
        fig.tight_layout(rect=(0, 0, 1, LEGEND_RESERVE_TOP))
        _draw_technology_bands(ax, x_centers, datasets_order)

    # Legend placement: a horizontal strip in a RESERVED band at the TOP of
    # the figure, inside the media box. Rationale: normalized plots pin platform segmentation to
    # y=1 on every dataset and the other methods cluster in [0.8, 1.1], so the
    # body of the axes is exactly where every bar lives -- there is no empty
    # corner for an in-plot `loc='best'` legend to occupy without overlapping
    # data.
    #
    # `_save_exact` saves WITHOUT `bbox_inches="tight"` (it has to, to land on
    # an exact media box), so anything drawn outside the axes rectangle -- such
    # as a legend below the axes -- would be clipped away. Anchoring the legend
    # just under the top edge and reserving that band with
    # `tight_layout(rect=...)` keeps the whole legend inside the exact media
    # box; the axes shrink to make room.
    #
    # The dashed y=1 reference line and the tech bracket strip both live in the
    # axes body, so reserving space at the top disturbs neither.
    method_handles = [
        mpatches.Patch(facecolor=METHOD_COLORS[m], edgecolor='black',
                       label=_method_label(m, v))
        for (m, v) in methods_order
    ]
    fig.legend(handles=method_handles, loc='upper center',
               bbox_to_anchor=(0.5, LEGEND_ANCHOR_Y),
               ncol=len(method_handles), frameon=False,
               columnspacing=1.2, handlelength=1.4, handletextpad=0.5)

    # Reserve the top band for the legend so the bars never overlap it.
    fig.tight_layout(rect=(0, 0, 1, LEGEND_RESERVE_TOP))
    attach_data(fig, df[['cancer', 'method', meta['row_col'], value_col]], 'per_cell_type')
    attach_data(fig, agg.rename(columns={value_col: f'{value_col}_normalized'}), 'bars')
    return fig


for metric_key in CONT_METRICS:
    short = ('enrichment' if metric_key == 'contamination_enrichment'
             else 'ratio')
    name = f"fig_bar_{short}_normalized"
    with page_type(name, BAR_NATIVE_PT[0]):
        fig = grouped_bar_plot_normalized(data_by_metric[metric_key], metric_key,
                                          datasets_order=DATASETS,
                                          methods_order=METHODS)
        if fig is not None:
            _save_maybe_exact(fig, name)
    show_figures()

# %% [markdown]
# ## Grouped box plots — DE concordance + marker specificity
#
# Per-unit distributions per `(dataset, method)`: each box is the spread across cell-type pairs (DE) or `(cell_type, marker)` rows (marker specificity). Box body = 25–75 percentile, whiskers = 5–95, center line = median, jittered points overlaid so the per-dataset n is visible.
#
# **Significance brackets.** Within each dataset, paired Wilcoxon signed-rank tests EBB&Flow against each baseline. Pairing is by the metric's natural unit (`pair` for DE, `(cell_type, marker)` for specificity). The test is one-sided in the EBB&Flow > baseline direction since both metrics are higher-is-better. Stars: `*` p<0.05, `**` p<0.01, `***` p<0.001, `****` p<1e-4. **Red-colored stars** flag the inverse case (EBB&Flow significantly *worse* than that baseline in the tested direction). `ns` = not significant.

# %%
# =============================================================================
# (4-5) Grouped box plot: DE / specificity metrics
# =============================================================================
#
# One group per dataset, one box per method per group. Box body = 25-75
# percentiles, whiskers = 5-95, center line = median, jittered points
# overlaid so per-dataset n is visible.
#
# Brackets: paired Wilcoxon signed-rank, EBB&Flow vs each baseline, paired by
# METRICS[metric_key]['pair_cols']. One-sided alternative driven by
# `higher_is_better` ('greater' for these metrics). Stars colored red when
# the test came back significant in the OPPOSITE direction (EBB&Flow worse).
#
# Legend: method-only, inside the plot at the best-fit corner. Same
# `loc='best'` strategy as the contamination bar plots.

# -----------------------------------------------------------------------------
# Stats helpers
# -----------------------------------------------------------------------------

def _make_unit_column(df, pair_cols):
    """Build the unit string used for paired Wilcoxon. Single column ->
    passthrough; multi-column -> ' | '-joined string.
    """
    if len(pair_cols) == 1:
        return df[pair_cols[0]].astype(str)
    return df[pair_cols].astype(str).agg(' | '.join, axis=1)


def _wilcoxon_paired(values_a, values_b, alternative='greater'):
    """Paired Wilcoxon signed-rank, one-sided. Returns (n_paired, p).
    NaN-safe via row-wise mask. Returns p=NaN when n<5 or when scipy raises
    ValueError (e.g. all paired differences are zero).
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 5:
        return len(a), np.nan
    try:
        res = stats.wilcoxon(a, b, alternative=alternative,
                             zero_method='wilcox')
        return len(a), float(res.pvalue)
    except ValueError:
        return len(a), np.nan


def _p_to_stars(p):
    """Map p-value to (label, color). Red labels flag the case where the
    test is significant in the OPPOSITE direction (EBB&Flow worse).
    """
    if pd.isna(p):
        return 'ns', 'tab:gray'
    if p < 1e-4:  return '****', 'black'
    if p < 1e-3:  return '***',  'black'
    if p < 1e-2:  return '**',   'black'
    if p < 5e-2:  return '*',    'black'
    # Symmetric high-p tail: significant in the opposite direction
    if p > 1 - 1e-4: return '****', 'red'
    if p > 1 - 1e-3: return '***',  'red'
    if p > 1 - 1e-2: return '**',   'red'
    if p > 1 - 5e-2: return '*',    'red'
    return 'ns', 'tab:gray'


def _paired_wilcoxon_per_dataset(df, value_col, pair_cols, methods_order,
                                  alternative):
    """For each dataset, paired Wilcoxon vs. the LAST method in methods_order
    (the "chosen" method, EBB&Flow by convention).
    Returns {(cancer, baseline_method_label): p_value}.
    """
    chosen_method, chosen_version = methods_order[-1]
    chosen_label = _method_label(chosen_method, chosen_version)

    work = df.copy()
    work['method_label'] = [
        _method_label(m, v)
        for m, v in zip(work['method'], work['version'])
    ]
    work['unit'] = _make_unit_column(work, pair_cols)

    out = {}
    for cancer, grp in work.groupby('cancer'):
        pivot = grp.pivot_table(index='unit', columns='method_label',
                                 values=value_col, aggfunc='first')
        if chosen_label not in pivot.columns:
            continue
        for (m, v) in methods_order[:-1]:
            base_label = _method_label(m, v)
            if base_label not in pivot.columns:
                out[cancer, base_label] = np.nan
                continue
            sub = pivot[[chosen_label, base_label]].dropna()
            if sub.empty:
                out[cancer, base_label] = np.nan
                continue
            # NOTE: with version-less _method_label, platform segmentation/Proseg/Segger collide
            # only if they share a name -- which they don't. EBB&Flow's
            # versioned label collapses to 'EBB&Flow', still unique. Safe.
            _, p = _wilcoxon_paired(sub[chosen_label].values,
                                     sub[base_label].values,
                                     alternative=alternative)
            out[cancer, base_label] = p
    return out


# -----------------------------------------------------------------------------
# Box plot
# -----------------------------------------------------------------------------

def grouped_box_plot(df, metric_key, datasets_order=None,
                     methods_order=None, figsize=None, y_min=None,
                     box_width=0.35, box_pad=0.05, group_gap=0.40,
                     box_range=(25, 75), whisker_range=(5, 95),
                     center_stat='median',
                     show_points=True, point_size=6, point_alpha=0.55,
                     point_jitter=0.08,
                     bracket_height_pt=5, step_pt=14, text_pad_pt=3.5,
                     asterisk_drop_pt=2.5, bracket_fontsize=8,
                     bracket_color='k', bracket_linewidth=0.9,
                     annotate_technology=True,
                     tech_gap_scale=TECH_BLOCK_GAP_SCALE):
    """Grouped box plot with per-dataset paired Wilcoxon brackets.

    Box body = box_range percentiles (default 25-75), whiskers =
    whisker_range (default 5-95), center line = median.

    Brackets compare EBB&Flow to each baseline within each dataset using a
    one-sided paired Wilcoxon signed-rank test (paired by METRICS[
    metric_key]['pair_cols']). Stars are colored red when EBB&Flow is
    significantly WORSE in the tested direction.

    Legend: method-only, inside the plot at the best-fit corner.
    """
    meta = DE_METRICS[metric_key]
    value_col = meta['value_col']
    pair_cols = meta['pair_cols']
    higher_is_better = meta['higher_is_better']
    alternative = 'greater' if higher_is_better else 'less'

    if methods_order is None:
        methods_order = list(METHODS)
    if datasets_order is None:
        datasets_order = list(DATASETS)
    if df.empty:
        print(f"  !! no data for {metric_key} box plot")
        return None

    n_ds = len(datasets_order)
    n_tech_blocks = (len(_technology_blocks(datasets_order))
                     if annotate_technology else 1)
    n_inter_tech_gaps = max(0, n_tech_blocks - 1)
    if figsize is None:
        extra_w = 0.6 * group_gap * (tech_gap_scale - 1) * n_inter_tech_gaps
        width = max(6.0, 0.95 * n_ds + 2.5 + extra_w)
        height = 4.0 if n_ds <= 8 else 4.5
        if annotate_technology:
            height += 0.5
        figsize = (width, height)
    fig, ax = plt.subplots(figsize=figsize)

    # ---- Per (dataset, method) descriptive stats + raw values ----
    n_methods = len(methods_order)
    stats_dict = {}
    raw_values = {}
    for ds in datasets_order:
        sub = df[df['cancer'] == ds]
        for (m, v) in methods_order:
            mask = _method_version_mask(sub, m, v)
            vals = sub.loc[mask, value_col].dropna().values
            if len(vals) == 0:
                continue
            label = _method_label(m, v)
            center = (float(np.median(vals)) if center_stat == 'median'
                      else float(np.mean(vals)))
            stats_dict[ds, label] = {
                'center': center,
                'q_lo': float(np.percentile(vals, box_range[0])),
                'q_hi': float(np.percentile(vals, box_range[1])),
                'wlo':  float(np.percentile(vals, whisker_range[0])),
                'whi':  float(np.percentile(vals, whisker_range[1])),
                'n':    int(len(vals)),
            }
            raw_values[ds, label] = vals

    # ---- Paired Wilcoxon per dataset ----
    mw_lookup = _paired_wilcoxon_per_dataset(
        df, value_col, pair_cols, methods_order, alternative)

    # ---- Draw boxes (and optional points) ----
    rng = np.random.default_rng(0)
    offset = 0.0
    x_ticks = []
    all_pos = []
    method_labels_ordered = [_method_label(m, v) for (m, v) in methods_order]
    prev_tech = None

    for ds in datasets_order:
        if annotate_technology:
            cur_tech = cancer2platform(ds)
            if prev_tech is not None and cur_tech != prev_tech:
                offset += group_gap * (tech_gap_scale - 1)
            prev_tech = cur_tech

        pos_group = []
        for (m, v), label in zip(methods_order, method_labels_ordered):
            x_pos = offset + box_width
            pos_group.append(x_pos)
            offset += box_width + box_pad
            if (ds, label) not in stats_dict:
                continue
            s = stats_dict[ds, label]
            color = METHOD_COLORS[m]

            box = mpatches.Rectangle(
                (x_pos - box_width / 2, s['q_lo']),
                box_width, s['q_hi'] - s['q_lo'],
                facecolor=color, edgecolor='black', linewidth=0.6, zorder=2)
            ax.add_patch(box)
            ax.plot([x_pos, x_pos], [s['wlo'], s['q_lo']],
                    color='black', lw=0.7, zorder=1)
            ax.plot([x_pos, x_pos], [s['q_hi'], s['whi']],
                    color='black', lw=0.7, zorder=1)
            cap_half = box_width / 4
            ax.plot([x_pos - cap_half, x_pos + cap_half], [s['wlo'], s['wlo']],
                    color='black', lw=0.7, zorder=1)
            ax.plot([x_pos - cap_half, x_pos + cap_half], [s['whi'], s['whi']],
                    color='black', lw=0.7, zorder=1)
            ax.plot([x_pos - box_width / 2, x_pos + box_width / 2],
                    [s['center'], s['center']],
                    color='black', lw=1.2, zorder=3)

            if show_points:
                vals = raw_values[ds, label]
                jx = rng.uniform(-point_jitter, point_jitter, size=len(vals))
                ax.scatter(np.full(len(vals), x_pos) + jx, vals,
                           s=point_size, color=color, edgecolor='black',
                           linewidth=0.25, alpha=point_alpha, zorder=4)

        all_pos.append(pos_group)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap

    ax.set_xticks(x_ticks)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets_order],
                       rotation=35, ha='center', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    # Y-label is the metric name itself (e.g. "DE concordance") so the
    # plot is self-identifying without a title. The unit (Spearman rho /
    # specificity fraction) is implicit in the metric name and documented
    # in the caption.
    ax.set_ylabel(meta['title'])
    # No title: single-panel plot.
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ---- Bracket geometry (axes-height-aware, in points) ----
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height

    def _upper_ref(ds, label):
        if (ds, label) not in stats_dict:
            return None
        top = stats_dict[ds, label]['whi']
        if show_points:
            top = max(top, float(raw_values[ds, label].max()))
        return top

    upper = {k: stats_dict[k]['whi'] for k in stats_dict}
    if show_points:
        upper = {k: max(upper[k], float(raw_values[k].max())) for k in upper}
    ymax_data = max(upper.values()) if upper else 1.0

    if y_min is not None:
        ymin_cur = y_min
    else:
        lows = [s['wlo'] for s in stats_dict.values()]
        if show_points and raw_values:
            lows.append(min(float(v.min()) for v in raw_values.values()))
        ymin_cur, _ = ax.get_ylim()
        ymin_cur = min(ymin_cur, min(lows) if lows else 0.0)

    n_brackets = len(methods_order) - 1
    total_pt_needed = n_brackets * step_pt + bracket_height_pt + text_pad_pt + 12
    scale = total_pt_needed / ax_height_pt
    if scale < 0.9:
        y_max_new = (ymax_data - scale * ymin_cur) / (1 - scale)
        ax.set_ylim(ymin_cur, y_max_new)
    else:
        ax.set_ylim(ymin_cur, ymax_data + 0.15 * (ymax_data - ymin_cur))

    ymin_f, ymax_f = ax.get_ylim()
    data_range = ymax_f - ymin_f
    h = (bracket_height_pt / ax_height_pt) * data_range
    step = (step_pt / ax_height_pt) * data_range
    text_pad = (text_pad_pt / ax_height_pt) * data_range
    asterisk_drop = (asterisk_drop_pt / ax_height_pt) * data_range

    # ---- Draw brackets ----
    chosen_method, chosen_version = methods_order[-1]
    chosen_label = _method_label(chosen_method, chosen_version)

    for i, ds in enumerate(datasets_order):
        pos = all_pos[i]
        y = _upper_ref(ds, chosen_label)
        if y is None:
            continue
        x2 = pos[-1]
        for p_idx in range(len(methods_order) - 2, -1, -1):
            m_base, v_base = methods_order[p_idx]
            base_label = _method_label(m_base, v_base)
            x1 = pos[p_idx]
            y_other = _upper_ref(ds, base_label)
            if y_other is None:
                continue
            y = max(y, y_other) + step
            p = mw_lookup.get((ds, base_label), np.nan)
            if np.isnan(p):
                txt, color = 'ns', 'tab:gray'
            else:
                txt, color = _p_to_stars(p)
            cur_pad = text_pad - (asterisk_drop if '*' in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                    lw=bracket_linewidth, color=bracket_color)
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt, ha='center',
                    va='bottom', color=color, fontsize=bracket_fontsize)

    if annotate_technology:
        x_centers_arr = np.asarray(x_ticks, dtype=float)
        _draw_technology_bands(ax, x_centers_arr, datasets_order)

    # Method-only legend inside the plot at the best-fit corner.
    method_handles = [
        mpatches.Patch(facecolor=METHOD_COLORS[m], edgecolor='black',
                       label=_method_label(m, v))
        for (m, v) in methods_order
    ]
    ax.legend(handles=method_handles, loc='best',
              frameon=True, framealpha=0.9, fontsize=7,
              edgecolor='0.7', borderpad=0.4, handlelength=1.5)

    fig.tight_layout()
    return fig


# Per-metric y-min override. Defaults to None (matplotlib auto-fits to data).
BOX_Y_MIN = {
    'de_concordance':     None,
    'marker_specificity': None,
}

for metric_key in DE_METRICS:
    fig = grouped_box_plot(data_by_metric[metric_key], metric_key,
                           datasets_order=DATASETS,
                           methods_order=METHODS,
                           y_min=BOX_Y_MIN.get(metric_key))
    if fig is not None:
        short = ('de' if metric_key == 'de_concordance'
                 else 'specificity')
        _save(fig, f"fig_box_{short}")
        show_figures()

# %% [markdown]
# ## Grouped rank bar plots — DE concordance + marker specificity

# %%
# =============================================================================
# (4-5b) Grouped rank bar plot: DE / specificity metrics
# =============================================================================
#
# Companion view to the box plot above. Same x-axis structure (one group per
# dataset, one bar per method per group, technology bands + bracket strip),
# but instead of plotting the raw metric distribution we rank methods
# *within each paired unit* and plot the mean rank.
#
# Why this view in addition to the box plot:
# the box plot shows the absolute distribution of a metric per method, which
# can be dominated by a few units with very large or very small values and
# obscures the per-unit ordering of methods. Ranks are scale-free and
# match-aware: rank 1 always means "best on this unit among the methods
# being compared", regardless of the absolute Spearman ρ or specificity
# fraction on that unit. The bar plot of mean ranks therefore reads as
# "how often does each method win, and by how much".
#
# Ranking is per-dataset, restricted to the set of units where every plotted
# method has a value. This is the same apples-to-apples filter the box plot
# uses for its paired Wilcoxon: ranking on the union of units would let a
# method whose missing units happen to be the hard ones look artificially
# better. The n that goes into each dataset's ranking is the number of
# fully-paired units; it's tracked per-bar and is identical across methods
# within a dataset.
#
# CIs: percentile bootstrap (B=2000) over units. Each bootstrap iteration
# resamples units with replacement, recomputes per-method mean ranks, and
# we take the 2.5%/97.5% quantiles. Bootstrap is preferred to a parametric
# SEM-based interval here because mean ranks are bounded and integer-valued
# on a small support (n_methods possibilities), so a Gaussian approximation
# is not justified at small n.
#
# Brackets: identical statistical test as the box plot -- paired Wilcoxon
# signed-rank on the raw values, EBB&Flow vs each baseline, paired by the
# metric's pair_cols. We deliberately do NOT re-test on the ranks: doing
# so would (a) duplicate the same paired comparison from a less powerful
# rank-of-rank quantity, and (b) make the stars on this figure mean
# something different from the stars on the box plot. Using the same test
# means a reader can read the two figures together without recalibrating.

# -----------------------------------------------------------------------------
# Ranking + bootstrap CI helpers
# -----------------------------------------------------------------------------

def _per_unit_ranks_for_dataset(df_ds, value_col, pair_cols, methods_order,
                                 higher_is_better):
    """Rank methods within each fully-paired unit of one dataset.

    Returns a wide DataFrame indexed by unit, columns = method labels,
    values = rank (1 = best). Units with any missing method are dropped.
    Tied values get averaged ranks (pandas default for `method='average'`).
    """
    work = df_ds.copy()
    work['method_label'] = [
        _method_label(m, v)
        for m, v in zip(work['method'], work['version'])
    ]
    work['unit'] = _make_unit_column(work, pair_cols)

    method_labels = [_method_label(m, v) for (m, v) in methods_order]
    pivot = work.pivot_table(index='unit', columns='method_label',
                             values=value_col, aggfunc='first')
    # Restrict to the methods we're plotting (in order) and drop any unit
    # missing any of them. Without dropna here, ranks would be computed
    # over a per-unit-variable set of methods and would not be comparable
    # across methods.
    present = [m for m in method_labels if m in pivot.columns]
    pivot = pivot[present].dropna(how='any')
    if pivot.empty:
        return pivot

    # Rank methods within each unit (axis=1), then transform to a normalized
    # score in [0, 1] where 1 = best and 0 = worst.
    #
    # Transform: score = (n - r) / (n - 1), where n is the number of methods
    # present on THIS unit (i.e. pivot.shape[1] after dropna). Using per-unit
    # n -- rather than the global n_methods -- means a dataset where one
    # method is absent (e.g. Segger on CosMx, n=3) still anchors 1 = best
    # and 0 = worst, so the score is comparable across datasets with
    # different cohort sizes. method='average' averages tied ranks, which
    # propagates through the linear transform.
    #
    # ascending=False so the largest raw value (best, for higher-is-better)
    # gets rank 1, which the transform maps to score 1. For lower-is-better
    # metrics the rank direction flips but the score semantics stay the same
    # (best metric -> rank 1 -> score 1).
    #
    # Edge case: n == 1 (only one method present on the unit). Division by
    # n-1 would be undefined; we map the lone method to 1.0 (it trivially
    # wins). This case should be rare given the pivot.dropna upstream, but
    # is handled defensively.
    ascending = not higher_is_better
    ranks = pivot.rank(axis=1, method='average', ascending=ascending)
    n = ranks.shape[1]
    if n == 1:
        scores = ranks * 0 + 1.0
    else:
        scores = (n - ranks) / (n - 1)
    return scores


def _bootstrap_rank_ci(ranks_wide, n_boot=2000, ci=0.95, seed=0):
    """Percentile bootstrap CI for mean rank per method.

    ranks_wide: DataFrame, rows=units, cols=method labels, values=ranks.
    Returns (mean, lo, hi) dicts keyed by method label.
    """
    rng = np.random.default_rng(seed)
    n = len(ranks_wide)
    cols = list(ranks_wide.columns)
    arr = ranks_wide.values  # (n, n_methods)

    means = {c: float(np.mean(arr[:, j])) for j, c in enumerate(cols)}
    if n < 3:
        # CI undefined for trivial n; return point estimates.
        return means, {c: means[c] for c in cols}, {c: means[c] for c in cols}

    boot = np.empty((n_boot, arr.shape[1]), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = arr[idx].mean(axis=0)
    lo_q = (1 - ci) / 2
    hi_q = 1 - lo_q
    lo_arr = np.quantile(boot, lo_q, axis=0)
    hi_arr = np.quantile(boot, hi_q, axis=0)
    lo = {c: float(lo_arr[j]) for j, c in enumerate(cols)}
    hi = {c: float(hi_arr[j]) for j, c in enumerate(cols)}
    return means, lo, hi


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

# Native canvas (pt) of the rank-bar panels (see BAR_NATIVE_PT).
RANKBAR_NATIVE_PT = (756, 346)


def grouped_rank_bar_plot(df, metric_key, datasets_order=None,
                          methods_order=None, figsize=None,
                          bar_width=0.35, bar_pad=0.05, group_gap=0.40,
                          n_boot=2000, ci=0.95, seed=0,
                          bracket_height_pt=5, step_pt=14, text_pad_pt=3.5,
                          asterisk_drop_pt=2.5, bracket_fontsize=8,
                          bracket_color='k', bracket_linewidth=0.9,
                          show_n_annotation=False,
                          annotate_technology=True,
                          tech_gap_scale=TECH_BLOCK_GAP_SCALE):
    """Grouped bar plot of mean within-unit rank, per (dataset, method).

    Bar height = mean rank within the dataset's fully-paired unit set.
    Error bars = percentile bootstrap CI (default 95%) over units.
    Brackets = same paired Wilcoxon as the box plot for cross-figure
    consistency (see module docstring above).
    """
    meta = DE_METRICS[metric_key]
    value_col = meta['value_col']
    pair_cols = meta['pair_cols']
    higher_is_better = meta['higher_is_better']
    alternative = 'greater' if higher_is_better else 'less'

    if methods_order is None:
        methods_order = list(METHODS)
    if datasets_order is None:
        datasets_order = list(DATASETS)
    if df.empty:
        print(f"  !! no data for {metric_key} rank bar plot")
        return None

    n_ds = len(datasets_order)
    n_methods = len(methods_order)
    n_tech_blocks = (len(_technology_blocks(datasets_order))
                     if annotate_technology else 1)
    n_inter_tech_gaps = max(0, n_tech_blocks - 1)
    if figsize is None:
        # Native working size at the target rankbar AR (306x140 pt), scaled to
        # the reference font proportion; _save_exact vector-scales to the box.
        figsize = (RANKBAR_NATIVE_PT[0] / 72.0, RANKBAR_NATIVE_PT[1] / 72.0)
    fig, ax = plt.subplots(figsize=figsize)

    # ---- Per-dataset ranks + bootstrap CIs ----
    method_labels_ordered = [_method_label(m, v) for (m, v) in methods_order]
    per_ds_stats = {}   # ds -> {label: (mean, lo, hi)}
    per_ds_n_units = {}
    per_ds_ranks = {}
    for ds in datasets_order:
        sub = df[df['cancer'] == ds]
        if sub.empty:
            continue
        ranks = _per_unit_ranks_for_dataset(
            sub, value_col, pair_cols, methods_order, higher_is_better)
        if ranks.empty:
            continue
        per_ds_n_units[ds] = len(ranks)
        per_ds_ranks[ds] = ranks
        means, lo, hi = _bootstrap_rank_ci(
            ranks, n_boot=n_boot, ci=ci, seed=seed)
        per_ds_stats[ds] = (means, lo, hi)

    # ---- Paired Wilcoxon per dataset (same as box plot) ----
    mw_lookup = _paired_wilcoxon_per_dataset(
        df, value_col, pair_cols, methods_order, alternative)

    # ---- Draw bars + error bars ----
    offset = 0.0
    x_ticks = []
    all_pos = []   # list per-dataset of bar centers, in methods_order order
    prev_tech = None

    for ds in datasets_order:
        if annotate_technology:
            cur_tech = cancer2platform(ds)
            if prev_tech is not None and cur_tech != prev_tech:
                offset += group_gap * (tech_gap_scale - 1)
            prev_tech = cur_tech

        pos_group = []
        for (m, v), label in zip(methods_order, method_labels_ordered):
            x_pos = offset + bar_width
            pos_group.append(x_pos)
            offset += bar_width + bar_pad
            if ds not in per_ds_stats:
                continue
            means, lo, hi = per_ds_stats[ds]
            if label not in means:
                continue
            color = METHOD_COLORS[m]
            mean_r = means[label]
            lo_r = lo[label]
            hi_r = hi[label]
            # asymmetric yerr expects shape (2, n), positive offsets from the
            # bar height. clamp to 0 to avoid spurious negative arms when
            # the bootstrap quantile lands above/below the mean by rounding.
            yerr_lo = max(0.0, mean_r - lo_r)
            yerr_hi = max(0.0, hi_r - mean_r)
            ax.bar(x_pos, mean_r, bar_width,
                   color=color, edgecolor='black', linewidth=0.6,
                   zorder=2)
            ax.errorbar(x_pos, mean_r,
                        yerr=np.array([[yerr_lo], [yerr_hi]]),
                        fmt='none', ecolor='black',
                        elinewidth=0.7, capsize=2.0, capthick=0.7,
                        zorder=4)

        all_pos.append(pos_group)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap

    ax.set_xticks(x_ticks)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets_order],
                       rotation=35, ha='center', rotation_mode='default')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    # Lowercase only the first char of the title for the y-label, and
    # only when that title starts title-case (e.g. "Marker specificity"
    # -> "marker specificity"). Leave all-caps abbreviations like "DE"
    # in "DE concordance" untouched -- detected by checking whether the
    # second character is lowercase.
    _title = meta['title']
    _title_lc = (_title[0].lower() + _title[1:]
                 if len(_title) >= 2 and _title[1].islower()
                 else _title)
    ax.set_ylabel(f"Ranked {_title_lc}")
    # Score axis is bounded at [0, 1] by construction (best -> 1, worst -> 0).
    # Set the lower bound to 0 explicitly here; the upper bound is left to
    # the bracket-headroom solve below, which extends ymax above 1 to make
    # room for the per-dataset Wilcoxon bracket stack.
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    # Light horizontal guides at each integer rank so the reader can read
    # bar tops off the grid without consulting the axis.
    ax.grid(axis='y', alpha=0.25, lw=0.4, zorder=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Optional small n annotation under each group's x-tick label.
    # Disabled by default to keep the axis clean; flip show_n_annotation
    # to True to show unit counts on the figure.
    if show_n_annotation:
        for x_c, ds in zip(x_ticks, datasets_order):
            n_units = per_ds_n_units.get(ds, 0)
            if n_units > 0:
                ax.annotate(f"n={n_units}",
                            xy=(x_c, 0.5), xycoords=('data', 'data'),
                            xytext=(0, -1), textcoords='offset points',
                            ha='center', va='top',
                            fontsize=5.5, color='0.4',
                            annotation_clip=False)

    # ---- Bracket geometry (axes-height-aware, in points) ----
    # Bracket geometry is computed in display-points and converted to data
    # coordinates so bracket height and spacing don't compress as the
    # y-axis range changes. Mirrors the box plot helper.
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height

    def _upper_ref(ds, label):
        if ds not in per_ds_stats:
            return None
        means, lo, hi = per_ds_stats[ds]
        if label not in means:
            return None
        # Bracket sits above the error-bar cap, not the bar top.
        return hi[label]

    # Allocate headroom above the highest bar/error-bar cap for the bracket
    # stack. With the higher-is-better score axis pinned at ymin = 0, the
    # natural free variable is ymax: we extend the top of the axis above 1
    # by exactly enough to fit the bracket stack. This mirrors the box
    # plot's solve direction (ymin pinned, ymax floats) -- which we
    # couldn't use in the rank-based version because there the worst-rank
    # ceiling was meaningful, but here there is no upper bound on score
    # because we're already at the best-possible score of 1.
    upper = {(ds, label): _upper_ref(ds, label)
             for ds in datasets_order
             for label in method_labels_ordered}
    upper = {k: v for k, v in upper.items() if v is not None}
    ymax_data = max(upper.values()) if upper else 1.0

    n_brackets = len(methods_order) - 1
    total_pt_needed = n_brackets * step_pt + bracket_height_pt + text_pad_pt + 12
    scale = total_pt_needed / ax_height_pt
    ymin_cur, ymax_cur = ax.get_ylim()
    if scale < 0.9:
        # Solve for new ymax so that the bracket stack fits above ymax_data
        # without changing ymin (which is anchored at 0 by the score axis).
        ymax_new = (ymax_data - scale * ymin_cur) / (1 - scale)
        ax.set_ylim(ymin_cur, max(ymax_new, ymax_cur))
    # else: not enough room even with full rescale; let brackets overlap
    # bars rather than break the score axis. Should never trigger for the
    # default 4-method setup.

    ymin_f, ymax_f = ax.get_ylim()
    data_range = ymax_f - ymin_f
    h = (bracket_height_pt / ax_height_pt) * data_range
    step = (step_pt / ax_height_pt) * data_range
    text_pad = (text_pad_pt / ax_height_pt) * data_range
    asterisk_drop = (asterisk_drop_pt / ax_height_pt) * data_range

    # ---- Draw brackets (EBB&Flow vs each baseline, per dataset) ----
    chosen_method, chosen_version = methods_order[-1]
    chosen_label = _method_label(chosen_method, chosen_version)
    tests = []

    for i, ds in enumerate(datasets_order):
        pos = all_pos[i]
        y = _upper_ref(ds, chosen_label)
        if y is None:
            continue
        x2 = pos[-1]
        for p_idx in range(len(methods_order) - 2, -1, -1):
            m_base, v_base = methods_order[p_idx]
            base_label = _method_label(m_base, v_base)
            x1 = pos[p_idx]
            y_other = _upper_ref(ds, base_label)
            if y_other is None:
                continue
            y = max(y, y_other) + step
            p = mw_lookup.get((ds, base_label), np.nan)
            if np.isnan(p):
                txt, color = 'ns', 'tab:gray'
            else:
                txt, color = _p_to_stars(p)
            cur_pad = text_pad - (asterisk_drop if '*' in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                    lw=bracket_linewidth, color=bracket_color)
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt, ha='center',
                    va='bottom', color=color, fontsize=bracket_fontsize)
            tests.append({'cancer': ds, 'method': chosen_label, 'vs': base_label,
                          'test': f'one-sided paired Wilcoxon ({alternative})',
                          'p': p, 'label': txt})

    if annotate_technology:
        x_centers_arr = np.asarray(x_ticks, dtype=float)
        # Final axes width first (see grouped_bar_plot_normalized).
        fig.tight_layout(rect=(0, 0, 1, LEGEND_RESERVE_TOP))
        _draw_technology_bands(ax, x_centers_arr, datasets_order)

    # Legend placement: a horizontal strip in a RESERVED band at the TOP of
    # the figure, inside the media box. The score axis is flipped to
    # higher-is-better, so every dataset has at least one bar near the top of
    # the [0, 1] range (the winner scores 1.0 by construction) and the bracket
    # stack pushes above that -- there is no reliably empty corner inside the
    # axes for an in-plot legend.
    #
    # `_save_exact` saves WITHOUT `bbox_inches="tight"` (it must, to hit an
    # exact media box), so anything drawn outside the axes rectangle -- such as
    # a legend below the axes -- would be clipped away. Anchoring the legend
    # just under the top edge and reserving that band with
    # `tight_layout(rect=...)` keeps the whole legend inside the exact media
    # box while the axes shrink to make room.
    method_handles = [
        mpatches.Patch(facecolor=METHOD_COLORS[m], edgecolor='black',
                       label=_method_label(m, v))
        for (m, v) in methods_order
    ]
    fig.legend(handles=method_handles, loc='upper center',
               bbox_to_anchor=(0.5, LEGEND_ANCHOR_Y),
               ncol=len(method_handles), frameon=False,
               columnspacing=1.2, handlelength=1.4, handletextpad=0.5)

    # Reserve the top band for the legend so the axes (and its bracket stack)
    # never overlap it.
    fig.tight_layout(rect=(0, 0, 1, LEGEND_RESERVE_TOP))

    attach_data(fig, df[['cancer', 'method', *pair_cols, value_col]], 'per_unit')
    attach_data(fig, pd.concat(
        {ds: r.rename_axis(columns='method').stack().rename('rank_score')
         for ds, r in per_ds_ranks.items()}, names=['cancer']), 'per_unit_rank')
    attach_data(fig, pd.DataFrame(
        [{'cancer': ds, 'method': lbl, 'mean_rank_score': m[lbl], 'ci_lo': lo[lbl],
          'ci_hi': hi[lbl], 'n_units': per_ds_n_units[ds]}
         for ds, (m, lo, hi) in per_ds_stats.items() for lbl in m]), 'bars')
    attach_data(fig, pd.DataFrame(tests), 'tests')
    return fig


for metric_key in DE_METRICS:
    short = ('de' if metric_key == 'de_concordance'
             else 'specificity')
    name = f"fig_rankbar_{short}"
    with page_type(name, RANKBAR_NATIVE_PT[0]):
        fig = grouped_rank_bar_plot(data_by_metric[metric_key], metric_key,
                                    datasets_order=DATASETS,
                                    methods_order=METHODS)
        if fig is not None:
            _save_maybe_exact(fig, name)
    show_figures()

# %% [markdown]
# ## Heatmaps — all four metrics
#
# Two-panel per metric: raw colormap on the left (`Reds` for contamination, `Blues` for DE / specificity), Δ vs platform segmentation (`RdBu_r`) on the right.
#
# **Color convention (universal across panels): red = worse, blue = better.** On the Δ panel, delta is metric-direction-aware:
# - For lower-is-better contamination: `delta = method − baseline` → positive delta = method has *more* contamination = worse → red.
# - For higher-is-better DE / specificity: `delta = baseline − method` → positive delta = baseline scored *higher* than method = method worse → red.
#
# Either way, RdBu_r maps positive to red and red means worse, so the reader doesn't have to recalibrate across metrics.
#
# **Dataset filtering.** Heatmaps run on `HEATMAP_DATASETS` (datasets where every method has data) so the per-cell-type mean for each method is computed over the same datasets. With Segger absent on CosMx, this excludes the CosMx cohort from the heatmaps. Bar / box plots above are unaffected and continue to show all datasets.

# %%
# =============================================================================
# (6-9) Heatmaps: cell type x method, averaged across HEATMAP_DATASETS
# =============================================================================
#
# Shared helper used by all four metrics. The contamination metrics always
# aggregate per-(cell_type) ('identity'); DE concordance uses 'pair_marginal'
# to expand each per-pair row into TWO per-cell-type rows so the heatmap
# collapses from ~100 pairs to ~14 cell types. Marker specificity is also
# 'identity' (rows are already cell types; markers average within them).
#
# Delta sign is metric-direction-aware so red=worse on the RdBu_r panel for
# every metric regardless of higher-is-better vs. lower-is-better.

# Minimum #datasets a cell type must appear in to be kept (see config cell).
# Fallback keeps this cell runnable if the config cell hasn't been re-run.
try:
    MIN_CELLTYPE_DATASETS
except NameError:
    MIN_CELLTYPE_DATASETS = 3


def _expand_pair_marginal(df, value_col, row_col):
    """Expand a per-pair long-form DataFrame into per-cell-type rows.

    Each input row has row_col like 'CD4T vs CD8T' and a metric value. We
    duplicate it into TWO output rows -- one anchored on each side of the
    pair -- so a downstream groupby on the new row column produces, per
    cell type T, the mean over every pair (T, *) and (*, T) involving T.

    Splits on ' vs '. Asserts each label has exactly two parts so a future
    cache schema change with a different delimiter fails loudly here rather
    than silently producing wrong marginals.
    """
    if df.empty:
        return df
    parts = df[row_col].astype(str).str.split(' vs ', expand=True)
    if parts.shape[1] != 2:
        raise ValueError(
            f"Expected each {row_col!r} label to be 'A vs B' (2 parts split "
            f"on ' vs '); got {parts.shape[1]} parts. Sample labels: "
            f"{df[row_col].head().tolist()}"
        )
    bad = parts.isna().any(axis=1)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} {row_col!r} label(s) failed to split on ' vs '. "
            f"Examples: {df.loc[bad, row_col].head().tolist()}"
        )
    left = df.copy()
    left[row_col] = parts.iloc[:, 0].values
    right = df.copy()
    right[row_col] = parts.iloc[:, 1].values
    return pd.concat([left, right], ignore_index=True)


def _heatmap_matrix(df, value_col, methods_order, row_col,
                    aggregation='identity',
                    min_datasets=MIN_CELLTYPE_DATASETS, context=''):
    """Return (raw_pivot, n_obs_pivot): row x method matrices.

    aggregation:
      'identity'      -- groupby(row_col).mean().
      'pair_marginal' -- expand per-pair rows to per-side rows before groupby.

    Methods are identified by display label (which is just the method name
    here, since `_method_label` strips the version).
    """
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    if aggregation == 'pair_marginal':
        work = _expand_pair_marginal(df, value_col, row_col)
    elif aggregation == 'identity':
        work = df.copy()
    else:
        raise ValueError(f"Unknown heatmap_aggregation: {aggregation!r}")
    work['method_label'] = [
        _method_label(m, v)
        for m, v in zip(work['method'], work['version'])
    ]
    grp = (work.groupby([row_col, 'method_label'])
               .agg(mean_val=(value_col, 'mean'),
                    n_obs=(value_col, 'count'))
               .reset_index())
    raw = grp.pivot(index=row_col, columns='method_label',
                    values='mean_val')
    nds = grp.pivot(index=row_col, columns='method_label',
                    values='n_obs')
    col_order = [_method_label(m, v) for (m, v) in methods_order
                 if _method_label(m, v) in raw.columns]
    raw = raw[col_order]
    nds = nds[col_order]

    # --- exclude cell types present in fewer than `min_datasets` datasets ---
    # "occurs in a dataset" == has >=1 observation for that cell type in that
    # `cancer`, pooled across methods. We count distinct `cancer` on `work`
    # (post pair-marginal expansion, so DE rows are per-cell-type) rather than
    # reusing the per-(row, method) n_obs above, which for specificity/DE is
    # inflated by markers/pairs and is not a dataset count. Computed per metric
    # on this heatmap's own input.
    if min_datasets and min_datasets > 1 and 'cancer' in work.columns:
        ds_per_row = work.groupby(row_col)['cancer'].nunique()
        keep = set(ds_per_row.index[ds_per_row >= min_datasets])
        dropped = [r for r in raw.index if r not in keep]
        if dropped:
            dropped_n = {r: int(ds_per_row.get(r, 0)) for r in dropped}
            tag = f" {context}" if context else ""
            print(f"  [heatmap{tag}] excluding {len(dropped)} cell type(s) in "
                  f"<{min_datasets} datasets: {dropped_n}")
        kept_rows = [r for r in raw.index if r in keep]
        raw = raw.loc[kept_rows]
        nds = nds.loc[kept_rows]

    return raw, nds


def _delta_pivot(raw_pivot, baseline_label, higher_is_better):
    """Delta vs baseline. Positive delta = method WORSE on the metric.

    higher_is_better=True  -> delta = baseline - method  (DE, specificity)
    higher_is_better=False -> delta = method - baseline  (contamination)

    Either way, RdBu_r maps worse cells to red. Baseline column is dropped.
    """
    if baseline_label not in raw_pivot.columns:
        return pd.DataFrame()
    base = raw_pivot[baseline_label]
    cols = [c for c in raw_pivot.columns if c != baseline_label]
    if higher_is_better:
        return raw_pivot[cols].rsub(base, axis=0)     # baseline - method
    return raw_pivot[cols].subtract(base, axis=0)     # method - baseline


# Display-only relabeling for heatmap x-ticks. The pivots and baseline
# lookup all key off the canonical _method_label value; we only swap the
# rendered text so long names like 'Platform segmentation' don't crowd the
# adjacent ticks at 35-deg rotation. Other figure types keep the full name.
_HEATMAP_LABEL_OVERRIDES = {
    'Platform segmentation': 'Plat-Seg',
}

def _heatmap_xtick_labels(columns):
    return [_HEATMAP_LABEL_OVERRIDES.get(c, c) for c in columns]


# Native canvas (pt) of the heatmap panels b, d and f (see BAR_NATIVE_PT).
HEATMAP_NATIVE_PT = (716, 407)


def _plot_heatmap_with_delta(raw_pivot, nds_pivot, delta_pivot,
                             metric_key, n_datasets_total,
                             figsize=None,
                             row_label_n_units='datasets'):
    """Two-panel heatmap. Raw panel on the left (`raw_cmap` from registry);
    Δ panel on the right (`RdBu_r` centered at 0). Row labels annotated
    with per-row n.
    """
    meta = ALL_METRICS[metric_key]

    n_rows = len(raw_pivot.index)
    if figsize is None:
        # Native working size at the target heatmap AR (264x150 pt), scaled to
        # the reference font proportion; _save_exact vector-scales to the box.
        figsize = (HEATMAP_NATIVE_PT[0] / 72.0, HEATMAP_NATIVE_PT[1] / 72.0)

    fig, axes = plt.subplots(1, 2, figsize=figsize,
                             gridspec_kw={'width_ratios': [4, 3]})

    # --- raw panel ---
    ax = axes[0]
    vmax = float(np.nanmax(raw_pivot.values)) if not raw_pivot.empty else 1.0
    raw_cmap = plt.get_cmap(meta.get('raw_cmap', 'Reds'))
    im = ax.imshow(raw_pivot.values, cmap=raw_cmap, aspect='auto',
                   vmin=0, vmax=vmax)
    ax.set_xticks(range(len(raw_pivot.columns)))
    ax.set_xticklabels(_heatmap_xtick_labels(raw_pivot.columns), rotation=35, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    ax.set_yticks(range(len(raw_pivot.index)))
    n_label = 'n' if row_label_n_units == 'datasets' else 'n_obs'
    y_labels = []
    for r in raw_pivot.index:
        if r in nds_pivot.index:
            n = int(np.nanmax(nds_pivot.loc[r].values))
        else:
            n = 0
        y_labels.append(f"{r} ({n_label}={n})")
    ax.set_yticklabels(y_labels)
    ax.tick_params(axis='y', labelsize=page_pt('row'))
    for i in range(raw_pivot.shape[0]):
        for j in range(raw_pivot.shape[1]):
            v = raw_pivot.values[i, j]
            if np.isnan(v):
                continue
            # Perceptual-luminance text color (Rec. 709). Works for any
            # colormap (Reds, Blues, etc.) where the v -> color mapping has
            # asymmetric brightness.
            r_, g_, b_, _ = raw_cmap(v / vmax if vmax > 0 else 0)
            cell_lum = 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_
            color = 'white' if cell_lum < 0.5 else 'black'
            ax.text(j, i, f"{v:.3g}", ha='center', va='center',
                    color=color, fontsize=6.5)
    ax.set_title(meta.get('title', meta['cbar_raw']))
    plt.colorbar(im, ax=ax, shrink=0.7)

    # --- delta panel (RdBu_r centered at 0) ---
    ax = axes[1]
    if delta_pivot.empty:
        ax.set_axis_off()
    else:
        signed = delta_pivot.values
        vabs = (float(np.nanmax(np.abs(signed)))
                if not delta_pivot.empty else 1.0)
        if vabs == 0 or np.isnan(vabs):
            vabs = 1.0
        delta_cmap = plt.get_cmap('RdBu_r')
        im = ax.imshow(signed, cmap=delta_cmap, aspect='auto',
                       vmin=-vabs, vmax=vabs)
        ax.set_xticks(range(len(delta_pivot.columns)))
        ax.set_xticklabels(_heatmap_xtick_labels(delta_pivot.columns), rotation=35, ha='right', rotation_mode='anchor')
        ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
        ax.set_yticks(range(len(delta_pivot.index)))
        ax.set_yticklabels(delta_pivot.index)
        ax.tick_params(axis='y', labelsize=page_pt('row'))
        for i in range(delta_pivot.shape[0]):
            for j in range(delta_pivot.shape[1]):
                d = delta_pivot.values[i, j]
                if np.isnan(d):
                    continue
                norm = (signed[i, j] + vabs) / (2 * vabs) if vabs > 0 else 0.5
                norm = max(0.0, min(1.0, norm))
                r_, g_, b_, _ = delta_cmap(norm)
                cell_lum = 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_
                color = 'white' if cell_lum < 0.5 else 'black'
                ax.text(j, i, f"{d:+.2g}", ha='center', va='center',
                        color=color, fontsize=6.5)
        ax.set_title(_delta_title(meta.get('title', ''), meta['cbar_delta']))
        plt.colorbar(im, ax=ax, shrink=0.7)

    # No sup-title: the two per-panel titles (raw "Mean ..." and delta
    # delta) together identify the figure; the caption
    # documents the dataset count and the complete-method filtering.
    fig.tight_layout()
    return fig


# Render each metric's heatmap on HEATMAP_DATASETS only.
for metric_key in ALL_METRICS:
    df = data_by_metric[metric_key]
    if df.empty:
        print(f"  !! no data for {metric_key} heatmap")
        continue
    # Filter to complete-method datasets so the per-cell-type breakdown
    # averages across the same datasets for every method.
    df_h = df[df['cancer'].isin(HEATMAP_DATASETS)]
    if df_h.empty:
        print(f"  !! no rows in HEATMAP_DATASETS for {metric_key}")
        continue
    meta = ALL_METRICS[metric_key]
    raw, nds = _heatmap_matrix(df_h, meta['value_col'], METHODS,
                                meta['row_col'],
                                aggregation=meta['heatmap_aggregation'],
                                context=metric_key)
    if raw.empty:
        print(f"  !! no pivot rows for {metric_key} heatmap")
        continue
    baseline_label = _method_label(
        BASELINE_METHOD,
        next(v for (m, v) in METHODS if m == BASELINE_METHOD),
    )
    delta = _delta_pivot(raw, baseline_label, meta['higher_is_better'])
    n_ds_total = df_h['cancer'].nunique()
    # Row-label n semantics depend on aggregation. For DE per-pair (identity)
    # n=n_datasets; for the others it's n_obs (inflated by markers or pairs).
    row_label_units = (
        'datasets'
        if (meta['heatmap_aggregation'] == 'identity'
            and metric_key in ('de_concordance', 'contamination_enrichment',
                               'contamination_to_marker_ratio'))
        else 'observations'
    )
    short_map = {
        'contamination_enrichment':       'enrichment',
        'contamination_to_marker_ratio':  'ratio',
        'de_concordance':                 'de',
        'marker_specificity':             'specificity',
    }
    name = f"fig_heatmap_{short_map[metric_key]}"
    with page_type(name, HEATMAP_NATIVE_PT[0]):
        fig = _plot_heatmap_with_delta(raw, nds, delta, metric_key, n_ds_total,
                                       row_label_n_units=row_label_units)
        row_col = meta['row_col']
        attach_data(fig, df_h.loc[df_h[row_col].isin(raw.index),
                                  ['cancer', 'method', row_col, meta['value_col']]], 'per_dataset')
        attach_data(fig, raw, 'mean')
        attach_data(fig, delta, 'difference_from_platform_seg')
        attach_data(fig, nds, 'n_datasets')
        _save_maybe_exact(fig, name)
    show_figures()

print("\nDone. All headline figures in figures/headline/.")

# %% [markdown]
# ## Gain vs. baseline difficulty (per-method, dataset-LOWESS overlay)
#
# For each of DE concordance and marker specificity, three panels — one per non-baseline method (Proseg, Segger, EBB&Flow). On each panel:
#
# - **x**: platform segmentation's per-unit value (unit is `pair` for DE, `(cell_type | marker)` for specificity).
# - **y**: method − platform segmentation, per unit (the gain).
#
# Per dataset, a LOWESS curve is fit on that dataset's (x, Δ) points and drawn faintly. The bold curve overlaid on each panel is the **pointwise mean of the per-dataset LOWESS curves** on a common x-grid spanning the pooled 5th–95th percentile of x. Datasets contribute to the mean only at grid points within their own observed x range; the mean is shown only where ≥ half of datasets have coverage.
#
# **Reading the figure.** A *downward-sloping* mean curve means the method's gain over platform segmentation grows on harder units, i.e. units where platform segmentation does poorly (low ρ for DE; low specificity for the specificity metric). A *flat or upward* mean curve means the method does not selectively help on hard units.
#
# **Mean-of-LOWESS, not LOWESS-on-pooled.** Pooling all (x, Δ) points across datasets and fitting one LOWESS would (a) weight datasets by their unit count and (b) confound across-dataset shifts in the difficulty distribution with within-dataset gain structure. Mean-of-per-dataset-LOWESS gives every dataset equal weight and isolates the within-dataset relationship.

# %%
# =============================================================================
# (10-11) Gain-vs-difficulty: single-panel LOWESS overlay across methods
# =============================================================================
#
# One panel per metric. All non-baseline methods are overlaid on the same
# axes. Each method shows:
#   - faint per-dataset LOWESS curves of (method - platform segmentation) vs platform segmentation, colored and
#     styled by method
#   - a bold mean curve = pointwise mean of the per-dataset LOWESS fits on
#     a common x-grid. Sparse tails (< MIN_DATASET_COVERAGE of datasets) are
#     trimmed; short interior coverage dips are bridged so each mean curve
#     is one continuous line (no interior gaps)
#
# Sign convention: delta is oriented so POSITIVE = method BETTER than the
# baseline. For the higher-is-better DE metrics that is (method - platform segmentation); the
# code respects `higher_is_better`, so a lower-is-better metric would use
# (platform segmentation - method) and still read 'positive = better'. A curve above zero means
# the method beats platform segmentation at that difficulty level. With platform segmentation's value on x
# (low = harder unit, high = easier unit): sloping up toward the right
# -> the method's edge over platform segmentation grows on easier units; sloping down toward
# the right -> its edge concentrates on the harder units.
#
# NOTE: this orientation is FLIPPED from the heatmap delta panels (which
# read the opposite way). If the manuscript caption ties these panels to the
# heatmaps, update it to state positive = method better than platform segmentation.
#
# Cohort per panel: (i) datasets outside the lung cohort and (ii) datasets where every
# method in METHODS has results FOR THE METRIC being plotted (a per-metric
# complete-method set). This keeps each panel's cross-method overlay
# apples-to-apples -- every method's mean curve is built from the same
# dataset support -- WITHOUT inheriting the contamination metrics'
# completeness requirement (which HEATMAP_DATASETS folds in but these DE
# panels never use). It is also independent of INCLUDE_LINGHUA: the gain
# panels always drop the lung cohort even when the bar/box panels keep
# it. See `_gain_cohort_for_metric` below.
#
# Line styles encode method as a secondary channel (color is primary) so
# the overlay remains legible for colorblind readers and B&W print.
# Pairing: each dataset is pivoted on `pair_cols` so each unit has one
# value per method. Units missing a value for either platform segmentation or the method are
# dropped (within that dataset only) -- matches the boxplot Wilcoxon unit
# definition exactly.

from statsmodels.nonparametric.smoothers_lowess import lowess

MIN_DATASET_COVERAGE = 0.5
LOWESS_FRAC = 0.5
N_GRID = 200

# Cohort policy for the gain-vs-difficulty panels. Both panels are ALWAYS
# restricted to (i) datasets outside the lung cohort and (ii) datasets where all four
# methods have results for the metric in question. This toggle only controls
# whether the two panels must share an IDENTICAL dataset set:
#   False (default) -> per-metric: each panel uses every dataset valid for
#                      its own metric (maximizes usable data per panel).
#   True            -> shared: both panels use the intersection across the
#                      two DE metrics (identical support in both panels,
#                      stricter -- a dataset incomplete on either metric is
#                      dropped from both).
GAIN_SHARED_COHORT = False

# Method -> linestyle for the LOWESS overlay. EBB&Flow gets solid (most
# legible) since it is the proposed method; competitors get dashed/dotted.
METHOD_LINESTYLES = {
    "EBB&Flow":  "-",
    "Proseg":    "--",
    "Segger":    ":",
}


def _per_dataset_lowess_curves(df, metric_key, baseline_method,
                               methods_order, lowess_frac=LOWESS_FRAC):
    """Per (method, dataset) LOWESS curve of (method - baseline) vs baseline.
    Returns {method_label: {dataset: {'x_obs', 'delta_obs', 'lowess_x',
    'lowess_y'}}}. Delta is oriented so POSITIVE = method better than the
    baseline: (method - baseline) for higher-is-better metrics (all of
    DE_METRICS), (baseline - method) otherwise.
    """
    meta = DE_METRICS[metric_key]
    value_col = meta['value_col']
    pair_cols = meta['pair_cols']

    work = df.copy()
    work['method_label'] = [
        _method_label(m, v)
        for m, v in zip(work['method'], work['version'])
    ]
    work['unit'] = _make_unit_column(work, pair_cols)

    baseline_label = _method_label(
        baseline_method,
        next(v for (m, v) in methods_order if m == baseline_method),
    )

    other_method_labels = [
        _method_label(m, v) for (m, v) in methods_order if m != baseline_method
    ]

    out = {lbl: {} for lbl in other_method_labels}

    for cancer, grp in work.groupby('cancer'):
        pivot = grp.pivot_table(
            index='unit', columns='method_label', values=value_col,
            aggfunc='first',
        )
        if baseline_label not in pivot.columns:
            continue
        for other_label in other_method_labels:
            if other_label not in pivot.columns:
                continue
            sub = pivot[[baseline_label, other_label]].dropna()
            if len(sub) < 5:
                continue
            x = sub[baseline_label].values.astype(float)
            # Oriented so POSITIVE = method BETTER than the baseline.
            # higher-is-better -> (method - baseline); else (baseline - method).
            _diff = (sub[other_label].values
                     - sub[baseline_label].values).astype(float)
            d = _diff if meta.get('higher_is_better', True) else -_diff
            sm = lowess(d, x, frac=lowess_frac, return_sorted=True)
            out[other_label][cancer] = {
                'x_obs': x,
                'delta_obs': d,
                'lowess_x': sm[:, 0],
                'lowess_y': sm[:, 1],
            }
    return out


def _mean_curve_across_datasets(per_dataset_curves, n_grid=N_GRID,
                                min_coverage=MIN_DATASET_COVERAGE):
    """Pointwise mean of per-dataset LOWESS curves on a common x-grid.
    Uses the pooled 5th-95th percentile of observed x values as the grid
    bounds; each dataset's curve is interpolated only within its own
    observed x range (no extrapolation). The under-covered tails (fewer than
    min_coverage of datasets) are trimmed, and any interior coverage dips
    within the covered span are bridged, so the returned mean curve is a
    single continuous line rather than broken segments.
    """
    if len(per_dataset_curves) == 0:
        return np.array([]), np.array([]), 0

    all_x = np.concatenate([c['x_obs'] for c in per_dataset_curves.values()])
    if all_x.size == 0:
        return np.array([]), np.array([]), 0
    lo, hi = np.percentile(all_x, [5, 95])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(all_x.min()), float(all_x.max())
        if hi <= lo:
            return np.array([]), np.array([]), 0
    grid_x = np.linspace(lo, hi, n_grid)

    n_datasets = len(per_dataset_curves)
    interp_matrix = np.full((n_datasets, n_grid), np.nan)

    for i, c in enumerate(per_dataset_curves.values()):
        lx, ly = c['lowess_x'], c['lowess_y']
        if lx.size < 2:
            continue
        x_lo, x_hi = c['x_obs'].min(), c['x_obs'].max()
        in_support = (grid_x >= x_lo) & (grid_x <= x_hi)
        interp_matrix[i, in_support] = np.interp(grid_x[in_support], lx, ly)

    coverage = np.sum(~np.isnan(interp_matrix), axis=0) / n_datasets
    # Column-wise nanmean ONLY over grid columns with >= 1 contributing
    # dataset. np.nanmean on an all-NaN column emits a 'Mean of empty slice'
    # RuntimeWarning and returns NaN; restricting to non-empty columns avoids
    # the warning without a warnings filter. Any all-NaN interior columns that
    # remain are bridged below.
    col_has_data = np.any(~np.isnan(interp_matrix), axis=0)
    mean_y = np.full(n_grid, np.nan)
    if col_has_data.any():
        mean_y[col_has_data] = np.nanmean(
            interp_matrix[:, col_has_data], axis=0)

    # Coverage guard WITHOUT interior gaps. Blanking every grid point below
    # min_coverage would punch holes in the middle of the mean curve wherever
    # the per-dataset x-supports fail to overlap. Instead the well-covered
    # region is kept as a single contiguous line: trim to the first and
    # last grid points that meet min_coverage, then linearly bridge any
    # residual interior holes (all-NaN columns) across that span. Bridging a
    # short gap on an already-smooth LOWESS-of-LOWESS curve is visually and
    # statistically innocuous; the sparse tails are still dropped.
    covered = coverage >= min_coverage
    out_y = np.full(n_grid, np.nan)
    if covered.any():
        first = int(np.argmax(covered))
        last = n_grid - 1 - int(np.argmax(covered[::-1]))
        span = slice(first, last + 1)
        seg_x = grid_x[span]
        seg_y = mean_y[span].copy()
        holes = np.isnan(seg_y)
        if holes.any() and (~holes).sum() >= 2:
            seg_y[holes] = np.interp(
                seg_x[holes], seg_x[~holes], seg_y[~holes])
        out_y[span] = seg_y
    return grid_x, out_y, n_datasets


def _draw_gain_panel(ax, df, metric_key, methods_order, baseline_method,
                     per_dataset_alpha=0.25, per_dataset_linewidth=0.8,
                     mean_linewidth=2.4, draw_legend=False):
    """Draw one gain-vs-difficulty overlay onto a provided Axes.

    Returns the list of mean-curve Line2D handles (for a shared legend).
    All non-baseline methods overlaid: faint per-dataset LOWESS curves plus
    a bold mean curve per method. Color encodes method (METHOD_COLORS);
    line style is a redundant secondary channel (METHOD_LINESTYLES).
    """
    meta = DE_METRICS[metric_key]

    curves = _per_dataset_lowess_curves(df, metric_key, baseline_method,
                                         methods_order)
    other_method_labels = [
        _method_label(m, v) for (m, v) in methods_order if m != baseline_method
    ]
    label_to_name = {
        _method_label(m, v): m for (m, v) in methods_order if m != baseline_method
    }

    baseline_label = _method_label(
        baseline_method,
        next(v for (m, v) in methods_order if m == baseline_method),
    )

    # Faint per-dataset curves first (low zorder).
    for lbl in other_method_labels:
        method_name = label_to_name[lbl]
        color = METHOD_COLORS[method_name]
        linestyle = METHOD_LINESTYLES.get(method_name, '-')
        per_ds = curves[lbl]
        for c in per_ds.values():
            ax.plot(c['lowess_x'], c['lowess_y'],
                    color=color, linestyle=linestyle,
                    alpha=per_dataset_alpha,
                    linewidth=per_dataset_linewidth, zorder=2)

    # Mean curves on top.
    attach_data(ax.figure, pd.DataFrame(
        [{'method': lbl, 'cancer': ds, f'platform_seg_{meta["value_col"]}': x,
          f'delta_{meta["value_col"]}': d}
         for lbl, per_ds in curves.items() for ds, c in per_ds.items()
         for x, d in zip(c['x_obs'], c['delta_obs'])]), f'{metric_key}_per_unit')
    attach_data(ax.figure, pd.DataFrame(
        [{'method': lbl, 'cancer': ds, 'x': x, 'lowess': y}
         for lbl, per_ds in curves.items() for ds, c in per_ds.items()
         for x, y in zip(c['lowess_x'], c['lowess_y'])]), f'{metric_key}_lowess_per_dataset')
    mean_handles, mean_rows = [], []
    for lbl in other_method_labels:
        method_name = label_to_name[lbl]
        color = METHOD_COLORS[method_name]
        linestyle = METHOD_LINESTYLES.get(method_name, '-')
        per_ds = curves[lbl]
        n_ds_panel = len(per_ds)
        gx, gy, _ = _mean_curve_across_datasets(per_ds)
        mean_rows += [{'method': lbl, 'x': x, 'mean_lowess': y}
                      for x, y in zip(gx, gy) if np.isfinite(y)]
        if gx.size > 0 and np.any(~np.isnan(gy)):
            (line,) = ax.plot(gx, gy, color=color, linestyle=linestyle,
                              linewidth=mean_linewidth, zorder=4,
                              solid_capstyle='round',
                              label=lbl)
            mean_handles.append(line)

    attach_data(ax.figure, pd.DataFrame(mean_rows), f'{metric_key}_mean_curve')
    ax.axhline(0, color='grey', linestyle='--',
               linewidth=0.8, alpha=0.7, zorder=1)
    # Parenthetical difficulty hint removed from the x-axis label per
    # manuscript styling; the caption documents the (harder <-) direction.
    # On this compact 170pt-wide panel the full baseline name overflows the
    # right edge, so use a short baseline tag ("Plat-Seg") for the x-axis only.
    _x_baseline = 'Plat-Seg' if baseline_label == 'Platform segmentation' else baseline_label
    ax.set_xlabel(f"{_x_baseline} {meta['unit']}")
    ax.set_ylabel(f"\u0394 {meta['unit']}")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.2, linewidth=0.4)

    if draw_legend and mean_handles:
        # One row above the top panel (constrained layout makes room), so the
        # legend never sits on the curves.
        ax.figure.legend(handles=mean_handles, loc='outside upper center',
                         ncol=len(mean_handles), frameon=False,
                         handlelength=1.6, handletextpad=0.5, columnspacing=1.2)
    return mean_handles


def _gain_cohort_for_metric(data_by_metric, metric_key):
    """Dataset cohort for the gain-vs-difficulty panel of `metric_key`.

    Encodes the two figure-spec conditions directly:
      1. Outside the lung cohort -- the lung cohort has its own Section 2, so it is dropped
         here regardless of the INCLUDE_LINGHUA toggle that governs the
         bar/box panels.
      2. complete-method for THIS metric -- every (method, version) in
         METHODS has >= 1 row for `metric_key` on the dataset. Computed
         over this panel's metric only (not all four in ALL_METRICS), so
         the DE panels are never gated by contamination-metric coverage.

    Returned in platform-sorted DATASETS order (complete_method_datasets
    preserves the order of the `datasets` argument).
    """
    base = [c for c in DATASETS if c not in set(LINGHUA_CANCERS)]
    return complete_method_datasets(
        {metric_key: data_by_metric[metric_key]}, METHODS, base)


# Native canvas (pt) of the gain-vs-difficulty panel (see BAR_NATIVE_PT).
GAIN_NATIVE_PT = (425, 440)


def gain_vs_difficulty_combined(data_by_metric, metric_keys,
                                methods_order=None, baseline_method=None):
    """Combined 2-row (one metric per row) gain-vs-difficulty figure.

    Both metric panels are stacked vertically (2 rows x 1 col) with a shared
    x-axis width. A single legend is drawn on the TOP panel only, with no
    bounding box. Final media box is locked to 170 x 176 pt by _save_exact.
    """
    if methods_order is None:
        methods_order = list(METHODS)
    if baseline_method is None:
        baseline_method = BASELINE_METHOD

    # Native working size at the target AR (170x176 pt) scaled up ~2.5x so the
    # 8/7 pt fonts, lines, and legend sit in the same proportion as the other
    # manuscript panels. _save_exact vector-scales this uniformly to 170x176.
    fig, axes = plt.subplots(
        2, 1, figsize=(GAIN_NATIVE_PT[0] / 72.0, GAIN_NATIVE_PT[1] / 72.0),
        layout='constrained')

    # Per-panel cohorts: datasets outside the lung cohort where all four methods have
    # results for that panel's metric (see _gain_cohort_for_metric).
    panel_cohorts = {
        mk: _gain_cohort_for_metric(data_by_metric, mk) for mk in metric_keys
    }
    if GAIN_SHARED_COHORT:
        # Intersect across panels so both metrics use identical dataset
        # support. Order follows the platform-sorted DATASETS.
        shared = (set.intersection(*(set(v) for v in panel_cohorts.values()))
                  if panel_cohorts else set())
        base = [c for c in DATASETS if c not in set(LINGHUA_CANCERS)]
        shared_order = [c for c in base if c in shared]
        panel_cohorts = {mk: shared_order for mk in metric_keys}

    for row_i, metric_key in enumerate(metric_keys):
        df = data_by_metric[metric_key]
        if df.empty:
            print(f"  !! no data for {metric_key} gain-vs-difficulty plot")
            axes[row_i].set_axis_off()
            continue
        cohort = panel_cohorts[metric_key]
        df_complete = df[df['cancer'].isin(cohort)]
        if df_complete.empty:
            print(f"  !! no complete-method rows for {metric_key} LOWESS")
            axes[row_i].set_axis_off()
            continue
        print(f"  {metric_key}: gain-vs-difficulty over {len(cohort)} "
              f"datasets -> {[DATASET_LABELS.get(c, c) for c in cohort]}")
        # Single legend for the whole figure -> only the top panel draws it.
        _draw_gain_panel(axes[row_i], df_complete, metric_key,
                         methods_order, baseline_method,
                         draw_legend=(row_i == 0))

    return fig


with page_type('fig_gain_vs_difficulty_combined', GAIN_NATIVE_PT[0]):
    fig = gain_vs_difficulty_combined(
        data_by_metric,
        ['de_concordance', 'marker_specificity'],
    )
    if fig is not None:
        _save_maybe_exact(fig, 'fig_gain_vs_difficulty_combined')
show_figures()

# %% [markdown]
# # Section 2 — Lung-cohort figures (Fig. 2j)

# %% [markdown]
# # Lung-cohort figures — contamination + cross-application
#
# Four figure families, **lung cohort only** (only the ratio source × target heatmap, Fig. 2j, is in the paper):
#
# 1. **Source × target heatmaps** — `contamination_enrichment` and `contamination_to_marker_ratio` for the lung cohort. Three normalization variants each (raw, /diagonal, /platform segmentation). The lung-cohort slice of the cross-application heatmaps, so it can stand as its own panel.
#
# 2. **Boxplots over (dataset × cell type)** — one figure per metric. x-axis and colors = the 4 benchmark methods (platform segmentation, Proseg, Segger, EBB&Flow). Each point is a single `(linghua dataset, cell type)` pair. Significance brackets: one-sided paired Wilcoxon signed-rank, EBB&Flow vs each of the other three methods, paired by `(cancer, cell_type)`. Stars use the same `_p_to_stars` convention as Section 1 (red stars = significant in the OPPOSITE direction, i.e. EBB&Flow worse).
#
# 3. **Transfer-quality heatmaps** — for each metric, rows = cell types, columns = target cancers within the lung cohort, cell value = the per-(cell type, target) **off-diagonal mean** of `EBB&Flow (cross)` performance (i.e. averaged over source models `s ≠ target` trained on other lung-cohort cancers, evaluated on this target). Three normalization variants (raw, /diagonal, /platform segmentation) so the value reads as either an absolute rate, a "fraction of self-application performance retained when cross-applied", or a "fraction of the platform-segmentation baseline".
#
# 4. **Cell-type summary heatmaps** — two figures, one per normalization (`over_diag`, `over_mm`). Rows = cell types. Columns = the two contamination metrics. Cell value = the across-target mean of the corresponding transfer-quality-heatmap row, i.e. the per-cell-type summary of how well EBB&Flow transfers across the lung cohort under cross-application. These are the "column marginal" of the transfer-quality heatmaps, summarized so both metrics read off one panel.
#
# **Style.** Same Nature Biotech rcParams as the other figure scripts (8 pt, Arial fallback, thin spines, PDF Type-42), same `METHOD_COLORS`, same `_save` output pattern.
#
# **Cohort scope.** Lung-cohort cancers minus `EXCLUDED` (empty: every lung-cohort sample has the full cross grid).
#
# **Caches assumed populated** (no `recompute=True` calls here):
# - For figure families **1** and **3**: `EBB&Flow @ v7`, `EBB&Flow (cross) @ v7/from_{source}` for every source ∈ the lung cohort \ EXCLUDED, `MM Segmentation @ None`, for every target ∈ the lung cohort \ EXCLUDED.
# - For figure family **2**: `MM Segmentation @ None`, `Proseg @ None`, `Segger @ None`, `EBB&Flow @ v7` for every lung-cohort dataset.
#
# If any caches are missing the loaders will print a `!! load failed` line and continue; missing rows show up as gaps rather than crashes.
#
# **Cell layout**
# - Setup: imports, font, rcParams
# - Config: cohort, methods, metric registry, save helper
# - Load (cross data): EBB&Flow diag + cross + platform segmentation, per metric, for the lung cohort
# - Load (benchmark data): platform segmentation + Proseg + Segger + EBB&Flow, per metric, for the lung cohort
# - Source × target heatmaps (lung cohort only)
# - 4-method boxplots over (dataset, cell type)
# - Cell type × target transfer-quality heatmaps
# - Cell type × metric summary heatmaps (two normalizations)

# %% [markdown]
# ## Config
#
# `HEADLINE_VERSION` is `'v7'` (the released EBB&Flow models). Cross versions are `f"{HEADLINE_VERSION}/from_{source_cancer}"` for source ≠ target; the diagonal uses the bare `EBB&Flow` method with `version=HEADLINE_VERSION`.
#
# `LINGHUA_DATASETS` is `LINGHUA_CANCERS` minus `EXCLUDED` so the cross matrix is square.
#
# `METHODS` is the full 4-method benchmark set, as in Section 1 (with identical `METHOD_COLORS`).

# %%
# =============================================================================
# (0) Config
# =============================================================================

HEADLINE_VERSION = FIGURE_VERSION

# Cancers to leave out of the cross grid (a cancer without a complete row and
# column of cross caches cannot sit in a square matrix). None are left out.
EXCLUDED = {}
LINGHUA_DATASETS = [c for c in LINGHUA_CANCERS if c not in EXCLUDED]

# 4-method benchmark set, as in Section 1: platform segmentation/Proseg/Segger are
# unversioned and EBB&Flow is at version=HEADLINE_VERSION.
METHODS = [
    ("MM Segmentation", None),
    ("Proseg",          None),
    ("Segger",          None),
    ("EBB&Flow",        HEADLINE_VERSION),
]
METHOD_COLORS = {
    "MM Segmentation":  "#d62728",
    "Proseg":           "#1f77b4",
    "Segger":           "#2ca02c",
    "Segger (Old)":     "#2ca0ff",
    "EBB&Flow":         "#9467bd",
    "EBB&Flow (cross)": "#7d3c98",
}

# Metric registry. Same value_col / loader / direction conventions as
# Section 1; lower-is-better for both contamination metrics.
METRICS = {
    'contamination_enrichment': {
        'value_col':       'enrichment_rate',
        'loader':          contamination_enrichment,
        'lower_is_better': True,
        'unit':            'contamination rate',
        'title':           'Contamination enrichment',
        'cbar_raw':        'Contamination enrichment',
        'short':           'enrichment',
    },
    'contamination_to_marker_ratio': {
        'value_col':       'ratio',
        'loader':          contamination_to_marker_ratio,
        'lower_is_better': True,
        'unit':            'contamination-to-marker ratio',
        'title':           'Contamination-to-marker ratio',
        'cbar_raw':        'Contamination-to-marker ratio',
        'short':           'ratio',
    },
}

# Dataset label prettification for the lung cohort. Lung-cohort codes
# (e.g. 'P4_LUAD') are mixed-case patient IDs, so this only needs to turn
# underscores into spaces (and up/title-case any all-lowercase code).
#
# IMPORTANT -- this is named `_prettify_linghua`, NOT `prettify_cancer`, so it
# does not shadow the Section 1 `prettify_cancer` that the bleed section
# (Section 3) uses; shadowing would drop the technology-suffix stripping and the
# DATASET_LABEL_OVERRIDES there (e.g. 'kidney_cosmx' would render as
# 'Kidney Cosmx' instead of 'ccRCC'). The lung-cohort figures below consume the
# DATASET_LABELS dict built here, not the function.
def _prettify_linghua(code):
    s = code.replace('_', ' ')
    if s.islower():
        s = s.upper() if len(s) <= 5 else s.title()
    return s

DATASET_LABELS = {c: _prettify_linghua(c) for c in LINGHUA_DATASETS}

# -----------------------------------------------------------------------------
# Method-matching helpers: defined in Section 1 and reused here to filter
# long-form frames by (method, version).
# -----------------------------------------------------------------------------

print(f"Linghua datasets ({len(LINGHUA_DATASETS)}): "
      f"{[DATASET_LABELS[c] for c in LINGHUA_DATASETS]}")

# %% [markdown]
# ## Load long-form cross-application data
#
# One long-form frame per metric, with rows tagged by `kind`:
#
# - `kind='diag'` : `EBB&Flow @ v7` evaluated on `target` (`source == target`)
# - `kind='cross'`: `EBB&Flow (cross) @ v7/from_{source}` evaluated on `target` (`source != target`)
# - `kind='mm'`  : `MM Segmentation @ None` evaluated on `target` (the denominator of the /platform segmentation normalization; `source` is set to the sentinel `__MM__`)
#
# The cross-metric frame, restricted to the lung cohort at load time so it stays small.

# %%
# =============================================================================
# (1a) Load cross-application data (EBB&Flow diag + cross, plus platform-segmentation baseline)
# =============================================================================
#
# The cross-metric loader, restricted at call time to one cohort (the lung cohort here;
# the spatch platforms in Section 2b).

MM_SENTINEL = "__MM__"


def _safe_load(loader, **kwargs):
    """Wrap loader call with diagnostic; returns None on failure."""
    try:
        df = loader(include_scrna=False, recompute=False, **kwargs)
        return df if (df is not None and not df.empty) else None
    except Exception as e:
        kw = ', '.join(f'{k}={v}' for k, v in kwargs.items())
        print(f"  !! load failed ({kw}): {e}")
        return None


def load_cross_metric(metric_key, cancers):
    """Long-form (source, target, cell_type, value, kind) frame for one cohort.

    For each ordered pair (source, target) in cancers x cancers:
      - source == target  -> EBB&Flow @ HEADLINE_VERSION       (kind='diag')
      - source != target  -> EBB&Flow (cross) @ v7/from_source (kind='cross')
    Plus, for each target:
      - Platform segmentation @ None                                  (kind='mm')
        with source = MM_SENTINEL.
    """
    meta = METRICS[metric_key]
    loader = meta['loader']
    value_col = meta['value_col']
    rows = []

    for source, target in product(cancers, cancers):
        if source == target:
            df = _safe_load(
                loader, cancer=target, method="EBB&Flow",
                version=HEADLINE_VERSION,
            )
            kind = 'diag'
        else:
            cross_version = f"{HEADLINE_VERSION}/from_{source}"
            df = _safe_load(
                loader, cancer=target, method="EBB&Flow (cross)",
                version=cross_version,
            )
            kind = 'cross'
        if df is None:
            continue
        sub = df[['cell_type', value_col]].copy()
        sub = sub.rename(columns={value_col: 'value'})
        sub['source'] = source
        sub['target'] = target
        sub['kind'] = kind
        rows.append(sub)

    for target in cancers:
        df = _safe_load(
            loader, cancer=target, method="MM Segmentation", version=None,
        )
        if df is None:
            continue
        sub = df[['cell_type', value_col]].copy()
        sub = sub.rename(columns={value_col: 'value'})
        sub['source'] = MM_SENTINEL
        sub['target'] = target
        sub['kind'] = 'mm'
        rows.append(sub)

    if not rows:
        return pd.DataFrame(
            columns=['source', 'target', 'cell_type', 'value', 'kind']
        )
    return pd.concat(rows, ignore_index=True)


print("Loading cross-application data...")
cross_data_by_metric = {}
for metric_key in METRICS:
    cross_data_by_metric[metric_key] = load_cross_metric(
        metric_key, LINGHUA_DATASETS)
    df = cross_data_by_metric[metric_key]
    print(f"  {metric_key}: {len(df):,} rows "
          f"(diag={int((df['kind']=='diag').sum())}, "
          f"cross={int((df['kind']=='cross').sum())}, "
          f"mm={int((df['kind']=='mm').sum())})")

# %% [markdown]
# ## Load long-form 4-method benchmark data
#
# One long-form frame per metric, with rows for every `(linghua dataset, method, cell_type)` combination across the 4 benchmark methods. This is what feeds the boxplots in figure family 2.
#
# We re-load instead of reusing `cross_data_by_metric` because the cross frame only contains `EBB&Flow` + `MM Segmentation`; the boxplots also need `Proseg` and `Segger`. Cache hits make this cheap.

# %%
# =============================================================================
# (1b) Load 4-method benchmark data on lung-cohort datasets
# =============================================================================
#
# Schema (per metric):
#   cancer       : lung-cohort dataset code
#   method       : one of METHODS' method names
#   version      : version string or NaN (matches METHODS)
#   cell_type    : (string)
#   <value_col>  : the metric value
#
# The Section 1 metric loader, restricted to the 4 methods x lung-cohort datasets that feed the
# boxplots. We re-load (rather than reuse cross_data_by_metric) because
# that frame only contains EBB&Flow + platform segmentation; the boxplots also need Proseg
# and Segger.

def load_headline_metric_linghua(metric_key, datasets, methods):
    meta = METRICS[metric_key]
    loader = meta['loader']
    frames = []
    for cancer in datasets:
        for (method, version) in methods:
            try:
                df = loader(
                    cancer=cancer, method=method, version=version,
                    include_scrna=False, recompute=False,
                )
                if df is not None and not df.empty:
                    df = df.copy()
                    df['cancer'] = cancer
                    df['method'] = method
                    df['version'] = version
                    frames.append(df)
            except Exception as e:
                print(f"  !! {metric_key} {cancer} / {method} / {version}: {e}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


print("Loading 4-method headline data for linghua...")
headline_data_by_metric = {}
for metric_key in METRICS:
    headline_data_by_metric[metric_key] = load_headline_metric_linghua(
        metric_key, LINGHUA_DATASETS, METHODS)
    df = headline_data_by_metric[metric_key]
    if df.empty:
        print(f"  {metric_key}: EMPTY")
        continue
    counts = (df.assign(method_label=[
                  _method_label(m, v)
                  for m, v in zip(df['method'], df['version'])])
                .groupby('method_label').size())
    print(f"  {metric_key}: {len(df):,} rows total")
    for lbl, n in counts.items():
        print(f"    {lbl}: {n:,} rows")

# %% [markdown]
# ## Source × target heatmaps (lung cohort only; ratio = Fig. 2j)
#
# One figure per metric, three panels: raw, /diagonal, /platform segmentation. Rendered by `plot_source_target`, for the lung cohort.
#
# - **Raw panel** (`Reds`, vmin=0): absolute metric values. Diagonal cells (self-application) are highlighted with a black box. The cell text is auto-rescaled to keep digits in the [0.5, 5) range so contamination rates of order 1e-4 read as `0.91` rather than `0.00091` — the rescale factor is encoded in the colorbar label as `(×10^k)`.
# - **/diagonal panel** (`RdBu_r` centered at 1.0): each column divided by its diagonal value. >1 = worse than self-application; <1 = better than self-application. Diagonal becomes 1.0 by construction (uninformative but plotted for context).
# - **/platform-segmentation panel** (`RdBu_r` centered at 1.0): each column divided by the platform-segmentation value on that target. >1 = worse than platform segmentation; <1 = better than platform segmentation (i.e. cross-applied EBB&Flow beats the standard baseline on that target).
#
# Each panel has a right-side row-mean strip and a bottom column-mean strip showing **off-diagonal** means only (rows: average performance of a source-trained model on non-self targets; columns: average performance of non-self models on this target).

# %%
# =============================================================================
# (2) Source x target heatmaps (lung cohort)
# =============================================================================
#
# Source x target heatmaps, raw and normalized.

# --- aggregation + normalization ------------------------------------------------

def source_target_matrix(df, cancers):
    """Build a (source x target) matrix of metric values, averaged across
    cell types. Returns (matrix, mm_series).

    The platform-segmentation baseline rows (kind='mm') are excluded from the matrix; they are
    returned separately as a target -> mm_value series for use by the
    `over_mm` normalization.
    """
    if df.empty:
        return (pd.DataFrame(index=cancers, columns=cancers, dtype=float),
                pd.Series(index=cancers, dtype=float))

    ef = df[df['kind'].isin(['diag', 'cross'])]
    grp = (ef.groupby(['source', 'target'])['value']
             .mean().reset_index())
    mat = grp.pivot(index='source', columns='target', values='value')
    mat = mat.reindex(index=cancers, columns=cancers)

    mm = df[df['kind'] == 'mm']
    mm_series = (mm.groupby('target')['value'].mean().reindex(cancers))
    return mat, mm_series


def normalize_by_diagonal(mat):
    """Divide each column by its diagonal element. Diagonal becomes 1.0;
    columns whose diagonal is missing or zero are returned as NaN.
    """
    out = mat.copy()
    for col in mat.columns:
        diag = mat.at[col, col] if col in mat.index else np.nan
        if pd.isna(diag) or diag == 0:
            out[col] = np.nan
        else:
            out[col] = mat[col] / diag
    return out


def normalize_by_mm(mat, mm_series):
    """Divide each column j by platform segmentation's value on target j."""
    out = mat.copy()
    for col in mat.columns:
        denom = mm_series.get(col, np.nan)
        if pd.isna(denom) or denom == 0:
            out[col] = np.nan
        else:
            out[col] = mat[col] / denom
    return out


def _off_diagonal_marginals(M):
    """Compute off-diagonal row and column means for a square matrix.

    Diagonal is matched by label (not position) so it works even if
    index/columns differ in order.
    """
    A = M.values.astype(float).copy()
    mask = np.ones_like(A, dtype=bool)
    col_pos = {c: j for j, c in enumerate(M.columns)}
    for i, src in enumerate(M.index):
        if src in col_pos:
            mask[i, col_pos[src]] = False
    A_off = np.where(mask, A, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        row_means = np.nanmean(A_off, axis=1)
        col_means = np.nanmean(A_off, axis=0)
    return (pd.Series(row_means, index=M.index, name='row_offdiag_mean'),
            pd.Series(col_means, index=M.columns, name='col_offdiag_mean'))


# --- heatmap renderer -----------------------------------------------------------

def _draw_heatmap(ax, M, cmap, vmin, vmax, center=None, fmt='.2g',
                  cbar=True, cbar_label=None, title=None,
                  highlight_diag=True, xticklabels=True, yticklabels=True,
                  show_xlabel=True, show_ylabel=True, label_map=None,
                  xtick_rotation=35):
    """Render a single heatmap onto `ax`.

    `label_map` is an optional dict applied to BOTH index and column labels
    (so e.g. 'P4_LUAD' renders as 'P4 LUAD').
    """
    im = ax.imshow(M.values, cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(M.columns)))
    ax.set_yticks(range(len(M.index)))
    if label_map is None:
        label_map = {}
    if xticklabels:
        ax.set_xticklabels([label_map.get(c, c) for c in M.columns],
                           rotation=xtick_rotation, ha='center',
                           # vertical labels hang below the tick
                           rotation_mode='default' if xtick_rotation == 90 else 'anchor')
        ax.tick_params(axis='x', pad=6)
    else:
        ax.tick_params(axis='x', labelbottom=False)
    if yticklabels:
        ax.set_yticklabels([label_map.get(r, r) for r in M.index])
    else:
        ax.tick_params(axis='y', labelleft=False)
    if show_xlabel:
        ax.set_xlabel('Target')
    if show_ylabel:
        ax.set_ylabel('Source')
    if title is not None:
        ax.set_title(title)
    elif cbar_label is not None:
        # Colorbar label promoted to a single-line heatmap title.
        ax.set_title(cbar_label)

    span = max(abs(vmax - (center if center is not None else 0)),
               abs((center if center is not None else 0) - vmin))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isnan(v):
                continue
            if center is None:
                lum = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
                color = 'white' if lum > 0.55 else 'black'
            else:
                lum = abs(v - center) / span if span > 0 else 0
                color = 'white' if lum > 0.55 else 'black'
            ax.text(j, i, format(v, fmt), ha='center', va='center',
                    color=color, fontsize=6.5)

    if highlight_diag:
        for i, src in enumerate(M.index):
            if src in M.columns:
                j = list(M.columns).index(src)
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                           fill=False, edgecolor='black',
                                           lw=1.0))
    if cbar:
        plt.colorbar(im, ax=ax, shrink=0.7)
    return im


def _draw_panel_with_marginals(fig, gs_panel, M, *, cmap, vmin, vmax,
                               center=None, fmt='.2g',
                               cbar_label=None, title=None,
                               yticklabels=True, show_ylabel=True,
                               label_map=None, xtick_rotation=35):
    """Heatmap with right-side row-mean strip and bottom column-mean strip,
    all sharing the same colormap and value range. Marginals show
    OFF-DIAGONAL means.
    """
    n_rows, n_cols = M.shape
    sub = gs_panel.subgridspec(
        2, 4,
        width_ratios=[n_cols, 1, 0.15, 0.4],
        height_ratios=[n_rows, 1],
        wspace=0.10, hspace=0.10,
    )
    ax_main = fig.add_subplot(sub[0, 0])
    ax_right = fig.add_subplot(sub[0, 1], sharey=ax_main)
    ax_bot = fig.add_subplot(sub[1, 0], sharex=ax_main)
    ax_cbar = fig.add_subplot(sub[0, 3])

    # The colorbar label is promoted to a single-line title (drawn below,
    # once the block is laid out); `title` (caller-supplied, usually None)
    # takes precedence.
    _draw_heatmap(
        ax_main, M, cmap=cmap, vmin=vmin, vmax=vmax, center=center,
        fmt=fmt, cbar=False,
        title=None,
        highlight_diag=True,
        xticklabels=False, yticklabels=yticklabels,
        show_xlabel=False, show_ylabel=show_ylabel,
        label_map=label_map,
    )

    row_means, col_means = _off_diagonal_marginals(M)
    row_strip = pd.DataFrame(row_means.values.reshape(-1, 1),
                             index=M.index, columns=['mean'])
    col_strip = pd.DataFrame(col_means.values.reshape(1, -1),
                             index=['mean'], columns=M.columns)

    _draw_heatmap(
        ax_right, row_strip, cmap=cmap, vmin=vmin, vmax=vmax, center=center,
        fmt=fmt, cbar=False, title=None, highlight_diag=False,
        xticklabels=False, yticklabels=False,
        show_xlabel=False, show_ylabel=False, label_map=label_map,
    )
    # 'mean' starts at the strip's left edge (no tick mark) so it does not
    # reach back under the heatmap's corner.
    ax_right.set_xticks([-0.5])
    ax_right.set_xticklabels(['mean'], rotation=0, ha='left')
    ax_right.tick_params(axis='x', labelbottom=True, length=0)

    _draw_heatmap(
        ax_bot, col_strip, cmap=cmap, vmin=vmin, vmax=vmax, center=center,
        fmt=fmt, cbar=False, title=None, highlight_diag=False,
        xticklabels=True, yticklabels=yticklabels,
        show_xlabel=True, show_ylabel=False, label_map=label_map,
        xtick_rotation=xtick_rotation,
    )
    ax_bot.set_yticks([0])
    if yticklabels:
        ax_bot.set_yticklabels(['mean'])

    im = ax_main.images[0]
    plt.colorbar(im, cax=ax_cbar)

    # Title centered over the whole block (heatmap, mean strip, colorbar): a
    # title wider than the heatmap would otherwise hang off its left edge.
    title = title if title is not None else cbar_label
    if title is not None:
        x_mid = 0.5 * (ax_main.get_position().x0 + ax_cbar.get_position().x1)
        ax_main.annotate(title, xy=(x_mid, 1),
                         xycoords=('figure fraction', 'axes fraction'),
                         xytext=(0, mpl.rcParams['axes.titlepad']),
                         textcoords='offset points', ha='center', va='bottom',
                         fontsize=mpl.rcParams['axes.titlesize'],
                         annotation_clip=False)
    return ax_main


def _ratio_vabs(M):
    """Symmetric half-range around 1.0 covering the matrix and its
    off-diagonal marginals."""
    if not M.notna().any().any():
        return 1.0
    rm, cm = _off_diagonal_marginals(M)
    cand = [float(np.nanmax(np.abs(M.values - 1.0)))]
    for s in (rm, cm):
        if s.notna().any():
            cand.append(float(np.nanmax(np.abs(s.values - 1.0))))
    vabs = max(cand)
    return vabs if vabs > 0 else 1.0


def source_target_panels(metric_key, mat, mm_series):
    """The three source x target panels for one metric, in order raw,
    /diagonal, /platform segmentation. Each is a dict of _draw_panel_with_marginals arguments:
    M, cmap, vmin, vmax, center, fmt, cbar_label. Color ranges cover the
    off-diagonal marginal strips as well as the matrix."""
    meta = METRICS[metric_key]

    # --- raw ---
    if mat.notna().any().any():
        vmax_candidates = [float(np.nanmax(mat.values))]
        rm, cm = _off_diagonal_marginals(mat)
        for s in (rm, cm):
            if s.notna().any():
                vmax_candidates.append(float(np.nanmax(s.values)))
        vmax = max(vmax_candidates)
        vmax = vmax if vmax > 0 else 1.0
    else:
        vmax = 1.0

    # Auto-rescale raw values so cell text stays short. Pick 10^k such that
    # vmax lands in [0.5, 5); the rescale factor is annotated on the cbar.
    if vmax > 0 and np.isfinite(vmax):
        scale_exp = int(np.floor(np.log10(vmax / 0.5))) if vmax > 0 else 0
    else:
        scale_exp = 0
    scale = 10.0 ** (-scale_exp)
    raw_unit = meta['cbar_raw']
    if scale_exp != 0:
        raw_unit_label = f"{raw_unit} (×10$^{{{scale_exp}}}$)"
    else:
        raw_unit_label = raw_unit

    nd = normalize_by_diagonal(mat)
    nm = normalize_by_mm(mat, mm_series)
    vabs_d, vabs_m = _ratio_vabs(nd), _ratio_vabs(nm)
    return [
        dict(M=mat * scale, cmap='Reds', vmin=0, vmax=vmax * scale,
             center=None, fmt='.2g', cbar_label=raw_unit_label),
        dict(M=nd, cmap='RdBu_r', vmin=1 - vabs_d, vmax=1 + vabs_d,
             center=1.0, fmt='.2f', cbar_label='Ratio to diagonal'),
        dict(M=nm, cmap='RdBu_r', vmin=1 - vabs_m, vmax=1 + vabs_m,
             center=1.0, fmt='.2f',
             cbar_label='Ratio to Platform segmentation (target)'),
    ]

def _attach_source_target(fig, df, mat, mm_series, prefix=''):
    """Source data for a source x target grid: the per-cell-type values it averages,
    and the three matrices it draws (raw, /diagonal, /platform segmentation)."""
    attach_data(fig, df[['source', 'target', 'kind', 'cell_type', 'value']], f'{prefix}per_cell_type')
    attach_data(fig, mat.rename_axis(index='source', columns=None), f'{prefix}raw')
    attach_data(fig, normalize_by_diagonal(mat).rename_axis(index='source', columns=None),
                f'{prefix}ratio_to_diagonal')
    attach_data(fig, normalize_by_mm(mat, mm_series).rename_axis(index='source', columns=None),
                f'{prefix}ratio_to_platform_seg')


# Native canvas (pt) of the source x target panel (see BAR_NATIVE_PT).
ST_NATIVE_PT = (1310, 506)


def plot_source_target(metric_key, mat, mm_series, *, label_map,
                       figsize=None):
    """Three-panel figure for one metric on one cohort: raw, /diag, /platform segmentation.
    `label_map` maps dataset codes to tick labels."""
    meta = METRICS[metric_key]
    if figsize is None:
        # Native working size at the target linghua-heatmap AR (440x170 pt),
        # scaled to the reference font proportion. _save_exact vector-scales
        # this uniformly to the 440x170 box. The inter-panel gap (wspace) is
        # the release valve for the small AR difference vs. the reference.
        figsize = (ST_NATIVE_PT[0] / 72.0, ST_NATIVE_PT[1] / 72.0)

    fig = plt.figure(figsize=figsize)
    # Tight outer borders + generous inter-panel spacing. The default figure
    # margins leave large absolute outer gaps on a wide figure (which persist
    # after the vector-scale to 440x170), while wspace between the three
    # panels was comparatively small -- giving too much border and too little
    # separation. Pull the borders in and open up wspace so each panel's
    # right-side colorbar clears the next panel's y-tick labels.
    # Cell aspect + spacing tuned to fill the 440x170 box while keeping a
    # legible inter-panel gap. With 3 panels, width is the binding constraint,
    # so forcing square cells would leave the panels short and the gaps tight;
    # instead cells are left slightly taller than wide (AR ~1.4) so the panels
    # fill the vertical band, and wspace is set so the *clear* whitespace
    # between panels is >= 3x the tick-label font size (~10 pt final at this
    # scale). top/bottom are pushed out to use the full height without
    # clipping the column-mean strip labels or the 'Target' x-label; left/right
    # pull the outer borders in. Verified: clear gap ~10 pt, no clipping.
    # top pulled down from 0.975 to leave vertical room for the single-line
    # per-panel titles (promoted from the colorbar labels).
    # Margins and wspace sized for TYPE_PT text (page_type): the sample labels
    # appear once, on the left panel, and the x labels stand vertical because
    # at that size they are taller than a column is wide.
    gs = fig.add_gridspec(1, 3, left=0.085, right=0.965,
                          top=0.94, bottom=0.23, wspace=0.16)

    for k, panel in enumerate(source_target_panels(metric_key, mat, mm_series)):
        _draw_panel_with_marginals(
            fig, gs[0, k], panel['M'],
            cmap=panel['cmap'], vmin=panel['vmin'], vmax=panel['vmax'],
            center=panel['center'], fmt=panel['fmt'],
            cbar_label=panel['cbar_label'], title=None,
            yticklabels=(k == 0), show_ylabel=(k == 0), label_map=label_map,
            xtick_rotation=90,
        )

    return fig


for metric_key in METRICS:
    df = cross_data_by_metric[metric_key]
    mat, mm_series = source_target_matrix(df, LINGHUA_DATASETS)
    if not mat.notna().any().any():
        print(f"  !! no data for {metric_key} source-target heatmap")
        continue
    name = f"fig_st_{METRICS[metric_key]['short']}_linghua"
    with page_type(name, ST_NATIVE_PT[0]):
        fig = plot_source_target(metric_key, mat, mm_series,
                                 label_map=DATASET_LABELS)
        _attach_source_target(fig, df, mat, mm_series)
        _save_maybe_exact(fig, name)
    show_figures()

# %% [markdown]
# ## 4-method boxplots over (dataset × cell type) on the lung cohort (not in the paper)
#
# One figure per metric. x-axis = the 4 benchmark methods, one box per method, colored via `METHOD_COLORS`. Each data point overlaid on the box is a single `(linghua dataset, cell_type)` pair: the metric value computed for that method on that cell type in that dataset.
#
# **Significance brackets.** Within each boxplot, three brackets — EBB&Flow vs each of platform segmentation, Proseg, Segger — drawn via one-sided **paired Wilcoxon signed-rank** with:
# - units paired by `(cancer, cell_type)`
# - one-sided alternative `'less'` (contamination metrics are lower-is-better, so EBB&Flow improving over the baseline means EBB&Flow's value is *less* than the baseline's)
# - `_p_to_stars` thresholds as in Section 1: `* < 5e-2`, `** < 1e-2`, `*** < 1e-3`, `**** < 1e-4`. Red stars on the high-p tail flag the case where the test is significant in the OPPOSITE direction (EBB&Flow worse).
#
# **Why pair on (cancer, cell_type) rather than just on cell_type or just on cancer.** The metric scale varies enormously across (dataset, cell_type) — both because cancers differ in their cell-type composition (and density, transcript-per-cell counts, marker quality) and because cell types differ in their baseline contamination susceptibility. Pairing on the full `(cancer, cell_type)` key removes both sources of variance from the test, which is the same pairing Section 1 uses for DE concordance (pairing on `pair`) and marker specificity (pairing on `(cell_type, marker)`). Pooling unpaired across datasets would let an easier dataset dominate the test through sheer N.
#
# The same `(cancer, cell_type)` key is used as the unit shown in the scatter overlay, so the boxes and the test see exactly the same data.
#
# **Y-axis scaling.** Contamination metrics span > 1 order of magnitude across (cancer, cell_type) units, with a long upper tail of high-contamination outliers. On a linear axis the boxes get compressed into the bottom ~30% of the panel and method-to-method differences read as small absolute shifts. Default `y_scale='log'` expands the dense bottom region and makes the differences proportional. Alternatives: `'linear'` (full range, original behaviour) or `'linear_trimmed'` (linear cap at the 99th percentile of the pooled distribution). Bracket geometry is computed in display units so the visual point-spacing of the brackets is the same on any scale.

# %%
# =============================================================================
# (3) 4-method boxplots over (dataset, cell_type) on the lung cohort
# =============================================================================
#
# Per metric: one box per method. Each point is a single (cancer, cell_type)
# pair. Paired Wilcoxon EBB&Flow vs each baseline, paired by (cancer, cell_type).
#
# Helpers follow the Section 1 grouped_box_plot but flatten
# the "group per dataset" axis -- here we have ONE group total (the whole
# lung cohort) and the x-axis is methods, not datasets.

# -----------------------------------------------------------------------------
# X-tick label overrides. Display-only relabeling for the boxplot x-axis;
# the pivots, paired-test lookups, and METHOD_COLORS keying are unchanged.
# Parallels _HEATMAP_LABEL_OVERRIDES in Section 1, which abbreviates the same 'Platform segmentation' label on heatmap
# x-ticks for the same reason -- at 35-deg rotation the full label sweeps
# across the adjacent column. Add other methods here if their full names
# encroach on neighboring ticks in future cohorts.
# -----------------------------------------------------------------------------
_BOX_XTICK_OVERRIDES = {
    'Platform segmentation': 'Plat-Seg',
}


def _box_xtick_labels(method_labels):
    return [_BOX_XTICK_OVERRIDES.get(m, m) for m in method_labels]


# -----------------------------------------------------------------------------
# Stats helpers (as in Section 1).
# -----------------------------------------------------------------------------

def _wilcoxon_paired(values_a, values_b, alternative='less'):
    """Paired Wilcoxon signed-rank, one-sided. Returns (n_paired, p).
    NaN-safe via row-wise mask. Returns p=NaN when n<5 or when scipy raises
    ValueError (e.g. all paired differences are zero).
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 5:
        return len(a), np.nan
    try:
        res = stats.wilcoxon(a, b, alternative=alternative,
                             zero_method='wilcox')
        return len(a), float(res.pvalue)
    except ValueError:
        return len(a), np.nan


def _p_to_stars(p):
    """Map p-value to (label, color). Red labels flag the case where the
    test is significant in the OPPOSITE direction (EBB&Flow worse).
    """
    if pd.isna(p):
        return 'ns', 'tab:gray'
    if p < 1e-4:  return '****', 'black'
    if p < 1e-3:  return '***',  'black'
    if p < 1e-2:  return '**',   'black'
    if p < 5e-2:  return '*',    'black'
    if p > 1 - 1e-4: return '****', 'red'
    if p > 1 - 1e-3: return '***',  'red'
    if p > 1 - 1e-2: return '**',   'red'
    if p > 1 - 5e-2: return '*',    'red'
    return 'ns', 'tab:gray'


def _build_paired_wide(df, value_col, methods_order):
    """Pivot long-form (cancer, cell_type, method, value) to a wide frame
    indexed by (cancer, cell_type) with one column per method label.

    Rows where ANY method in methods_order is missing are dropped, so the
    same (cancer, cell_type) set feeds every box and every paired test.
    This is the apples-to-apples filter; without it, EBB&Flow could end up
    being tested on a different (cancer, cell_type) subset than Proseg.
    """
    work = df.copy()
    work['method_label'] = [
        _method_label(m, v)
        for m, v in zip(work['method'], work['version'])
    ]
    method_labels = [_method_label(m, v) for (m, v) in methods_order]
    # Mean across any duplicate (cancer, cell_type, method_label) rows
    # (shouldn't happen with the loader, but be defensive).
    wide = (work.groupby(['cancer', 'cell_type', 'method_label'])
                [value_col].mean().reset_index()
                .pivot(index=['cancer', 'cell_type'],
                       columns='method_label', values=value_col))
    # Keep only rows where every method has a value.
    have_all = wide[method_labels].notna().all(axis=1)
    return wide.loc[have_all, method_labels]


# -----------------------------------------------------------------------------
# Box plot
# -----------------------------------------------------------------------------

def paired_method_box_plot(
        df, metric_key,
        methods_order=None, figsize=None, y_min=None,
        y_scale='log', y_pad_frac=0.18,
        box_width=0.55, box_pad=0.18,
        box_range=(25, 75), whisker_range=(5, 95),
        center_stat='median',
        show_points=True, point_size=10, point_alpha=0.55,
        point_jitter=0.13,
        bracket_height_pt=5, step_pt=14, text_pad_pt=3.5,
        asterisk_drop_pt=2.5, bracket_fontsize=8,
        bracket_color='k', bracket_linewidth=0.9):
    """One figure: x-axis = methods, one box per method. Points = paired
    (cancer, cell_type) values. Brackets: the LAST method in
    methods_order vs each of the others, via paired Wilcoxon (EBB&Flow vs
    the three baselines with the default METHODS order).

    Box body = box_range percentiles (default 25-75), whiskers =
    whisker_range (default 5-95), center line = median.

    Pairs are restricted to (cancer, cell_type) units where every method
    in methods_order has a value -- so the boxes, the points, and the test
    all see the same set.
    """
    meta = METRICS[metric_key]
    value_col = meta['value_col']
    # contamination metrics are lower-is-better -> EBB&Flow improving means
    # its value < baseline's. alternative='less' on (chosen, baseline).
    alternative = 'less' if meta['lower_is_better'] else 'greater'

    if methods_order is None:
        methods_order = list(METHODS)
    if df.empty:
        print(f"  !! no data for {metric_key} box plot")
        return None

    wide = _build_paired_wide(df, value_col, methods_order)
    if wide.empty:
        print(f"  !! no (cancer, cell_type) pairs with all 4 methods "
              f"for {metric_key}")
        return None

    method_labels = [_method_label(m, v) for (m, v) in methods_order]
    n_methods = len(methods_order)
    n_pairs = len(wide)

    if figsize is None:
        width = max(4.0, 1.05 * n_methods + 1.4)
        height = 4.0
        figsize = (width, height)
    fig, ax = plt.subplots(figsize=figsize)

    # ---- per-method descriptive stats + raw values ----
    stats_dict = {}
    raw_values = {}
    for label in method_labels:
        vals = wide[label].dropna().values
        center = (float(np.median(vals)) if center_stat == 'median'
                  else float(np.mean(vals)))
        stats_dict[label] = {
            'center': center,
            'q_lo': float(np.percentile(vals, box_range[0])),
            'q_hi': float(np.percentile(vals, box_range[1])),
            'wlo':  float(np.percentile(vals, whisker_range[0])),
            'whi':  float(np.percentile(vals, whisker_range[1])),
            'n':    int(len(vals)),
        }
        raw_values[label] = vals

    # ---- Paired Wilcoxon EBB&Flow vs each baseline ----
    chosen_label = method_labels[-1]
    p_lookup = {}
    for base_label in method_labels[:-1]:
        sub = wide[[chosen_label, base_label]].dropna()
        if sub.empty:
            p_lookup[base_label] = np.nan
            continue
        _, p = _wilcoxon_paired(sub[chosen_label].values,
                                 sub[base_label].values,
                                 alternative=alternative)
        p_lookup[base_label] = p

    # ---- Draw boxes (and optional points) ----
    rng = np.random.default_rng(0)
    x_positions = np.arange(n_methods, dtype=float)

    for k, ((method, version), label) in enumerate(zip(methods_order, method_labels)):
        x_pos = x_positions[k]
        s = stats_dict[label]
        color = METHOD_COLORS[method]

        box = mpatches.Rectangle(
            (x_pos - box_width / 2, s['q_lo']),
            box_width, s['q_hi'] - s['q_lo'],
            facecolor=color, edgecolor='black', linewidth=0.6, zorder=2)
        ax.add_patch(box)
        ax.plot([x_pos, x_pos], [s['wlo'], s['q_lo']],
                color='black', lw=0.7, zorder=1)
        ax.plot([x_pos, x_pos], [s['q_hi'], s['whi']],
                color='black', lw=0.7, zorder=1)
        cap_half = box_width / 4
        ax.plot([x_pos - cap_half, x_pos + cap_half], [s['wlo'], s['wlo']],
                color='black', lw=0.7, zorder=1)
        ax.plot([x_pos - cap_half, x_pos + cap_half], [s['whi'], s['whi']],
                color='black', lw=0.7, zorder=1)
        ax.plot([x_pos - box_width / 2, x_pos + box_width / 2],
                [s['center'], s['center']],
                color='black', lw=1.2, zorder=3)

        if show_points:
            vals = raw_values[label]
            jx = rng.uniform(-point_jitter, point_jitter, size=len(vals))
            ax.scatter(np.full(len(vals), x_pos) + jx, vals,
                       s=point_size, color=color, edgecolor='black',
                       linewidth=0.25, alpha=point_alpha, zorder=4)

    ax.set_xticks(x_positions)
    # Tick label rotation matches the Section 1 grouped_box_plot:
    # rotation=35, ha='center', rotation_mode='anchor' anchors the label
    # baseline under the tick rather than letting the right-aligned text
    # at 20deg float off-axis. tick_params(pad=8) gives a clean visual gap
    # below the spine (matches TICK_LABEL_PAD_PT in Section 1 figures).
    ax.set_xticklabels(_box_xtick_labels(method_labels),
                       rotation=35, ha='center',
                       rotation_mode='anchor')
    ax.tick_params(axis='x', pad=8)
    ax.set_xlim(-0.55, n_methods - 1 + 0.55)
    ax.set_ylabel(meta['title'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ---- Y-scale + axis range ----
    # y_scale options:
    #   'log'             -- log axis. Default for contamination metrics:
    #                        rates are bounded below by 0 and typically span
    #                        an order of magnitude or more, so log expands
    #                        the dense bottom region where the boxes live
    #                        and keeps the upper tail visible. Method-to-
    #                        method differences read proportionally rather
    #                        than being dominated by a handful of outliers.
    #   'linear'          -- linear axis, full data range visible.
        #   'linear_trimmed'  -- linear axis clipped at the 99th percentile of
    #                        the pooled point distribution. Outlier points
    #                        beyond the cap are clipped by the axes (they
    #                        still exist in the data, just not on the
    #                        figure). Use when log feels too aggressive and
    #                        the tail is just a few stragglers.
    if y_scale not in ("log", "linear", "linear_trimmed"):
        raise ValueError(f"y_scale must be log/linear/linear_trimmed, "
                         f"got {y_scale!r}")
    use_log = (y_scale == "log")

    if use_log:
        # Log scale needs strictly positive y. Contamination metrics are
        # always >= 0; values that are exactly 0 (e.g. a cell type with no
        # marker contamination) would silently get clipped by matplotlib.
        # Replace 0s with a small positive floor (half the smallest
        # positive observed value) so those points stay visible at the
        # bottom of the axes. Rebuild box/whisker stats from the clipped
        # arrays so box bottoms also sit at the floor rather than -inf.
        all_vals = np.concatenate([v for v in raw_values.values()])
        positive_vals = all_vals[all_vals > 0]
        if len(positive_vals) > 0:
            zero_floor = float(np.min(positive_vals)) / 2
        else:
            zero_floor = 1e-12
        for label in method_labels:
            vals = raw_values[label]
            n_zero = int((vals <= 0).sum())
            if n_zero > 0:
                print(f"  note: {n_zero} non-positive value(s) for {label} "
                      f"clipped to {zero_floor:.2e} for log axis")
                raw_values[label] = np.where(vals > 0, vals, zero_floor)
            v = raw_values[label]
            stats_dict[label].update({
                "q_lo": float(np.percentile(v, box_range[0])),
                "q_hi": float(np.percentile(v, box_range[1])),
                "wlo":  float(np.percentile(v, whisker_range[0])),
                "whi":  float(np.percentile(v, whisker_range[1])),
                "center": (float(np.median(v)) if center_stat == "median"
                           else float(np.mean(v))),
            })
        ax.set_yscale("log")

    # ---- Bracket geometry (axes-height-aware, in points) ----
    # Geometry math is done in axis *display* units: log10(y) for log
    # scale, y for linear. A "step of 14 points" is 14 points of vertical
    # pixel space regardless of axis scaling, which is the right invariant
    # for visual bracket spacing.
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height

    def _upper_ref(label):
        top = stats_dict[label]["whi"]
        if show_points:
            top = max(top, float(raw_values[label].max()))
        return top

    upper_all = {label: _upper_ref(label) for label in method_labels}
    ymax_data = max(upper_all.values())

    # For linear_trimmed, cap the visible range at the 99th percentile of
    # the pooled distribution. Outliers beyond the cap are clipped by the
    # axes (still in the data, not on the figure). The cap is bumped above
    # every box whisker so the brackets always fit.
    #
    # The bracket loop below uses `_upper_ref_capped` rather than the raw
    # `_upper_ref` -- without this the bracket y-coordinate would be the
    # outlier-point max (above the cap), so brackets float into invisible
    # axes space above the trimmed top spine.
    if y_scale == "linear_trimmed":
        pooled = np.concatenate([v for v in raw_values.values()])
        cap = float(np.percentile(pooled, 99))
        cap = max(cap, max(s["whi"] for s in stats_dict.values()) * 1.02)
        ymax_data = cap
        def _upper_ref_capped(label):
            return min(_upper_ref(label), cap)
    else:
        _upper_ref_capped = _upper_ref

    # Lower bound for the axes range.
    if y_min is not None:
        ymin_cur = y_min
    else:
        lows = [s["wlo"] for s in stats_dict.values()]
        if show_points:
            lows.append(min(float(v.min()) for v in raw_values.values()))
        ymin_cur = min(lows) if lows else 0.0
        if use_log:
            # On log scale the natural lower bound is the smallest *value*,
            # not the smallest minus a margin. zero_floor (computed above)
            # is already <= the smallest positive value, so this gives
            # breathing room.
            ymin_cur = min(ymin_cur, zero_floor)

    # Compute the new top of the axes so brackets fit in `total_pt_needed`
    # points without overlapping data. The arithmetic is in *display
    # units* (log10 for log scale, identity for linear).
    if use_log:
        ydisp_max = np.log10(ymax_data)
        ydisp_min = np.log10(ymin_cur)
    else:
        ydisp_max = ymax_data
        ydisp_min = ymin_cur

    n_brackets = len(methods_order) - 1
    total_pt_needed = n_brackets * step_pt + bracket_height_pt + text_pad_pt + 12
    scale_frac = total_pt_needed / ax_height_pt
    if scale_frac < 0.9:
        ydisp_top = (ydisp_max - scale_frac * ydisp_min) / (1 - scale_frac)
    else:
        ydisp_top = ydisp_max + y_pad_frac * (ydisp_max - ydisp_min)

    if use_log:
        ax.set_ylim(10**ydisp_min, 10**ydisp_top)
    else:
        ax.set_ylim(ydisp_min, ydisp_top)

    # Bracket geometry in display units.
    disp_range = ydisp_top - ydisp_min
    h_disp = (bracket_height_pt / ax_height_pt) * disp_range
    step_disp = (step_pt / ax_height_pt) * disp_range
    text_pad_disp = (text_pad_pt / ax_height_pt) * disp_range
    asterisk_drop_disp = (asterisk_drop_pt / ax_height_pt) * disp_range

    def _to_disp(y):
        return np.log10(y) if use_log else y

    def _from_disp(yd):
        return 10**yd if use_log else yd

    # ---- Draw brackets, working OUTWARD from EBB&Flow ----
    # Bracket order: closest baseline to EBB&Flow first (shortest bracket),
    # then progressively farther baselines stacked above. With METHODS in
    # the order [platform segmentation, Proseg, Segger, EBB&Flow], we draw Segger first
    # (adjacent), then Proseg, then platform segmentation (farthest).
    chosen_idx = n_methods - 1
    x_chosen = x_positions[chosen_idx]
    y_cursor_disp = _to_disp(_upper_ref_capped(chosen_label))
    for p_idx in range(chosen_idx - 1, -1, -1):
        base_label = method_labels[p_idx]
        x_base = x_positions[p_idx]
        y_other_disp = _to_disp(_upper_ref_capped(base_label))
        y_cursor_disp = max(y_cursor_disp, y_other_disp) + step_disp
        p = p_lookup.get(base_label, np.nan)
        txt, color = _p_to_stars(p)
        cur_pad_disp = (text_pad_disp
                        - (asterisk_drop_disp if "*" in txt else 0))
        y_bot = _from_disp(y_cursor_disp)
        y_top = _from_disp(y_cursor_disp + h_disp)
        y_text = _from_disp(y_cursor_disp + h_disp + cur_pad_disp)
        ax.plot([x_base, x_base, x_chosen, x_chosen],
                [y_bot, y_top, y_top, y_bot],
                lw=bracket_linewidth, color=bracket_color)
        ax.text((x_base + x_chosen) / 2, y_text,
                txt, ha="center", va="bottom",
                color=color, fontsize=bracket_fontsize)

    # n-pair annotation in the lower-right to show the sample size
    # directly. The number of paired (cancer, cell_type) units is identical
    # across all four boxes by construction (`_build_paired_wide` drops any
    # incomplete unit), so one annotation suffices.
    # n annotation goes in the upper-left, where empty space is reliable
    # across linear / log / linear_trimmed scales (bottom-right overlaps the
    # EBB&Flow scatter on log scale).
    ax.text(0.02, 0.98,
            f"n = {n_pairs} (cancer, cell type) pairs",
            transform=ax.transAxes, ha='left', va='top',
            fontsize=7, color='0.35')

    fig.tight_layout()
    return fig


# Per-metric y-scale defaults. Both contamination metrics span > 1 order
# of magnitude across (cancer, cell_type) units, so log is the right
# default -- it expands the dense bottom region where the boxes live and
# keeps the upper tail visible without compressing the method differences.
# Override to 'linear' for the literal data range, or 'linear_trimmed' for
# a 99th-percentile cap that hides a handful of outliers.
BOX_Y_SCALE = {
    'contamination_enrichment':       'log',
    'contamination_to_marker_ratio':  'log',
}

for metric_key in METRICS:
    fig = paired_method_box_plot(
        headline_data_by_metric[metric_key], metric_key,
        y_scale=BOX_Y_SCALE.get(metric_key, 'log'))
    if fig is None:
        continue
    short = METRICS[metric_key]['short']
    _save(fig, f"fig_box_4method_{short}_linghua")
    show_figures()

# %% [markdown]
# ## Cell type × target transfer-quality heatmaps (not in the paper)
#
# Rows = cell types, columns = target cancers (lung cohort). The cell value at `(c, t)` is the **off-diagonal mean** of cross-applied EBB&Flow on that `(cell type, target)`:
#
# $$
# \text{transfer}(c, t) \;=\; \frac{1}{|\{s : s \neq t\}|} \sum_{s \neq t} \text{cross}(s, t, c)
# $$
#
# i.e. for each `(cell_type, target)`, average the metric value across source models trained on every *other* lung-cohort cancer. This is the natural "how well does the model transfer to this dataset on this cell type" quantity: it does not depend on the diagonal, and a low contamination rate here means cross-application produced clean cell types regardless of which source was used.
#
# **Three normalization variants**, applied per-(target, cell_type) **before** the average-over-sources step (so each cell reads as a within-source ratio, then averaged across sources):
#
# - **`raw`**: absolute contamination rate. `Reds`, vmin=0. Lower = better transfer.
# - **`over_diag`**: `cross(s, t, c) / diag(t, c)` for each `s ≠ t`, then averaged. Reads as "fraction of self-application contamination rate when cross-applied". 1.0 means the cross model is as clean as the self-trained model; >1 means cross is worse. `RdBu_r` centered at 1.0.
# - **`over_mm`**: `cross(s, t, c) / mm(t, c)` for each `s ≠ t`, then averaged. Reads as "fraction of the platform-segmentation baseline when cross-applied". <1 means the cross-applied EBB&Flow still beats platform segmentation on this `(cell type, target)`, despite never having trained on this target. `RdBu_r` centered at 1.0.
#
# **Granularity note.** Denominators are per-(target, cell_type), not cross-cell-type-averaged. Mismatching granularities (per-cell-type EBB&Flow over cross-cell-type-averaged platform segmentation) would re-introduce an absolute-rate confound: rare cell types get tiny ratios independent of how the method actually performed. Per-(target, cell_type) denominators answer the right question for each cell.
#
# **Row ordering.** Cell types are sorted by the mean `over_diag` transfer ratio (descending) — the most-degraded cell types under cross-application sit at the top. The same row order is reused across all three normalization modes for the same metric so figures stack visually.
#
# The cell value at `(c, t)` is `NaN` if no source ≠ t produced data for that cell type on target t (the cell type is missing from the cross caches for every off-diagonal source on this target). The row label still appears as long as some `(c, t)` cell has data.

# %%
# =============================================================================
# (4) Cell type x target transfer-quality heatmaps
# =============================================================================
#
# Per (cell_type, target) transfer = mean over sources != target of the
# (optionally normalized) cross-applied EBB&Flow value at (source, target,
# cell_type). Normalization is per-(target, cell_type) and applied BEFORE
# the average-over-sources step.
#
# This is closely related to a per-cell-type cross-vs-self delta, which is
#   mean_s(cross[s,t,c]) - diag[t,c]    (or /diag, or /mm)
# i.e. the DIFFERENCE between cross and self-application. Here we want the
# LEVEL of transfer (just the cross value, optionally normalized) because
# the user-facing question is "how well does the model transfer" rather
# than "how much does the model degrade vs self-application". Both
# share the same per-(target, cell_type) granularity convention.

def cell_type_target_transfer(df, cancers, mode='raw'):
    """Build a (cell_type x target) matrix of cross-applied EBB&Flow levels.

    `mode`:
      - 'raw'        : mean_{s != t} cross[s, t, c]
      - 'over_diag'  : mean_{s != t} (cross[s, t, c] / diag[t, c])
      - 'over_mm'    : mean_{s != t} (cross[s, t, c] / mm[t, c])

    Returns a DataFrame indexed by cell type, columns are target cancers in
    `cancers` order. Cell types not seen in cross data yield no rows;
    (c, t) cells missing from the cross caches stay NaN.
    """
    if df.empty:
        return pd.DataFrame()

    cross_df = df[df['kind'] == 'cross'][
        ['source', 'target', 'cell_type', 'value']].rename(
            columns={'value': 'cross_value'})

    if mode == 'raw':
        cross_df = cross_df.copy()
        cross_df['transfer'] = cross_df['cross_value']
    elif mode == 'over_diag':
        diag_df = df[df['kind'] == 'diag'][
            ['target', 'cell_type', 'value']].rename(
                columns={'value': 'diag_value'})
        diag_lookup = (diag_df.groupby(['target', 'cell_type'])['diag_value']
                              .mean().reset_index())
        merged = cross_df.merge(diag_lookup, on=['target', 'cell_type'],
                                how='left')
        denom = merged['diag_value'].replace(0, np.nan)
        merged['transfer'] = merged['cross_value'] / denom
        cross_df = merged
    elif mode == 'over_mm':
        mm_df = df[df['kind'] == 'mm'][
            ['target', 'cell_type', 'value']].rename(
                columns={'value': 'mm_value'})
        mm_lookup = (mm_df.groupby(['target', 'cell_type'])['mm_value']
                          .mean().reset_index())
        merged = cross_df.merge(mm_lookup, on=['target', 'cell_type'],
                                how='left')
        denom = merged['mm_value'].replace(0, np.nan)
        merged['transfer'] = merged['cross_value'] / denom
        cross_df = merged
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Mean over sources within each (cell_type, target).
    grp = (cross_df.groupby(['cell_type', 'target'])['transfer']
                   .mean().reset_index())
    M = grp.pivot(index='cell_type', columns='target', values='transfer')
    cols_present = [c for c in cancers if c in M.columns]
    M = M[cols_present]
    return M


def _cell_type_order_by_over_diag_transfer(df, cancers):
    """Order cell types by mean over_diag transfer ratio (descending) so
    the most-degraded cell types under cross-application sit at the top.
    The same order is then reused across the three normalization modes.
    """
    M = cell_type_target_transfer(df, cancers, mode='over_diag')
    if M.empty:
        return []
    return list(M.mean(axis=1, skipna=True)
                 .sort_values(ascending=False, na_position='last').index)


def plot_cell_type_target_transfer(df, cancers, metric_key, mode, *,
                                    label_map, family, row_order=None,
                                    figsize=None):
    """Single-panel heatmap (cell_type x target) of transfer levels.

    Color convention:
      - raw         -> Reds, vmin=0. Lower is better (contamination metrics
                       are lower-is-better), so the lighter the cell the
                       better the transfer.
      - over_diag   -> RdBu_r centered at 1.0. red = worse than self-
                       application on that (cell type, target).
      - over_mm     -> RdBu_r centered at 1.0. red = worse than platform segmentation, blue =
                       cross-applied EBB&Flow still beats platform segmentation.
    """
    meta = METRICS[metric_key]
    M = cell_type_target_transfer(df, cancers, mode=mode)
    if M.empty:
        print(f"  !! no data for {metric_key} / {mode} ct-target transfer")
        return None

    if row_order is not None:
        ordered = [r for r in row_order if r in M.index]
        ordered += [r for r in M.index if r not in ordered]
        M = M.loc[ordered]

    n_ct, n_t = M.shape
    if figsize is None:
        figsize = (max(4.5, 0.55 * n_t + 2.0), max(3.0, 0.30 * n_ct + 0.8))
    fig, ax = plt.subplots(figsize=figsize)

    # Pick cmap / range / format / cbar label per mode.
    if mode == 'raw':
        cmap = 'Reds'
        if M.notna().any().any():
            vmax_raw = float(np.nanmax(M.values))
            vmax_raw = vmax_raw if vmax_raw > 0 else 1.0
        else:
            vmax_raw = 1.0
        # Rescale so cell text stays short (as in the source-target
        # heatmap above).
        if vmax_raw > 0 and np.isfinite(vmax_raw):
            scale_exp = int(np.floor(np.log10(vmax_raw / 0.5))) if vmax_raw > 0 else 0
        else:
            scale_exp = 0
        scale = 10.0 ** (-scale_exp)
        M_plot = M * scale
        vmin = 0.0
        vmax = vmax_raw * scale
        center = None
        cell_fmt = '.2g'
        raw_unit = meta['cbar_raw']
        cbar_label = (f"{raw_unit} (×10$^{{{scale_exp}}}$)"
                      if scale_exp != 0 else raw_unit)
    else:
        M_plot = M
        if M.notna().any().any():
            vabs = float(np.nanmax(np.abs(M.values - 1.0)))
            vabs = vabs if vabs > 0 else 1.0
        else:
            vabs = 1.0
        cmap = 'RdBu_r'
        vmin = 1 - vabs
        vmax = 1 + vabs
        center = 1.0
        cell_fmt = '.2f'
        cbar_label = ('ratio to diagonal' if mode == 'over_diag'
                      else 'ratio to Plat-Seg (target)')

    im = ax.imshow(M_plot.values, cmap=cmap, aspect='auto',
                   vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(M_plot.columns)))
    ax.set_xticklabels([label_map.get(c, c) for c in M_plot.columns],
                       rotation=35, ha='right')
    ax.set_yticks(range(len(M_plot.index)))
    ax.set_yticklabels(M_plot.index)
    ax.set_xlabel('target (eval)')
    ax.set_ylabel('cell type')

    # Cell text. NaN cells get nothing.
    span = max(abs(vmax - (center if center is not None else 0)),
               abs((center if center is not None else 0) - vmin))
    for i in range(M_plot.shape[0]):
        for j in range(M_plot.shape[1]):
            v = M_plot.values[i, j]
            if np.isnan(v):
                continue
            if center is None:
                lum = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
            else:
                lum = abs(v - center) / span if span > 0 else 0
            color = 'white' if lum > 0.55 else 'black'
            ax.text(j, i, format(v, cell_fmt), ha='center', va='center',
                    color=color, fontsize=6.5)

    ax.set_title(cbar_label)
    plt.colorbar(im, ax=ax, shrink=0.7)

    title_suffix = {
        'raw':       'Raw cross-applied level',
        'over_diag': 'Cross / self-application',
        'over_mm':   'Cross / Plat-Seg (target)',
    }[mode]
    fig.suptitle(
        f"{meta['title']} — cross-application transfer to target "
        f"by cell type, {family} ({title_suffix})",
        y=1.10, fontsize=9.5,
    )
    fig.tight_layout()
    return fig


for metric_key in METRICS:
    df = cross_data_by_metric[metric_key]
    # One cell-type order per metric, reused across modes so rows align.
    row_order = _cell_type_order_by_over_diag_transfer(df, LINGHUA_DATASETS)
    for mode in ('raw', 'over_diag', 'over_mm'):
        fig = plot_cell_type_target_transfer(
            df, LINGHUA_DATASETS, metric_key, mode,
            label_map=DATASET_LABELS, family='linghua family',
            row_order=row_order)
        if fig is None:
            continue
        short = METRICS[metric_key]['short']
        _save(fig, f"fig_transfer_{short}_linghua_{mode}")
        show_figures()


print("\nDone. All figures in figures/linghua/.")

# %% [markdown]
# ## Cell-type × metric summary heatmaps (not in the paper)
#
# Two figures, one per normalization (`over_diag`, `over_mm`). Rows = cell types. Columns = the two contamination metrics (`Contamination enrichment`, `Contamination-to-marker ratio`). Cell value at `(c, metric)` is the **across-target mean** of the corresponding row in the Figure 3 transfer-quality heatmap for that metric and normalization:
#
# $$
# \text{summary}(c, \text{metric}) \;=\; \frac{1}{|T_c|} \sum_{t \in T_c} \text{transfer}(c, t; \text{metric}, \text{mode})
# $$
#
# where `T_c` is the set of lung-cohort targets with at least one cross-applied source producing data for cell type `c` (so a cell type that's missing on one target still contributes through the other targets).
#
# Reading the value:
# - **`over_diag`**: 1.0 means cross-application is as clean as self-application on this cell type, on average across lung-cohort targets. >1 = worse than self-application; <1 = somehow cleaner than self-application (unusual, would warrant investigation).
# - **`over_mm`**: <1 means cross-applied EBB&Flow still beats platform segmentation on this cell type on average. >1 means cross-application has degraded enough that platform segmentation is now the better choice for this cell type.
#
# **Rationale for the column choice.** This figure is the "column marginal" of the transfer-quality heatmaps — a row there tells you how cell type `c` transfers across the seven lung-cohort targets; this figure's column tells you the same thing summarized to one number per metric. Two metrics side-by-side lets a reader see when a cell type transfers well on one metric but not the other (e.g., contamination rate stays low but the marker-ratio degrades — i.e. EBB&Flow leaks fewer foreign transcripts in but is missing more of the canonical marker for this cell type).
#
# **Row ordering.** Both figures share a single cell-type ordering, computed once from the `over_diag` figure's mean across the two metric columns (descending — most-degraded cell types at the top). The shared order means a reader running their eye horizontally across the two figures compares the same cell type's `over_diag` value to its `over_mm` value, which is the intended side-by-side comparison. To use `over_mm`'s ordering instead, change the `mode` argument to `_shared_celltype_order` in the driver loop.
#
# Choice of `over_diag` as the seed ordering: it answers the more fundamental "did the model transfer to this cell type" question. `over_mm` mixes EBB&Flow's transfer quality with platform segmentation's per-cell-type baseline, so its ordering reflects two effects rather than one and is harder to interpret directly.

# %%
# =============================================================================
# (5) Cell type x metric summary heatmaps
# =============================================================================
#
# Two figures, one per normalization mode. Rows = cell types, columns = the
# two contamination metrics. Cell value = across-target mean of the
# corresponding (cell_type, target) entry in the transfer-quality
# heatmap.
#
# Implementation reuses `cell_type_target_transfer` from the transfer-quality heatmaps so the
# summary is mechanically guaranteed to be the row mean of that figure --
# i.e. the two figures cannot diverge by accident.

# -----------------------------------------------------------------------------
# X-tick display strings. Display-only relabeling for the summary heatmap
# x-axis; the dataframe columns are still keyed by the canonical
# METRICS[metric_key]['title'] strings ('Contamination enrichment',
# 'Contamination-to-marker ratio'), so cell_type_summary_matrix's output
# is unchanged. We only swap what gets rendered.
#
# Two-line labels at rotation=0 are visually centered under each tick, in
# contrast to the rotated-anchor approach that put the label's right edge
# under the tick. Line breaks are chosen at natural word boundaries:
#   - 'Contamination enrichment'      -> 'Contamination\nenrichment'
#   - 'Contamination-to-marker ratio' -> 'Contamination-to-marker\nratio'
# The second keeps the compound noun 'Contamination-to-marker' together
# on one line; the trailing 'ratio' alone reads as the qualifier.
# -----------------------------------------------------------------------------
_SUMMARY_XTICK_DISPLAY = {
    'Contamination enrichment':       'Contamination\nenrichment',
    'Contamination-to-marker ratio':  'Contamination-to-marker\nratio',
}


def cell_type_summary_matrix(mode, row_order=None):
    """Build a (cell_type x metric) summary matrix for one normalization mode.

    For each metric, compute the (cell_type x target) transfer
    matrix and average across targets, skipping NaN cells. Cell types that
    appear in any metric are included; missing-metric cells stay NaN.

    Returns a DataFrame indexed by cell_type with one column per metric_key
    in METRICS.

    `row_order`: optional list of cell types in desired top-to-bottom
    order. Cells not present in the data are dropped; cells present in the
    data but not in row_order are appended in alphabetical order at the
    bottom. Pass `None` to fall back to within-figure sorting by mean
    across metric columns (descending). Use the driver loop's shared
    ordering whenever you're rendering both `over_diag` and `over_mm` --
    keeping rows aligned across the two figures makes side-by-side
    comparison readable.
    """
    per_metric_means = {}
    for metric_key in METRICS:
        df = cross_data_by_metric[metric_key]
        M = cell_type_target_transfer(df, LINGHUA_DATASETS, mode=mode)
        if M.empty:
            per_metric_means[metric_key] = pd.Series(dtype=float)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            per_metric_means[metric_key] = M.mean(axis=1, skipna=True)

    all_cell_types = set()
    for s in per_metric_means.values():
        all_cell_types.update(s.index)
    cell_types_sorted = sorted(all_cell_types)

    out = pd.DataFrame(index=cell_types_sorted, dtype=float)
    for metric_key in METRICS:
        # METRICS[metric_key]['title'] is the column display name -- it IS
        # what we want on the x-axis ('Contamination enrichment',
        # 'Contamination-to-marker ratio'), so wiring the column index to
        # the title saves a separate rename step at plot time.
        out[METRICS[metric_key]['title']] = (
            per_metric_means[metric_key].reindex(cell_types_sorted))

    if row_order is None:
        out = out.loc[out.mean(axis=1, skipna=True)
                         .sort_values(ascending=False,
                                      na_position='last').index]
    else:
        kept = [c for c in row_order if c in out.index]
        leftover = [c for c in out.index if c not in kept]
        out = out.loc[kept + leftover]
    return out


def _shared_celltype_order(mode='over_diag'):
    """Cell-type order shared across the over_diag and over_mm figures.

    Computes within-figure ordering from the chosen `mode` and returns the
    sorted index. By default uses over_diag because:
      - over_diag answers the more fundamental "did the model transfer"
        question; over_mm mixes EBB&Flow's transfer quality with platform segmentation's
        per-celltype baseline, so its ordering is harder to interpret.
      - over_diag matches the transfer-quality heatmaps' row ordering convention, so the two
        figures stack visually with the same vertical layout.

    To use over_mm's ordering instead, pass mode='over_mm'.
    """
    seed = cell_type_summary_matrix(mode, row_order=None)
    return list(seed.index)


def plot_cell_type_summary(mode, row_order=None, figsize=None,
                            xtick_pad_pt=6):
    """Single-panel heatmap (cell_type x metric) summary, one normalization.

    Color convention matches the source x target / transfer-quality ratio panels: RdBu_r
    centered at 1.0, symmetric vabs around 1. red = worse than the
    denominator (diagonal or platform segmentation), blue = better.

    X-tick labels are two-line strings rendered at rotation=0 so the
    label is visually centered under its tick (see _SUMMARY_XTICK_DISPLAY
    for the line breaks). `xtick_pad_pt=6` sets the vertical gap between
    the bottom of the heatmap and the top of the first label line.
    """
    M = cell_type_summary_matrix(mode, row_order=row_order)
    if M.empty:
        print(f"  !! no data for cell-type summary, mode={mode}")
        return None

    cbar_label = ('Ratio to diagonal' if mode == 'over_diag'
                  else 'Ratio to Platform segmentation')

    n_ct, n_metric = M.shape
    if figsize is None:
        # Two columns -- width tuned to give each label room without
        # squashing the cells. Height scales with cell-type count.
        figsize = (4.2, max(3.0, 0.32 * n_ct + 1.0))
    fig, ax = plt.subplots(figsize=figsize)

    if M.notna().any().any():
        vabs = float(np.nanmax(np.abs(M.values - 1.0)))
        vabs = vabs if vabs > 0 else 1.0
    else:
        vabs = 1.0
    vmin, vmax = 1 - vabs, 1 + vabs
    center = 1.0

    im = ax.imshow(M.values, cmap='RdBu_r', aspect='auto',
                   vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(M.columns)))
    # Multi-line labels at rotation=0 give true visual centering under
    # each tick: ha='center' + va='top' + the canonical column keys
    # swapped through _SUMMARY_XTICK_DISPLAY for the two-line breaks.
    # rotation_mode is left at the matplotlib default (no anchor) -- with
    # rotation=0 the anchor distinction doesn't matter, and skipping the
    # anchor mode lets matplotlib's automatic vertical alignment of
    # multi-line text work cleanly. tick_params(pad) sets the gap between
    # the bottom of the heatmap and the top of the first label line.
    display_labels = [_SUMMARY_XTICK_DISPLAY.get(c, c) for c in M.columns]
    ax.set_xticklabels(display_labels, rotation=0,
                       ha='center', va='top')
    ax.tick_params(axis='x', pad=xtick_pad_pt)
    ax.set_yticks(range(len(M.index)))
    ax.set_yticklabels(M.index)
    # No y-axis label, per the spec -- the row tick labels (cell type
    # names) are self-identifying. Keeping the label out also gives the
    # cell type names more horizontal room in narrow figure widths.
    ax.set_ylabel('')

    # Cell text. NaN cells get nothing.
    span = max(abs(vmax - center), abs(center - vmin))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isnan(v):
                continue
            lum = abs(v - center) / span if span > 0 else 0
            color = 'white' if lum > 0.55 else 'black'
            ax.text(j, i, format(v, '.2f'), ha='center', va='center',
                    color=color, fontsize=7)

    ax.set_title(cbar_label)
    plt.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    return fig


# Compute the shared cell-type order from over_diag ONCE and apply it to
# both figures so the two heatmaps stack visually -- a reader running
# their eye horizontally compares the same cell type on the two
# normalizations. Without this the orderings diverged badly (e.g. SMC
# went from row 3 in over_diag to row 15 in over_mm), which made the
# figures hard to read side by side.
#
# To switch to over_mm's ordering, pass 'over_mm' to _shared_celltype_order.
SHARED_CELLTYPE_ORDER = _shared_celltype_order(mode='over_diag')

for mode in ('over_diag', 'over_mm'):
    fig = plot_cell_type_summary(mode, row_order=SHARED_CELLTYPE_ORDER)
    if fig is None:
        continue
    _save(fig, f"fig_summary_celltype_linghua_{mode}")
    show_figures()

# %% [markdown]
# # Section 2b — SPATCH cross-application (within platform; ratio grid = Supp. Fig. 5f)

# %% [markdown]
# # spatch cross-application — zero-shot transfer within platform
#
# Each EBB&Flow model trained on one spatch tumor (COAD, HCC, OV) is applied, with no retraining, to the other two tumors **on the same platform**. Xenium 5K and CosMx 6K are separate 3×3 grids; no model is ever applied across platforms. Within a platform all three tumors share one gene panel (5001 genes on Xenium 5K, 6175 on CosMx 6K), so off-diagonal runs differ from the target's diagonal run only in the model.
#
# This is a different axis from Section 2: the lung-cohort transfer is cross-patient / cross-stage within lung, while spatch transfer is **cross-tissue** (colon, liver, ovary). The two platforms profile serial sections of the same three tumors.
#
# Same schema and helpers as Section 2 (`load_cross_metric`, `source_target_matrix`, `plot_source_target`, `paired_method_box_plot`, `cell_type_target_transfer`), one call per platform:
#
# 1. **Source × target grid** — one figure per metric: rows raw, /diagonal, /Platform segmentation; columns Xenium 5K | CosMx 6K. The contamination-to-marker ratio version is the main-text panel.
# 2. **Paired box plots** — Platform segmentation vs EBB&Flow (self-application) vs EBB&Flow (cross), per platform. The cross value for a `(target, cell_type)` unit is the mean over the two off-diagonal source models; units are kept only where all three methods have a value. Brackets are one-sided paired Wilcoxon of cross vs each reference, paired on `(target, cell_type)`: black stars = cross better, red stars = cross worse (same `_p_to_stars` convention as Section 2).
# 3. **Cell type × target transfer heatmaps** — raw, /diagonal, /Platform segmentation, per platform.
#
# Section 2's cell-type summary heatmaps (averaged across targets) are not repeated: cell-type sets are tissue-specific here, so an across-target mean would average over different tissues.
#
# **Caches assumed populated** (`ebbf-analysis contamination --task-source cross`): `EBB&Flow @ v7`, `EBB&Flow (cross) @ v7/from_{source}`, `MM Segmentation @ None` for every spatch target on both platforms. Missing caches print `!! load failed` and show up as gaps.
#
# All panels route to `figures/supplemental` unless added to `MAIN_FIGURES`.

# %% [markdown]
# ## Config
#
# `XFER_COHORTS` maps each platform to its tumor list, both in `SPATCH_CANCERS` order so the Xenium and CosMx grids line up cell-for-cell (`registry.SPATCH_COSMX_CANCERS` is ordered differently). Tick labels come from Section 1's `prettify_cancer`, so both platforms read COAD / HCC / OV as in the Section 1 figures. Reuses Section 2's `METRICS`, `METHOD_COLORS`, and `HEADLINE_VERSION`.

# %%
# =============================================================================
# (2b-0) Config: one 3x3 cross-application grid per platform
# =============================================================================

XFER_COHORTS = {
    PLATFORM_XENIUM_5K: list(SPATCH_CANCERS),
    PLATFORM_COSMX_6K:  [f"{c}_cosmx" for c in SPATCH_CANCERS],
}
assert set(XFER_COHORTS[PLATFORM_COSMX_6K]) == set(SPATCH_COSMX_CANCERS)

# Output-filename slug per platform.
XFER_SLUG = {PLATFORM_XENIUM_5K: "xenium", PLATFORM_COSMX_6K: "cosmx"}

XFER_LABELS = {c: prettify_cancer(c)
               for cancers in XFER_COHORTS.values() for c in cancers}

# Box-plot methods. paired_method_box_plot brackets the LAST entry against
# each of the others, so cross-application goes last.
XFER_CROSS_METHOD = "EBB&Flow (cross)"
XFER_BOX_METHODS = [
    ("MM Segmentation", None),
    ("EBB&Flow",        HEADLINE_VERSION),
    (XFER_CROSS_METHOD, None),
]

for platform, cancers in XFER_COHORTS.items():
    print(f"{PLATFORM_DISPLAY_NAMES[platform]:10s}: "
          f"{[XFER_LABELS[c] for c in cancers]}  ({cancers})")

# %% [markdown]
# ## Load long-form cross-application data
#
# One `load_cross_metric` frame per `(platform, metric)`, same `kind` schema as Section 2 (`diag` / `cross` / `mm`). The printout counts distinct `(source, target)` pairs per kind against what a complete 3×3 grid needs (3 diag, 6 cross, 3 platform segmentation).

# %%
# =============================================================================
# (2b-1) Load cross-application data per platform
# =============================================================================

xfer_data = {}   # (platform, metric_key) -> load_cross_metric frame

print("Loading spatch cross-application data...")
for platform, cancers in XFER_COHORTS.items():
    n = len(cancers)
    expected = {'diag': n, 'cross': n * (n - 1), 'mm': n}
    for metric_key in METRICS:
        df = load_cross_metric(metric_key, cancers)
        xfer_data[(platform, metric_key)] = df
        got = {k: len(df.loc[df['kind'] == k, ['source', 'target']]
                       .drop_duplicates())
               for k in expected}
        counts = "  ".join(f"{k} {got[k]}/{expected[k]}" for k in expected)
        flag = "" if got == expected else "   <-- incomplete"
        print(f"  {XFER_SLUG[platform]:6s} {metric_key:30s} {counts}"
              f"  ({len(df):,} rows){flag}")

# %% [markdown]
# ## Source × target grid: Xenium 5K | CosMx 6K (ratio = Supp. Fig. 5f)
#
# One figure per metric, three rows × two columns. Columns are platforms (Xenium 5K left, CosMx 6K right); rows are the three `source_target_panels` views shared with Section 2: raw (`Reds`, diagonal boxed), /diagonal and /Platform segmentation (`RdBu_r` centered at 1; red = worse). Every panel has its own color scale and colorbar. Marginal strips are off-diagonal means: the right strip is how a source model does on the other two tumors, the bottom strip is how the other two models do on a target.
#
# `fig_st_ratio_spatch` (contamination-to-marker ratio) is the main-text panel; `fig_st_enrichment_spatch` is the same layout for contamination enrichment, in supplemental.

# %%
# =============================================================================
# (2b-2) Source x target grid, rows = raw / diag / platform segmentation,
#        columns = platforms
# =============================================================================

def plot_source_target_grid(metric_key, mats, *, label_map, figsize):
    """3 x n_platforms grid for one metric. `mats` maps platform ->
    (mat, mm_series) from source_target_matrix, in column order. Rows are
    source_target_panels (raw, /diag, /platform segmentation); each panel keeps its own scale."""
    platforms = list(mats)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, len(platforms), left=0.08, right=0.97,
                          top=0.93, bottom=0.05, wspace=0.35, hspace=0.45)
    for c, platform in enumerate(platforms):
        mat, mm_series = mats[platform]
        for r, panel in enumerate(source_target_panels(metric_key, mat,
                                                       mm_series)):
            _draw_panel_with_marginals(
                fig, gs[r, c], panel['M'],
                cmap=panel['cmap'], vmin=panel['vmin'], vmax=panel['vmax'],
                center=panel['center'], fmt=panel['fmt'],
                cbar_label=panel['cbar_label'], title=None,
                label_map=label_map,
            )
        top = gs[0, c].get_position(fig)
        fig.text((top.x0 + top.x1) / 2, 0.985,
                 PLATFORM_DISPLAY_NAMES[platform], ha='center', va='top',
                 color=PLATFORM_COLORS[platform], fontweight='bold',
                 fontsize=9)
    return fig


# Native size for the 3 x 2 grid of 3x3 heatmaps; _save crops to content.
XFER_GRID_FIGSIZE = (7.6, 8.4)

for metric_key in METRICS:
    mats = {platform: source_target_matrix(xfer_data[(platform, metric_key)],
                                           cancers)
            for platform, cancers in XFER_COHORTS.items()}
    missing = [XFER_SLUG[p] for p, (mat, _) in mats.items()
               if not mat.notna().any().any()]
    if missing:
        print(f"  !! no data for {metric_key} on {missing}")
        continue
    fig = plot_source_target_grid(metric_key, mats, label_map=XFER_LABELS,
                                  figsize=XFER_GRID_FIGSIZE)
    for platform, (mat, mm_series) in mats.items():
        _attach_source_target(fig, xfer_data[(platform, metric_key)], mat, mm_series,
                              prefix=f'{XFER_SLUG[platform]}_')
    _save(fig, f"fig_st_{METRICS[metric_key]['short']}_spatch")
    show_figures()

# %% [markdown]
# ## Platform segmentation vs self-application vs cross-application, per platform (not in the paper)
#
# `paired_method_box_plot` (Section 2) with methods `[Platform segmentation, EBB&Flow, EBB&Flow (cross)]`. Each point is one `(target, cell_type)` unit; the cross value is the mean over the two off-diagonal source models. Units missing any of the three methods are dropped, so boxes and tests see the same set.
#
# The printed summary gives, per platform and metric, the paired n, the median per-unit ratio cross / reference, the fraction of units where cross is better, and the one-sided Wilcoxon p-value drawn on the bracket (`alternative='less'` for these lower-is-better metrics, i.e. H1: cross better). A cross-vs-self p near 1 means cross is worse than self-application; that is the expected direction for a transfer cost and renders as red stars.

# %%
# =============================================================================
# (2b-3) Paired box plots, one figure per (metric, platform)
# =============================================================================

def xfer_box_frame(df, metric_key):
    """paired_method_box_plot input (cancer, cell_type, method, version,
    <value_col>) from a load_cross_metric frame: Platform segmentation and
    EBB&Flow self-application per target, plus EBB&Flow cross-application
    averaged over the off-diagonal sources for each (target, cell_type)."""
    value_col = METRICS[metric_key]['value_col']
    cross = (df[df['kind'] == 'cross']
             .groupby(['target', 'cell_type'], as_index=False)['value'].mean()
             .assign(method=XFER_CROSS_METHOD, version=None))
    diag = df[df['kind'] == 'diag'].assign(method="EBB&Flow",
                                           version=HEADLINE_VERSION)
    mm = df[df['kind'] == 'mm'].assign(method="MM Segmentation", version=None)
    cols = ['target', 'cell_type', 'method', 'version', 'value']
    out = pd.concat([x[cols] for x in (mm, diag, cross)], ignore_index=True)
    return out.rename(columns={'target': 'cancer', 'value': value_col})


xfer_labels = [_method_label(m, v) for m, v in XFER_BOX_METHODS]
cross_label = xfer_labels[-1]

print("Paired (target, cell type) units: EBB&Flow (cross) vs each reference")
for metric_key, meta in METRICS.items():
    alt = 'less' if meta['lower_is_better'] else 'greater'
    for platform in XFER_COHORTS:
        box_df = xfer_box_frame(xfer_data[(platform, metric_key)], metric_key)
        if box_df.empty:
            print(f"  !! no data for {metric_key} / {XFER_SLUG[platform]}")
            continue

        wide = _build_paired_wide(box_df, meta['value_col'], XFER_BOX_METHODS)
        for ref in xfer_labels[:-1]:
            ratio = wide[cross_label] / wide[ref].replace(0, np.nan)
            better = (wide[cross_label] < wide[ref] if alt == 'less'
                      else wide[cross_label] > wide[ref])
            n, p = _wilcoxon_paired(wide[cross_label].values,
                                    wide[ref].values, alternative=alt)
            print(f"  {meta['short']:10s} {XFER_SLUG[platform]:6s} "
                  f"vs {ref:22s} n={n:3d}  median ratio={np.nanmedian(ratio):6.3f}  "
                  f"cross better in {better.mean():5.1%}  p({alt})={p:.2e}")

        fig = paired_method_box_plot(
            box_df, metric_key, methods_order=XFER_BOX_METHODS,
            y_scale=BOX_Y_SCALE.get(metric_key, 'log'))
        if fig is None:
            continue
        fig.axes[0].set_title(PLATFORM_DISPLAY_NAMES[platform],
                              color=PLATFORM_COLORS[platform],
                              fontweight='bold')
        _save(fig, f"fig_box_transfer_{meta['short']}_spatch_"
                   f"{XFER_SLUG[platform]}")
        show_figures()

# %% [markdown]
# ## Cell type × target transfer heatmaps, per platform (not in the paper)
#
# Section 2's `plot_cell_type_target_transfer` on each platform: rows = cell types, columns = target tumors, value = mean over the two off-diagonal sources of the (optionally normalized) cross-applied value. Rows are ordered by mean /diagonal ratio (most degraded on top), shared across the three modes within a `(metric, platform)`. Cell types present in only one tissue occupy a single column.

# %%
# =============================================================================
# (2b-4) Cell type x target transfer heatmaps per platform
# =============================================================================

for metric_key in METRICS:
    short = METRICS[metric_key]['short']
    for platform, cancers in XFER_COHORTS.items():
        df = xfer_data[(platform, metric_key)]
        row_order = _cell_type_order_by_over_diag_transfer(df, cancers)
        for mode in ('raw', 'over_diag', 'over_mm'):
            fig = plot_cell_type_target_transfer(
                df, cancers, metric_key, mode,
                label_map=XFER_LABELS,
                family=f"spatch {PLATFORM_DISPLAY_NAMES[platform]}",
                row_order=row_order)
            if fig is None:
                continue
            _save(fig, f"fig_transfer_{short}_spatch_{XFER_SLUG[platform]}_"
                       f"{mode}")
            show_figures()

# %% [markdown]
# # Section 3 — Bleed benchmark figures (Fig. 2e,f)

# %% [markdown]
# # Bleed benchmark figures — combined
#
# Cross-dataset bleed benchmarks across the **benchmark cohort** — the same datasets as the Section 1 contamination bar plots (Xenium 5K, CosMx 6K, CosMx WTx, MERFISH 2.0, and Atera). The lung cohort is excluded (it has its own Section 2).
#
# - **Cumulative curves** (Fig. 2e): one panel per dataset, lines colored by method. Two-row small-multiples layout grouped by platform, with a labeled bracket per platform run beneath (or above) each row.
# - **Cell type × method heatmaps** (r = 20 µm: Fig. 2f): bleed at r=10 and r=20 μm, averaged across datasets, two-panel (raw + Δ vs platform segmentation). **Heatmaps are computed only on datasets where every method has data** so the per-cell-type breakdown is on equal footing across methods. Segger is absent on the CosMx panels, so those datasets drop out of the heatmaps by construction (cumulative curves still show every dataset, with missing-method lines rendered as gaps).
# - **EBB&Flow vs null** (not in the paper): per-dataset and per-sink-type true-vs-null cumulative curves.
#
# **Style.** Nature Biotech rcParams shared with the Section 1 figures. Identical `METHODS`, `METHOD_COLORS`, dataset prettification (with the manuscript label overrides), and the fine-grained *platform* technology axis so panels typeset uniformly when laid out side-by-side with the Section 1 panels.

# %% [markdown]
# ## Config
#
# **Cohort.** The benchmark cohort (every dataset except the lung cohort) — `ALL_CANCERS` minus `LINGHUA_CANCERS` — identical to the Section 1 bar plots. Sorted by `sort_cancers_by_platform` so cumulative-curve rows read as contiguous Xenium 5K / CosMx 6K / CosMx WTx / MERFISH 2.0 / Atera blocks. Set `INCLUDE_LINGHUA=True` to fold the lung-cohort datasets back in.
#
# **Methods.** `HEADLINE_VERSION` is the EBB&Flow release tag (`'v7'`). Version is intentionally dropped from the display label in `_method_label` — the legend should read as a method comparison, not a version sweep. The version is still tracked in the underlying frame's `version` column for data loading.
#
# **Dataset labels + platform axis.** Reuses the Section 1 taxonomy: `prettify_cancer` (with `DATASET_LABEL_OVERRIDES`, e.g. `kidney_cosmx → ccRCC`, `colon_merfish → COAD`, `breast_* → BRCA`, `cervical_* → CESC`) for labels, and the `PLATFORM_COLORS` / `PLATFORM_DISPLAY_NAMES` bands (via the `TECH_COLORS` / `TECH_DISPLAY_NAMES` aliases) for the row brackets. The platform is encoded via the bracket, so it is stripped from the per-panel label to avoid redundancy.

# %%
# =============================================================================
# (0) Config
# =============================================================================

# Methods and their canonical versions. Platform segmentation and Proseg are version-less; Segger
# and EBB&Flow share a version axis. HEADLINE_VERSION drives data loading; the
# version is intentionally stripped from the legend in `_method_label`.
HEADLINE_VERSION = FIGURE_VERSION
METHODS = [
    ("MM Segmentation", None),
    ("Proseg",          None),
    ("Segger",          None),
    ("EBB&Flow",        HEADLINE_VERSION),
]
METHOD_COLORS = {
    "MM Segmentation": "#d62728",
    "Proseg":          "#1f77b4",
    "Segger":          "#2ca02c",
    "EBB&Flow":        "#9467bd",
}
BASELINE_METHOD = "MM Segmentation"

# -----------------------------------------------------------------------------
# Cohort: the benchmark cohort (every dataset except the lung cohort), identical to the normalized
# bar-plot section (Section 1). Every dataset in ALL_CANCERS except the lung cohort
# patient/condition datasets, sorted by the fine-grained *platform* axis
# (Xenium 5K / CosMx 6K / CosMx WTx / MERFISH 2.0 / Atera) defined in the
# Section 1 config cell.
#
# The bleed figures span the same datasets as the contamination bar plots,
# with matching technology bands, colors, and labels.
#
# The platform taxonomy (cancer2platform, PLATFORM_*, sort_cancers_by_platform,
# DATASET_LABEL_OVERRIDES, prettify_cancer) is owned by the Section 1 config
# cell and reused here so the two sections stay consistent -- this script is
# a single top-to-bottom run, so those names are already in scope. Set
# INCLUDE_LINGHUA=True to fold the lung-cohort datasets back in (they get their own
# Section 2 by default).
# -----------------------------------------------------------------------------
INCLUDE_LINGHUA = False
_EXCLUDED = set() if INCLUDE_LINGHUA else set(LINGHUA_CANCERS)
DATASETS = [c for c in ALL_CANCERS if c not in _EXCLUDED]
DATASETS = sort_cancers_by_platform(DATASETS)
print(f"Cohort: {len(DATASETS)} datasets across "
      f"{len({cancer2platform(c) for c in DATASETS})} platforms")

# -----------------------------------------------------------------------------
# Dataset labels + technology axis. Reuse the Section 1 taxonomy so the bleed
# panels typeset identically to the bar plots:
#   * DATASET_LABELS  -- prettified codes WITH the manuscript overrides
#                        (colon_merfish -> COAD, kidney_cosmx -> ccRCC,
#                        breast_* -> BRCA, cervical_* -> CESC), built via the
#                        local `_bleed_dataset_label` helper below rather than
#                        the global `prettify_cancer` name. The helper
#                        derives labels from the override table, so no later
#                        rebinding of `prettify_cancer` can change them.
#   * TECH_COLORS / TECH_DISPLAY_NAMES -- pointed at the 5-band PLATFORM_* dicts
#                        so the small-multiples brackets use the same colors and
#                        names as the bar-plot technology strip. (The Section 1
#                        cell already aliases these; re-affirming here documents
#                        the dependency and keeps the section self-contained.)
#   * _technology_blocks -- the platform-based version from the Section 1 cell
#                        groups a dataset order into contiguous platform runs;
#                        the small-multiples helpers pick it up by name.
# -----------------------------------------------------------------------------
def _bleed_dataset_label(code):
    """Panel label for a dataset code, derived exactly as Section 1's
    `prettify_cancer` does (override table -> tech-suffix strip -> underscore/
    casing) but WITHOUT referencing the global `prettify_cancer` name.

    DATASET_LABEL_OVERRIDES and TECH_SUFFIXES are plain data that no later cell
    reassigns, so re-deriving here cannot be affected by a rebinding of
    `prettify_cancer` (which would drop the suffix strip and the overrides,
    e.g. 'kidney_cosmx' -> 'Kidney Cosmx' instead of 'ccRCC'). Every cohort
    dataset is an explicit override, so the result matches the bar plots exactly.
    """
    if code in DATASET_LABEL_OVERRIDES:
        return DATASET_LABEL_OVERRIDES[code]
    s = code
    for suf in TECH_SUFFIXES:
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
            break
    s = s.replace('_', ' ')
    if s.islower():
        s = s.upper() if len(s) <= 5 else s.title()
    return s

DATASET_LABELS = {c: _bleed_dataset_label(c) for c in DATASETS}
TECH_COLORS = PLATFORM_COLORS
TECH_DISPLAY_NAMES = PLATFORM_DISPLAY_NAMES

# -----------------------------------------------------------------------------
# Row layout for the per-dataset small-multiples figures (the Fig. 2e curves and the
# EBB&Flow-vs-null curves). Built from the platform partition so it tracks the cohort automatically.
# Two rows, each spanning a contiguous run of platforms in PLATFORM_ORDER:
#   row 1 : Xenium 5K | CosMx 6K
#   row 2 : CosMx WTx | MERFISH 2.0 | Atera
# `make_tech_rows_grid` renders a separate labeled bracket for each contiguous
# platform run within a row, so every platform reads as its own group. Rows are
# balanced (~7 + ~6 panels) to keep the figure close to the original two-row
# aspect. Empty rows/blocks are dropped so the layout degrades gracefully.
# -----------------------------------------------------------------------------
_by_platform = {
    plat: [c for c in DATASETS if cancer2platform(c) == plat]
    for plat in PLATFORM_ORDER
}
_xenium5k = _by_platform[PLATFORM_XENIUM_5K]
_cosmx6k  = _by_platform[PLATFORM_COSMX_6K]
_cosmxwtx = _by_platform[PLATFORM_COSMX_WTX]
_merfish  = _by_platform[PLATFORM_MERFISH_2]
_atera    = _by_platform[PLATFORM_ATERA]

BLEED_FIG_ROWS = [
    _xenium5k + _cosmx6k,             # row 1
    _cosmxwtx + _merfish + _atera,    # row 2
]
BLEED_FIG_ROWS = [r for r in BLEED_FIG_ROWS if r]


def _row_is_single_platform(row):
    """True if every dataset in `row` is on the same platform."""
    return len({cancer2platform(c) for c in row}) == 1


# Bracket placement per row: a single-platform top row can sit ABOVE the panels
# (free vertical space, doesn't crowd tick labels); any multi-platform row --
# and every non-top row -- puts its bracket(s) BELOW, closer to the panels so
# the grouping reads correctly. For the current cohort both rows are
# multi-platform, so this evaluates to ['below', 'below'].
BLEED_BRACKET_POSITIONS = [
    'above' if (i == 0 and _row_is_single_platform(r)) else 'below'
    for i, r in enumerate(BLEED_FIG_ROWS)
]

for _i, _r in enumerate(BLEED_FIG_ROWS):
    _groups = []
    for _c in _r:
        _p = PLATFORM_DISPLAY_NAMES[cancer2platform(_c)]
        if not _groups or _groups[-1] != _p:
            _groups.append(_p)
    print(f"  fig row {_i + 1}: {len(_r)} panels "
          f"[{' | '.join(_groups)}] bracket={BLEED_BRACKET_POSITIONS[_i]}")

# Distance grid for cumulative curves (mu m)
MAX_DIST = 20.0
R_GRID = np.linspace(0.0, MAX_DIST, 200)

# Radii for heatmap panels
HEATMAP_RADII = [10.0, 20.0]

# %% [markdown]
# ## Technology-grouped small-multiples helper
#
# `make_tech_rows_grid` takes an explicit row structure passed in by the caller, with a horizontal tech-bracket strip **below each row**. Rows with mixed technologies (e.g. CosMx + Atera) render with separate brackets side-by-side. Drives the Fig. 2e curves and the EBB&Flow-vs-null curves.
#
# It returns `(fig, axes_by_dataset)` so callers stay agnostic of layout details.

# %%
# =============================================================================
# Tech-grouped small-multiples grid
# =============================================================================
#
# The Section 1 figures encode technology with a labeled bracket strip below
# the x-axis of a single shared-axis bar plot. For the bleed cumulative
# plots, each dataset is its own subplot, so the natural analogue is a row
# bracket: one row block per technology, with the tech name + colored
# bracket spanning the left of the block.
#
# Layout: gridspec with (n_tech_blocks * 1) outer rows. The block label
# column gets a narrow width; each tech's panel row uses NCOLS columns and
# is padded with hidden axes when the block has fewer datasets than NCOLS.
# Sharing the x-axis across all panels keeps r-axis scales consistent.

def make_tech_rows_grid(rows,
                         bracket_positions=None,
                         panel_size=(2.6, 2.0),
                         bracket_strip_height=0.30,
                         bracket_lw_pt=2.5,
                         row_vspace_in=0.55,
                         bracket_gap_above_in=0.30,
                         bracket_gap_below_in=0.50,
                         top_margin_in=0.20,
                         bottom_margin_in=0.55,
                         left_margin_in=0.55,
                         right_margin_in=0.15,
                         wspace=0.22,
                         tint=True,
                         tint_alpha=0.10,
                         sharex=True):
    """Build a small-multiples grid with horizontal tech-bracket strips
    placed above or below each row, plus a soft tinted background
    per tech group spanning the panels + inter-panel gaps within the
    same group.

    Parameters
    ----------
    rows : list[list[str]]
        Each inner list is one row of dataset codes, left-to-right.
        Contiguous runs of the same technology within a row become a
        single bracket group.
    bracket_positions : list[str] or None
        Per-row placement, one of 'above' or 'below'. Defaults to 'below'
        for every row.
    panel_size : (w, h)
        Inches per panel.
    bracket_gap_above_in, bracket_gap_below_in : float
        (bracket_gap_below_in may also be a list, one gap per row.)
        Gap (inches) between panels and bracket strip. The below gap is
        larger because the panel's x-tick labels live there and the
        bracket has to clear them.
    top_margin_in, bottom_margin_in : float
        Outer margins (inches). bottom_margin_in needs to accommodate
        per-panel xlabels if the caller adds them on the last row.
    wspace : float
        Inter-panel horizontal spacing (gridspec wspace).
    tint : bool
        Whether to render the per-tech-group background tints. The
        helper sets each panel's facecolor to 'none' so the tint shows
        through; if the caller subsequently calls set_facecolor on a
        panel they'll occlude the tint behind that panel.
    tint_alpha : float
        Alpha for the tint rectangles. Defaults to 0.10 (very soft).

    Returns
    -------
    fig : Figure
    axes_by_dataset : dict[str, Axes]
        One Axes per dataset code in `rows`.
    """
    n_rows = len(rows)
    ncols = max(len(r) for r in rows)
    if bracket_positions is None:
        bracket_positions = ['below'] * n_rows
    assert len(bracket_positions) == n_rows, \
        'bracket_positions must have one entry per row'

    gaps_below = (list(bracket_gap_below_in) if np.iterable(bracket_gap_below_in)
                  else [bracket_gap_below_in] * n_rows)

    def row_height(ri):
        gap = (bracket_gap_above_in if bracket_positions[ri] == 'above'
               else gaps_below[ri])
        return panel_size[1] + gap + bracket_strip_height

    fig_w = left_margin_in + ncols * panel_size[0] + right_margin_in
    fig_h = (top_margin_in
             + sum(row_height(ri) for ri in range(n_rows))
             + (n_rows - 1) * row_vspace_in
             + bottom_margin_in)
    fig = plt.figure(figsize=(fig_w, fig_h))

    outer_hratios = []
    for ri in range(n_rows):
        outer_hratios.append(row_height(ri))
        if ri < n_rows - 1:
            outer_hratios.append(row_vspace_in)
    outer = fig.add_gridspec(
        len(outer_hratios), 1,
        height_ratios=outer_hratios,
        left=left_margin_in / fig_w,
        right=1 - right_margin_in / fig_w,
        top=1 - top_margin_in / fig_h,
        bottom=bottom_margin_in / fig_h,
        hspace=0,
    )

    axes_by_dataset = {}
    panel_axes_per_row = []
    bracket_specs = []
    shared_x_ax = None

    for ri, row_ds in enumerate(rows):
        pos = bracket_positions[ri]
        row_slot = outer[ri * 2, 0]
        if pos == 'above':
            inner = row_slot.subgridspec(
                3, ncols,
                height_ratios=[bracket_strip_height,
                               bracket_gap_above_in,
                               panel_size[1]],
                wspace=wspace, hspace=0,
            )
            strip_row, panel_row = 0, 2
        else:
            inner = row_slot.subgridspec(
                3, ncols,
                height_ratios=[panel_size[1],
                               gaps_below[ri],
                               bracket_strip_height],
                wspace=wspace, hspace=0,
            )
            panel_row, strip_row = 0, 2

        row_axes = []
        for ci in range(ncols):
            if ci < len(row_ds):
                kwargs = {}
                if sharex and shared_x_ax is not None:
                    kwargs['sharex'] = shared_x_ax
                ax = fig.add_subplot(inner[panel_row, ci], **kwargs)
                if shared_x_ax is None:
                    shared_x_ax = ax
                # Transparent face so the per-group tint shows through.
                ax.set_facecolor('none')
                axes_by_dataset[row_ds[ci]] = ax
                row_axes.append(ax)
            else:
                blank = fig.add_subplot(inner[panel_row, ci])
                blank.set_visible(False)
                row_axes.append(None)
        panel_axes_per_row.append(row_axes)

        bax = fig.add_subplot(inner[strip_row, :])
        bracket_specs.append((bax, row_axes, pos, row_ds))

    # Brackets and tints positioned AFTER all axes are placed: we read
    # each panel's actual bounding box (figure-fraction coords) so that
    # tints and brackets stay aligned with the panels regardless of
    # wspace.
    fig.canvas.draw()

    # Compute contiguous tech groups per row -- shared by tint + bracket.
    groups_per_row = []
    for ri, (_, row_axes, _, row_ds) in enumerate(bracket_specs):
        groups = []
        cur_tech, cur_start = None, None
        for ci, ds in enumerate(row_ds):
            tech = cancer2platform(ds)
            if tech != cur_tech:
                if cur_tech is not None:
                    groups.append((cur_tech, cur_start, ci - 1))
                cur_tech, cur_start = tech, ci
        if cur_tech is not None:
            groups.append((cur_tech, cur_start, len(row_ds) - 1))
        groups_per_row.append(groups)

    # --- Background tints. Each group spans from its first panel's left
    # edge to its last panel's right edge. Rectangles
    # are attached at the figure level with negative zorder so they
    # sit behind the axes (panels have facecolor='none').
    if tint:
        for ri, groups in enumerate(groups_per_row):
            row_axes = panel_axes_per_row[ri]
            ax_ref = next(a for a in row_axes if a is not None)
            y0 = ax_ref.get_position().y0
            y1 = ax_ref.get_position().y1
            for tech, c0, c1 in groups:
                left_ax  = row_axes[c0]
                right_ax = row_axes[c1]
                left_bbox  = left_ax.get_position()
                right_bbox = right_ax.get_position()
                # The tint spans the group's panels and the gaps between
                # them, but not the gap before the next group: that gap holds
                # the next group's y tick labels, which would otherwise sit
                # on this group's tint.
                x_left = left_bbox.x0
                x_right = right_bbox.x1
                fig.patches.append(Rectangle(
                    (x_left, y0), x_right - x_left, y1 - y0,
                    transform=fig.transFigure,
                    facecolor=TECH_COLORS[tech],
                    alpha=tint_alpha,
                    edgecolor='none',
                    zorder=-10,
                    clip_on=False,
                ))

    # --- Bracket lines (no end-ticks) + tech label.
    for (bax, row_axes, pos, _), groups in zip(bracket_specs, groups_per_row):
        bax.set_xlim(0, 1)
        bax.set_ylim(0, 1)
        bax.set_axis_off()

        bax_bbox = bax.get_position()
        bax_x0_fig    = bax_bbox.x0
        bax_width_fig = bax_bbox.width

        if pos == 'below':
            y_bar = 0.85
            label_y = 0.25
            label_va = 'top'
        else:  # 'above'
            y_bar = 0.15
            label_y = 0.75
            label_va = 'bottom'

        for tech, c0, c1 in groups:
            left_ax  = row_axes[c0]
            right_ax = row_axes[c1]
            if left_ax is None or right_ax is None:
                continue
            left_bbox  = left_ax.get_position()
            right_bbox = right_ax.get_position()
            x_left  = (left_bbox.x0  - bax_x0_fig) / bax_width_fig
            x_right = (right_bbox.x1 - bax_x0_fig) / bax_width_fig

            bax.plot([x_left, x_right], [y_bar, y_bar],
                     color=TECH_COLORS[tech], lw=bracket_lw_pt,
                     solid_capstyle='butt', clip_on=False)
            x_mid = 0.5 * (x_left + x_right)
            bax.text(x_mid, label_y,
                     TECH_DISPLAY_NAMES[tech],
                     ha='center', va=label_va,
                     color=TECH_COLORS[tech],
                     fontsize=mpl.rcParams['axes.labelsize'],
                     fontweight='bold')

    return fig, axes_by_dataset

# %% [markdown]
# ## Load long-form bleed data
#
# For the per-dataset curves we need pooled cumulative per `(cancer, method)`. For the heatmap we need `bleed_at_radius` per `(cancer, method, sink_type)`. Both come from `bleed_df`; we build two long-form tables in one pass.

# %%
# =============================================================================
# (1) Load long-form bleed data across all (dataset, method)
# =============================================================================

print("Loading bleed data...")
cum_rows = []      # (cancer, method, version, r, cum_mean)
radius_rows = []   # (cancer, method, version, sink_type, r, bleed_rate, ...)

for cancer in DATASETS:
    for (method, version) in METHODS:
        try:
            # Pooled cumulative (direction='sink', no groupby = pooled)
            cum = bleed_cumulative(
                cancer=cancer, method=method, version=version,
                n_grid=len(R_GRID), max_dist=MAX_DIST, direction='sink', groupby=None,
            )
            if not cum.empty:
                cum['cancer'] = cancer
                cum['method'] = method
                cum['version'] = version
                cum_rows.append(cum)

            for r in HEATMAP_RADII:
                bar = bleed_at_radius(
                    cancer=cancer, method=method, version=version,
                    r=r, direction='sink',
                )
                if not bar.empty:
                    radius_rows.append(bar)
        except Exception as e:
            print(f"  !! {cancer} / {method} / {version}: {e}")

cum_all = (pd.concat(cum_rows, ignore_index=True)
            if cum_rows else pd.DataFrame())
radius_all = (pd.concat(radius_rows, ignore_index=True)
               if radius_rows else pd.DataFrame())
print(f"  cum_all: {len(cum_all):,} rows; "
      f"radius_all: {len(radius_all):,} rows")


# -----------------------------------------------------------------------------
# Datasets where every method in METHODS produced data. Used for the
# heatmaps so the per-cell-type breakdown is on equal footing across
# methods. With Segger absent on CosMx, this drops the CosMx cohort from
# the heatmaps by construction; cumulative plots still include all
# datasets with missing-method lines rendered as gaps.
# -----------------------------------------------------------------------------
def _complete_method_datasets(df):
    if df.empty:
        return []
    have = (df.groupby('cancer')
              .apply(lambda g: set(zip(g['method'], g['version']))))
    target = set((m, v) for (m, v) in METHODS)
    return [c for c in DATASETS if c in have.index and target.issubset(have.loc[c])]


HEATMAP_DATASETS = _complete_method_datasets(radius_all)
print(f"  HEATMAP_DATASETS: {len(HEATMAP_DATASETS)} of {len(DATASETS)} "
      f"datasets have all {len(METHODS)} methods "
      f"({[DATASET_LABELS[c] for c in HEATMAP_DATASETS]})")

# %% [markdown]
# ## Per-dataset cumulative bleed curves (Fig. 2e)
#
# One panel per dataset, lines colored by method. Two-row small-multiples layout driven by `BLEED_FIG_ROWS`: row 1 holds the Xenium 5K + CosMx 6K datasets, row 2 holds CosMx WTx + MERFISH 2.0 + Atera. Each contiguous platform run within a row gets its own labeled bracket in the strip beside the panels, placed per `BLEED_BRACKET_POSITIONS`.

# %%
# =============================================================================
# (2) Fig. 2e: per-dataset cumulative curve block, two-row layout
# =============================================================================
#
# Layout (declared once in the config cell, reused by the EBB&Flow-vs-null curves):
#   - rows and platform grouping come from BLEED_FIG_ROWS; each contiguous
#     platform run within a row gets its own labeled bracket
#   - bracket placement per row comes from BLEED_BRACKET_POSITIONS
#   - legend lives inside the first panel (top-left of the figure)
#   - per-panel x-axis labels on the last row only

# Grid geometry (native inches). The canvas width sets the scale page_type
# corrects the text for, so it is computed here from the same numbers the grid
# uses (checked below). Vertical gaps hold, on the page: the legend strip and
# row-1 titles (top), x tick labels (row 1 gap) plus the shared x-label (row 2
# gap), and the bracket labels hanging below each strip.
BLEED_PANEL_SIZE_IN = (2.6, 2.65)
BLEED_LEFT_IN, BLEED_RIGHT_IN = 1.3, 0.4
BLEED_NATIVE_W_PT = PT_PER_IN * (BLEED_LEFT_IN + BLEED_RIGHT_IN
                                 + max(map(len, BLEED_FIG_ROWS)) * BLEED_PANEL_SIZE_IN[0])

with page_type('fig1_per_dataset_cumulative', BLEED_NATIVE_W_PT):
    fig, axes_by_dataset = make_tech_rows_grid(
        BLEED_FIG_ROWS,
        bracket_positions=BLEED_BRACKET_POSITIONS,
        panel_size=BLEED_PANEL_SIZE_IN,
        left_margin_in=BLEED_LEFT_IN,
        right_margin_in=BLEED_RIGHT_IN,
        top_margin_in=1.05,
        bracket_gap_below_in=[0.45, 0.9],
        row_vspace_in=0.81,
        bottom_margin_in=0.35,
        wspace=0.45,
        sharex=True,
    )
    assert abs(fig.get_size_inches()[0] * PT_PER_IN - BLEED_NATIVE_W_PT) < 1e-6

    for cancer in DATASETS:
        if cancer not in axes_by_dataset:
            continue  # not laid out in BLEED_FIG_ROWS
        ax = axes_by_dataset[cancer]
        sub = cum_all[cum_all['cancer'] == cancer]
        if sub.empty:
            ax.set_title(f"{DATASET_LABELS[cancer]}\n(no data)")
            ax.set_axis_off()
            continue
        for (method, version) in METHODS:
            cs = sub[_method_version_mask(sub, method, version)]
            if cs.empty:
                continue
            ax.plot(cs['r'], cs['cum_mean'],
                    color=METHOD_COLORS[method], lw=1.2)
        ax.set_title(DATASET_LABELS[cancer])
        ax.grid(alpha=0.25, lw=0.4)
        ax.set_xlim(0, MAX_DIST)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # y-axis label on the leftmost panel of each row.
    for row_ds in BLEED_FIG_ROWS:
        if row_ds:
            axes_by_dataset[row_ds[0]].set_ylabel(
                'Cumulative bleed\n(counts/cell)')

    # One x-axis label centered under the last row (a per-panel label is
    # wider than a panel), just below that row's tick labels. y is in axes
    # fraction + points so it holds when _save_exact reflows the height.
    last_axes = [axes_by_dataset[ds] for ds in BLEED_FIG_ROWS[-1]]
    fig.canvas.draw()
    tick_bottom = min(t.get_window_extent().y0
                      for a in last_axes for t in a.get_xticklabels() if t.get_visible())
    drop_pt = (last_axes[0].get_window_extent().y0 - tick_bottom) * 72 / fig.dpi
    last_axes[0].annotate(
        'Distance from source (\u03bcm)',
        xy=(0.5 * (last_axes[0].get_position().x0 + last_axes[-1].get_position().x1), 0),
        xycoords=('figure fraction', 'axes fraction'),
        xytext=(0, -drop_pt - 0.3 * mpl.rcParams['axes.labelsize']),
        textcoords='offset points', ha='center', va='top',
        fontsize=mpl.rcParams['axes.labelsize'], annotation_clip=False)

    # Method legend: one row across the top, as in the bar panels.
    legend_handles = [
        plt.Line2D([0], [0], color=METHOD_COLORS[m], lw=2,
                    label=_method_label(m, v))
        for (m, v) in METHODS
    ]
    fig.legend(handles=legend_handles, loc='upper center',
               bbox_to_anchor=(0.5, 1.0), ncol=len(legend_handles),
               frameon=False, columnspacing=1.2,
               handlelength=1.5, handletextpad=0.5)

    attach_data(fig, cum_all.loc[cum_all['cancer'].isin(axes_by_dataset),
                                 ['cancer', 'method', 'r', 'cum_mean']], 'curves')
    _save_maybe_exact(fig, 'fig1_per_dataset_cumulative')
show_figures()

# %% [markdown]
# ## Cell type × method heatmaps (r = 20 µm: Fig. 2f)
#
# Two-panel block per radius: raw bleed rates per method (left) and Δ vs platform segmentation (right). Restricted to `HEATMAP_DATASETS` — datasets where every method has data, so the per-cell-type breakdown is on equal footing. With Segger absent on CosMx, this drops the CosMx cohort by construction.
#
# **Δ convention.** Δ = method − baseline; positive Δ means the method has *more* bleed than platform segmentation (worse), so red = worse and blue = better on the Δ panel. This matches the `Reds` colormap on the raw panel (darker red = more bleed = worse), keeping internal consistency between the two heatmap halves.

# %%
# =============================================================================
# (3) Fig. 2f: cell type x method heatmap, avg across complete-method
# datasets
# =============================================================================

# Minimum #datasets a cell type must appear in to be kept (see config cell).
# Fallback keeps this cell runnable if the config cell hasn't been re-run.
try:
    MIN_CELLTYPE_DATASETS
except NameError:
    MIN_CELLTYPE_DATASETS = 3


def _heatmap_matrix(radius_all, r, methods_order, datasets_subset,
                    min_datasets=MIN_CELLTYPE_DATASETS):
    """Return (raw_pivot, n_ds_pivot) for radius r: sink_type x method.

    Cell types (sink_type) present in fewer than `min_datasets` distinct
    datasets (pooled across methods) are excluded, so every row shown is
    backed by at least `min_datasets` datasets.
    """
    sub = radius_all[(radius_all['r'] == r) &
                       (radius_all['cancer'].isin(datasets_subset))].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()
    grp = (sub.groupby(['sink_type', 'method'])
              .agg(bleed_rate=('bleed_rate', 'mean'),
                    n_ds=('bleed_rate', 'count'))
              .reset_index())
    raw = grp.pivot(index='sink_type', columns='method', values='bleed_rate')
    nds = grp.pivot(index='sink_type', columns='method', values='n_ds')
    raw = raw[[m for m in methods_order if m in raw.columns]]
    nds = nds[[m for m in methods_order if m in nds.columns]]

    # --- exclude cell types present in fewer than `min_datasets` datasets ---
    # Count distinct `cancer` per sink_type, pooled across methods.
    if min_datasets and min_datasets > 1:
        ds_per_ct = sub.groupby('sink_type')['cancer'].nunique()
        keep = set(ds_per_ct.index[ds_per_ct >= min_datasets])
        dropped = [ct for ct in raw.index if ct not in keep]
        if dropped:
            dropped_n = {ct: int(ds_per_ct.get(ct, 0)) for ct in dropped}
            print(f"  [bleed heatmap r={r}] excluding {len(dropped)} cell "
                  f"type(s) in <{min_datasets} datasets: {dropped_n}")
        kept = [ct for ct in raw.index if ct in keep]
        raw = raw.loc[kept]
        nds = nds.loc[kept]
    return raw, nds


def _delta_pivot(raw_pivot, baseline):
    if baseline not in raw_pivot.columns:
        return pd.DataFrame()
    base = raw_pivot[baseline]
    cols = [c for c in raw_pivot.columns if c != baseline]
    delta = raw_pivot[cols].subtract(base, axis=0)
    return delta


def _plot_heatmap_with_delta(raw_pivot, nds_pivot, delta_pivot, r,
                              figsize=None):
    if figsize is None:
        # Native working size at the target heatmap AR (264x150 pt), scaled to
        # the reference font proportion; _save_exact vector-scales to the box.
        figsize = (HEATMAP_NATIVE_PT[0] / 72.0, HEATMAP_NATIVE_PT[1] / 72.0)
    fig, axes = plt.subplots(1, 2, figsize=figsize,
                              gridspec_kw={'width_ratios': [4, 3]})

    # --- raw panel ---
    ax = axes[0]
    vmax = float(np.nanmax(raw_pivot.values)) if not raw_pivot.empty else 1.0
    im = ax.imshow(raw_pivot.values, cmap='Reds', aspect='auto',
                    vmin=0, vmax=vmax)
    ax.set_xticks(range(len(raw_pivot.columns)))
    ax.set_xticklabels(_heatmap_xtick_labels([_method_label(m, None) for m in raw_pivot.columns]), rotation=35, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    ax.set_yticks(range(len(raw_pivot.index)))
    # Annotate row labels with n-datasets so power per cell type is visible.
    y_labels = []
    for ct in raw_pivot.index:
        n = int(nds_pivot.loc[ct].max()) if ct in nds_pivot.index else 0
        y_labels.append(f"{ct} (n={n})")
    ax.set_yticklabels(y_labels)
    ax.tick_params(axis='y', labelsize=page_pt('row'))
    for i in range(raw_pivot.shape[0]):
        for j in range(raw_pivot.shape[1]):
            v = raw_pivot.values[i, j]
            if np.isnan(v):
                continue
            lum = v / vmax if vmax > 0 else 0
            color = 'white' if lum > 0.55 else 'black'
            ax.text(j, i, f"{v:.3g}", ha='center', va='center',
                    color=color, fontsize=6.5)
    ax.set_title('Bleed (counts/cell)')
    plt.colorbar(im, ax=ax, shrink=0.7)

    # --- delta panel ---
    # delta = method - baseline. Positive delta means more bleed than platform segmentation,
    # i.e. worse. Red on RdBu_r maps to positive, so red = worse here,
    # consistent with the raw panel's Reds colormap (darker red = more bleed).
    ax = axes[1]
    if delta_pivot.empty:
        ax.set_axis_off()
    else:
        signed = delta_pivot.values
        vabs = float(np.nanmax(np.abs(signed))) if not delta_pivot.empty else 1.0
        im = ax.imshow(signed, cmap='RdBu_r', aspect='auto',
                        vmin=-vabs, vmax=vabs)
        ax.set_xticks(range(len(delta_pivot.columns)))
        ax.set_xticklabels(_heatmap_xtick_labels([_method_label(m, None) for m in delta_pivot.columns]), rotation=35, ha='right', rotation_mode='anchor')
        ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
        ax.set_yticks(range(len(delta_pivot.index)))
        ax.set_yticklabels(delta_pivot.index)
        ax.tick_params(axis='y', labelsize=page_pt('row'))
        for i in range(delta_pivot.shape[0]):
            for j in range(delta_pivot.shape[1]):
                d = delta_pivot.values[i, j]
                if np.isnan(d):
                    continue
                lum = abs(signed[i, j]) / vabs if vabs > 0 else 0
                color = 'white' if lum > 0.55 else 'black'
                ax.text(j, i, f"{d:+.2g}", ha='center', va='center',
                        color=color, fontsize=6.5)
        ax.set_title('Bleed (counts/cell)\n(Method − Plat-Seg)')
        plt.colorbar(im, ax=ax, shrink=0.7)

    fig.tight_layout()
    return fig


for r in HEATMAP_RADII:
    raw, nds = _heatmap_matrix(radius_all, r,
                                 [m for (m, _) in METHODS],
                                 HEATMAP_DATASETS)
    if raw.empty:
        print(f"No data for r={r}")
        continue
    delta = _delta_pivot(raw, BASELINE_METHOD)
    name = f'fig2_heatmap_r{int(r)}um'
    with page_type(name, HEATMAP_NATIVE_PT[0]):
        fig = _plot_heatmap_with_delta(raw, nds, delta, r=r)
        attach_data(fig, radius_all.loc[(radius_all['r'] == r)
                                        & radius_all['cancer'].isin(HEATMAP_DATASETS)
                                        & radius_all['sink_type'].isin(raw.index),
                                        ['cancer', 'method', 'sink_type', 'bleed_rate']], 'per_dataset')
        attach_data(fig, raw, 'mean')
        attach_data(fig, delta, 'difference_from_platform_seg')
        attach_data(fig, nds, 'n_datasets')
        _save_maybe_exact(fig, name)
    show_figures()

# %% [markdown]
# ## EBB&Flow vs null, per-dataset cumulative (not in the paper)
#
# Same platform-grouped row layout as the Fig. 2e curves. Purple line = EBB&Flow true; gray lines = null draws; dashed black = null mean. Pooled across sink types within each dataset.

# %%
# =============================================================================
# (S1) EBB&Flow vs null, per-dataset cumulative (tech-grouped)
# =============================================================================

print("Loading null comparison data for EBB&Flow...")
null_rows = []
NULL_METHOD, NULL_VERSION = "EBB&Flow", HEADLINE_VERSION
for cancer in DATASETS:
    try:
        ndf = bleed_null_comparison(
            cancer=cancer, method=NULL_METHOD, version=NULL_VERSION,
            # merged API: n_grid + max_dist instead of r_grid
            n_grid=len(R_GRID), max_dist=MAX_DIST,
        )
        if not ndf.empty:
            null_rows.append(ndf)
    except Exception as e:
        print(f"  !! {cancer}: {e}")

null_all = (pd.concat(null_rows, ignore_index=True)
             if null_rows else pd.DataFrame())

if not null_all.empty:
    fig, axes_by_dataset = make_tech_rows_grid(
        BLEED_FIG_ROWS,
        bracket_positions=BLEED_BRACKET_POSITIONS,
        panel_size=(2.6, 2.0),
        sharex=True,
    )

    for cancer in DATASETS:
        if cancer not in axes_by_dataset:
            continue
        ax = axes_by_dataset[cancer]
        sub = null_all[(null_all['cancer'] == cancer) &
                         (null_all['sink_type'] == '__all__')]
        if sub.empty:
            ax.set_title(f"{DATASET_LABELS[cancer]}\n(no data)", fontsize=7)
            ax.set_axis_off()
            continue
        # Null draws
        null_sub = sub[sub['variant'] == 'null']
        for draw_i, gd in null_sub.groupby('draw'):
            ax.plot(gd['r'], gd['cum_mean'], color='gray', lw=0.6, alpha=0.5)
        # Null mean
        null_mean = (null_sub.groupby('r', as_index=False)['cum_mean']
                       .mean())
        ax.plot(null_mean['r'], null_mean['cum_mean'], '--',
                color='black', lw=1.0)
        # True
        true_sub = sub[sub['variant'] == 'true']
        ax.plot(true_sub['r'], true_sub['cum_mean'],
                color=METHOD_COLORS['EBB&Flow'], lw=1.4)
        ax.set_title(DATASET_LABELS[cancer], fontsize=7.5)
        ax.grid(alpha=0.25, lw=0.4)
        ax.set_xlim(0, MAX_DIST)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Per-panel x-axis labels on the last row only; y-axis labels on
    # the leftmost panel of each row.
    last_row = BLEED_FIG_ROWS[-1]
    for ds in last_row:
        if ds in axes_by_dataset:
            axes_by_dataset[ds].set_xlabel('Distance from source (\u03bcm)')
    for row_ds in BLEED_FIG_ROWS:
        if row_ds and row_ds[0] in axes_by_dataset:
            axes_by_dataset[row_ds[0]].set_ylabel(
                'Cumulative bleed\n(counts/cell)')

    # Legend inside the first panel (COAD Xenium, top-left).
    legend_handles = [
        plt.Line2D([0], [0], color=METHOD_COLORS['EBB&Flow'], lw=2,
                    label='EBB&Flow (true)'),
        plt.Line2D([0], [0], color='gray', lw=0.8, alpha=0.7,
                    label='Null draws'),
        plt.Line2D([0], [0], color='black', lw=1.0, ls='--',
                    label='Null mean'),
    ]
    first_panel_ds = BLEED_FIG_ROWS[0][0]
    if first_panel_ds in axes_by_dataset:
        axes_by_dataset[first_panel_ds].legend(
            handles=legend_handles, loc='upper left',
            frameon=False, fontsize=7,
            handlelength=1.5, handletextpad=0.5,
            labelspacing=0.3, borderaxespad=0.4,
        )
    _save(fig, 'figS1_ebb_vs_null_per_dataset')
    show_figures()

# %% [markdown]
# ## EBB&Flow vs null, per-sink small multiples (not in the paper)
#
# Single representative dataset. True-vs-null curves broken out by sink cell type (first 9). Single dataset, so no tech grouping needed.

# %%
# =============================================================================
# (S2) EBB&Flow vs null, per-sink small multiples
# =============================================================================

SUPP_DATASET = "coad" if "coad" in DATASETS else DATASETS[0]
print(f"\nBuilding per-sink null comparison for "
      f"{DATASET_LABELS[SUPP_DATASET]}...")
ndf = null_all[null_all['cancer'] == SUPP_DATASET] if not null_all.empty \
    else pd.DataFrame()

if not ndf.empty:
    sinks = [s for s in sorted(ndf['sink_type'].unique()) if s != '__all__']
    sinks = sinks[:9]
    n = len(sinks)
    if n == 0:
        print(f"  no per-sink data for {DATASET_LABELS[SUPP_DATASET]}; "
              f"skipping S2")
    else:
        NCOLS = 3
        NROWS = int(np.ceil(n / NCOLS))
        fig, axes = plt.subplots(NROWS, NCOLS,
                                  figsize=(NCOLS * 3.0, NROWS * 2.3),
                                  sharex=True)
        axes_flat = np.atleast_1d(axes).flatten()

        for ax, sink in zip(axes_flat, sinks):
            sub = ndf[ndf['sink_type'] == sink]
            null_sub = sub[sub['variant'] == 'null']
            for draw_i, gd in null_sub.groupby('draw'):
                ax.plot(gd['r'], gd['cum_mean'], color='gray', lw=0.6, alpha=0.5)
            null_mean = (null_sub.groupby('r', as_index=False)['cum_mean']
                           .mean())
            ax.plot(null_mean['r'], null_mean['cum_mean'], '--',
                    color='black', lw=1.0)
            true_sub = sub[sub['variant'] == 'true']
            ax.plot(true_sub['r'], true_sub['cum_mean'],
                    color=METHOD_COLORS['EBB&Flow'], lw=1.5)
            ax.set_title(f'→ {sink}', fontsize=8)
            ax.grid(alpha=0.25, lw=0.4)
            ax.set_xlim(0, MAX_DIST)
            ax.set_xlabel('Distance from source (μm)')
            ax.set_ylabel('Cumulative bleed\n(counts/cell)')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        for ax in axes_flat[n:]:
            ax.set_visible(False)

        legend_handles = [
            plt.Line2D([0], [0], color=METHOD_COLORS['EBB&Flow'], lw=2,
                        label='EBB&Flow (true)'),
            plt.Line2D([0], [0], color='gray', lw=0.8, alpha=0.7,
                        label='Null draws'),
            plt.Line2D([0], [0], color='black', lw=1.0, ls='--',
                        label='Null mean'),
        ]
        fig.legend(handles=legend_handles, loc='upper center',
                    ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
        fig.suptitle(f'{DATASET_LABELS[SUPP_DATASET]} · EBB&Flow per-sink null '
                      f'comparison',
                      y=1.04, fontsize=9.5)
        fig.tight_layout()
        _save(fig, f'figS2_ebb_vs_null_per_sink_{SUPP_DATASET}')
        show_figures()

print("\nDone. All figures in figures/bleed/.")

# %%
print("radius_all shape:", radius_all.shape)
print("radius_all empty:", radius_all.empty)
if not radius_all.empty:
    print("\ncolumns:", list(radius_all.columns))
    print("\nunique r values:", sorted(radius_all['r'].unique()))
    print("\nrows per method:")
    print(radius_all['method'].value_counts())
    print("\nrows per (method, version):")
    print(radius_all.groupby(['method','version'], dropna=False).size())

print("HEATMAP_DATASETS:", HEATMAP_DATASETS)
print("len:", len(HEATMAP_DATASETS))

if not radius_all.empty:
    target = set(METHODS)   # {('MM Segmentation', None), ..., ('EBB&Flow', 'v7')}
    print("\ntarget (method,version) tuples:", target)
    have = (radius_all.groupby('cancer')
                      .apply(lambda g: set(zip(g['method'], g['version']))))
    for c in DATASETS:
        if c in have.index:
            got = have.loc[c]
            missing = target - got
            print(f"{c:20s} missing={missing if missing else 'COMPLETE'}")
        else:
            print(f"{c:20s} NO ROWS AT ALL")

if not radius_all.empty:
    print("r dtype:", radius_all['r'].dtype)
    for r in HEATMAP_RADII:
        exact = (radius_all['r'] == r).sum()
        near  = (np.isclose(radius_all['r'], r)).sum()
        print(f"r={r}: exact matches={exact}, isclose matches={near}")
    # also: does r survive the HEATMAP_DATASETS intersection?
    for r in HEATMAP_RADII:
        n = radius_all[(radius_all['r']==r) &
                       (radius_all['cancer'].isin(HEATMAP_DATASETS))].shape[0]
        print(f"r={r} within HEATMAP_DATASETS: {n} rows")

cancer0 = HEATMAP_DATASETS[0] if HEATMAP_DATASETS else DATASETS[0]
for (method, version) in METHODS:
    bar = bleed_at_radius(cancer=cancer0, method=method, version=version,
                          r=20.0, direction='sink')
    print(f"{method:18s} v={version}: empty={bar.empty}, shape={bar.shape}", 
          end="")
    if not bar.empty:
        print(f", r vals={sorted(bar['r'].unique())}, cols={list(bar.columns)}")
    else:
        print()
