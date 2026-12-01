# %% [markdown]
# # Bleed attribution: platform segmentation → EBB&Flow contamination reduction
#
# For every dataset in the **benchmark cohort**, i.e. every dataset except the lung cohort (the same 13 datasets as `figure_1_all_cancers`: COAD, HCC, OV, CESC, BRCA, ccRCC and normal Pancreas, profiled across Xenium 5K / CosMx 6K / CosMx WTx / MERFISH 2.0 / Atera) and a fixed EBB&Flow version, this script finds every transcript that is **contaminating under platform segmentation but not under EBB&Flow**, attributes each to one of three mechanisms, and measures a **bleed distance** — the centroid-to-centroid distance from the platform-segmentation cell the transcript sits in to the nearest platform-segmentation cell of a type the gene marks (union of the gene's marker types).
#
# **Mechanisms** (platform segmentation and EBB&Flow are both nucleus-anchored and reference the *same nuclei*, Jaccard 1.0, so `ef_cell_id == mm_cell_id` is a valid same-nucleus test):
# - `reassigned_to_correct_type` — moved to a **different** nucleus-anchored cell it does not contaminate.
# - `retyped_cell` — same nucleus, relabeled to a non-contaminating type.
# - `not_assigned_to_nucleus_cell` — noise, unassigned, or placed in a cell that is not nucleus-anchored (de novo or fragment). De novo cell types are not graded (too few transcripts to type reliably).
#
# **Outputs.** (1) a joint cumulative-bleed-distance curve panel across the full cohort (Supp. Fig. 4b); (2) a grouped bar plot of bleed-distance percentiles (50/75/90/95/99) for the *assigned* pool (`retyped_cell` + `reassigned_to_correct_type`), per dataset (Supp. Fig. 4a).
#
# **Caching.** The expensive per-dataset work (reference, typed adatas, transcript join, KD-tree bleed scan) is reduced to two tiny summary frames per dataset — a curve frame and a percentile frame — cached under `<cache>/bleed_attribution/` by `ebbf-analysis bleed-attribution`. Every plot reads from cache; only a change to the *analysis* (mechanism defs, distance grid, percentile set, or the reference) invalidates it, via the cache key. Editing a plot never triggers recompute.
#
# **Conventions kept identical to `ebbf_analysis.analyses.contamination`:** same per-dataset scref reference (fixed platform-segmentation panel ∩ scRNAseq, QC-filtered), same seeded logreg classifier typing both methods, same FOV-margin exclusion, nucleus-anchored EBB&Flow cells only. Contamination: a transcript is contaminating in a cell iff `feature_name ∈ wrong_genes[predicted_type_of_that_cell]`.
#
# **Conventions shared with `figure_1_all_cancers`:** the cohort (all cancers except the lung cohort, platform-sorted), the publication dataset labels (COAD / HCC / OV / CESC / BRCA / ccRCC / Pancreas), and the fine-grained platform axis (Xenium 5K / CosMx 6K / CosMx WTx / MERFISH 2.0 / Atera, with its colors and bracket strip) are copied from that script, so these panels label and group identically to the main figures.

# %% [markdown]
# ## Setup — imports + Nature Biotech style
#
# Font resolution, rcParams, and the PDF `_save` router are the same as in figure_1_all_cancers so these panels typeset identically alongside the others.

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, save, show_figures, tables_dir
configure()
from ebbf_analysis.analyses.bleed_attribution import dataset_summaries

# %%
import os
import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
from scipy.spatial import cKDTree

import scref
from ebbf_analysis.analyses import contamination as ca
from ebbf_analysis.io import load_tx_lazyframe
from ebbf_analysis.references import resolve_scrna_reference
from ebbf_analysis.registry import (SPATCH_CANCERS, LINGHUA_CANCERS, SPATCH_COSMX_CANCERS, PUBLIC_10x_CANCERS, PUBLIC_COSMX_CANCERS, PUBLIC_MERFISH_CANCERS, ALL_CANCERS)

pl.Config.set_tbl_rows(30)

# %%
# Font: prefer Arial, fall back through metric-compatible / bundled options.
_available = {f.name for f in fm.fontManager.ttflist}
for candidate in ('Arial', 'Liberation Sans', 'DejaVu Sans'):
    if candidate in _available:
        _FONT = candidate
        break
else:
    _FONT = mpl.rcParams['font.family'][0]
print(f"Using font: {_FONT}")

# Nature Biotech rcParams, shared by every figure script.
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

# PDF output router (PDF only; main vs supplemental).
FIG_ROOT = Path(tables_dir("bleed_attribution"))
MAIN_DIR = Path(tables_dir("bleed_attribution"))
SUPP_DIR = Path(tables_dir("bleed_attribution"))
MAIN_DIR.mkdir(parents=True, exist_ok=True)
SUPP_DIR.mkdir(parents=True, exist_ok=True)
MAIN_FIGURES = set()  # these bleed-attribution panels are supplementary

def _save(fig, name):
    """Write panel `name` into its paper figure folder(s)."""
    save(fig, name)

# %% [markdown]
# ## Config
#
# The cohort (all cancers except the lung cohort, platform-sorted), the fine-grained platform taxonomy and publication labels (ported from `figure_1_all_cancers`), the EBB&Flow version, the mechanism palette, the shared distance grid for the curves, and the percentile set for the bar plot. The grid ceiling and percentile set are folded into the cache key, so changing either invalidates cleanly. The platform/label machinery is display-only and is deliberately *not* part of the cache key.

# %%
# =============================================================================
# Cohort, platform taxonomy, and dataset labels  (ported from figure_1_all_cancers)
# =============================================================================
#
# These definitions are kept identical to figure_1_all_cancers so the
# bleed-attribution panels span the SAME cohort, carry the SAME publication
# labels (COAD / HCC / OV / CESC / BRCA / ccRCC / Pancreas), and use the SAME
# fine-grained platform axis, with x-axis labels and platform brackets matching
# the Fig. 2 panels.
#
# The platform layer below is finer than the vendor level -- it splits CosMx 6K vs CosMx WTx, which have very
# different transcript budgets, so collapsing them into one "CosMx" band would
# hide a comparison the figures are meant to make.

# --- fine-grained platform taxonomy (local, matches figure_1_all_cancers) ----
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
# cancer), so adding a cancer to a cohort list flows through here
# automatically. The cervical public_10x cancers are the only ones named
# explicitly (as in figure_1_all_cancers).
# The lung cohort is mapped (to xenium_5k) so the ALL_CANCERS partition check passes,
# even though the lung cohort is excluded from the plotted cohort below.
_PLATFORM_MEMBERS = {
    PLATFORM_XENIUM_5K: set(SPATCH_CANCERS) | set(LINGHUA_CANCERS) | {"cervical_xenium"},
    PLATFORM_COSMX_6K:  set(SPATCH_COSMX_CANCERS),
    PLATFORM_COSMX_WTX: set(PUBLIC_COSMX_CANCERS),
    PLATFORM_MERFISH_2: set(PUBLIC_MERFISH_CANCERS),
    PLATFORM_ATERA:     {"cervical_atera"},
}

# Invert to a cancer -> platform lookup, validating an exact partition against
# ALL_CANCERS (fails loudly on an unmapped or double-mapped cancer).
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


# --- cohort: ALL cancers except the lung cohort (matches figure_1_all_cancers) -------
# Set INCLUDE_LINGHUA=True to fold the lung-cohort patient/condition datasets back
# in; excluded by default so this script matches the Fig. 2 benchmark cohort.
INCLUDE_LINGHUA = False
_EXCLUDED = set() if INCLUDE_LINGHUA else set(LINGHUA_CANCERS)
DATASETS = [c for c in ALL_CANCERS if c not in _EXCLUDED]
DATASETS = sort_cancers_by_platform(DATASETS)

# --- publication labels (authoritative override table, matches figure_1) -----
# Tumors get their TCGA-style abbreviation (COAD, HCC, OV, BRCA, CESC) or the
# standard clinical code (ccRCC). The same tumor profiled on more than one
# platform shares one label so the reader groups by biology, not assay.
# pancreas_cosmx is NORMAL pancreas (healthy tissue, not a tumor), so it keeps a
# plain-tissue label ("Pancreas") -- do not "correct" it to PAAD/PDAC.
TECH_SUFFIXES = ('_cosmx', '_atera', '_xenium', '_merfish')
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
    """Publication-ready label for a cancer dataset code: the override table
    first, then a suffix-strip + casing heuristic as a fallback. Matches
    figure_1_all_cancers exactly."""
    if code in DATASET_LABEL_OVERRIDES:
        return DATASET_LABEL_OVERRIDES[code]
    s = code
    for suf in TECH_SUFFIXES:
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
            break
    s = s.replace('_', ' ')
    # Only act on all-lowercase strings, to avoid clobbering mixed-case patient
    # IDs (e.g. P17_LUAD). Short all-lowercase -> uppercase (coad -> COAD);
    # longer all-lowercase -> title-case (cervical -> Cervical).
    if s.islower():
        s = s.upper() if len(s) <= 5 else s.title()
    return s

DATASET_LABELS = {c: prettify_cancer(c) for c in DATASETS}

# --- platform axis: colors + display names (matches figure_1_all_cancers) ----
PLATFORM_COLORS = {
    PLATFORM_XENIUM_5K: "#1b9e9c",   # teal
    PLATFORM_COSMX_6K:  "#e6ab02",   # amber
    PLATFORM_COSMX_WTX: "#d95f02",   # orange (CosMx family)
    PLATFORM_MERFISH_2: "#e7298a",   # magenta
    PLATFORM_ATERA:     "#66a61e",   # green
}
PLATFORM_DISPLAY_NAMES = {
    PLATFORM_XENIUM_5K: "Xenium 5K",
    PLATFORM_COSMX_6K:  "CosMx 6K",
    PLATFORM_COSMX_WTX: "CosMx WTx",
    PLATFORM_MERFISH_2: "MERFISH 2.0",
    PLATFORM_ATERA:     "Atera",
}
# TECH_COLORS / TECH_DISPLAY_NAMES: the platform dicts under the names
# figure_1_all_cancers.py uses (not read in this script).
TECH_COLORS = PLATFORM_COLORS
TECH_DISPLAY_NAMES = PLATFORM_DISPLAY_NAMES

# Layout constants shared with figure_1_all_cancers (used by the bar panel).
TECH_BAND_ALPHA      = 0.10   # background-band alpha (bands sit behind bars)
TECH_BLOCK_GAP_SCALE = 1.25   # inter-platform gap multiplier
DATASET_STEP         = 1.28   # within-platform group spacing (x-data units)
OUTER_PAD            = 0.12   # fixed outer x-padding beyond outermost bars
TICK_LABEL_PAD_PT    = 8      # x-tick label padding (pt)


def _technology_blocks(datasets_order):
    """Contiguous (platform, [datasets]) runs, preserving order."""
    blocks, cur_tech, cur_block = [], None, []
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


def _x_positions_with_tech_gaps(datasets_order, base_step=1.0,
                                 tech_gap_scale=TECH_BLOCK_GAP_SCALE):
    """x-positions for `datasets_order` with enlarged gaps between platform
    blocks. Within a block, datasets are spaced by `base_step`; between blocks
    the spacing is `base_step * tech_gap_scale`. (Matches figure_1_all_cancers.)"""
    positions, x, prev_tech = [], 0.0, None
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


def _draw_technology_bands(ax, x_centers, datasets_order,
                            band_alpha=TECH_BAND_ALPHA,
                            draw_bracket=True,
                            bracket_thickness_pt=3.0,
                            bracket_label_pad_pt=2.5,
                            tick_label_clearance_pt=4.0):
    """Render the platform-band background and labeled bracket strip below the
    x-tick labels. Copied from figure_1_all_cancers. The bracket is
    positioned dynamically by measuring the rendered extent of the rotated
    x-tick labels, so it stays clear of long names."""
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
    ax.set_ylim(ymin, ymax)   # re-assert; axvspan can nudge it

    # --- bracket strip + label -------------------------------------------
    if not draw_bracket:
        return

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_y_displays = []
    for tick_label in ax.get_xticklabels():
        if not tick_label.get_visible():
            continue
        bbox = tick_label.get_window_extent(renderer=renderer)
        label_y_displays.append(bbox.y0)
    lowest_label_y_display = (min(label_y_displays) if label_y_displays
                              else ax.transAxes.transform((0.5, 0.0))[1])

    pt_to_px = fig.dpi / 72.0
    clearance_px = tick_label_clearance_pt * pt_to_px
    label_pad_px = bracket_label_pad_pt * pt_to_px
    bracket_lw_px = bracket_thickness_pt * pt_to_px
    bracket_y_display = lowest_label_y_display - clearance_px - bracket_lw_px / 2
    label_y_display = bracket_y_display - bracket_lw_px / 2 - label_pad_px

    inv = ax.transData.inverted()
    bracket_y_data = inv.transform((0, bracket_y_display))[1]
    label_y_data = inv.transform((0, label_y_display))[1]

    cursor = 0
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
        ax.plot([left, right], [bracket_y_data, bracket_y_data],
                color=PLATFORM_COLORS[tech], lw=bracket_thickness_pt,
                solid_capstyle='butt', clip_on=False, zorder=5)
        ax.text((left + right) / 2, label_y_data, PLATFORM_DISPLAY_NAMES[tech],
                ha='center', va='top', color=PLATFORM_COLORS[tech],
                fontsize=7.5, fontweight='bold', clip_on=False)
        cursor += block_size


# =============================================================================
# Bleed-attribution analysis config  (unchanged from the 8-dataset version)
# =============================================================================
from ebbf_analysis.registry import RELEASE
EF_VERSION      = RELEASE

MM_METHOD       = "MM Segmentation"
EF_METHOD       = "EBB&Flow"
MM_VERSION      = None

ANNOTATION_COL  = "harmonized_annotation"
SCRNA_REFERENCE = None          # None -> per-cancer default
FOV_MARGIN      = None          # None -> per-cohort default (spatch_cosmx: 50um)
UNASSIGNED      = "UNASSIGNED"

# --- mechanism definitions ---------------------------------------------------
MECH_ORDER = [
    "reassigned_to_correct_type",
    "retyped_cell",
    "not_assigned_to_nucleus_cell",
]
# The 'assigned' pool used for the percentile bar plot.
ASSIGNED_MECHS = ["reassigned_to_correct_type", "retyped_cell"]

MECH_COLORS = {
    "reassigned_to_correct_type":   "#9467bd",
    "retyped_cell":                 "#ff7f0e",
    "not_assigned_to_nucleus_cell": "#7f7f7f",
}
MECH_LABELS = {
    "reassigned_to_correct_type":   "Reassigned to correct cell",
    "retyped_cell":                 "Retyped cell",
    "not_assigned_to_nucleus_cell": "Removed from nucleus-anchored cells",
}

# --- curve grid + percentiles (folded into the cache key) --------------------
GRID_CEIL   = 200.0     # um; shared curve x-ceiling across datasets
GRID_N      = 400
CURVE_GRID  = np.linspace(0.0, GRID_CEIL, GRID_N)
PERCENTILES = [50, 75, 90, 95, 99]

# --- cache directory ---------------------------------------------------------
print(f"datasets ({len(DATASETS)}):", DATASETS)
print("labels:  ", [DATASET_LABELS[c] for c in DATASETS])
print("platforms:", [cancer2platform(c) for c in DATASETS])

# %% [markdown]
# ## Per-dataset compute (with cache)
#
# `dataset_summaries(cancer)` returns two small frames — `curve_df` (cumulative fraction per mechanism on the shared grid) and `pctl_df` (bleed-distance percentiles over the assigned pool). It reads them from cache when present, else computes the full per-transcript fixed table, aggregates to the two frames, writes them, and discards the heavy table.
#
# The cache key hashes everything the summaries depend on: the reference hash (so a reference rebuild invalidates), the mechanism ordering, the assigned-pool definition, the grid ceiling/resolution, and the percentile set. The per-transcript table is never persisted — only the two summaries, which are a few KB each.
#
# All the single-dataset mechanics (reference, typed adatas, same-nucleus check, wrong/marker joins, three-way mechanism, KD-tree bleed distance) live in `ebbf_analysis.analyses.bleed_attribution.fixed_transcripts`.

# %% [markdown]
# ## Build (or load) every dataset
#
# One row per dataset in the cohort. Set `RECOMPUTE = True` to force a rebuild of every dataset's cache (e.g. after changing a mechanism definition without changing the key — normally the key handles invalidation automatically).
#
# A dataset not yet in the cache computes its two summary frames on first run; every subsequent run reads them from cache. Any dataset whose load fails is logged to stderr and skipped, so a single missing cohort doesn't abort the panel.

# %%
RECOMPUTE = False

curves, pctls = {}, {}
for cancer in DATASETS:
    try:
        curves[cancer], pctls[cancer] = dataset_summaries(cancer, recompute=RECOMPUTE)
    except Exception as e:
        print(f"  !! FAILED {cancer}: {e}", file=sys.stderr)

print(f"loaded summaries for {len(curves)}/{len(DATASETS)} datasets")
# quick peek at the percentile table across datasets
pctl_wide = pd.concat(
    [p.assign(cancer=c) for c, p in pctls.items()], ignore_index=True
).pivot(index='cancer', columns='percentile', values='bleed_distance')
print(pctl_wide.round(2).to_string())

# %% [markdown]
# ## Joint cumulative bleed-distance curves (Supp. Fig. 4b)
#
# One panel per dataset on a fixed-width grid (4 columns, as many rows as the cohort needs), shared axes. Each panel shows the three mechanisms' cumulative fraction of transcripts resolved by distance ≤ d. Denominator is the full per-mechanism count, so an asymptote below 1 means that fraction is never explained by proximity to a correct-type cell.
#
# Platform is encoded **per panel** — a colored panel title plus a faint platform-tinted background — with a shared platform legend, because a bracket strip does not fit a ragged 13-panel grid. The mechanism legend sits in the first panel; outer axis labels are shared across the grid.

# %%
# Dynamic grid: fixed 4 columns, enough rows for the full platform-sorted
# cohort. The per-row above/below bracket strip from the 8-dataset version
# doesn't generalize to a ragged 13-panel grid, so platform is encoded
# per-panel instead: a colored panel title + a faint platform-tinted
# background, with one shared platform legend.
ncols = 4
nrows = int(np.ceil(len(DATASETS) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.3, nrows * 2.25),
                         sharex=True, sharey=True)
axes = np.atleast_1d(axes).ravel()

for k, cancer in enumerate(DATASETS):
    ax = axes[k]
    plat = cancer2platform(cancer)
    if cancer not in curves:
        ax.set_title(f"{DATASET_LABELS[cancer]}\n(no data)", fontsize=7.5,
                     color=PLATFORM_COLORS[plat])
        ax.set_axis_off()
        continue
    # Faint platform tint behind the curves (echoes the figure_1 tech bands).
    ax.axvspan(0, GRID_CEIL, facecolor=PLATFORM_COLORS[plat],
               alpha=0.06, zorder=0, lw=0)
    cdf = curves[cancer]
    for m in MECH_ORDER:
        sub = cdf[cdf['mechanism'] == m]
        ax.plot(sub['d'], sub['cum_frac'], color=MECH_COLORS[m], lw=1.2)
    ax.set_title(DATASET_LABELS[cancer], fontsize=7.5, color=PLATFORM_COLORS[plat])
    ax.set_xlim(0, GRID_CEIL)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25, lw=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Turn off any unused trailing axes; keep the first spare for the legend.
spare_axes = [axes[i] for i in range(len(DATASETS), len(axes))]
for ax in spare_axes:
    ax.set_axis_off()

# With sharex, only the physical bottom row shows tick labels; re-enable them on
# the lowest USED panel of each column so every column is labeled on the ragged
# grid.
for c in range(ncols):
    rows_used = [r for r in range(nrows) if r * ncols + c < len(DATASETS)]
    if rows_used:
        axes[max(rows_used) * ncols + c].tick_params(labelbottom=True)

# Shared outer axis labels (robust to the ragged grid).
fig.supxlabel('Distance to nearest correct-type cell (\u03bcm)', fontsize=8)
fig.supylabel('Cumulative fraction of contamination resolved', fontsize=8)

# Mechanism legend in the first panel.
mech_handles = [plt.Line2D([0], [0], color=MECH_COLORS[m], lw=2, label=MECH_LABELS[m])
                for m in MECH_ORDER]
axes[0].legend(handles=mech_handles, loc='lower right', frameon=False, fontsize=6,
               handlelength=1.4, handletextpad=0.5, labelspacing=0.25,
               borderaxespad=0.3)

# Platform legend: one colored handle per platform present in the cohort, placed
# in the first spare cell if any, else as a bottom figure legend.
plats_present = [p for p in PLATFORM_ORDER
                if any(cancer2platform(c) == p for c in DATASETS)]
plat_handles = [plt.Line2D([0], [0], color=PLATFORM_COLORS[p], lw=3,
                           label=PLATFORM_DISPLAY_NAMES[p]) for p in plats_present]
if spare_axes:
    spare_axes[0].legend(handles=plat_handles, loc='center', frameon=False,
                         fontsize=7, title='Platform', title_fontsize=7,
                         handlelength=1.6, handletextpad=0.6, labelspacing=0.5,
                         borderaxespad=0.2)
else:
    fig.legend(handles=plat_handles, loc='lower center', frameon=False,
               fontsize=7, title='Platform', title_fontsize=7,
               ncol=len(plat_handles), bbox_to_anchor=(0.5, -0.02))

fig.tight_layout()
attach_data(fig, pd.concat([curves[c][['mechanism', 'd', 'cum_frac']].assign(cancer=c)
                            for c in DATASETS if c in curves], ignore_index=True), 'curves')
_save(fig, f"fig_bleed_attribution_curves")
show_figures()

# %% [markdown]
# ## Assigned-pool bleed-distance percentiles (Supp. Fig. 4a)
#
# For transcripts that were **assigned to a nucleus-anchored cell** (`retyped_cell` + `reassigned_to_correct_type`), the bleed distance at the 50th/75th/90th/95th/99th percentiles, per dataset. Grouped bars: x-axis groups are datasets, bars within a group are percentiles. Log-scaled y-axis (percentiles span orders of magnitude); value labels printed on each bar. Datasets are platform-sorted with enlarged gaps between platform blocks, and the platform background bands + labeled bracket strip below the x-axis are drawn with the shared `figure_1_all_cancers` helper.

# %%
# Assemble a (dataset x percentile) matrix of bleed distances, in the
# platform-sorted cohort order.
mat = pctl_wide.reindex(index=[c for c in DATASETS if c in pctl_wide.index],
                        columns=PERCENTILES)
cancers_present = list(mat.index)
n_p = len(PERCENTILES)

# Group centers with enlarged gaps between platform blocks (figure_1 style).
x_centers = _x_positions_with_tech_gaps(cancers_present, base_step=DATASET_STEP)
group_width = 0.92
bar_width = group_width / n_p
_finite = np.isfinite(mat.to_numpy())
vmax = float(np.nanmax(mat.to_numpy())) if _finite.any() else 1.0

# Sequential palette for the ordered percentiles (light -> dark).
pctl_colors = plt.cm.viridis(np.linspace(0.15, 0.85, n_p))

# Width scales with the number of dataset groups so bars stay legible.
fig_w = max(7.6, 0.62 * len(cancers_present) + 2.2)
fig, ax = plt.subplots(figsize=(fig_w, 3.4))
for j, p in enumerate(PERCENTILES):
    vals = mat[p].to_numpy()
    offs = x_centers + (j - (n_p - 1) / 2) * bar_width
    ax.bar(offs, vals, bar_width, color=pctl_colors[j], label=f"P{p}",
           edgecolor='none', zorder=3)
    for xi, v in zip(offs, vals):
        if np.isfinite(v):
            ax.text(xi, v * 1.05, f"{v:.0f}", ha='center', va='bottom',
                    fontsize=5, rotation=90)

ax.set_yscale('log')
ax.set_ylim(top=vmax * 2.2)   # headroom so the rotated value labels clear the bars
ax.set_ylabel('Bleed distance (\u03bcm)')
ax.set_xticks(x_centers)
ax.set_xticklabels([DATASET_LABELS[c] for c in cancers_present],
                   rotation=35, ha='center', rotation_mode='anchor')
ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
_half_group = group_width / 2.0
ax.set_xlim(x_centers[0] - _half_group - OUTER_PAD,
            x_centers[-1] + _half_group + OUTER_PAD)
ax.grid(alpha=0.25, lw=0.4, axis='y', which='both', zorder=1)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Platform background bands + labeled bracket strip below the x labels. Drawn
# after tick setup so the bracket can measure the rendered tick-label extents
# (same call convention as the figure_1 bar panels).
_draw_technology_bands(ax, x_centers, cancers_present)

ax.legend(title='Percentile', frameon=False, fontsize=7, title_fontsize=7,
          ncol=n_p, loc='upper center', bbox_to_anchor=(0.5, 1.14),
          handlelength=1.2, handletextpad=0.5, columnspacing=1.2)

fig.tight_layout()
attach_data(fig, mat.rename(columns=lambda p: f'P{p}_bleed_distance_um'), 'percentiles')
_save(fig, f"fig_bleed_attribution_percentiles")
show_figures()
