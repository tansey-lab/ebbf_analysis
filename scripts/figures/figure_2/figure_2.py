# %% [markdown]
# # Combined split-cell figures — cervical_atera
#
# The split-cell panels of Fig. 3 (cervical_atera): split-cell metrics, neighborhood
# composition, parent/daughter UMAP embeddings, and single-example qualitative
# panels. Every value is read from the analysis cache (`ebbf-analysis split-cells`,
# `split-embedding`, `split-neighborhood`); panels are written as PDF through
# `ebbf_analysis.figures.save`.

# %% [markdown]
# ---
# ## Shared setup

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, page_pt, page_type, save, show_figures, tables_dir
from ebbf_analysis.figures import top_legend as _top_legend
configure()
from ebbf_analysis import io as _io

# %%
# =============================================================================
# Shared imports
# =============================================================================

import os
import textwrap
import warnings
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
from scipy import stats
from scipy.stats import spearmanr as _spearmanr

from ebbf_analysis.analyses.split_cell import (split_cell_entropy, split_cell_parent_geometry)
from ebbf_analysis.analyses.split_neighborhood import (split_neighborhood_pairs, split_neighborhood_enrichment)
from ebbf_analysis.analyses.split_embedding import (SplitEmbeddingContext, render_separate_umaps, compute_neighbor_label_consistency, render_neighbor_consistency)
from ebbf_analysis.figures.qualitative_split import (SplitContext, SinglePanelExample, render_single_example, render_single_examples, _STAIN_COLOR, _STAIN_GAMMA, stain_color, stain_gamma)

# Font fallback chain — consistent across all figure sections.
_available = {f.name for f in fm.fontManager.ttflist}
for candidate in ('Arial', 'Liberation Sans', 'DejaVu Sans'):
    if candidate in _available:
        _FONT = candidate
        break
else:
    _FONT = mpl.rcParams['font.family'][0]
print(f"Using font: {_FONT}")
warnings.filterwarnings('ignore')


def stats_spearman(x, y):
    """Spearman rho, p as plain floats."""
    r = _spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)

# %% [markdown]
# ## Shared config

# %%
# =============================================================================
# Shared config
# =============================================================================

CANCER           = 'cervical_atera'
from ebbf_analysis.registry import RELEASE
HEADLINE_VERSION = RELEASE
METHOD           = 'EBB&Flow'

# Split-family definition thresholds (match module defaults).
MIN_SPLIT_FRACTION       = 0.30
MIN_DAUGHTER_N_TX        = 50
MIN_PARENT_N_TX          = 50
MIN_DAUGHTERS_PER_PARENT = 2

# Variant order and palette (split-cell metrics sections).
VARIANTS = ['mm_parent', 'sum_of_daughters', 'daughter_perm_mean', 'daughter']
REFERENCE_VARIANT = 'daughter'

VARIANT_COLORS = {
    'daughter':           '#9467bd',
    'daughter_perm_mean': '#7f7f7f',
    'sum_of_daughters':   '#ff7f0e',
    'mm_parent':          '#d62728',
}
VARIANT_LABELS = {
    'daughter':           'EBB&Flow split',
    'daughter_perm_mean': 'EBB&Flow split + permutation',
    'sum_of_daughters':   'EBB&Flow split + re-merged',
    'mm_parent':          'Platform segmentation original',
}

# n_tx bin edges.
N_TX_BIN_EDGES = [0, 250, 500, 1000, 1500, np.inf]
N_TX_BIN_LABELS = [
    '<250', '250\u2013499', '500\u2013999', '1000\u20131499', '\u22651500',
]

MIN_CELLS_PER_BOX = 30
MIN_CELLS_PER_CELLTYPE = 50

SPLIT_METRICS = {
    'entropy':    {'value_col': 'entropy',    'higher_is_better': False,
                    'title': 'cell type uncertainty'},
    'enrichment': {'value_col': 'enrichment', 'higher_is_better': False,
                    'title': 'contamination enrichment'},
    'ratio':      {'value_col': 'ratio',      'higher_is_better': False,
                    'title': 'contamination-to-marker ratio'},
}

# Neighborhood-specific config.
TYPING_SOURCE          = 'ebbflow_anchored'
TOUCH_SLACK            = 1.0
CENTROID_PRUNE_RADIUS  = 60.0
MIN_PAIR_COUNT         = 10

COARSE_MAP = {
    'Tumor': 'Epithelial', 'Epithelial': 'Epithelial',
    'Fibroblast': 'Fibroblast', 'SMC': 'SMC', 'Endothelial': 'Endothelial',
    'Macrophage': 'Myeloid', 'Monocyte': 'Myeloid', 'DC': 'Myeloid', 'Mast': 'Myeloid',
    'CD4T': 'Lymphoid', 'CD8T': 'Lymphoid', 'B': 'Lymphoid',
    'Plasma': 'Lymphoid', 'NK': 'Lymphoid',
}
COARSE_ORDER = ['Epithelial', 'Fibroblast', 'SMC', 'Endothelial', 'Myeloid', 'Lymphoid']
_TOL_MUTED = ['#332288', '#117733', '#88CCEE', '#DDCC77', '#CC6677', '#AA4499']
COARSE_COLOR = dict(zip(COARSE_ORDER, _TOL_MUTED))

def _coarse(fine_type):
    return COARSE_MAP.get(fine_type, 'Other')

# Embedding config.
ANNOTATION_COL  = 'harmonized_annotation'
SCRNA_REFERENCE = None

# Single-example config.
MORPHOLOGY_DIR = _io.morphology_focus_dir('cervical_atera')
PIXEL_SIZE_UM = 0.2125

# %% [markdown]
# ## Output directories and save helper

# %%
# =============================================================================
# Output directories: figures/main/ and figures/supplemental/
# =============================================================================

MAIN_DIR = Path(tables_dir("figure_2"))
SUPP_DIR = Path(tables_dir("figure_2"))
MAIN_DIR.mkdir(parents=True, exist_ok=True)
SUPP_DIR.mkdir(parents=True, exist_ok=True)

# Figures routed to figures/main/; everything else goes to figures/supplemental/.
MAIN_FIGURES = {
    'fig_bars_enrichment_by_n_tx_cervical_atera',
    'fig_bars_entropy_by_n_tx_cervical_atera',
    'fig_bars_marker_frac_per_celltype_cervical_atera',
    'fig_bars_ratio_by_n_tx_cervical_atera',
    'fig_geometry_by_celltype_ratio_cervical_atera',
    'fig_sankey_reassignment_raw_count_weighted_cervical_atera',
    'fig_sankey_reassignment_raw_offdiag_count_weighted_cervical_atera',
    'fig3_observed_vs_expected_cervical_atera',
    'split_example_j',
    'split_example_l',
    'split_example_m',
    'split_example_n',
    'split_example_r',
    'split_example_t',
    'split_neighbor_consistency_cervical_atera_umap_fine',
    'split_separate_umaps_cervical_atera_fine',
}


# Panels saved at an exact size: (w, h) in pt as placed in figure_2.ai, and the
# scale of the native canvas each is drawn on (about the scale it was placed at
# before, so line widths and markers print as they did). Build a panel inside
# panel_type(name) with figsize=panel_figsize(name): its tick labels, axis labels,
# titles and legends then print at TYPE_PT (ebbf_analysis.figures.output), and
# `_save` writes the w x h page.
PANEL_BOXES = {
    'fig_bars_entropy_by_n_tx_cervical_atera':                   (196, 100, 2.85),
    'fig_bars_enrichment_by_n_tx_cervical_atera':                (196, 100, 2.85),
    'fig_bars_ratio_by_n_tx_cervical_atera':                     (196, 100, 2.85),
    'fig_bars_marker_frac_per_celltype_cervical_atera':          (410, 100, 2.85),
    'fig_sankey_reassignment_raw_count_weighted_cervical_atera': (176, 159, 2.92),
    'fig_geometry_by_celltype_ratio_cervical_atera':             (259, 120, 2.0),
    # i: wider than before to hold the class legend on the right; its figure
    # background is transparent, so the empty top-right corner can sit under
    # panel g's x-label in the layout.
    'fig3_observed_vs_expected_cervical_atera':                  (190, 128, 3.1),
    'split_separate_umaps_cervical_atera_fine':                  (245, 120, 2.15),
    'split_neighbor_consistency_cervical_atera_umap_fine':       (223, 100, 2.25),
}


def panel_figsize(name, default=None):
    """Native canvas (inches) of an exact-size panel; `default` for the others."""
    if name not in PANEL_BOXES:
        return default
    w, h, k = PANEL_BOXES[name]
    return (w * k / 72, h * k / 72)


def panel_type(name):
    """rc context sizing the text of panel `name` (no change if not exact-size)."""
    return page_type(PANEL_BOXES[name][2]) if name in PANEL_BOXES else nullcontext()


def _axis_label(text):
    """Axis label broken into short lines, to fit the 100 pt tall panels a-d."""
    return textwrap.fill(text, width=16)


def _bracket_ymax(tops, ax_h_pt, *, step_pt, h_pt, pad_pt, text_pt):
    """Smallest y_max (axis from 0) at which every stack of significance brackets
    fits. `tops` holds (highest CI, number of stacked brackets) per group. The
    bracket offsets are in points, so the data range a stack takes grows with
    y_max: a stack of k above m needs m + frac * y_max <= y_max, with frac its
    height as a fraction of the axes height."""
    need = 0.0
    for m, k in tops:
        frac = (k * step_pt + h_pt + pad_pt + text_pt) / ax_h_pt
        need = max(need, m / max(1.0 - frac, 0.05))
    return need * 1.02


def _stack_tops(stats_dict, variants):
    """(highest CI, number of brackets) per group of a {(group, variant): stats} dict."""
    groups = {g for g, _v in stats_dict}
    return [(max(st['ci_hi'] for (g, _v), st in stats_dict.items() if g == grp),
             sum((grp, v) in stats_dict for v in variants if v != REFERENCE_VARIANT))
            for grp in groups if (grp, REFERENCE_VARIANT) in stats_dict]


def _save(fig, name, dpi=300):
    """Write panel `name` into its paper figure folder(s), at its exact size if
    it has one."""
    if name in PANEL_BOXES:
        save(fig, name, size_pt=PANEL_BOXES[name][:2], dpi=dpi)
    else:
        save(fig, name, dpi=dpi)

# %% [markdown]
# ## Matplotlib rcParams

# %%
# =============================================================================
# Matplotlib rcParams — shared across all sections
# =============================================================================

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

# %% [markdown]
# ---
# # Part 1 — Split-cell metrics figures

# %% [markdown]
# ## Load
#
# Single-dataset metrics frame from the same cache as `split_cell_multidataset_figures.py`.

# %%
# =============================================================================
# (1) Load metrics + geometry for cervical_atera
# =============================================================================
#
# The thresholds passed here must match the values the metrics cache was built
# with, otherwise split_cell_entropy / split_cell_parent_geometry will trigger
# a recompute. They default to the module defaults and are passed explicitly so
# the script documents them.

print(f"Loading split-cell metrics for {CANCER} ({HEADLINE_VERSION})...")
metrics_df = split_cell_entropy(
    cancer=CANCER, version=HEADLINE_VERSION,
    min_split_fraction=MIN_SPLIT_FRACTION,
    min_daughter_n_tx=MIN_DAUGHTER_N_TX,
    min_parent_n_tx=MIN_PARENT_N_TX,
    min_daughters=MIN_DAUGHTERS_PER_PARENT,
    recompute=False,
)
print(f"  metrics: {len(metrics_df):,} rows")
print(f"  variants present: {sorted(metrics_df['variant'].unique().tolist())}")

# Family / daughter counts from the daughter variant.
_dau = metrics_df[metrics_df['variant'] == 'daughter']
print(f"  split families: {_dau['parent_cell_id'].nunique():,}")
print(f"  total daughters: {len(_dau):,}")
# If the metrics parquet carries the per-daughter split annotations (newer
# module versions), summarize them here as a sanity check.
if 'is_anchored' in _dau.columns:
    print(f"    anchored daughters:   {int(_dau['is_anchored'].sum()):,}")
    print(f"    non-anchored daughters: {int((~_dau['is_anchored']).sum()):,}")
if 'has_anchored_sibling' in _dau.columns:
    fam_with_anchor = (_dau.drop_duplicates('parent_cell_id')
                            ['has_anchored_sibling'].sum())
    print(f"    families with anchored sibling: {int(fam_with_anchor):,}")

print(f"\nLoading parent geometry for {CANCER}...")
geometry_df = split_cell_parent_geometry(
    cancer=CANCER, version=HEADLINE_VERSION,
    min_split_fraction=MIN_SPLIT_FRACTION,
    min_daughter_n_tx=MIN_DAUGHTER_N_TX,
    min_parent_n_tx=MIN_PARENT_N_TX,
    min_daughters=MIN_DAUGHTERS_PER_PARENT,
    recompute=False,
)
print(f"  geometry: {len(geometry_df):,} rows, is_split={geometry_df['is_split'].mean():.3f}")
if 'has_anchored_sibling' in geometry_df.columns:
    n_split = int(geometry_df['is_split'].sum())
    n_anchor_split = int((geometry_df['is_split']
                           & (geometry_df['has_anchored_sibling'] == True)).sum())
    print(f"    of {n_split:,} split parents, {n_anchor_split:,} have an anchored sibling")

# %% [markdown]
# ## n_tx bin assignment + diagnostic histogram
#
# Same bin edges as `split_cell_multidataset_figures.py`; this histogram confirms whether they cover the Atera n_tx distribution sensibly.

# %%
# =============================================================================
# (2) Binning + diagnostic
# =============================================================================

def assign_n_tx_bin(s, edges=N_TX_BIN_EDGES, labels=N_TX_BIN_LABELS):
    return pd.cut(s, bins=edges, labels=labels, right=False,
                   include_lowest=True, ordered=True)


metrics_df['n_tx_bin'] = assign_n_tx_bin(metrics_df['n_tx'])

counts_table = (metrics_df[metrics_df['variant'].isin(VARIANTS)]
                 .groupby(['n_tx_bin', 'variant'], observed=True)
                 .size().unstack(fill_value=0).reindex(columns=VARIANTS))
print("Counts per (n_tx_bin, variant):")
print(counts_table)

fig, ax = plt.subplots(figsize=(6.0, 2.8))
max_n_tx = max(int(metrics_df['n_tx'].max()), 5000)
log_edges = np.logspace(np.log10(1), np.log10(max_n_tx), num=60)
for variant in VARIANTS:
    vals = metrics_df.loc[metrics_df['variant'] == variant, 'n_tx'].values
    if len(vals) == 0:
        continue
    ax.hist(vals, bins=log_edges, histtype='step', linewidth=1.2,
             color=VARIANT_COLORS[variant],
             label=f"{VARIANT_LABELS[variant]} (n={len(vals):,})")
for e in N_TX_BIN_EDGES[1:-1]:
    ax.axvline(e, color='black', lw=0.5, ls='--', alpha=0.4, zorder=0)
ax.set_xscale('log')
ax.set_xlabel('n_tx (log)')
ax.set_ylabel('cell count')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='best', frameon=True, framealpha=0.9, edgecolor='0.7', fontsize=7)
fig.tight_layout()
_save(fig, f"diag_n_tx_distribution_{CANCER}")
show_figures()

# %% [markdown]
# ## Split-family thresholds are upstream
#
# The split-family definition (per-daughter `n_tx_edge / n_tx_parent` floor, per-daughter `n_tx` floor, per-parent `n_tx` floor, minimum daughters per family) is enforced inside `analyses.split_cell._split_families` and baked into the metrics-parquet cache key. The `metrics_df` we just loaded already reflects those thresholds: every daughter has `n_tx ≥ MIN_DAUGHTER_N_TX`, every family has ≥ `MIN_DAUGHTERS_PER_PARENT` daughters, etc. No filter is re-applied here, so there is exactly one place where the family definition is encoded.
#
# If you want to evaluate a tighter / looser definition, change the `MIN_*` parameters in the config cell and re-run the loader — a different parquet will be produced (and cached separately).

# %%
# =============================================================================
# (1.5) Sanity-check the loaded split set against the configured thresholds
# =============================================================================
#
# These are assertions that the parquet matches the parameters we asked for.
# If they trip, the cached parquet was built with different thresholds and
# needs `recompute=True` in the loader above.

_dau = metrics_df[metrics_df['variant'] == 'daughter']
_min_n_tx_observed = float(_dau['n_tx'].min())
_min_daughters_observed = int(_dau.groupby('parent_cell_id').size().min())

assert _min_n_tx_observed >= MIN_DAUGHTER_N_TX, (
    f"Loaded parquet has a daughter with n_tx={_min_n_tx_observed:.0f} "
    f"< MIN_DAUGHTER_N_TX={MIN_DAUGHTER_N_TX}. Cache stale; re-run with recompute=True.")
assert _min_daughters_observed >= MIN_DAUGHTERS_PER_PARENT, (
    f"Loaded parquet has a family with {_min_daughters_observed} daughters "
    f"< MIN_DAUGHTERS_PER_PARENT={MIN_DAUGHTERS_PER_PARENT}. Cache stale; "
    f"re-run with recompute=True.")
if 'split_fraction' in _dau.columns:
    _min_sf_observed = float(_dau['split_fraction'].min())
    assert _min_sf_observed >= MIN_SPLIT_FRACTION - 1e-9, (
        f"Loaded parquet has split_fraction={_min_sf_observed:.4f} "
        f"< MIN_SPLIT_FRACTION={MIN_SPLIT_FRACTION}. Cache stale.")
    print(f"min observed split_fraction: {_min_sf_observed:.3f} (threshold {MIN_SPLIT_FRACTION})")
print(f"min observed daughter n_tx:    {_min_n_tx_observed:.0f} (threshold {MIN_DAUGHTER_N_TX})")
print(f"min observed daughters/family: {_min_daughters_observed}  (threshold {MIN_DAUGHTERS_PER_PARENT})")

print("\nCounts per (n_tx_bin, variant):")
print(metrics_df.groupby(['n_tx_bin', 'variant'], observed=True)
      .size().unstack(fill_value=0).reindex(columns=VARIANTS))

# %% [markdown]
# ## Shared helpers
#
# Same as `ebbf_analysis.figures.split_multidataset` (Mann-Whitney, p-to-stars, per-bin stats).

# %%
# =============================================================================
# (3) Shared statistical helpers
# =============================================================================

def _mannwhitney(values_a, values_b, alternative='less'):
    a = np.asarray(values_a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(values_b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return len(a), len(b), np.nan
    try:
        res = stats.mannwhitneyu(a, b, alternative=alternative)
        return len(a), len(b), float(res.pvalue)
    except ValueError:
        return len(a), len(b), np.nan


def _p_to_stars(p):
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


def _per_bin_variant_stats(df, value_col, bins=N_TX_BIN_LABELS,
                            variants=VARIANTS, min_cells=MIN_CELLS_PER_BOX,
                            box_range=(25, 75), whisker_range=(5, 95)):
    stats_dict, raw_values = {}, {}
    for bin_lbl in bins:
        for variant in variants:
            vals = df[(df['n_tx_bin'] == bin_lbl)
                      & (df['variant'] == variant)][value_col].dropna().values
            if len(vals) < min_cells:
                continue
            stats_dict[bin_lbl, variant] = {
                'center': float(np.median(vals)),
                'q_lo':   float(np.percentile(vals, box_range[0])),
                'q_hi':   float(np.percentile(vals, box_range[1])),
                'wlo':    float(np.percentile(vals, whisker_range[0])),
                'whi':    float(np.percentile(vals, whisker_range[1])),
                'n':      int(len(vals)),
            }
            raw_values[bin_lbl, variant] = vals
    return stats_dict, raw_values

# %% [markdown]
# ## n_tx-stratified box plots (within-cohort, parent-normalized; not in the paper)
#
# Two things define this layout:
#
# 1. **Single cohort.** Every box in every bin is drawn from the same dataset, so the within-bin Mann-Whitney brackets compare like with like.
# 2. **Per-bin platform-segmentation parent normalization.** Within each n_tx bin, every value (across all four variants) is divided by the bin's platform-segmentation parent median. By construction, the platform-segmentation parent box centers on **1.0**; daughter values below 1.0 mean *daughter beats platform segmentation* on the metric (lower is better for entropy, enrichment, and ratio). The unnormalized plots are dominated by the absolute scale of the leftmost bin, where small cells naturally have high entropy/enrichment/ratio — that absolute-scale variation is a nuisance dimension that hides the daughter-vs-null gaps in the larger bins. Normalizing within each bin removes the nuisance and makes the gap-of-interest visible at every cell size.
#
# The Mann-Whitney p-values are rank-based and scale-invariant within a bin, so the bracket significance levels are identical to the unnormalized version — only the visual encoding changes, not the inference.
#
# If the platform-segmentation parent group is too sparse in a bin to define a stable median (< `MIN_CELLS_PER_BOX` observations), that bin is skipped with a warning instead of producing a noisy denominator.

# %%
# =============================================================================
# (4) n_tx-stratified box plots — per-bin parent-normalized
# =============================================================================
#
# Each value is divided by the per-bin median of `normalizer_variant`
# (default 'mm_parent') BEFORE the box stats and Mann-Whitney brackets are
# computed. Result: platform-segmentation parent box centers at 1.0 in every bin, and daughter
# values < 1 mean daughter beats platform segmentation. A horizontal reference line at 1.0
# marks the platform-segmentation parent baseline.
#
# A bin is silently skipped if the platform-segmentation parent group has fewer than MIN_CELLS_PER_BOX
# observations in that bin (so the denominator would be unstable).
#
# The y-axis is clipped to (0, Y_MAX_NORMALIZED) by default so the visible
# range focuses on the IQRs / medians rather than the long upper whiskers,
# which can be huge for metrics whose platform-segmentation parent median approaches zero in
# the right-tail bins (entropy in the >=1500 bin). Whiskers above the clip
# extend off the visible axis; box-plot semantics are preserved (the box
# itself is always the IQR; the median line is always the median).
#
# Brackets are anchored to the visible whisker height (clipped at Y_MAX_NORMALIZED
# minus a small margin) so the significance stars never float off the top.


def _per_bin_variant_stats_normalized(
        df, value_col, bins=N_TX_BIN_LABELS, variants=VARIANTS,
        normalizer_variant='mm_parent',
        min_cells=MIN_CELLS_PER_BOX,
        box_range=(25, 75), whisker_range=(5, 95),
        eps=1e-12):
    """
    Returns (stats_dict, raw_values, bin_denominators) on values divided by
    the per-bin median of `normalizer_variant`. Bins where the normalizer
    variant is too sparse get a NaN denominator and are skipped entirely.
    """
    # 1) per-bin denominator
    bin_denominators = {}
    for bin_lbl in bins:
        norm_vals = df[(df['n_tx_bin'] == bin_lbl)
                       & (df['variant'] == normalizer_variant)][value_col]\
                       .dropna().values
        if len(norm_vals) < min_cells:
            bin_denominators[bin_lbl] = np.nan
            continue
        med = float(np.median(norm_vals))
        bin_denominators[bin_lbl] = med if med > eps else np.nan

    # 2) per (bin, variant) stats on normalized values
    stats_dict, raw_values = {}, {}
    for bin_lbl in bins:
        denom = bin_denominators[bin_lbl]
        if not np.isfinite(denom):
            continue
        for variant in variants:
            vals = df[(df['n_tx_bin'] == bin_lbl)
                      & (df['variant'] == variant)][value_col].dropna().values
            if len(vals) < min_cells:
                continue
            n_arr = vals / denom
            stats_dict[bin_lbl, variant] = {
                'center': float(np.median(n_arr)),
                'q_lo':   float(np.percentile(n_arr, box_range[0])),
                'q_hi':   float(np.percentile(n_arr, box_range[1])),
                'wlo':    float(np.percentile(n_arr, whisker_range[0])),
                'whi':    float(np.percentile(n_arr, whisker_range[1])),
                'n':      int(len(n_arr)),
            }
            raw_values[bin_lbl, variant] = n_arr
    return stats_dict, raw_values, bin_denominators


# Y-axis clip for the normalized plots. 3.0 captures the great majority of
# IQRs (platform-segmentation parent IQR maxes out around 2.5x its own median in the noisiest
# Atera bin) while leaving plenty of headroom for brackets. If you find an
# IQR pokes above the clip on real data, bump this up.
Y_MAX_NORMALIZED = 3.0


def n_tx_stratified_box_plot_normalized(
        df, metric_key,
        bins=N_TX_BIN_LABELS, variants=VARIANTS,
        figsize=None,
        normalizer_variant='mm_parent',
        y_max=Y_MAX_NORMALIZED,
        box_width=0.16, box_pad=0.03, group_gap=0.40,
        bracket_height_pt=5, step_pt=14, text_pad_pt=3.5,
        asterisk_drop_pt=2.5, bracket_fontsize=8,
        bracket_color='k', bracket_linewidth=0.9):
    meta = SPLIT_METRICS[metric_key]
    value_col = meta['value_col']
    alternative = 'less' if not meta['higher_is_better'] else 'greater'

    stats_dict, raw_values, denoms = _per_bin_variant_stats_normalized(
        df, value_col, bins=bins, variants=variants,
        normalizer_variant=normalizer_variant)

    skipped = [b for b in bins if not np.isfinite(denoms[b])]
    if skipped:
        print(f"  [{metric_key}] skipped bins (MM-parent too sparse): {skipped}")
    if not stats_dict:
        print(f"  !! [{metric_key}] no bins survived normalization")
        return None

    n_bins = len(bins); n_var = len(variants)
    if figsize is None:
        width = max(6.0, 1.2 * n_bins + 1.8)
        figsize = (width, 4.0)
    fig, ax = plt.subplots(figsize=figsize)

    offset = 0.0
    x_ticks = []
    pos_lookup = {}
    for bin_lbl in bins:
        pos_group = []
        for variant in variants:
            x_pos = offset + box_width
            pos_group.append(x_pos)
            pos_lookup[bin_lbl, variant] = x_pos
            offset += box_width + box_pad
            if (bin_lbl, variant) not in stats_dict:
                continue
            s = stats_dict[bin_lbl, variant]
            color = VARIANT_COLORS[variant]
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
            ax.plot([x_pos - cap_half, x_pos + cap_half],
                    [s['wlo'], s['wlo']], color='black', lw=0.7, zorder=1)
            ax.plot([x_pos - cap_half, x_pos + cap_half],
                    [s['whi'], s['whi']], color='black', lw=0.7, zorder=1)
            ax.plot([x_pos - box_width / 2, x_pos + box_width / 2],
                    [s['center'], s['center']],
                    color='black', lw=1.2, zorder=3)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap

    ax.set_xticks(x_ticks); ax.set_xticklabels(bins, rotation=0, ha='center')
    ax.tick_params(axis='x', pad=8)
    ax.set_xlabel('n_tx bin')
    ax.set_ylabel(f"Normalized {meta['title']}")
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Platform-segmentation parent reference line at 1.0
    ax.axhline(1.0, color=VARIANT_COLORS[normalizer_variant],
               lw=0.7, ls='--', alpha=0.7, zorder=1.5)

    # Fix y-axis to a clipped range; brackets get anchored to a capped whisker.
    ax.set_ylim(0.0, y_max)
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height
    ymin_f, ymax_f = ax.get_ylim()
    data_range = ymax_f - ymin_f
    h = (bracket_height_pt / ax_height_pt) * data_range
    step = (step_pt / ax_height_pt) * data_range
    text_pad = (text_pad_pt / ax_height_pt) * data_range
    asterisk_drop = (asterisk_drop_pt / ax_height_pt) * data_range

    # Anchor brackets at min(whisker, 0.85 * y_max) so they sit inside the axis.
    bracket_anchor_cap = ymin_f + 0.70 * data_range

    ref_variant = REFERENCE_VARIANT
    null_variants = [v for v in variants if v != ref_variant]
    for bin_lbl in bins:
        if (bin_lbl, ref_variant) not in stats_dict:
            continue
        x1 = pos_lookup[bin_lbl, ref_variant]
        y = min(stats_dict[bin_lbl, ref_variant]['whi'], bracket_anchor_cap)
        for variant in reversed(null_variants):
            if (bin_lbl, variant) not in stats_dict:
                continue
            x2 = pos_lookup[bin_lbl, variant]
            y = max(y, min(stats_dict[bin_lbl, variant]['whi'],
                            bracket_anchor_cap)) + step
            _, _, p = _mannwhitney(raw_values[bin_lbl, ref_variant],
                                    raw_values[bin_lbl, variant],
                                    alternative=alternative)
            txt, color = _p_to_stars(p)
            cur_pad = text_pad - (asterisk_drop if '*' in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                    lw=bracket_linewidth, color=bracket_color)
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt, ha='center',
                    va='bottom', color=color, fontsize=bracket_fontsize)

    handles = [mpatches.Patch(facecolor=VARIANT_COLORS[v], edgecolor='black',
                                label=VARIANT_LABELS[v])
                for v in variants]
    ax.legend(handles=handles, loc='upper right', frameon=True, framealpha=0.9,
               fontsize=7, edgecolor='0.7', borderpad=0.4, handlelength=1.5)

    fig.tight_layout()
    return fig


for metric_key in SPLIT_METRICS:
    fig = n_tx_stratified_box_plot_normalized(metrics_df, metric_key)
    if fig is not None:
        _save(fig, f"fig_box_{metric_key}_by_n_tx_{CANCER}_normalized")
        show_figures()

# %% [markdown]
# ## n_tx-stratified bar plot variant (within-cohort, parent-normalized; Fig. 3a-c)
#
# Same data as the box plots above (per-bin parent-normalized entropy / enrichment / ratio), rendered as bars + bootstrap CIs instead of boxes. The box plot variant shows IQRs but their density and overlap obscured the daughter-vs-null gap; this variant collapses each (bin, variant) to a single point estimate so the gap is the dominant visual feature.
#
# - **Bar height** = median of normalized values for that (bin, variant). Platform-segmentation parent bars sit at 1.0 by construction.
# - **Error bar** = 95% bootstrap percentile CI on the median (`N_BOOT_NTX` resamples).
# - **Bracket stars** = Mann-Whitney U on the normalized values, alternative `'less'`. Identical to the box plot variant — Mann-Whitney is rank-based and scale-invariant within a group.
#
# A note for readers: the `1000–1499` and `≥1500` entropy bins have very small platform-segmentation parent medians (typical absolute entropy ~ 10⁻²–10⁻³), so the relative-scale numerators for the non-daughter variants can climb well above 1 even when the absolute differences are tiny. The bar heights for those bins are real signal (the null methods are genuinely worse than platform segmentation on average), but the *magnitude* of the ratio is amplified by the small denominator. Interpret those bins as direction, not as effect size.

# %%
# =============================================================================
# (4b) n_tx-stratified bar plot — per-bin parent-normalized, bootstrap CI
# =============================================================================
#
# Companion to (4). Same normalization, same Mann-Whitney brackets, but each
# (bin, variant) cell collapses to one point estimate + CI rather than a box.

N_BOOT_NTX = 1000


# If (6b) already ran in this session, _bootstrap_median_ci is already in
# scope; redefine here so cell ordering doesn't matter.
def _bootstrap_median_ci(values, n_boot=1000, ci=0.95, rng=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    n = len(v)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = np.median(v[idx])
    lo = float(np.percentile(boots, 100 * (1 - ci) / 2))
    hi = float(np.percentile(boots, 100 * (1 + ci) / 2))
    return float(np.median(v)), lo, hi


def _per_bin_variant_stats_normalized_bar(
        df, value_col, bins=N_TX_BIN_LABELS, variants=VARIANTS,
        normalizer_variant='mm_parent',
        min_cells=MIN_CELLS_PER_BOX,
        n_boot=N_BOOT_NTX, eps=1e-12, rng=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    # 1) per-bin denominator
    bin_denominators = {}
    for bin_lbl in bins:
        v = df[(df['n_tx_bin'] == bin_lbl)
               & (df['variant'] == normalizer_variant)][value_col]\
               .dropna().values
        if len(v) < min_cells:
            bin_denominators[bin_lbl] = np.nan
            continue
        med = float(np.median(v))
        bin_denominators[bin_lbl] = med if med > eps else np.nan

    # 2) bootstrap stats on normalized values
    stats_dict, raw_values = {}, {}
    for bin_lbl in bins:
        d = bin_denominators[bin_lbl]
        if not np.isfinite(d): continue
        for variant in variants:
            vals = df[(df['n_tx_bin'] == bin_lbl)
                      & (df['variant'] == variant)][value_col].dropna().values
            if len(vals) < min_cells: continue
            normed = vals / d
            center, lo, hi = _bootstrap_median_ci(normed, n_boot=n_boot, rng=rng)
            stats_dict[bin_lbl, variant] = {
                'center': center, 'ci_lo': lo, 'ci_hi': hi,
                'n': int(len(normed)),
            }
            raw_values[bin_lbl, variant] = normed
    return stats_dict, raw_values, bin_denominators


def n_tx_stratified_bar_plot_normalized(
        df, metric_key,
        bins=N_TX_BIN_LABELS, variants=VARIANTS,
        figsize=None,
        normalizer_variant='mm_parent',
        y_max=None,
        bar_width=0.16, bar_pad=0.03, group_gap=0.40,
        bracket_height_pt=5, step_pt=14, text_pad_pt=3.5,
        asterisk_drop_pt=2.5, bracket_fontsize=8,
        bracket_color='k', bracket_linewidth=0.9,
        legend=True, n_boot=N_BOOT_NTX, rng=None):
    meta = SPLIT_METRICS[metric_key]
    value_col = meta['value_col']
    alternative = 'less' if not meta['higher_is_better'] else 'greater'

    stats_dict, raw_values, denoms = _per_bin_variant_stats_normalized_bar(
        df, value_col, bins=bins, variants=variants,
        normalizer_variant=normalizer_variant,
        n_boot=n_boot, rng=rng)
    skipped = [b for b in bins if not np.isfinite(denoms[b])]
    if skipped:
        print(f"  [{metric_key}] skipped bins: {skipped}")
    if not stats_dict:
        print(f"  !! [{metric_key}] no bins survived normalization")
        return None

    n_bins = len(bins); n_var = len(variants)
    if figsize is None:
        width = max(6.0, 1.2 * n_bins + 1.8)
        figsize = (width, 4.0)
    fig, ax = plt.subplots(figsize=figsize)

    offset = 0.0
    x_ticks = []
    pos_lookup = {}
    for bin_lbl in bins:
        pos_group = []
        for variant in variants:
            x_pos = offset + bar_width
            pos_group.append(x_pos)
            pos_lookup[bin_lbl, variant] = x_pos
            offset += bar_width + bar_pad
            if (bin_lbl, variant) not in stats_dict: continue
            s = stats_dict[bin_lbl, variant]
            color = VARIANT_COLORS[variant]
            ax.bar(x_pos, s['center'], width=bar_width,
                   facecolor=color, edgecolor='black', linewidth=0.6, zorder=2)
            ax.errorbar(x_pos, s['center'],
                        yerr=[[s['center'] - s['ci_lo']],
                              [s['ci_hi'] - s['center']]],
                        fmt='none', ecolor='black', elinewidth=0.8,
                        capsize=2.0, capthick=0.8, zorder=3)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(bins, rotation=35, ha='center', rotation_mode='default')
    ax.tick_params(axis='x', pad=8)
    ax.set_xlabel('Assigned transcript count')
    ax.set_ylabel(_axis_label(f"Normalized {meta['title']}"))
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.axhline(1.0, color=VARIANT_COLORS[normalizer_variant],
               lw=0.7, ls='--', alpha=0.7, zorder=1.5)

    # y-axis upper: enough headroom for n_var - 1 = 3 brackets above the
    # tallest CI cap.
    if y_max is None:
        top = max(s['ci_hi'] for s in stats_dict.values())
        y_max = top * 1.55
    ax.set_ylim(0.0, y_max)

    # Final layout before the bracket geometry, which is computed in points.
    top_frac = 0.0
    if legend:
        top_frac = _top_legend(fig, [mpatches.Patch(facecolor=VARIANT_COLORS[v], edgecolor='black',
                                                    label=VARIANT_LABELS[v]) for v in variants])
    fig.tight_layout(rect=(0, 0, 1, 1 - top_frac))
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height
    # The brackets are sized in points, so on a short axes a fixed headroom
    # factor can leave the top of a tall stack outside the axes: raise y_max
    # until every stack fits.
    y_max = max(y_max, _bracket_ymax(_stack_tops(stats_dict, variants), ax_height_pt,
                                     step_pt=step_pt, h_pt=bracket_height_pt,
                                     pad_pt=text_pad_pt, text_pt=bracket_fontsize))
    ax.set_ylim(0.0, y_max)
    data_range = y_max
    h = (bracket_height_pt / ax_height_pt) * data_range
    step = (step_pt / ax_height_pt) * data_range
    text_pad = (text_pad_pt / ax_height_pt) * data_range
    asterisk_drop = (asterisk_drop_pt / ax_height_pt) * data_range

    ref_variant = REFERENCE_VARIANT
    null_variants = [v for v in variants if v != ref_variant]
    tests = []
    for bin_lbl in bins:
        if (bin_lbl, ref_variant) not in stats_dict: continue
        x1 = pos_lookup[bin_lbl, ref_variant]
        y = stats_dict[bin_lbl, ref_variant]['ci_hi']
        for variant in reversed(null_variants):
            if (bin_lbl, variant) not in stats_dict: continue
            x2 = pos_lookup[bin_lbl, variant]
            y = max(y, stats_dict[bin_lbl, variant]['ci_hi']) + step
            _, _, p = _mannwhitney(raw_values[bin_lbl, ref_variant],
                                    raw_values[bin_lbl, variant],
                                    alternative=alternative)
            txt, color = _p_to_stars(p)
            tests.append({'n_tx_bin': bin_lbl, 'variant': ref_variant, 'vs': variant,
                          'test': f'one-sided Mann-Whitney U ({alternative})',
                          'p': p, 'label': txt, 'label_color': color})
            cur_pad = text_pad - (asterisk_drop if '*' in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                    lw=bracket_linewidth, color=bracket_color)
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt, ha='center',
                    va='bottom', color=color, fontsize=bracket_fontsize)


    attach_data(fig, pd.DataFrame(
        [{'n_tx_bin': b, 'variant': v, value_col + '_normalized': x}
         for (b, v), vals in raw_values.items() for x in vals]), 'per_cell')
    attach_data(fig, pd.DataFrame(
        [{'n_tx_bin': b, 'variant': v, 'normalizer': denoms[b], **st}
         for (b, v), st in stats_dict.items()]), 'bars')
    attach_data(fig, pd.DataFrame(tests), 'tests')
    return fig


for metric_key in SPLIT_METRICS:
    name = f"fig_bars_{metric_key}_by_n_tx_{CANCER}"
    with panel_type(name):
        # The variant legend is drawn once, in panel d (same four variants).
        fig = n_tx_stratified_bar_plot_normalized(metrics_df, metric_key,
                                                    figsize=panel_figsize(name),
                                                    legend=name not in PANEL_BOXES,
                                                    rng=np.random.default_rng(42))
        if fig is not None:
            _save(fig, name)
    show_figures()

# %% [markdown]
# ## Per-cell-type effect-size bars (not in the paper)
#
# Per cell type, the n_tx-weighted-across-bins median(daughter) − median(null). Negative bars = daughter wins.
#
# **Why this aggregation.** Cell types differ in their typical n_tx distribution (tumor cells are large, immune cells small), so a flat per-cell-type mean of the metric would carry an n_tx confound. The bin-weighted aggregation controls for this in the same way the per-dataset robustness figure did across datasets. Each bin contributes its own median difference, weighted by the minimum count of (daughter, null) cells in that (cell_type, bin) cell.
#
# Cell types are ordered by descending daughter count — types where EBB&Flow does the most splitting appear on the left. Cell types with fewer than `MIN_CELLS_PER_CELLTYPE` daughter cells are dropped.

# %%
# =============================================================================
# (5) Per-cell-type effect-size bars
# =============================================================================
#
# Cell types are read from the `predicted_annotation` column. For a given
# (cell_type, null_variant) effect, we aggregate over n_tx_bins:
#
#   effect = sum_bin [median(daughter | bin) - median(null | bin)] * w_bin
#                          / sum_bin w_bin
#   w_bin  = min(n_daughter, n_null) within the (cell_type, bin) cell.
#
# A (cell_type, bin) cell is dropped if either side has fewer than
# MIN_CELLS_PER_BOX cells. Cell types with fewer than MIN_CELLS_PER_CELLTYPE
# total daughter cells are dropped entirely.
#
# Important subtlety for per-cell-type aggregation:
#   The cell_type label is read from each row's `predicted_annotation` field.
#   For a given parent_cell_id, the daughter and mm_parent rows may have
#   DIFFERENT predicted_annotations (that's the whole point of the split-cell
#   mechanism). We group by the per-row cell type, NOT by the mm_parent's
#   call, so each row contributes to the bucket it's predicted into. This is
#   the same convention the contamination analyses use.

def cell_type_effects(df, value_col, ref_variant, null_variant,
                       bins=N_TX_BIN_LABELS,
                       min_cells_per_bin=MIN_CELLS_PER_BOX,
                       min_cells_per_celltype=MIN_CELLS_PER_CELLTYPE):
    """Return a DataFrame [cell_type, effect, n_daughter, n_total_weighted].
    Sorted by daughter count, descending.
    """
    ref_df = df[df['variant'] == ref_variant]
    null_df = df[df['variant'] == null_variant]
    # Daughter counts per cell type, used both as ordering key and for the
    # MIN_CELLS_PER_CELLTYPE filter.
    dau_counts = ref_df['predicted_annotation'].value_counts()
    candidate_types = dau_counts[dau_counts >= min_cells_per_celltype].index.tolist()

    out = []
    for ct in candidate_types:
        per_bin = []
        for bin_lbl in bins:
            ref_vals = ref_df.loc[(ref_df['predicted_annotation'] == ct)
                                   & (ref_df['n_tx_bin'] == bin_lbl),
                                   value_col].dropna().values
            null_vals = null_df.loc[(null_df['predicted_annotation'] == ct)
                                     & (null_df['n_tx_bin'] == bin_lbl),
                                     value_col].dropna().values
            n_ref, n_null = len(ref_vals), len(null_vals)
            if n_ref < min_cells_per_bin or n_null < min_cells_per_bin:
                continue
            diff = float(np.median(ref_vals) - np.median(null_vals))
            per_bin.append((diff, min(n_ref, n_null)))
        if not per_bin:
            out.append({'cell_type': ct, 'effect': np.nan,
                         'n_daughter': int(dau_counts[ct]),
                         'n_total_weighted': 0})
            continue
        diffs = np.array([d for d, _ in per_bin])
        ws    = np.array([w for _, w in per_bin], dtype=float)
        out.append({
            'cell_type': ct,
            'effect':    float(np.sum(diffs * ws) / np.sum(ws)),
            'n_daughter': int(dau_counts[ct]),
            'n_total_weighted': int(np.sum(ws)),
        })
    return pd.DataFrame(out).sort_values('n_daughter', ascending=False)


def per_cell_type_effect_figure(df, metric_key, figsize=None):
    meta = SPLIT_METRICS[metric_key]
    null_variants = [v for v in VARIANTS if v != REFERENCE_VARIANT]

    # Compute all three effect tables once so we can use a consistent cell-type
    # ordering across panels. Use daughter-vs-perm's table for the order
    # (any of them works; perm is the most populated by construction).
    effect_tables = {nv: cell_type_effects(df, meta['value_col'],
                                            REFERENCE_VARIANT, nv)
                      for nv in null_variants}
    order = effect_tables[null_variants[0]]['cell_type'].tolist()
    if not order:
        print(f"  !! no cell types pass threshold for {metric_key}")
        return None

    n_ct = len(order)
    if figsize is None:
        width = max(5.0, 0.45 * n_ct + 2.0)
        figsize = (width, 1.9 * len(null_variants) + 0.6)
    fig, axes = plt.subplots(len(null_variants), 1, figsize=figsize,
                              sharex=True, squeeze=False)
    axes = axes[:, 0]

    x = np.arange(n_ct, dtype=float)
    for ax_idx, null_variant in enumerate(null_variants):
        ax = axes[ax_idx]
        eff = effect_tables[null_variant].set_index('cell_type')
        heights = np.array([eff.loc[ct, 'effect'] if ct in eff.index else np.nan
                              for ct in order])
        ax.bar(x, heights, 0.7,
                color=VARIANT_COLORS[null_variant],
                edgecolor=VARIANT_COLORS[REFERENCE_VARIANT],
                linewidth=0.8, zorder=3)
        ax.axhline(0.0, color='black', lw=0.6, ls='--', alpha=0.6, zorder=2)
        ax.set_ylabel(
            f"med({VARIANT_LABELS[REFERENCE_VARIANT].lower()}) \u2212 "
            f"med({VARIANT_LABELS[null_variant].lower()})",
            fontsize=7)
        ax.grid(axis='y', alpha=0.25, lw=0.4, zorder=1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    bot = axes[-1]
    bot.set_xticks(x)
    # Annotate ticks with daughter count: 'CD4T (n=1234)'
    n_dau = effect_tables[null_variants[0]].set_index('cell_type')['n_daughter']
    labels = [f"{ct} (n={n_dau.get(ct, 0):,})" for ct in order]
    bot.set_xticklabels(labels, rotation=35, ha='right', rotation_mode='anchor')
    fig.suptitle(
        f"{meta['title'].capitalize()}: per-cell-type effect on {CANCER} (lower = EBB&Flow split wins)",
        fontsize=8.5, y=0.995)
    fig.tight_layout()
    return fig


for metric_key in SPLIT_METRICS:
    fig = per_cell_type_effect_figure(metrics_df, metric_key)
    if fig is not None:
        _save(fig, f"fig_celltype_effect_{metric_key}_{CANCER}")
        show_figures()

# %% [markdown]
# ## Marker-gene fraction per cell type — box plots (parent-normalized; not in the paper)
#
# For each cell type, the fraction of cellular transcripts that are canonical lineage markers (`marker_tx / total_tx`), per variant. Higher = the cell's transcripts are more enriched for its own lineage markers.
#
# This says something the entropy/enrichment/ratio metrics don't say directly. Those metrics test for the absence of *wrong* markers; this figure tests for the presence of *right* markers, i.e. whether daughters carry their lineage signal and are not merely uncontaminated.
#
# **Per-cell-type platform-segmentation parent normalization.** Different cell types have very different absolute marker fractions — Plasma cells carry ~3–8x more lineage-marker transcripts per cell than most immune subtypes, so on the raw scale Plasma's box visually dominates and the per-cell-type daughter-vs-null gaps for the other types are squashed to a thin band near zero. We divide every value by the platform-segmentation parent median for its *cell type* (not its bin); after normalization, each cell type's platform-segmentation parent box centers on 1.0, and daughter > 1 means daughter is more marker-enriched than platform segmentation in that cell type. Cross-cell-type comparisons of absolute marker fraction are not shown; they are not the comparison of interest.
#
# Direction note: marker_frac is a higher-is-better quantity. Brackets use Mann-Whitney with alternative `'greater'`. Red stars = daughter is significantly *lower* than the null (a warning sign).

# %%
# =============================================================================
# (6) Marker-gene fraction: per-cell-type marker_tx / total_tx,
#     normalized within each cell type by the platform-segmentation parent median.
# =============================================================================

# Build the derived 'marker_frac' column from the parquet's marker_tx and
# total_tx. Cells with total_tx == 0 get NaN.
with np.errstate(invalid='ignore', divide='ignore'):
    metrics_df['marker_frac'] = np.where(
        metrics_df['total_tx'] > 0,
        metrics_df['marker_tx'] / metrics_df['total_tx'],
        np.nan,
    )


# Per-cell-type normalization cap. The IQRs typically sit between 0.3 and
# 2.5; we leave headroom for brackets up to 4.0 by default.
Y_MAX_MARKER_NORMALIZED = 4.0


def per_cell_type_marker_frac_figure_normalized(
        df, figsize=None,
        min_cells_per_box=MIN_CELLS_PER_BOX,
        min_cells_per_celltype=MIN_CELLS_PER_CELLTYPE,
        normalizer_variant='mm_parent',
        y_max=Y_MAX_MARKER_NORMALIZED,
        box_width=0.16, box_pad=0.03, group_gap=0.40,
        box_range=(25, 75), whisker_range=(5, 95),
        bracket_height_pt=5, step_pt=14,
        text_pad_pt=3.5, asterisk_drop_pt=2.5,
        eps=1e-12):
    """Per-cell-type box plot of marker_frac, divided by the per-cell-type
    platform-segmentation parent median. Direction: higher-is-better, so Mann-Whitney alternative
    is 'greater' for daughter vs null.
    """
    dau_counts = df[df['variant'] == REFERENCE_VARIANT]['predicted_annotation']\
                    .value_counts()
    order = dau_counts[dau_counts >= min_cells_per_celltype].index.tolist()
    if not order:
        print("  !! no cell types pass threshold for marker_frac figure")
        return None

    # Per-cell-type platform-segmentation parent denominator
    denominators = {}
    for ct in order:
        v = df[(df['predicted_annotation'] == ct)
               & (df['variant'] == normalizer_variant)]['marker_frac']\
               .dropna().values
        if len(v) < min_cells_per_box:
            denominators[ct] = np.nan
            continue
        med = float(np.median(v))
        denominators[ct] = med if med > eps else np.nan
    # Drop cell types we can't normalize.
    order = [ct for ct in order if np.isfinite(denominators[ct])]
    if not order:
        print("  !! no cell types have a usable MM-parent denominator")
        return None

    n_ct = len(order)
    if figsize is None:
        figsize = (max(6.0, 1.1 * n_ct + 2.0), 4.0)
    fig, ax = plt.subplots(figsize=figsize)

    stats_dict, raw_values = {}, {}
    for ct in order:
        d = denominators[ct]
        for variant in VARIANTS:
            vals = df.loc[(df['variant'] == variant)
                           & (df['predicted_annotation'] == ct),
                           'marker_frac'].dropna().values
            if len(vals) < min_cells_per_box:
                continue
            n_arr = vals / d
            stats_dict[ct, variant] = {
                'center': float(np.median(n_arr)),
                'q_lo':   float(np.percentile(n_arr, box_range[0])),
                'q_hi':   float(np.percentile(n_arr, box_range[1])),
                'wlo':    float(np.percentile(n_arr, whisker_range[0])),
                'whi':    float(np.percentile(n_arr, whisker_range[1])),
                'n':      int(len(n_arr)),
            }
            raw_values[ct, variant] = n_arr

    offset = 0.0
    x_ticks = []
    pos_lookup = {}
    for ct in order:
        pos_group = []
        for variant in VARIANTS:
            x_pos = offset + box_width
            pos_group.append(x_pos)
            pos_lookup[ct, variant] = x_pos
            offset += box_width + box_pad
            if (ct, variant) not in stats_dict:
                continue
            s = stats_dict[ct, variant]
            color = VARIANT_COLORS[variant]
            ax.add_patch(mpatches.Rectangle(
                (x_pos - box_width / 2, s['q_lo']),
                box_width, s['q_hi'] - s['q_lo'],
                facecolor=color, edgecolor='black', linewidth=0.6, zorder=2))
            ax.plot([x_pos, x_pos], [s['wlo'], s['q_lo']],
                    color='black', lw=0.7, zorder=1)
            ax.plot([x_pos, x_pos], [s['q_hi'], s['whi']],
                    color='black', lw=0.7, zorder=1)
            cap_half = box_width / 4
            ax.plot([x_pos - cap_half, x_pos + cap_half],
                    [s['wlo'], s['wlo']], color='black', lw=0.7, zorder=1)
            ax.plot([x_pos - cap_half, x_pos + cap_half],
                    [s['whi'], s['whi']], color='black', lw=0.7, zorder=1)
            ax.plot([x_pos - box_width / 2, x_pos + box_width / 2],
                    [s['center'], s['center']],
                    color='black', lw=1.2, zorder=3)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(
        [f"{ct} (n={dau_counts.get(ct, 0):,})" for ct in order],
        rotation=35, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=8)
    ax.set_ylabel("Normalized marker enrichment")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Platform-segmentation parent reference line at 1.0
    ax.axhline(1.0, color=VARIANT_COLORS[normalizer_variant],
               lw=0.7, ls='--', alpha=0.7, zorder=1.5)

    ax.set_ylim(0.0, y_max)
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height
    ymin_f, ymax_f = ax.get_ylim()
    data_range = ymax_f - ymin_f
    h = (bracket_height_pt / ax_height_pt) * data_range
    step = (step_pt / ax_height_pt) * data_range
    text_pad = (text_pad_pt / ax_height_pt) * data_range
    asterisk_drop = (asterisk_drop_pt / ax_height_pt) * data_range
    bracket_anchor_cap = ymin_f + 0.70 * data_range

    null_variants = [v for v in VARIANTS if v != REFERENCE_VARIANT]
    for ct in order:
        if (ct, REFERENCE_VARIANT) not in stats_dict:
            continue
        x1 = pos_lookup[ct, REFERENCE_VARIANT]
        y = min(stats_dict[ct, REFERENCE_VARIANT]['whi'], bracket_anchor_cap)
        for variant in reversed(null_variants):
            if (ct, variant) not in stats_dict:
                continue
            x2 = pos_lookup[ct, variant]
            y = max(y, min(stats_dict[ct, variant]['whi'],
                            bracket_anchor_cap)) + step
            _, _, p = _mannwhitney(
                raw_values[ct, REFERENCE_VARIANT],
                raw_values[ct, variant],
                alternative='greater')
            txt, color = _p_to_stars(p)
            cur_pad = text_pad - (asterisk_drop if '*' in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                    lw=0.9, color='k')
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt,
                    ha='center', va='bottom', color=color, fontsize=8)

    handles = [mpatches.Patch(facecolor=VARIANT_COLORS[v], edgecolor='black',
                                label=VARIANT_LABELS[v]) for v in VARIANTS]
    ax.legend(handles=handles, loc='upper right', frameon=True, framealpha=0.9,
               fontsize=7, edgecolor='0.7', borderpad=0.4, handlelength=1.5)

    fig.tight_layout()
    return fig


fig = per_cell_type_marker_frac_figure_normalized(metrics_df)
if fig is not None:
    _save(fig, f"fig_marker_frac_per_celltype_{CANCER}_normalized")
    show_figures()

# %% [markdown]
# ## Marker-gene fraction per cell type — bars (parent-normalized; Fig. 3d)
#
# Same data as the box plots above (per-cell-type `marker_tx / total_tx`, divided by each cell type's platform-segmentation parent median), rendered as bars instead of boxes. The box plot variant shows the IQR but its visual density was making the per-cell-type daughter-vs-null gap hard to read at a glance; this version collapses each (cell type, variant) to a single point estimate plus a 95% bootstrap CI on that estimate.
#
# - **Bar height** = median of normalized values for that (cell type, variant).
# - **Error bar** = 95% bootstrap percentile CI on the median (`N_BOOT_MARKER` resamples).
# - **Bracket stars** = Mann-Whitney U on the normalized values; alternative `'greater'` (higher is better for marker_frac). Same test as the box variant.
#
# Caveat to note in the figure caption: CIs are computed on rank-based central tendency; with the per-cell-type sample sizes we have here, they will appear tight or invisible at this resolution — that's expected. Use the bracket stars for inference and the CIs as a small visual robustness check, not as the primary signal.

# %%
# =============================================================================
# (6b) Marker-gene fraction: per-cell-type marker_frac, bar+CI variant
# =============================================================================

N_BOOT_MARKER = 1000


def _bootstrap_median_ci(values, n_boot=1000, ci=0.95, rng=None):
    """Percentile bootstrap CI for the median. Returns (median, lo, hi).

    For very large arrays each resample is O(n) so this is fast even at our
    sizes. If we later care about runtime we can switch to the Maritz-Jarrett
    analytical CI for the median.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    n = len(v)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = np.median(v[idx])
    lo = float(np.percentile(boots, 100 * (1 - ci) / 2))
    hi = float(np.percentile(boots, 100 * (1 + ci) / 2))
    return float(np.median(v)), lo, hi


def per_cell_type_marker_frac_bar_figure_normalized(
        df, figsize=None,
        min_cells_per_box=MIN_CELLS_PER_BOX,
        min_cells_per_celltype=MIN_CELLS_PER_CELLTYPE,
        normalizer_variant='mm_parent',
        y_max=None,
        bar_width=0.16, bar_pad=0.03, group_gap=0.40,
        bracket_height_pt=5, step_pt=14,
        text_pad_pt=3.5, asterisk_drop_pt=2.5,
        n_boot=N_BOOT_MARKER, eps=1e-12, rng=None):
    """Bar+CI variant of per_cell_type_marker_frac_figure_normalized."""
    rng = rng if rng is not None else np.random.default_rng(0)
    if 'marker_frac' not in df.columns:
        with np.errstate(invalid='ignore', divide='ignore'):
            df = df.assign(marker_frac=np.where(
                df['total_tx'] > 0,
                df['marker_tx'] / df['total_tx'],
                np.nan,
            ))

    dau_counts = df[df['variant'] == REFERENCE_VARIANT]['predicted_annotation']\
                    .value_counts()
    order = dau_counts[dau_counts >= min_cells_per_celltype].index.tolist()
    if not order:
        print("  !! no cell types pass threshold for marker_frac bar figure")
        return None

    # Per-cell-type platform-segmentation parent denominator
    denominators = {}
    for ct in order:
        v = df[(df['predicted_annotation'] == ct)
               & (df['variant'] == normalizer_variant)]['marker_frac']\
               .dropna().values
        if len(v) < min_cells_per_box:
            denominators[ct] = np.nan
            continue
        med = float(np.median(v))
        denominators[ct] = med if med > eps else np.nan
    order = [ct for ct in order if np.isfinite(denominators[ct])]
    if not order:
        print("  !! no cell types have a usable MM-parent denominator")
        return None

    # Per (cell_type, variant) bootstrap stats on normalized values.
    stats_dict, raw_values = {}, {}
    for ct in order:
        d = denominators[ct]
        for variant in VARIANTS:
            vals = df.loc[(df['variant'] == variant)
                           & (df['predicted_annotation'] == ct),
                           'marker_frac'].dropna().values
            if len(vals) < min_cells_per_box: continue
            normed = vals / d
            center, lo, hi = _bootstrap_median_ci(normed, n_boot=n_boot, rng=rng)
            stats_dict[ct, variant] = {
                'center': center, 'ci_lo': lo, 'ci_hi': hi,
                'n': int(len(normed)),
            }
            raw_values[ct, variant] = normed

    n_ct = len(order)
    if figsize is None:
        figsize = (max(6.0, 1.1 * n_ct + 2.0), 4.0)
    fig, ax = plt.subplots(figsize=figsize)

    offset = 0.0
    x_ticks = []
    pos_lookup = {}
    for ct in order:
        pos_group = []
        for variant in VARIANTS:
            x_pos = offset + bar_width
            pos_group.append(x_pos)
            pos_lookup[ct, variant] = x_pos
            offset += bar_width + bar_pad
            if (ct, variant) not in stats_dict: continue
            s = stats_dict[ct, variant]
            color = VARIANT_COLORS[variant]
            ax.bar(x_pos, s['center'], width=bar_width,
                   facecolor=color, edgecolor='black', linewidth=0.6, zorder=2)
            ax.errorbar(x_pos, s['center'],
                        yerr=[[s['center'] - s['ci_lo']],
                              [s['ci_hi'] - s['center']]],
                        fmt='none', ecolor='black', elinewidth=0.8,
                        capsize=2.0, capthick=0.8, zorder=3)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(
        [f"{ct}\n(n={dau_counts.get(ct, 0):,})" for ct in order],
        rotation=35, ha='center', rotation_mode='default', multialignment='center')
    ax.tick_params(axis='x', pad=8)
    ax.set_ylabel(_axis_label("Normalized marker enrichment"))
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.axhline(1.0, color=VARIANT_COLORS[normalizer_variant],
               lw=0.7, ls='--', alpha=0.7, zorder=1.5)

    # y-axis upper: enough headroom for n_var - 1 = 3 brackets above the
    # tallest CI cap.
    if y_max is None:
        top = max(s['ci_hi'] for s in stats_dict.values())
        y_max = top * 1.45
    ax.set_ylim(0.0, y_max)

    # Legend strip and final layout before the bracket geometry (in points).
    top_frac = _top_legend(fig, [mpatches.Patch(facecolor=VARIANT_COLORS[v], edgecolor='black',
                                                label=VARIANT_LABELS[v]) for v in VARIANTS])
    fig.tight_layout(rect=(0, 0, 1, 1 - top_frac))
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height
    # The brackets are sized in points, so on a short axes a fixed headroom
    # factor can leave the top of a tall stack outside the axes: raise y_max
    # until every stack fits.
    y_max = max(y_max, _bracket_ymax(_stack_tops(stats_dict, VARIANTS), ax_height_pt,
                                     step_pt=step_pt, h_pt=bracket_height_pt,
                                     pad_pt=text_pad_pt, text_pt=8))
    ax.set_ylim(0.0, y_max)
    data_range = y_max
    h = (bracket_height_pt / ax_height_pt) * data_range
    step = (step_pt / ax_height_pt) * data_range
    text_pad = (text_pad_pt / ax_height_pt) * data_range
    asterisk_drop = (asterisk_drop_pt / ax_height_pt) * data_range

    null_variants = [v for v in VARIANTS if v != REFERENCE_VARIANT]
    tests = []
    for ct in order:
        if (ct, REFERENCE_VARIANT) not in stats_dict: continue
        x1 = pos_lookup[ct, REFERENCE_VARIANT]
        y = stats_dict[ct, REFERENCE_VARIANT]['ci_hi']
        for variant in reversed(null_variants):
            if (ct, variant) not in stats_dict: continue
            x2 = pos_lookup[ct, variant]
            y = max(y, stats_dict[ct, variant]['ci_hi']) + step
            _, _, p = _mannwhitney(
                raw_values[ct, REFERENCE_VARIANT],
                raw_values[ct, variant],
                alternative='greater')
            txt, color = _p_to_stars(p)
            tests.append({'cell_type': ct, 'variant': REFERENCE_VARIANT, 'vs': variant,
                          'test': 'one-sided Mann-Whitney U (greater)',
                          'p': p, 'label': txt, 'label_color': color})
            cur_pad = text_pad - (asterisk_drop if '*' in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                    lw=0.9, color='k')
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt,
                    ha='center', va='bottom', color=color, fontsize=8)


    attach_data(fig, pd.DataFrame(
        [{'cell_type': ct, 'variant': v, 'marker_frac_normalized': x}
         for (ct, v), vals in raw_values.items() for x in vals]), 'per_cell')
    attach_data(fig, pd.DataFrame(
        [{'cell_type': ct, 'variant': v, 'normalizer': denominators[ct], **st}
         for (ct, v), st in stats_dict.items()]), 'bars')
    attach_data(fig, pd.DataFrame(tests), 'tests')
    return fig


name = f"fig_bars_marker_frac_per_celltype_{CANCER}"
with panel_type(name):
    fig = per_cell_type_marker_frac_bar_figure_normalized(
        metrics_df, figsize=panel_figsize(name))
    if fig is not None:
        _save(fig, name)
show_figures()

# %% [markdown]
# ## Cell-type reassignment, transcript-weighted — Sankey + heatmap (not in the paper)
#
# Four Sankeys, paired across two axes:
#
# |                     | **All flows**                          | **Off-diagonal only**                              |
# |---------------------|----------------------------------------|----------------------------------------------------|
# | **Raw mass**        | absolute tx-mass, each ribbon = its actual transcript weight | absolute reassignment mass — same scale as raw, with same-type stripped |
# | **Within-source**   | each source rescaled to unit height; same-type ribbons are gray clutter | each source's band height = fraction of its mass that EBB&Flow reassigns away |
#
# The off-diagonal-only views are the cleanest way to read the reassignment behavior because the same-type flows that dominate the full Sankeys (most cells stay in their parent's predicted type) are removed entirely. The within-source-off-diagonal view is the most interpretable single figure: a thick source band means "EBB&Flow routinely disagrees with platform segmentation about this cell type"; a thin one means "EBB&Flow rarely overrules platform segmentation here."
#
# Plus the heatmap, row-normalized — the matrix equivalent of the within-source Sankey, easier to scan numerically.

# %%
# =============================================================================
# (8) Reassignment Sankeys (four views) + heatmap
# =============================================================================
#
# The reassignment ribbon renderer, with two additions over the
# multi-dataset version: a within-source normalization option that rescales
# each platform-segmentation source band to unit height, and an `only_reassigned` flag that drops
# the (usually dominant) same-type ribbons.
#
# The four resulting views are:
#   - raw, all flows                : EBB&Flow's actual behavior on this
#                                     dataset's cell-type frequencies
#   - within-source, all flows      : reassignment pattern independent of those
#                                     frequencies (same-type ribbons gray)
#   - raw, off-diagonal only        : absolute mass of reassignment flows;
#                                     hides the dominant same-type bulk
#   - within-source, off-diagonal   : each source's band height = fraction of
#                                     its mass that EBB&Flow reassigns away

def _build_reassignment_pairs(df, weighting='tx'):
    """Build (mm_type, daughter_type, weight) flow table.

    Parameters
    ----------
    weighting : 'tx' or 'count'
        'tx'    : weight = sum of daughter transcript counts (default).
                  Each daughter contributes its own n_tx to its
                  (mm_type, daughter_type) edge. Bigger daughters move
                  more visual mass. "How much spatial signal flowed
                  where."
        'count' : weight = number of daughter cells. Each daughter
                  contributes 1.0, regardless of size. "How many
                  daughter cells were reassigned where."

        For 2-way splits — the dominant case in our data — tx weighting
        reflects unequal split fractions, while count weighting treats
        every daughter as one vote. Under count weighting, a family that
        splits platform-segmentation Tumor into 1 Tumor daughter + 1 CD4T daughter
        contributes 1 each to (Tumor->Tumor) and (Tumor->CD4T), so a
        single family always splits its mass evenly across its
        daughters' types.
    """
    mm = (df[df['variant'] == 'mm_parent']
          [['cancer', 'parent_cell_id', 'predicted_annotation']]
          .rename(columns={'predicted_annotation': 'mm_type'}))
    daughters = df[df['variant'] == 'daughter']
    if weighting == 'tx':
        collapsed = (daughters
            .groupby(['cancer', 'parent_cell_id', 'predicted_annotation'],
                      observed=True)['n_tx']
            .sum().reset_index()
            .rename(columns={'predicted_annotation': 'daughter_type',
                              'n_tx': 'weight'}))
    elif weighting == 'count':
        # One unit of weight per daughter cell.
        collapsed = (daughters
            .groupby(['cancer', 'parent_cell_id', 'predicted_annotation'],
                      observed=True)
            .size().reset_index(name='weight')
            .rename(columns={'predicted_annotation': 'daughter_type'}))
        collapsed['weight'] = collapsed['weight'].astype(float)
    else:
        raise ValueError(f"weighting must be 'tx' or 'count', got {weighting!r}")
    merged = collapsed.merge(mm, on=['cancer', 'parent_cell_id'], how='inner')
    return (merged.groupby(['mm_type', 'daughter_type'])['weight']
            .sum().reset_index())


def _parent_switch_summary(df):
    """Per original (platform segmentation) type: how many split parents have >= 1 daughter
    typed differently from the parent.

    A parent counts once regardless of how many daughters it has or how
    many of them switch (e.g. Tumor -> {Tumor, CD4T}, Tumor -> {CD4T, CD4T}
    and Tumor -> {Tumor, Tumor, Fibroblast} all count). Uses the same
    mm_parent/daughter join as `_build_reassignment_pairs`, so the parent
    set is exactly the one drawn in the Sankeys. Computed on the unfiltered
    frame, i.e. independent of any ribbon threshold.

    Returns
    -------
    per_type : DataFrame indexed by mm_type, columns
               [n_split, n_switch, pct_switch]
    overall  : dict with n_split, n_switch, pct_switch pooled over types
    """
    mm = (df[df['variant'] == 'mm_parent']
          [['cancer', 'parent_cell_id', 'predicted_annotation']]
          .rename(columns={'predicted_annotation': 'mm_type'}))
    dau = (df[df['variant'] == 'daughter']
           [['cancer', 'parent_cell_id', 'predicted_annotation']]
           .rename(columns={'predicted_annotation': 'daughter_type'}))
    m = dau.merge(mm, on=['cancer', 'parent_cell_id'], how='inner')
    m['mm_type'] = m['mm_type'].astype(str)
    m['differs'] = m['daughter_type'].astype(str) != m['mm_type']
    fam = (m.groupby(['cancer', 'parent_cell_id'], observed=True)
             .agg(mm_type=('mm_type', 'first'), any_switch=('differs', 'any'))
             .reset_index())
    per_type = (fam.groupby('mm_type')['any_switch']
                   .agg(n_split='size', n_switch='sum'))
    per_type['n_switch'] = per_type['n_switch'].astype(int)
    per_type['pct_switch'] = 100.0 * per_type['n_switch'] / per_type['n_split']
    n_split, n_switch = len(fam), int(fam['any_switch'].sum())
    overall = {'n_split': n_split, 'n_switch': n_switch,
               'pct_switch': 100.0 * n_switch / n_split if n_split else np.nan}
    return per_type, overall


def _daughter_switch_summary(df):
    """Per EBB&Flow split (daughter) type: what fraction of daughters of
    that type came from an original (platform segmentation) cell of a different type.

    Unit is the daughter cell (not the parent), matching the count-weighted
    Sankey: in the raw count-weighted view this is the colored (non-gray)
    share of each right-hand band. Same join and parent set as
    `_build_reassignment_pairs`; computed on the unfiltered frame.

    Returns
    -------
    per_type : DataFrame indexed by daughter_type, columns
               [n_daughters, n_from_other, pct_from_other]
    overall  : dict with n_daughters, n_from_other, pct_from_other pooled
    """
    mm = (df[df['variant'] == 'mm_parent']
          [['cancer', 'parent_cell_id', 'predicted_annotation']]
          .rename(columns={'predicted_annotation': 'mm_type'}))
    dau = (df[df['variant'] == 'daughter']
           [['cancer', 'parent_cell_id', 'predicted_annotation']]
           .rename(columns={'predicted_annotation': 'daughter_type'}))
    m = dau.merge(mm, on=['cancer', 'parent_cell_id'], how='inner')
    m['daughter_type'] = m['daughter_type'].astype(str)
    m['from_other'] = m['daughter_type'] != m['mm_type'].astype(str)
    per_type = (m.groupby('daughter_type')['from_other']
                  .agg(n_daughters='size', n_from_other='sum'))
    per_type['n_from_other'] = per_type['n_from_other'].astype(int)
    per_type['pct_from_other'] = (100.0 * per_type['n_from_other']
                                  / per_type['n_daughters'])
    n_d, n_o = len(m), int(m['from_other'].sum())
    overall = {'n_daughters': n_d, 'n_from_other': n_o,
               'pct_from_other': 100.0 * n_o / n_d if n_d else np.nan}
    return per_type, overall


def _normalize_pairs_within_source(pairs):
    """Rescale weights so each mm_type sums to 1 (then to a constant for the
    Sankey to read at comparable visual scale across sources).

    We scale each source row to 1, then multiply by the *total* across all
    rows / number of rows so the rendered total height is comparable to
    the raw version.
    """
    out = pairs.copy()
    src_totals = out.groupby('mm_type')['weight'].transform('sum')
    # Avoid /0 for any zero-mass sources (shouldn't happen but be safe)
    safe = src_totals.where(src_totals > 0, np.nan)
    out['weight'] = out['weight'] / safe
    out = out.dropna(subset=['weight'])
    # Each source row sums to 1 by construction. No further scaling needed —
    # the visual height of each source band is uniform across sources.
    return out


def _sankey_layout(pairs, node_pad_frac=0.02, node_width=0.04, min_gap_frac=0.0):
    """Node and ribbon geometry. `min_gap_frac` is the least distance between
    the middles of neighboring nodes, as a fraction of the column height: set
    to one line of label text, it keeps every label at its node's middle."""
    left_totals = pairs.groupby('mm_type')['weight'].sum().sort_values(ascending=False)
    right_totals = pairs.groupby('daughter_type')['weight'].sum().sort_values(ascending=False)
    total = float(pairs['weight'].sum())

    base10 = list(plt.get_cmap('tab10').colors)
    extra10 = list(plt.get_cmap('tab20').colors[10:])
    color_cycle = base10 + extra10
    type_colors = {t: color_cycle[i % len(color_cycle)]
                    for i, t in enumerate(right_totals.index)}

    pad = node_pad_frac * total

    def _stack(totals, gap):
        nodes, y, prev_mid = {}, 0.0, None
        for t, w in totals.items():
            if prev_mid is not None:
                y = max(y, prev_mid + gap - w / 2)
            nodes[t] = (y, y + w)
            prev_mid, y = y + w / 2, y + w + pad
        return nodes, y - pad

    # The gap is a fraction of the column height it helps set, so find the
    # height as a fixed point (it converges while the gaps fill less than it).
    n_max = max(len(left_totals), len(right_totals))
    min_gap_frac = min(min_gap_frac, 0.9 / n_max)
    height = total + pad * (n_max - 1)
    for _ in range(100):
        left_nodes, left_height = _stack(left_totals, min_gap_frac * height)
        right_nodes, right_height = _stack(right_totals, min_gap_frac * height)
        if abs(max(left_height, right_height) - height) < 1e-9 * total:
            break
        height = max(left_height, right_height)

    right_order = list(right_totals.index)
    left_order = list(left_totals.index)
    cursor_left = {t: lo for t, (lo, hi) in left_nodes.items()}
    cursor_right = {t: lo for t, (lo, hi) in right_nodes.items()}

    pairs_sorted = (pairs.assign(
                        _l=pairs['mm_type'].map(
                            {t: i for i, t in enumerate(left_order)}),
                        _r=pairs['daughter_type'].map(
                            {t: i for i, t in enumerate(right_order)}))
                    .sort_values(['_l', '_r']))
    ribbons = []
    for _, r in pairs_sorted.iterrows():
        lt, rt, w = r['mm_type'], r['daughter_type'], r['weight']
        y_l_bot = cursor_left[lt]; y_l_top = y_l_bot + w
        y_r_bot = cursor_right[rt]; y_r_top = y_r_bot + w
        cursor_left[lt] = y_l_top; cursor_right[rt] = y_r_top
        if lt == rt:
            color, alpha = '#cccccc', 0.35
        else:
            color, alpha = type_colors[rt], 0.65
        ribbons.append((lt, rt, y_l_bot, y_l_top, y_r_bot, y_r_top, color, alpha))

    left_node_color = {t: '#888888' for t in left_nodes}
    right_node_color = {t: type_colors[t] for t in right_nodes}
    return (left_nodes, right_nodes, ribbons,
             left_node_color, right_node_color,
             max(left_height, right_height), node_width)


def _sankey_curve_patch(x0, x1, y0_bot, y0_top, y1_bot, y1_top, **kwargs):
    cx0 = x0 + 0.4 * (x1 - x0); cx1 = x0 + 0.6 * (x1 - x0)
    verts = [
        (x0, y0_bot),
        (cx0, y0_bot), (cx1, y1_bot), (x1, y1_bot),
        (x1, y1_top),
        (cx1, y1_top), (cx0, y0_top), (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [MplPath.MOVETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.CLOSEPOLY]
    return mpatches.PathPatch(MplPath(verts, codes), **kwargs)


def sankey_reassignment(df, normalize='raw', figsize=(7.5, 6.5),
                         min_weight_frac=0.001, only_reassigned=False,
                         weighting='tx', title=None,
                         annotate_switch_pct=False):
    """normalize: 'raw' (weights direct) or 'within_source' (each platform-segmentation
    source row sums to 1 before any filtering).

    weighting: see `_build_reassignment_pairs`. 'tx' (default) weights flows
    by daughter transcript counts; 'count' weights flows by daughter cell
    count (one vote per daughter).

    only_reassigned: if True, drop rows where mm_type == daughter_type so the
    figure shows only off-diagonal flows. Crucially this filter happens AFTER
    the within-source normalization, so each source's residual ribbon mass
    equals its reassignment fraction (rather than being renormalized back up
    to 1, which would erase the magnitude information).

    annotate_switch_pct: if True, append "(NN%)" to every node label and
    add a pooled "All types (NN%)" label above each column.
      - Left (original type): % of split original cells of that type with
        >= 1 daughter of a different type (`_parent_switch_summary`;
        unit = parent cell). Not readable from band heights, which count
        daughters.
      - Right (split type): % of daughters of that type that came from an
        original cell of a different type (`_daughter_switch_summary`;
        unit = daughter cell).
    Both are computed on the unfiltered `df`, so they do not depend on
    `min_weight_frac` or `only_reassigned`. Explain both in the caption.
    """
    pairs = _build_reassignment_pairs(df, weighting=weighting)
    if normalize == 'within_source':
        pairs = _normalize_pairs_within_source(pairs)
    if only_reassigned:
        pairs = pairs[pairs['mm_type'] != pairs['daughter_type']]
    total = float(pairs['weight'].sum())
    if total <= 0:
        print("  !! no reassignment pairs after filtering")
        return None
    pairs = pairs[pairs['weight'] >= min_weight_frac * total]
    if pairs.empty:
        print("  !! no reassignment pairs above threshold")
        return None

    # Text sizes and the axes height set the node spacing: one label line
    # between node middles. The axes also hold the pooled labels above the
    # columns (`top_lines`) and the column headers below (`bottom_lines`).
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    fig.tight_layout()
    label_fs, header_fs = page_pt('tick'), page_pt('label')
    line_pt = 1.25 * label_fs
    top_lines = 1.7 if annotate_switch_pct else 0.5
    headers = {'left': 'Plat-seg\noriginal type',
               'right': 'EBB&Flow\nsplit type'}
    header_lines = max(h.count('\n') + 1 for h in headers.values())
    bottom_lines = 0.5 + header_lines * 1.2 * header_fs / line_pt
    node_span_pt = (ax.get_window_extent().height * 72 / fig.dpi
                    - (top_lines + bottom_lines) * line_pt)
    (left_nodes, right_nodes, ribbons,
     left_node_color, right_node_color,
     total_h, node_w) = _sankey_layout(pairs, min_gap_frac=line_pt / node_span_pt)
    line = total_h * line_pt / node_span_pt          # one label line, in data units
    if annotate_switch_pct:
        _l_per, _l_all = _parent_switch_summary(df)
        _r_per, _r_all = _daughter_switch_summary(df)
        left_pct, right_pct = _l_per['pct_switch'], _r_per['pct_from_other']
    else:
        left_pct = right_pct = None

    x_left, x_right = 0.0, 1.0
    for lt, rt, y_lb, y_lt, y_rb, y_rt, color, alpha in ribbons:
        ax.add_patch(_sankey_curve_patch(
            x_left + node_w, x_right - node_w,
            y_lb, y_lt, y_rb, y_rt,
            facecolor=color, edgecolor='none', alpha=alpha, zorder=2))
    for nodes, x0, node_color in ((left_nodes, x_left, left_node_color),
                                  (right_nodes, x_right - node_w, right_node_color)):
        for t, (lo, hi) in nodes.items():
            ax.add_patch(mpatches.Rectangle((x0, lo), node_w, hi - lo,
                                            facecolor=node_color[t],
                                            edgecolor='black', linewidth=0.5,
                                            zorder=3))
    if title:
        ax.set_title(title, fontsize=9, pad=10)
    ax.invert_yaxis()

    def _label(t, pct):
        return f"{t} ({pct[t]:.0f}%)" if pct is not None and t in pct.index else t

    texts = {'left': [_label(t, left_pct) for t in left_nodes],
             'right': [_label(t, right_pct) for t in right_nodes]}
    if annotate_switch_pct:
        texts['left'].append(f"All types ({_l_all['pct_switch']:.0f}%)")
        texts['right'].append(f"All types ({_r_all['pct_from_other']:.0f}%)")
    ax_px = ax.get_window_extent()
    renderer = fig.canvas.get_renderer()

    def _width(strings, fontsize):
        """Widest string (drawn bold, the widest case), as a fraction of the axes width."""
        tt = [ax.text(0, 0, x, fontsize=fontsize, fontweight='bold') for x in strings]
        w = max(t.get_window_extent(renderer).width for t in tt)
        for t in tt:
            t.remove()
        return w / ax_px.width

    # x limits that fit the label columns beside the nodes, and each header
    # centered under its node: with the nodes at [0, 1], a gap `text_dx` on
    # each side and outer columns taking fractions wl, wr of the axes width,
    # the span L solves L = 1 + 2*dx + (wl + wr)*L.
    text_dx = 0.04
    wl, wr = (max(_width(texts[side], label_fs), _width([headers[side]], header_fs) / 2)
              for side in ('left', 'right'))
    span = (1 + 2 * text_dx) / (1 - wl - wr - 0.02)
    ax.set_xlim(-(text_dx + (wl + 0.01) * span), 1 + text_dx + (wr + 0.01) * span)
    ax.set_ylim(total_h + bottom_lines * line, -top_lines * line)

    for nodes, x_text, ha, side in ((left_nodes, x_left - text_dx, 'right', 'left'),
                                    (right_nodes, x_right + text_dx, 'left', 'right')):
        for text, (lo, hi) in zip(texts[side], nodes.values()):
            ax.text(x_text, (lo + hi) / 2, text, ha=ha, va='center', fontsize=label_fs)
        if annotate_switch_pct:
            ax.text(x_text, -0.9 * line, texts[side][-1], ha=ha, va='center',
                    fontsize=label_fs, fontweight='bold')
    for x, side in ((x_left + node_w / 2, 'left'), (x_right - node_w / 2, 'right')):
        ax.text(x, total_h + 0.5 * line, headers[side], ha='center', va='top',
                multialignment='center', fontsize=header_fs, fontweight='bold')

    attach_data(fig, pairs.rename(columns={'mm_type': 'platform_seg_type',
                                           'daughter_type': 'ebbf_split_type'}), 'flows')
    if annotate_switch_pct:
        attach_data(fig, pd.concat([_l_per, pd.DataFrame([_l_all], index=['All types'])])
                    .rename_axis('platform_seg_type'), 'left_labels_pct_switch')
        attach_data(fig, pd.concat([_r_per, pd.DataFrame([_r_all], index=['All types'])])
                    .rename_axis('ebbf_split_type'), 'right_labels_pct_from_other')
    return fig


def reassignment_heatmap(df, figsize=None, annot=True, cmap='Blues',
                          order='alphabetical', weighting='tx'):
    """Heatmap of cell-type reassignment.

    Parameters
    ----------
    order : 'alphabetical' | 'by_total'
        How to order both the rows and the columns. The same ordering is
        applied to both axes so the diagonal is meaningful. 'alphabetical'
        sorts both axes by cell-type name. 'by_total' uses the union of
        row+column totals descending (largest types in the top-left).
    weighting : 'tx' | 'count'
        See `_build_reassignment_pairs`. 'tx' weights by daughter tx counts;
        'count' weights by daughter cell count (one vote per daughter).
    """
    pairs = _build_reassignment_pairs(df, weighting=weighting)
    if pairs.empty:
        print("  !! no reassignment pairs")
        return None
    mat = pairs.pivot_table(index='mm_type', columns='daughter_type',
                              values='weight', aggfunc='sum', fill_value=0.0)

    # Build a single ordering used for BOTH rows and columns, so the
    # diagonal stays meaningful. Restrict to the union of cell types
    # appearing on either side so nothing is dropped.
    all_types = sorted(set(mat.index) | set(mat.columns))
    if order == 'alphabetical':
        ordering = all_types
    elif order == 'by_total':
        row_t = mat.sum(axis=1)
        col_t = mat.sum(axis=0)
        totals = pd.Series(
            {t: float(row_t.get(t, 0.0)) + float(col_t.get(t, 0.0))
             for t in all_types}
        ).sort_values(ascending=False)
        ordering = totals.index.tolist()
    else:
        raise ValueError(f"order must be 'alphabetical' or 'by_total', got {order!r}")

    # Reindex BOTH axes to the same ordering. Types absent from one axis
    # get a row/column of zeros, which keeps the matrix square and the
    # diagonal cell present for inspection.
    mat = mat.reindex(index=ordering, columns=ordering, fill_value=0.0)
    row_sums = mat.sum(axis=1).replace(0, np.nan)
    mat_norm = mat.div(row_sums, axis=0)
    n_rows, n_cols = mat_norm.shape
    if figsize is None:
        figsize = (max(5.0, 0.4 * n_cols + 2.5),
                    max(4.0, 0.4 * n_rows + 1.5))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(mat_norm.values, cmap=cmap, aspect='auto', vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(mat_norm.columns, rotation=45, ha='right',
                        rotation_mode='anchor', fontsize=7)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(mat_norm.index, fontsize=7)
    ax.set_xlabel('EBB&Flow split predicted type')
    ax.set_ylabel('Platform segmentation original predicted type')
    if annot:
        for i in range(n_rows):
            for j in range(n_cols):
                v = mat_norm.iat[i, j]
                if pd.isna(v) or v < 0.005: continue
                txt_color = 'white' if v > 0.6 else 'black'
                ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                         fontsize=6.5, color=txt_color)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    if weighting == 'tx':
        cb_label = 'Fraction of Platform segmentation original-type tx\u2192 EBB&Flow split type'
    else:
        cb_label = 'Fraction of EBB&Flow splits from Platform segmentation original-type \u2192 each type'
    cb.set_label(cb_label, fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


# Raw view: total transcript mass
fig = sankey_reassignment(metrics_df, normalize='raw',
                            title='Reassignment by transcript mass (tx-weighted)')
if fig is not None:
    _save(fig, f"fig_sankey_reassignment_raw_tx_weighted_{CANCER}")
    show_figures()

# Within-source view: each platform-segmentation source band rescaled to unit height
fig = sankey_reassignment(metrics_df, normalize='within_source',
                            title='Reassignment normalized within each Platform segmentation original source (tx-weighted)')
if fig is not None:
    _save(fig, f"fig_sankey_reassignment_within_source_tx_weighted_{CANCER}")
    show_figures()

# Reassigned-only views (drop same-type ribbons). These zoom in on what
# EBB&Flow's split mechanism is actually doing differently from platform segmentation:
# they hide the bulk of cells that stay in their parent's type and show the
# off-diagonal flux directly.
#
# Raw + reassigned-only: absolute reassignment mass per (source, destination)
# pair. Source band height = total tx-mass that source contributes to
# reassignments (NOT its total mass; mostly-stable types end up small).
fig = sankey_reassignment(metrics_df, normalize='raw',
                            only_reassigned=True,
                            title='Reassignment by transcript mass, off-diagonal only (tx-weighted)')
if fig is not None:
    _save(fig, f"fig_sankey_reassignment_raw_offdiag_tx_weighted_{CANCER}")
    show_figures()

# Within-source + reassigned-only: each source's residual band height equals
# the FRACTION of its mass that EBB&Flow reassigns away. A source band that
# fills almost the full unit means EBB&Flow disagrees with platform segmentation on this type
# nearly always; a thin band means platform segmentation and EBB&Flow agree on this type.
fig = sankey_reassignment(metrics_df, normalize='within_source',
                            only_reassigned=True,
                            title='Reassignment fraction per Platform segmentation original source, off-diagonal only (tx-weighted)')
if fig is not None:
    _save(fig, f"fig_sankey_reassignment_within_source_offdiag_tx_weighted_{CANCER}")
    show_figures()

# Heatmap: row-normalized matrix view
fig = reassignment_heatmap(metrics_df)
if fig is not None:
    _save(fig, f"fig_heatmap_reassignment_tx_weighted_{CANCER}")
    show_figures()

# %% [markdown]
# ## Reassignment, count-weighted (one vote per daughter; raw Sankey = Fig. 3e)
#
# The figures above weight each daughter by its `n_tx` — bigger daughters dominate the visual mass. That's the most natural interpretation of "where does the spatial signal go," but it does mean a 70/30 tx split contributes 70% of its weight to one branch and 30% to the other.
#
# These count-weighted versions instead give each daughter one unit of weight, regardless of size. Under count weighting a 2-way split always contributes 0.5 to each of its daughter-type edges (or 1 + 1 in un-normalized totals), so each family votes equally for its two destinations. Daughter cell counts are also what matters for downstream cell-type-level analyses (one cell = one observation), so this view is the right one for questions like "what fraction of daughters from platform-segmentation Tumor cells ended up as a different cell type?"
#
# If the two weighting schemes tell substantially different stories, that's diagnostic: it means small daughters and big daughters are systematically going to different types. If they agree (which they typically do for 2-way-dominated split distributions like ours), the qualitative reassignment pattern is robust to weighting.

# %%
# =============================================================================
# (9) Reassignment Sankeys + heatmap, count-weighted
# =============================================================================
#
# Same renderer as section (8), but every daughter cell contributes one unit
# of weight regardless of its n_tx. Filenames carry "_count_weighted" so they
# don't collide with the tx-weighted set above.

# Raw view, count-weighted. Main-text figure: no title. Labels carry "(NN%)":
#   left  = % of split original cells of that type with >= 1 daughter of a
#           different type (unit: original cell)
#   right = % of split cells of that type that came from an original cell
#           of a different type (unit: split/daughter cell)
# plus a pooled "All types (NN%)" above each column. Explained in the
# caption; the per-type tables are printed here for reference.
_switch_per, _switch_all = _parent_switch_summary(metrics_df)
print("Left: split original cells with >= 1 daughter of a different type")
print(_switch_per.sort_values('n_split', ascending=False)
                 .to_string(float_format=lambda v: f"{v:.1f}"))
print(f"  all types: {_switch_all['pct_switch']:.1f}% "
      f"({_switch_all['n_switch']:,} / {_switch_all['n_split']:,})\n")
_from_per, _from_all = _daughter_switch_summary(metrics_df)
print("Right: split cells that came from an original cell of a different type")
print(_from_per.sort_values('n_daughters', ascending=False)
               .to_string(float_format=lambda v: f"{v:.1f}"))
print(f"  all types: {_from_all['pct_from_other']:.1f}% "
      f"({_from_all['n_from_other']:,} / {_from_all['n_daughters']:,})")
name = f"fig_sankey_reassignment_raw_count_weighted_{CANCER}"
with panel_type(name):
    fig = sankey_reassignment(
        metrics_df, normalize='raw', weighting='count',
        annotate_switch_pct=True, figsize=panel_figsize(name, (7.5, 6.5)))
    if fig is not None:
        _save(fig, name)
show_figures()

# Within-source view, count-weighted
fig = sankey_reassignment(
    metrics_df, normalize='within_source', weighting='count',
    title='Reassignment normalized within each Platform segmentation original source (count-weighted)')
if fig is not None:
    _save(fig, f"fig_sankey_reassignment_within_source_count_weighted_{CANCER}")
    show_figures()

# Raw + reassigned-only, count-weighted
fig = sankey_reassignment(
    metrics_df, normalize='raw', only_reassigned=True, weighting='count',
    title='Reassignment by EBB&Flow split count, off-diagonal only (count-weighted)')
if fig is not None:
    _save(fig, f"fig_sankey_reassignment_raw_offdiag_count_weighted_{CANCER}")
    show_figures()

# Within-source + reassigned-only, count-weighted
fig = sankey_reassignment(
    metrics_df, normalize='within_source', only_reassigned=True, weighting='count',
    title='Reassignment fraction per Platform segmentation original source, off-diagonal only (count-weighted)')
if fig is not None:
    _save(fig, f"fig_sankey_reassignment_within_source_offdiag_count_weighted_{CANCER}")
    show_figures()

# Heatmap, count-weighted
fig = reassignment_heatmap(metrics_df, weighting='count')
if fig is not None:
    _save(fig, f"fig_heatmap_reassignment_count_weighted_{CANCER}")
    show_figures()

# %%
daughter_mdf = metrics_df[metrics_df["variant"]=="daughter"].drop_duplicates(subset=["parent_cell_id", "daughter_id"]).reset_index(drop=True)
parent_mdf = metrics_df[metrics_df["variant"]=="mm_parent"].drop_duplicates(subset=["parent_cell_id", "daughter_id"]).reset_index(drop=True)
daughter_mdf = daughter_mdf[["parent_cell_id", "is_anchored", "daughter_id", "predicted_annotation", "n_tx"]].rename(columns={"predicted_annotation":"daughter_annotation", "n_tx":"daughter_n_tx"})
parent_mdf = parent_mdf[["parent_cell_id", "predicted_annotation", "n_tx"]].rename(columns={"predicted_annotation":"parent_annotation", "n_tx":"parent_n_tx"})
comb_mdf = daughter_mdf.merge(parent_mdf, on="parent_cell_id", how="left")

# %%
"""
Split-topology diagnostics for EBB&Flow daughter cells.

Operates on `comb_df`, one row per daughter cell, columns:
    parent_cell_id, is_anchored, daughter_id, daughter_annotation,
    daughter_n_tx, parent_annotation, parent_n_tx

A "split" = all daughters sharing one parent_cell_id.
Topology is determined by whether the originating nucleus was retained:
    RETAINED_ANCHOR : exactly one daughter has is_anchored == True
    ALL_DE_NOVO     : no daughter is anchored (nucleus orphaned)
"""

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


# ----------------------------------------------------------------------
# Build a per-parent (per-split) table from the per-daughter comb_df
# ----------------------------------------------------------------------
def build_split_table(comb_df):
    g = comb_df.groupby("parent_cell_id", sort=False)
    split = g.agg(
        n_daughters=("daughter_id", "size"),
        n_anchored=("is_anchored", "sum"),
        parent_annotation=("parent_annotation", "first"),
        parent_n_tx=("parent_n_tx", "first"),
        daughter_tx_sum=("daughter_n_tx", "sum"),
    )
    # sanity: parent_annotation / parent_n_tx must be constant within a parent
    bad = g["parent_annotation"].nunique()
    if (bad > 1).any():
        print(f"  [WARN] {(bad > 1).sum()} parents have inconsistent parent_annotation")

    def topology(n_anchored):
        if n_anchored == 0:
            return "ALL_DE_NOVO"
        elif n_anchored == 1:
            return "RETAINED_ANCHOR"
        else:
            return "VIOLATION_MULTI_ANCHOR"  # rule 3 says at most one

    split["topology"] = split["n_anchored"].apply(topology)
    # fraction of the parent's platform-segmentation transcripts retained by the daughter set
    split["tx_retained_frac"] = split["daughter_tx_sum"] / split["parent_n_tx"]
    return split


# ----------------------------------------------------------------------
# PRINTOUT 1 -- split topology breakdown
# ----------------------------------------------------------------------
def printout_1_topology(split):
    print("=" * 70)
    print("PRINTOUT 1: Split topology breakdown")
    print("=" * 70)
    counts = split["topology"].value_counts()
    pct = (counts / len(split) * 100).round(1)
    out = pd.DataFrame({"n_splits": counts, "pct": pct})
    print(out.to_string())
    print(f"\nTotal splits: {len(split)}")

    if "VIOLATION_MULTI_ANCHOR" in counts.index:
        print(f"\n[WARN] {counts['VIOLATION_MULTI_ANCHOR']} splits have >1 anchored "
              f"daughter -- violates rule 3. Inspect these.")

    print("\nn_daughters distribution within each topology:")
    print(split.groupby("topology")["n_daughters"]
              .value_counts().unstack(fill_value=0).to_string())


# ----------------------------------------------------------------------
# PRINTOUT 2 -- transcript-mass accounting by topology
# ----------------------------------------------------------------------
def printout_2_tx_accounting(split):
    print("\n" + "=" * 70)
    print("PRINTOUT 2: Transcript retention by topology")
    print("  tx_retained_frac = sum(daughter_n_tx) / parent_n_tx")
    print("  (how much of the parent's MM transcript mass survives into daughters)")
    print("=" * 70)
    desc = (split.groupby("topology")["tx_retained_frac"]
                 .describe(percentiles=[.1, .25, .5, .75, .9]))
    print(desc.to_string())
    print("\nparent_n_tx by topology (are orphaned-nucleus parents systematically "
          "different in size?):")
    print(split.groupby("topology")["parent_n_tx"]
              .describe(percentiles=[.1, .5, .9]).to_string())


# ----------------------------------------------------------------------
# PRINTOUT 3 -- off-diagonal flow split BY topology
#   the core question: does "B->Fibroblast" mean "B cleaned up" or
#   "B dissolved"?  Built per-daughter, faceted by parent topology.
# ----------------------------------------------------------------------
def printout_3_offdiag_by_topology(comb_df, split):
    print("\n" + "=" * 70)
    print("PRINTOUT 3: Off-diagonal daughters, split by parent topology")
    print("=" * 70)
    df = comb_df.merge(
        split["topology"].rename("topology"),
        left_on="parent_cell_id", right_index=True, how="left",
    )
    offdiag = df[df["parent_annotation"] != df["daughter_annotation"]].copy()
    print(f"Off-diagonal daughters: {len(offdiag)} of {len(df)} "
          f"({len(offdiag)/len(df)*100:.1f}% of all daughters)\n")

    # for RETAINED_ANCHOR splits, distinguish whether the off-diagonal
    # daughter IS the anchored cell or a de novo sibling
    ret = offdiag[offdiag["topology"] == "RETAINED_ANCHOR"]
    print("Within RETAINED_ANCHOR splits, is the off-diagonal daughter "
          "the anchored cell or de novo?")
    print(ret["is_anchored"].value_counts()
             .rename({True: "off-diag daughter IS anchored",
                      False: "off-diag daughter is de novo"}).to_string())
    print("  (off-diag + anchored == EBB&Flow re-typed the nucleus itself;\n"
          "   off-diag + de novo == nucleus kept parent type, sibling peeled off)\n")

    print("Top 15 off-diagonal (parent -> daughter) pairs, counts by topology:")
    pair = (offdiag.groupby(["parent_annotation", "daughter_annotation",
                             "topology"]).size()
                   .unstack("topology", fill_value=0))
    pair["total"] = pair.sum(axis=1)
    print(pair.sort_values("total", ascending=False).head(15).to_string())


# ----------------------------------------------------------------------
# PRINTOUT 4 -- low-N heatmap cells: which (parent->daughter) cells are
#   noise-dominated?  Flags cells the row-normalized heatmap inflates.
# ----------------------------------------------------------------------
def printout_4_lowN_cells(comb_df, min_n=30):
    print("\n" + "=" * 70)
    print(f"PRINTOUT 4: (parent -> daughter) pairs with n < {min_n}")
    print("  these heatmap cells are noise-dominated; mask or annotate them")
    print("=" * 70)
    pair = (comb_df.groupby(["parent_annotation", "daughter_annotation"])
                   .size().rename("n").reset_index())
    row_tot = (comb_df.groupby("parent_annotation").size()
                      .rename("parent_total"))
    pair = pair.merge(row_tot, on="parent_annotation")
    pair["row_frac"] = (pair["n"] / pair["parent_total"]).round(3)
    offdiag = pair[pair["parent_annotation"] != pair["daughter_annotation"]]
    low = offdiag[offdiag["n"] < min_n].sort_values("row_frac", ascending=False)
    print(f"{len(low)} off-diagonal cells below n={min_n}:")
    print(low.to_string(index=False))
    print("\nParent rows with low total daughter count (whole row unreliable):")
    print(row_tot[row_tot < 50].sort_values().to_string())



split = build_split_table(comb_mdf)
printout_1_topology(split)
printout_2_tx_accounting(split)
printout_3_offdiag_by_topology(comb_mdf, split)
printout_4_lowN_cells(comb_mdf, min_n=30)

# %% [markdown]
# ## Parent-cell geometry — split vs. non-split (not in the paper)
#
# For every platform-segmentation cell we compare geometric properties between cells
# that EBB&Flow split and those it left intact. Core metrics (nucleus area, cell
# area, nucleus aspect ratio, cell aspect ratio) are shown as a 2×2 grid; the
# cell-to-nucleus area ratio is broken out as a standalone figure. Mann-Whitney U
# tests assess whether the split distribution is stochastically greater than the
# non-split distribution (one-sided, `alternative='greater'`). Black stars
# indicate split > non-split; red stars indicate the reverse.

# %%
# =============================================================================
# (10) Geometry setup: cell-type annotations for ALL platform-segmentation cells
# =============================================================================

from ebbf_analysis.io import load_adata as _load_adata
from ebbf_analysis.references import (load_scrna_adata as _load_scrna_adata, common_genes as _common_genes_fn)
from ebbf_analysis.references import get_reference as _get_reference

print(f"Loading MM Segmentation adata for {CANCER}...")
_mm_adata = _load_adata(cancer=CANCER, method='MM Segmentation', version=None)

_scrna_adata = _load_scrna_adata(cancer=CANCER)
_common = _common_genes_fn(_scrna_adata, _mm_adata)
_mm_panel = _mm_adata[:, _common].copy()
del _scrna_adata

print("Running scref classifier on all MM cells...")
_reference, _ = _get_reference(CANCER)
_classifier = _reference.classifier
_probs = _classifier.predict_proba(_mm_panel)
mm_cell_types = pd.Series(
    _classifier.classes_[_probs.argmax(axis=1)],
    index=_mm_panel.obs.index.astype(str),
    name='predicted_annotation',
)
del _mm_adata, _mm_panel, _probs, _reference, _classifier
print(f"  {len(mm_cell_types):,} MM cells annotated, "
      f"{mm_cell_types.nunique()} cell types")

# Build the working geometry DataFrame with annotations merged in.
geo = geometry_df.copy()
geo['predicted_annotation'] = geo['cell_id'].map(mm_cell_types)

# ---- Derived metric: cell-to-nucleus area ratio ----
with np.errstate(invalid='ignore', divide='ignore'):
    geo['cell_to_nucleus_ratio'] = np.where(
        geo['nucleus_area'] > 0,
        geo['cell_boundary_area'] / geo['nucleus_area'],
        np.nan,
    )

_n_mapped = geo['predicted_annotation'].notna().sum()
print(f"  {_n_mapped:,}/{len(geo):,} geometry rows matched to a cell type")
_ns = geo['is_split'].value_counts()
print(f"  not-split: {_ns.get(False, 0):,}   split: {_ns.get(True, 0):,}")

# Core metrics shown in the 2x2 grids.
CORE_GEOMETRY_METRICS = {
    'nucleus_area':                'Nucleus area',
    'cell_boundary_area':          'Cell area',
    'nucleus_aspect_ratio':        'Nucleus aspect ratio',
    'cell_boundary_aspect_ratio':  'Cell aspect ratio',
}
# Standalone metric.
RATIO_METRIC = {'cell_to_nucleus_ratio': 'Cell-to-nucleus area ratio'}
# Union — used by the summary table.
GEOMETRY_METRICS = {**CORE_GEOMETRY_METRICS, **RATIO_METRIC}

SPLIT_COLORS = {True: '#9467bd', False: '#bdbdbd'}
SPLIT_LABELS = {True: 'Split', False: 'Not split'}

# %%
# =============================================================================
# (11) Aggregate geometry: box plots, split vs. non-split
# =============================================================================

def aggregate_geometry_figure(geo, metrics, ncols=2, figsize=None,
                               label_as_ylabel=False,
                               bracket_height_pt=5, text_pad_pt=3.0,
                               asterisk_drop_pt=2.5, bracket_fontsize=8):
    n_metrics = len(metrics)
    n_rows = (n_metrics + ncols - 1) // ncols
    if figsize is None:
        figsize = (3.6 * ncols, 3.6 * n_rows)

    fig, axes = plt.subplots(n_rows, ncols, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    for ax_idx, (col, label) in enumerate(metrics.items()):
        ax = axes[ax_idx]
        valid = geo.dropna(subset=[col])

        if valid.empty:
            ax.text(0.5, 0.5, f"{label}\n(no data)", transform=ax.transAxes,
                    ha='center', va='center', fontsize=8, color='tab:gray')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            continue

        groups = [False, True]
        data = [valid[valid['is_split'] == s][col].values for s in groups]

        bp = ax.boxplot(
            data, positions=[0, 1], widths=0.5,
            patch_artist=True, showfliers=False,
            medianprops=dict(color='black', linewidth=1.2),
            boxprops=dict(linewidth=0.6),
            whiskerprops=dict(linewidth=0.6),
            capprops=dict(linewidth=0.6),
        )
        for i, patch in enumerate(bp['boxes']):
            patch.set_facecolor(SPLIT_COLORS[groups[i]])
            patch.set_alpha(0.85)
            patch.set_edgecolor('black')

        # Mann-Whitney bracket (split > non-split); stars only.
        _, _, pval = _mannwhitney(data[1], data[0], alternative='greater')
        stars, star_color = _p_to_stars(pval)

        y_cap = max(max(line.get_ydata()) for line in bp['caps'])
        y_max = y_cap * 1.28
        ax.set_ylim(bottom=0, top=y_max)

        fig.canvas.draw()
        fig_height_in = fig.get_size_inches()[1]
        ax_height_pt = fig_height_in * 72 * ax.get_position().height
        data_range = y_max
        h = (bracket_height_pt / ax_height_pt) * data_range
        pad = (text_pad_pt / ax_height_pt) * data_range
        adrop = (asterisk_drop_pt / ax_height_pt) * data_range
        cur_pad = pad - (adrop if '*' in stars else 0)

        y_brk = y_cap + h
        ax.plot([0, 0, 1, 1], [y_brk, y_brk + h, y_brk + h, y_brk],
                lw=0.9, color='k')
        ax.text(0.5, y_brk + h + cur_pad, stars,
                ha='center', va='bottom', fontsize=bracket_fontsize,
                color=star_color)

        ax.set_xticks([0, 1])
        ax.set_xticklabels([
            f"Not split\n(n={len(data[0]):,})",
            f"Split\n(n={len(data[1]):,})",
        ], fontsize=7)
        if label_as_ylabel:
            ax.set_ylabel(label, fontsize=8.5)
        else:
            ax.set_title(label, fontsize=8.5, pad=4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', alpha=0.2, lw=0.4)

    for ax_idx in range(n_metrics, len(axes)):
        axes[ax_idx].set_visible(False)

    fig.tight_layout()
    return fig


# Core 4 metrics as a 2x2 grid.
fig = aggregate_geometry_figure(geo, CORE_GEOMETRY_METRICS, ncols=2)
_save(fig, f"fig_geometry_aggregate_{CANCER}")
show_figures()

# Cell-to-nucleus ratio as a standalone figure (label on the y-axis).
fig = aggregate_geometry_figure(geo, RATIO_METRIC, ncols=1,
                                 figsize=(3.4, 3.8), label_as_ylabel=True)
_save(fig, f"fig_geometry_aggregate_ratio_{CANCER}")
show_figures()

# %% [markdown]
# ## Geometry by cell type — split vs. non-split (cell:nucleus ratio = Fig. 3h)
#
# Same geometry metrics, stratified by the scref classifier's predicted cell type
# for each platform-segmentation parent. Cell types with fewer than `MIN_CELLS_PER_CELLTYPE` cells
# in **either** the split or non-split group are excluded. U-shaped brackets show
# one-sided Mann-Whitney results (split > non-split). The cell-to-nucleus ratio
# is again broken out as a standalone figure.

# %%
# =============================================================================
# (12) Per-cell-type geometry: grouped bars + bootstrap CI + U-brackets
# =============================================================================

N_BOOT_GEO = 1000
MIN_CELLS_GEO = MIN_CELLS_PER_CELLTYPE


def _bootstrap_median_ci_geo(values, n_boot=N_BOOT_GEO, ci=0.95, rng=None):
    rng = rng if rng is not None else np.random.default_rng(42)
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    n = len(v)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        boots[i] = np.median(v[rng.integers(0, n, size=n)])
    lo = float(np.percentile(boots, 100 * (1 - ci) / 2))
    hi = float(np.percentile(boots, 100 * (1 + ci) / 2))
    return float(np.median(v)), lo, hi


def _qualifying_cell_types(geo, col, min_cells=MIN_CELLS_GEO):
    '''Return cell types with >= min_cells in BOTH split and non-split groups,
    sorted by total count descending.'''
    valid = geo.dropna(subset=[col, 'predicted_annotation'])
    counts = (
        valid.groupby(['predicted_annotation', 'is_split']).size()
        .unstack(fill_value=0)
    )
    for s in [True, False]:
        if s not in counts.columns:
            counts[s] = 0
    qualifying = counts[(counts[True] >= min_cells)
                        & (counts[False] >= min_cells)]
    total = qualifying.sum(axis=1).sort_values(ascending=False)
    return total.index.tolist()


def per_celltype_geometry_figure(
        geo, metrics, ncols=2, figsize=None, label_as_ylabel=False,
        bar_width=0.38, bar_pad=0.04, group_gap=0.30,
        bracket_height_pt=5, step_pt=14,
        text_pad_pt=3.5, asterisk_drop_pt=2.5,
        bracket_fontsize=8, n_boot=N_BOOT_GEO,
        sort_by='count'):
    n_metrics = len(metrics)
    n_rows = (n_metrics + ncols - 1) // ncols

    # Shared cell-type ordering from the first metric with data.
    order = None
    for col in metrics:
        cand = _qualifying_cell_types(geo, col)
        if cand:
            order = cand
            break
    if order is None:
        print("  !! no cell types qualify for any geometry metric")
        return None

    # Optional: sort by the split group's median value (descending).
    if sort_by == 'split_median':
        first_col = list(metrics.keys())[0]
        valid_sort = geo.dropna(subset=[first_col, 'predicted_annotation'])
        split_medians = (
            valid_sort[valid_sort['is_split'] == True]
            .groupby('predicted_annotation')[first_col]
            .median()
        )
        order = [ct for ct in sorted(order,
                    key=lambda ct: split_medians.get(ct, 0),
                    reverse=True)]

    n_ct = len(order)
    if figsize is None:
        width_per_panel = max(5.0, 0.5 * n_ct + 1.5)
        figsize = (width_per_panel * ncols, 3.4 * n_rows)

    fig, axes = plt.subplots(n_rows, ncols, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()
    rng = np.random.default_rng(42)
    split_groups = [False, True]

    for ax_idx, (col, label) in enumerate(metrics.items()):
        ax = axes_flat[ax_idx]
        valid = geo.dropna(subset=[col, 'predicted_annotation'])

        if valid.empty:
            ax.text(0.5, 0.5, f"{label}\n(no data)", transform=ax.transAxes,
                    ha='center', va='center', fontsize=8, color='tab:gray')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            continue

        ct_order = _qualifying_cell_types(geo, col)
        ct_order_here = [ct for ct in order if ct in ct_order]
        if not ct_order_here:
            ax.text(0.5, 0.5, f"{label}\n(no qualifying types)",
                    transform=ax.transAxes,
                    ha='center', va='center', fontsize=8, color='tab:gray')
            ax.set_xticks([]); ax.set_yticks([])
            continue

        offset = 0.0
        x_ticks, pos_lookup, stats_dict, raw_values = [], {}, {}, {}

        for ct in ct_order_here:
            pos_group = []
            for is_split in split_groups:
                x_pos = offset + bar_width
                pos_group.append(x_pos)
                pos_lookup[ct, is_split] = x_pos
                offset += bar_width + bar_pad

                vals = valid[(valid['predicted_annotation'] == ct)
                             & (valid['is_split'] == is_split)][col].values
                center, lo, hi = _bootstrap_median_ci_geo(vals, rng=rng)
                stats_dict[ct, is_split] = {
                    'center': center, 'ci_lo': lo, 'ci_hi': hi, 'n': len(vals),
                }
                raw_values[ct, is_split] = vals

                ax.bar(x_pos, center, width=bar_width,
                       facecolor=SPLIT_COLORS[is_split],
                       edgecolor='black', linewidth=0.6, zorder=2,
                       label=(SPLIT_LABELS[is_split]
                              if ax_idx == 0 and ct == ct_order_here[0]
                              else None))
                yerr_lo = center - lo if pd.notna(lo) else 0
                yerr_hi = hi - center if pd.notna(hi) else 0
                ax.errorbar(x_pos, center, yerr=[[yerr_lo], [yerr_hi]],
                            fmt='none', ecolor='black', elinewidth=0.8,
                            capsize=2.0, capthick=0.8, zorder=3)

            x_ticks.append(np.mean(pos_group))
            offset += group_gap

        ax.set_xticks(x_ticks)
        ax.set_xticklabels(ct_order_here, rotation=35, ha='right',
                           rotation_mode='anchor')

        if stats_dict:
            top = max(s['ci_hi'] for s in stats_dict.values()
                      if pd.notna(s['ci_hi']))
            y_max = top * 1.35
        else:
            y_max = 1.0
        ax.set_ylim(0.0, y_max)

        fig.canvas.draw()
        fig_height_in = fig.get_size_inches()[1]
        ax_height_pt = fig_height_in * 72 * ax.get_position().height
        data_range = y_max
        h = (bracket_height_pt / ax_height_pt) * data_range
        step = (step_pt / ax_height_pt) * data_range
        pad = (text_pad_pt / ax_height_pt) * data_range
        adrop = (asterisk_drop_pt / ax_height_pt) * data_range

        tests = []
        for ct in ct_order_here:
            x1 = pos_lookup[ct, False]
            x2 = pos_lookup[ct, True]
            y_base = max(
                stats_dict[ct, False]['ci_hi'] if pd.notna(stats_dict[ct, False]['ci_hi']) else 0,
                stats_dict[ct, True]['ci_hi']  if pd.notna(stats_dict[ct, True]['ci_hi'])  else 0,
            ) + step * 0.4

            _, _, pval = _mannwhitney(raw_values[ct, True],
                                       raw_values[ct, False],
                                       alternative='greater')
            stars, star_color = _p_to_stars(pval)
            tests.append({'cell_type': ct, 'group': 'split', 'vs': 'not split',
                          'test': 'one-sided Mann-Whitney U (greater)',
                          'p': pval, 'label': stars, 'label_color': star_color})
            cur_pad = pad - (adrop if '*' in stars else 0)

            ax.plot([x1, x1, x2, x2],
                    [y_base, y_base + h, y_base + h, y_base],
                    lw=0.9, color='k')
            ax.text((x1 + x2) / 2, y_base + h + cur_pad, stars,
                    ha='center', va='bottom', color=star_color,
                    fontsize=bracket_fontsize)

        attach_data(fig, pd.DataFrame(
            [{'cell_type': ct, 'is_split': s, col: x}
             for (ct, s), vals in raw_values.items() for x in vals]), f'{col}_per_cell')
        attach_data(fig, pd.DataFrame(
            [{'cell_type': ct, 'is_split': s, **st} for (ct, s), st in stats_dict.items()]),
            f'{col}_bars')
        attach_data(fig, pd.DataFrame(tests), f'{col}_tests')
        if label_as_ylabel:
            ax.set_ylabel(label)
        else:
            ax.set_title(label, pad=4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', alpha=0.2, lw=0.4, zorder=1)

    for ax_idx in range(n_metrics, len(axes_flat)):
        axes_flat[ax_idx].set_visible(False)

    top_frac = _top_legend(fig, [mpatches.Patch(facecolor=SPLIT_COLORS[g], edgecolor='black',
                                                linewidth=0.6, label=SPLIT_LABELS[g])
                                 for g in split_groups])
    fig.tight_layout(rect=(0, 0, 1, 1 - top_frac))
    return fig


# Core 4 metrics as a 2x2 grid.
fig = per_celltype_geometry_figure(geo, CORE_GEOMETRY_METRICS, ncols=2)
if fig is not None:
    _save(fig, f"fig_geometry_by_celltype_{CANCER}")
    show_figures()

# Cell-to-nucleus ratio as a standalone figure (label on the y-axis).
name = f"fig_geometry_by_celltype_ratio_{CANCER}"
with panel_type(name):
    fig = per_celltype_geometry_figure(geo, RATIO_METRIC, ncols=1,
                                        label_as_ylabel=True,
                                        sort_by='split_median',
                                        figsize=panel_figsize(name))
    if fig is not None:
        _save(fig, name)
show_figures()

# %% [markdown]
# ### Geometry summary table
#
# Tabular companion to the per-cell-type figures: median(split), median(not-split),
# Mann-Whitney p-value, and group counts for every (cell type, metric) pair.

# %%
# =============================================================================
# (13) Geometry summary table: per-cell-type medians + Mann-Whitney p-values
# =============================================================================

def geometry_summary_table(geo, metrics=None, min_cells=MIN_CELLS_GEO):
    if metrics is None:
        metrics = GEOMETRY_METRICS
    rows = []
    for col, label in metrics.items():
        valid = geo.dropna(subset=[col, 'predicted_annotation'])
        ct_order = _qualifying_cell_types(geo, col, min_cells=min_cells)
        for ct in ct_order:
            split_v = valid[(valid['predicted_annotation'] == ct)
                            & (valid['is_split'])][col].values
            nonsplit_v = valid[(valid['predicted_annotation'] == ct)
                               & (~valid['is_split'])][col].values
            _, _, pval = _mannwhitney(split_v, nonsplit_v,
                                       alternative='greater')
            stars, _ = _p_to_stars(pval)
            rows.append({
                'metric':            label,
                'cell_type':         ct,
                'n_split':           len(split_v),
                'n_not_split':       len(nonsplit_v),
                'median_split':      float(np.median(split_v)),
                'median_not_split':  float(np.median(nonsplit_v)),
                'p_value':           pval,
                'significance':      stars,
            })
    return pd.DataFrame(rows)


geo_table = geometry_summary_table(geo)
print(f"Geometry summary: {len(geo_table)} (cell_type x metric) rows")
print(geo_table.to_string(formatters={
    'median_split':     '{:.2f}'.format,
    'median_not_split': '{:.2f}'.format,
    'p_value':          '{:.2e}'.format,
}))

# %% [markdown]
# ---
# # Part 2 — Type pairs of split daughters vs. touching neighbours

# %% [markdown]
# ## Load
#
# `split_neighborhood_pairs` / `split_neighborhood_enrichment` with
# `typing_source=TYPING_SOURCE`. The enrichment table is one row per type-pair
# with observed daughter-pair count, expected count under the touching-null
# model, and the two component types.

# %%
# =============================================================================
# (1) Load — the EBB&Flow-typed (ebbflow_anchored) null drawn in Fig. 3i
# =============================================================================

print(f"Loading split-neighborhood analyses for {CANCER} ({HEADLINE_VERSION}), "
      f"typing_source={TYPING_SOURCE!r}...")

_load_kw = dict(
    cancer=CANCER, version=HEADLINE_VERSION,
    min_split_fraction=MIN_SPLIT_FRACTION,
    min_daughter_n_tx=MIN_DAUGHTER_N_TX,
    min_parent_n_tx=MIN_PARENT_N_TX,
    min_daughters=MIN_DAUGHTERS_PER_PARENT,
    touch_slack=TOUCH_SLACK,
    centroid_prune_radius=CENTROID_PRUNE_RADIUS,
    min_pair_count=MIN_PAIR_COUNT,
    typing_source=TYPING_SOURCE,
    recompute=False,
)
pairs_df = split_neighborhood_pairs(**_load_kw)
enrich_df = split_neighborhood_enrichment(**_load_kw)

daughter_pairs = pairs_df[pairs_df['pair_source'] == 'daughter']
null_pairs     = pairs_df[pairs_df['pair_source'] == 'touching_null']

print(f"  daughter pairs:      {len(daughter_pairs):,}")
print(f"  touching-null pairs: {len(null_pairs):,}")
print(f"  enrichment type-pairs: {len(enrich_df):,}")
print(f"  split families represented: "
      f"{daughter_pairs['parent_cell_id'].nunique():,}")

# %% [markdown]
# ## Observed vs. expected type-pair counts (Fig. 3i)
#
# For each cell-type pair, the **expected** count is what the touching-null
# model predicts (`total daughter pairs × that pair's share of touching-null
# pairs`); the **observed** count is how often EBB&Flow's split daughters
# actually form that pair. Points on the diagonal occur exactly as the
# touching-null predicts.
#
# The panel shows the *closeness* to the diagonal (Spearman rho, annotated
# in-panel), i.e. whether daughter type-pairs track touching cell pairs. It does
# not by itself show that the daughters are two distinct cells.
#
# **Marker encoding.**
# - *Colour* — each type-pair marker is a disc split into two half-discs, one
#   per coarse class of the two cell types (six coarse classes; see
#   `COARSE_MAP`). A same-coarse pair renders as a single solid disc.
# - *Size* — marker **area** is proportional to the number of daughter pairs of
#   that type-pair (`n_daughter_pairs`). The size legend gives reference
#   circles at round counts.

# %%
# =============================================================================
# (2) Fig. 3i — observed vs. expected, coarse-type half-markers
# =============================================================================

sc = enrich_df[(enrich_df['n_daughter_pairs'] > 0)
               & (enrich_df['expected'] > 0)
               & np.isfinite(enrich_df['expected'])].copy()
sc['coarse_a'] = sc['type_a'].map(_coarse)
sc['coarse_b'] = sc['type_b'].map(_coarse)

# --- marker size: UNIFORM ---
# The y-axis already encodes the observed pair count, so scaling marker area
# by count was redundant. A single fixed marker size is used instead: it
# removes the overlap artifacts that large markers produced, keeps every
# marker inside the axes, and lets colour (the only non-redundant channel)
# read cleanly. MARKER_AREA is display-only.
MARKER_AREA = 90.0          # scatter `s`, points^2 — uniform for all pairs

# --- half-disc marker paths (proper marker space, scale/save-safe) ---
# A type-pair is drawn as two semicircles: LEFT half coloured by coarse_a,
# RIGHT half by coarse_b. Each half is a unit-radius semicircle Path passed
# to scatter as a custom marker, so it lives in marker coordinates and
# scales/saves correctly.
def _half_disc(side):
    """Unit semicircle Path. side='left' -> 90..270 deg, 'right' -> -90..90."""
    if side == 'left':
        theta = np.linspace(np.pi / 2, 3 * np.pi / 2, 60)
    else:
        theta = np.linspace(-np.pi / 2, np.pi / 2, 60)
    pts = np.column_stack([np.cos(theta), np.sin(theta)])
    pts = np.vstack([pts, pts[0]])          # close the arc through centre
    return mpl.path.Path(pts)

_LEFT_MARKER = _half_disc('left')
_RIGHT_MARKER = _half_disc('right')

col_a = [COARSE_COLOR.get(c, '#999999') for c in sc['coarse_a']]
col_b = [COARSE_COLOR.get(c, '#999999') for c in sc['coarse_b']]

name = f"fig3_observed_vs_expected_{CANCER}"
with panel_type(name):
    fig, ax = plt.subplots(figsize=panel_figsize(name, (5.8, 5.6)))

    # axis limits: pad generously beyond the data so no uniform marker touches
    # the frame (a marker is drawn at the data point; padding the limits keeps
    # its drawn extent clear of the spines).
    data_lo = min(sc['expected'].min(), sc['n_daughter_pairs'].min())
    data_hi = max(sc['expected'].max(), sc['n_daughter_pairs'].max())
    lim_lo = data_lo / 2.0
    lim_hi = data_hi * 2.0
    ident_line, = ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], ls='--',
            color='0.35', lw=0.9, zorder=1, label='Identity')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(lim_lo, lim_hi); ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect('equal')

    # Draw each type-pair as ONE unit: its left half then its right half, with
    # a per-marker zorder. Two global scatter calls (all lefts, then all rights)
    # would interleave -- a neighbour's left half paints on top of this marker's
    # right half, visually tearing markers in half where they overlap. Drawing
    # both halves of one marker consecutively keeps each marker a coherent disc
    # at a single depth. Points are drawn largest-count first so smaller-count
    # markers land on top and are not hidden.
    _order = np.argsort(-sc['n_daughter_pairs'].values)   # descending
    _xv = sc['expected'].values
    _yv = sc['n_daughter_pairs'].values
    for rank, idx in enumerate(_order):
        z = 3 + rank * 1e-3        # strictly increasing -> stable paint order
        ax.scatter([_xv[idx]], [_yv[idx]], s=MARKER_AREA, marker=_LEFT_MARKER,
                   facecolors=[col_a[idx]], edgecolors='black',
                   linewidths=0.4, alpha=0.95, zorder=z)
        ax.scatter([_xv[idx]], [_yv[idx]], s=MARKER_AREA, marker=_RIGHT_MARKER,
                   facecolors=[col_b[idx]], edgecolors='black',
                   linewidths=0.4, alpha=0.95, zorder=z)

    # --- OLS fit in log-log space (axes are both log) ---
    # Fit log10(observed) ~ log10(expected); draw the fitted line back in linear
    # data coordinates across the visible x-range.
    _lx = np.log10(sc['expected'].values)
    _ly = np.log10(sc['n_daughter_pairs'].values)
    _ols = stats.linregress(_lx, _ly)
    _xfit = np.array([lim_lo, lim_hi])
    _yfit = 10.0 ** (_ols.intercept + _ols.slope * np.log10(_xfit))
    ols_line, = ax.plot(_xfit, _yfit, ls='-', color="#534AB7", lw=1.4,
            zorder=2, label='OLS fit')

    ax.set_xlabel('Expected pairs  (Touching cells)')
    ax.set_ylabel('Observed pairs\n(EBB&Flow splits)')
    # ax.set_title(f'Daughter type-pairs track genuinely-touching pairs\n'
    #              f'{CANCER} ({HEADLINE_VERSION})')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Spearman rho in-panel. Placed top-left, clear of the
    # upper-right cloud of points.
    rho, _ = stats_spearman(sc['expected'].values, sc['n_daughter_pairs'].values)
    ax.text(0.05, 0.95, f'Spearman $\\rho$ = {rho:.2f}', transform=ax.transAxes,
            va='top', ha='left', fontsize=page_pt('label'))

    # --- colour legend: six coarse classes (lower right, clear of the cloud) ---
    colour_handles = [mpatches.Patch(facecolor=COARSE_COLOR[c], edgecolor='black',
                                     linewidth=0.4, label=c)
                      for c in COARSE_ORDER]

    # Class legend in a column right of the axes, clear of the points.
    # It is the axes' own legend so the layout makes room for it; the
    # reference-line legend inside the axes is added as an extra artist.
    line_legend = ax.legend(handles=[ident_line, ols_line], loc='upper left',
                            bbox_to_anchor=(0.05, 0.88), frameon=False, handlelength=1.8)
    ax.add_artist(line_legend)
    ax.legend(handles=colour_handles, loc='center left', bbox_to_anchor=(1.03, 0.5),
              frameon=False, handlelength=1.0, handletextpad=0.4, borderaxespad=0)
    fig.patch.set_alpha(0.0)
    fig.tight_layout()
    attach_data(fig, sc[['type_a', 'type_b', 'coarse_a', 'coarse_b', 'expected', 'n_daughter_pairs']]
                .rename(columns={'expected': 'expected_pairs_touching_cells',
                                 'n_daughter_pairs': 'observed_pairs_ebbf_splits'}), 'pairs')
    attach_data(fig, pd.DataFrame([{'fit': 'OLS of log10(observed) on log10(expected)',
                                    'slope': _ols.slope, 'intercept': _ols.intercept,
                                    'r': _ols.rvalue, 'p': _ols.pvalue, 'n': len(sc)}]), 'ols_fit')
    _save(fig, name)
show_figures()

print(f"Spearman rho (observed vs expected, n={len(sc)} type-pairs): "
      f"{rho:.3f}")

# %% [markdown]
# ## Extra: type-pair distribution — split daughters vs. touching null (not in the paper)
#
# The two distributions side by side. They are broadly similar (consistent with
# the Fig. 3i scatter's high Spearman rho) but not identical — as expected,
# since touching and undersegmentation are different processes. No equality
# test is applied; the panel is descriptive.

# %%
# =============================================================================
# (S1) Type-pair distribution: split daughters vs. touching-null
# =============================================================================

d_freq = daughter_pairs['type_pair'].value_counts(normalize=True).rename('daughter')
n_freq = null_pairs['type_pair'].value_counts(normalize=True).rename('null')
freq = pd.concat([d_freq, n_freq], axis=1).fillna(0.0)
freq['combined'] = freq['daughter'] + freq['null']
freq_top = freq.sort_values('combined', ascending=False).head(18)

fig, ax = plt.subplots(figsize=(7.0, 4.6))
y = np.arange(len(freq_top)); h = 0.38
ax.barh(y + h/2, freq_top['daughter'].values, height=h,
        color='#9467bd', edgecolor='black', linewidth=0.3,
        label='EBB&Flow split pairs')
ax.barh(y - h/2, freq_top['null'].values, height=h,
        color='#1f77b4', edgecolor='black', linewidth=0.3,
        label='Touching null')
ax.set_yticks(y); ax.set_yticklabels(freq_top.index, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel('Fraction of pairs')
ax.set_title('Type-pair distribution: EBB&Flow splits vs. touching null')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='0.7')
fig.tight_layout()
_save(fig, f"figS1_type_pair_distribution_{CANCER}")
show_figures()

# %% [markdown]
# ## Extra: touching-null QC (not in the paper)
#
# Left: boundary-distance distribution of touching-null pairs — should pile
# near 0 and cut off at `TOUCH_SLACK`. Right: same- vs different-type
# composition of both sources.

# %%
# =============================================================================
# (S2) Touching-null QC
# =============================================================================

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))

ax = axes[0]
bd = null_pairs['boundary_distance'].dropna().values
if len(bd):
    ax.hist(bd, bins=40, color='#1f77b4', alpha=0.85,
            edgecolor='black', linewidth=0.3)
ax.axvline(TOUCH_SLACK, color='#c62828', lw=1.0, ls='--',
           label=f'touch_slack = {TOUCH_SLACK}')
ax.set_xlabel('Boundary-to-boundary distance (microns)')
ax.set_ylabel('Touching-null pair count')
ax.set_title('Touching-null boundary distances')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='0.7')

ax = axes[1]
same_frac = [float(null_pairs['same_type'].mean()),
             float(daughter_pairs['same_type'].mean())]
diff_frac = [1 - s for s in same_frac]
x = np.arange(2)
ax.bar(x, same_frac, width=0.55, color='#bbbbbb', edgecolor='black',
       linewidth=0.4, label='same-type pair')
ax.bar(x, diff_frac, width=0.55, bottom=same_frac, color='#9467bd',
       edgecolor='black', linewidth=0.4, label='different-type pair')
ax.set_xticks(x); ax.set_xticklabels(['touching\nnull', 'EBB&Flow\nsplits'])
ax.set_ylabel('Fraction of pairs'); ax.set_ylim(0, 1)
ax.set_title('Same- vs. different-type composition')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='0.7')
for xi, (s, d) in enumerate(zip(same_frac, diff_frac)):
    ax.text(xi, s/2, f'{s:.0%}', ha='center', va='center', fontsize=7)
    ax.text(xi, s + d/2, f'{d:.0%}', ha='center', va='center', fontsize=7,
            color='white')
fig.tight_layout()
_save(fig, f"figS2_touching_null_qc_{CANCER}")
show_figures()

# %% [markdown]
# ## Extra: null-typing robustness — EBB&Flow-typed vs. platform-segmentation-typed null (not in the paper)
#
# The Fig. 3i null types its cells with EBB&Flow's anchored-cell assignments.
# This panel cross-checks against the fully independent platform-segmentation-typed null (platform-segmentation
# geometry, platform-segmentation cells, platform-segmentation transcripts, platform-segmentation types). Both nulls are restricted to
# the shared set of platform-segmentation cells typeable both ways, so the two columns differ only
# in the type labels. A tight diagonal means the Fig. 3i result does not
# depend on the typing choice.

# %%
# =============================================================================
# (S3) Null-typing robustness: ebbflow_anchored vs platform segmentation
# =============================================================================

_common = dict(
    cancer=CANCER, version=HEADLINE_VERSION,
    min_split_fraction=MIN_SPLIT_FRACTION,
    min_daughter_n_tx=MIN_DAUGHTER_N_TX,
    min_parent_n_tx=MIN_PARENT_N_TX,
    min_daughters=MIN_DAUGHTERS_PER_PARENT,
    touch_slack=TOUCH_SLACK, centroid_prune_radius=CENTROID_PRUNE_RADIUS,
    min_pair_count=MIN_PAIR_COUNT, recompute=False,
)
pairs_ebf = split_neighborhood_pairs(typing_source='ebbflow_anchored', **_common)
pairs_mm  = split_neighborhood_pairs(typing_source='mm', **_common)

def _null_cells(pairs):
    n = pairs[pairs['pair_source'] == 'touching_null']
    return set(n['cell_id_a']).union(n['cell_id_b'])

shared = _null_cells(pairs_ebf) & _null_cells(pairs_mm)
print(f"shared typed null cells: {len(shared):,}")

def _enr_shared(pairs, shared):
    d = pairs[pairs['pair_source'] == 'daughter'].dropna(subset=['type_pair'])
    n = pairs[pairs['pair_source'] == 'touching_null']
    n = n[n['cell_id_a'].isin(shared) & n['cell_id_b'].isin(shared)]
    n = n.dropna(subset=['type_pair'])
    dc = d.groupby('type_pair').size()
    nc = n.groupby('type_pair').size()
    total_d, total_n = int(dc.sum()), int(nc.sum())
    idx = dc.index.union(nc.index)
    out = pd.DataFrame(index=idx)
    out['obs'] = dc.reindex(idx).fillna(0)
    out['exp'] = total_d * (nc.reindex(idx).fillna(0) / total_n)
    return out

e_ebf = _enr_shared(pairs_ebf, shared)
e_mm  = _enr_shared(pairs_mm, shared)
cmp = pd.DataFrame({'ebf': e_ebf['obs'], 'mm': e_mm['obs']})
cmp = cmp[(cmp['ebf'] > 0) & (cmp['mm'] > 0)]

fig, ax = plt.subplots(figsize=(5.0, 4.8))
ax.scatter(cmp['mm'], cmp['ebf'], s=26, color='#1f77b4', alpha=0.8,
           edgecolor='black', linewidth=0.4)
lo, hi = 0.7, max(cmp.max()) * 1.3
ax.plot([lo, hi], [lo, hi], ls='--', color='0.35', lw=0.9)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
ax.set_xlabel('Observed pairs — Platform segmentation-typed null (independent)')
ax.set_ylabel('Observed pairs — EBB&Flow-typed null (headline)')
ax.set_title('Null-typing robustness')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
rho, _ = stats_spearman(cmp['mm'].values, cmp['ebf'].values)
ax.text(0.04, 0.96, f'Spearman $\\rho$ = {rho:.2f}', transform=ax.transAxes,
        va='top', ha='left', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor='0.7', linewidth=0.6))
fig.tight_layout()
_save(fig, f"figS3_null_typing_robustness_{CANCER}")
show_figures()
print(f"Spearman rho (MM vs EBB&Flow-typed null): {rho:.3f}")

# %% [markdown]
# ## Export enrichment table

# %%
# =============================================================================
# (S4) Export
# =============================================================================

out_csv = SUPP_DIR / f"enrichment_table_{CANCER}.csv"
enrich_df.sort_values('n_daughter_pairs', ascending=False).to_csv(
    out_csv, index=False)
print(f"  wrote {out_csv}")

# %% [markdown]
# ---
# # Part 3 — Reference-anchored split embedding

# %% [markdown]
# ## 2. Build the context
#
# `SplitEmbeddingContext.build_standalone` does the setup once:
#
# 1. Loads the split families (defines both the parent set and the daughter set).
# 2. Loads **platform segmentation**, subsets to exactly the family `parent_cell_id`s.
# 3. Loads EBB&Flow (split/denovo included), subsets to the family daughters.
# 4. Types every cell with the scref classifier (`predicted_annotation`) — a per-cell label only; **no reference embedding is fit**. Pass `annotate=False` to skip the classifier entirely.
# 5. Classifies each family **cross-type** vs **same-type** (lateral split of two like cells — both daughters correctly get the same predicted type).
#
# Each population's UMAP is fit later, independently, inside `render_separate_umaps` (section 3). The `split_cell_families` table is cached on disk.

# %%
print(f'Building standalone SplitEmbeddingContext for {CANCER}/{HEADLINE_VERSION}...')
ctx = SplitEmbeddingContext.build_standalone(
    cancer=CANCER,
    version=HEADLINE_VERSION,
    annotation_col=ANNOTATION_COL,
    scrna_reference=SCRNA_REFERENCE,
    min_split_fraction=MIN_SPLIT_FRACTION,
    min_daughter_n_tx=MIN_DAUGHTER_N_TX,
    min_parent_n_tx=MIN_PARENT_N_TX,
    min_daughters=MIN_DAUGHTERS_PER_PARENT,
)

print()
print(f'  classifier ref: {ctx.scrna_reference}  (cell-type labels only; no reference embedding)')
print(f'  split parents : {ctx.n_parents:,}  (from MM Segmentation)')
print(f'  daughters     : {ctx.n_daughters:,}  (from EBB&Flow {HEADLINE_VERSION})')

kinds = ctx.daughter_adata.obs['split_kind'].value_counts()
print(f'  split kinds   : ' + ', '.join(f'{k}={v:,}' for k, v in kinds.items()))

# A de novo daughter can be a daughter of >1 platform-segmentation parent (it captures
# >= min_split_fraction of each parent's tx independently). Such a cell
# is one point in the embedding but several family memberships.
shared = (ctx.daughter_adata.obs['n_parents_for_daughter'] > 1).sum()
print(f'  shared cells  : {shared:,} daughter cells claimed by >1 parent')

# %% [markdown]
# ## 3. Separate-UMAP landscape — parents vs. daughters by cell type (fine = Fig. 3n)
#
# The descriptive panel: an **independent** UMAP of the platform-segmentation parents (left) and the EBB&Flow daughters (right) — the cell-type landscape before vs. after splitting.
#
# Two versions are rendered, sharing the *same fitted UMAP coordinates* (the embedding is fit once, then drawn twice):
#
# - **fine** — coloured by the 13 logreg predicted types, using a 13-colour de-collided palette.
# - **coarse** — the 13 types collapsed onto a 7-class scheme (Epithelial / Fibroblast / SMC / Endothelial / Myeloid / Lymphoid / Tumor). Fewer, maximally-separated hues, so the before/after comparison reads without the legend.
#
# Not reference-anchored: the two UMAPs are fit separately and do not share a coordinate frame, so this is a descriptive landscape, not a cross-panel geometric comparison. The quantitative test is the neighbour-label consistency panel (section 4).

# %%
from ebbf_analysis.analyses.split_embedding import render_separate_umaps

# Fit the two independent UMAPs ONCE (fine call), then reuse the
# coordinates for the coarse call so both figures share identical point
# positions and the embedding is not recomputed.
name = 'split_separate_umaps_cervical_atera_fine'
with panel_type(name):
    fig_fine, umaps = render_separate_umaps(
        ctx,
        color_by='fine',
        panel_size_in=panel_figsize(name)[1],
        point_size=2.5,
        alpha=0.6,
        save_path=None,
        save_png=False,
    )
    _save(fig_fine, name)
show_figures()

fig_coarse, _ = render_separate_umaps(
    ctx,
    color_by='coarse',
    point_size=2.5,
    alpha=0.6,
    _cached_umaps=umaps,          # reuse the coordinates fit above
    save_path=None,
    save_png=False,
)
save(fig_coarse, 'split_separate_umaps_cervical_atera_coarse', bbox_inches='tight', dpi=300)
show_figures()

# %% [markdown]
# ## 4. Neighbour-label consistency — quantitative companion to §3 (UMAP / fine = Fig. 3o)
#
# For each cell, take its **k nearest neighbours** in a chosen coordinate space and ask: what fraction share the cell's own logreg-predicted type? Call this **`neighbor_label_consistency`** — not "purity," since the latter implies ground truth and we only have a classifier's prediction. The quantity: whether cells that are close in expression space get assigned the same type more often after splitting than before.
#
# Four bar charts span the two choices that affect the result:
#
# |              | **fine (13-class)** | **coarse (7-class)** |
# |--------------|---------------------|----------------------|
# | **PCA**      | Substantive, hardest test. A Macrophage neighbour of a Monocyte cell counts as a *mismatch*. | Substantive, easier. Within-lineage neighbours now match. Companion to the coarse UMAP visual. |
# | **UMAP**     | Visualisation-geometry version of fine. Partly measures 'did UMAP succeed at its job.' | Visualisation-geometry version of coarse. Closest to what a reader sees in the coarse panel in section 3. |
#
# - **PCA vs. UMAP:** PCA carries the full transcriptional variation; UMAP optimises local neighbourhood preservation, so kNN-in-UMAP isn't a fully independent witness. If direction & magnitude survive PCA → UMAP, the picture is corroborated.
# - **fine vs. coarse:** fine is the harder test (within-lineage confusion penalised); coarse matches the granularity of the coarse UMAP in section 3.
#
# Same n_tx bins as Fig. 3a–c. Bootstrap 95% CIs — Wilcoxon p-values underflow at n≈70k and would be uninformative.

# %%
from ebbf_analysis.analyses.split_embedding import (compute_neighbor_label_consistency, render_neighbor_consistency)

# All four calls reuse the SAME PCA + UMAP fits from section 3 (`umaps`)
# — picture and numbers are on consistent geometry, no refitting.

summaries = {}
for space in ('pca', 'umap'):
    for granularity in ('fine', 'coarse'):
        name = f'split_neighbor_consistency_cervical_atera_{space}_{granularity}'
        with panel_type(name):
            fig, summary = render_neighbor_consistency(
                ctx, umaps,
                k=15, space=space, granularity=granularity, n_boot=1000,
                split_daughter_by_kind=False,
                show_values=(space, granularity) == ('umap', 'fine'),
                figsize=panel_figsize(name, (7.0, 3.2)),
                save_path=None,
                save_png=False,
            )
            _save(fig, name)
        show_figures()
        summaries[(space, granularity)] = summary

for (space, granularity), summary in summaries.items():
    print(f'--- {space.upper()} / {granularity} ---')
    print(summary.pivot(index='n_tx_bin', columns='group',
                        values=['mean', 'ci_lo', 'ci_hi', 'n']).round(3).to_string())

# %% [markdown]
# ---
# # Part 4 — Single-example split figures

# %% [markdown]
# ## 2. Build the SplitContext
#
# Heavy lifting (polygon GDF read, metrics parquet read, channel discovery, palette construction) happens once and is shared across every example. Inspect the printed channel labels — the per-example `channels` lists below must match these labels **exactly**.

# %%
print(f'Building SplitContext for {CANCER}/{HEADLINE_VERSION}...')
ctx = SplitContext.build(
    cancer=CANCER,
    version=HEADLINE_VERSION,
    morphology_dir=MORPHOLOGY_DIR,
    pixel_size_um=PIXEL_SIZE_UM,
    min_split_fraction=MIN_SPLIT_FRACTION,
    min_daughter_n_tx=MIN_DAUGHTER_N_TX,
    min_parent_n_tx=MIN_PARENT_N_TX,
    min_daughters=MIN_DAUGHTERS_PER_PARENT,
    # Build the per-cell-type marker gene sets (via
    # analyses.contamination._build_markers) so the stain panel can
    # overlay marker transcripts. This adds one rank_genes_groups pass.
    # The marker sets are built via the SAME path analyses.split_cell
    # uses (_build_markers_maybe_cached) with the same default marker
    # params as compute_all_split_metrics — so this hits the same marker
    # cache and matches the metric strip's marker_tx exactly. Only pass
    # marker_kwargs if you ran compute_all_split_metrics with NON-default
    # marker params; recognised keys: lfc_floor, score_quantile,
    # max_markers, pval_cutoff, min_markers_before_fallback,
    # min_scrna_cells, annotation_col, scrna_reference.
    build_marker_genes=True,
    # marker_kwargs={'lfc_floor': 2.0, 'max_markers': 75},  # only if you overrode
)

print()
print('Available channel labels (use these verbatim in SinglePanelExample.channels):')
for c in ctx.channels:
    print(f'  {c.label!r}')
print()
print(f'  families: {len(ctx.families):,} daughter rows '
      f'({ctx.families["parent_cell_id"].nunique():,} parents)')
print(f'  metrics:  {len(ctx.metrics):,} rows')
if ctx.marker_genes:
    sizes = {ct: len(g) for ct, g in sorted(ctx.marker_genes.items())}
    print(f'  marker gene sets: {len(sizes)} cell types '
          f'(sizes: {sizes})')
else:
    print('  marker gene sets: NONE — marker-tx overlay will be disabled. '
          'See the warning above for why.')

# %% [markdown]
# ## 3. Stain colors & contrast
#
# The composite image panel tints each stain a **fixed** color. The map lives in `ebbf_analysis.figures.qualitative_split._STAIN_COLOR` so it is identical across every figure. If a stain you use is missing, add it to that dict so its color is locked rather than relying on the cycled fallback.
#
# **Contrast.** A faint stain reads dimmer once tinted than it did as grayscale, because a colored pixel carries less perceptual luminance than a gray pixel of the same value — worst for **blue**, so faint DAPI nuclei look washed out in the merge. The fix is a per-channel display **gamma** (`intensity ** gamma`, applied after the percentile clip, before tinting): `gamma < 1` lifts faint signal while leaving bright pixels near 1.0. `_STAIN_GAMMA` sets the defaults — DAPI is lifted to 0.6, every other stain stays at 1.0 (no change). Override per-figure with `render_single_example(..., gamma=...)` (uniform) or `gamma_overrides={label: value}` (per-stain).
#
# The cell-type palette for the transcript panel is `ctx.celltype_palette`, already batch-stable — nothing to configure.

# %%
from ebbf_analysis.figures.qualitative_split import (_STAIN_COLOR, _STAIN_GAMMA, stain_color, stain_gamma)

print('Fixed stain -> color / gamma (composite image panel):')
print(f'  {"channel":32s} {"color":9s} gamma')
for label in (c.label for c in ctx.channels):
    mapped_c = label in _STAIN_COLOR
    mapped_g = label in _STAIN_GAMMA
    note = []
    if not mapped_c:
        note.append('color=fallback')
    if not mapped_g:
        note.append('gamma=default 1.0')
    tag = ('   (' + ', '.join(note) + ')') if note else ''
    print(f'  {label:32s} {stain_color(label):9s} {stain_gamma(label):.2f}{tag}')

# A gamma below 1.0 brightens faint signal; DAPI is lifted by default so
# faint nuclei stay visible once tinted blue. Tune it on one crop in
# section 5 before committing a batch value.

# %% [markdown]
# ## 4. Define the examples
#
# One `SinglePanelExample` per figure. Each carries:
#
# - **`parent_cell_id`** — the platform-segmentation parent of the split family.
# - **`channels`** — stain channels to **composite into the image panel** (in addition to DAPI; DAPI is always included, do **not** list it). Empty list → DAPI only. Each stain gets its fixed color from `_STAIN_COLOR`; the panel draws a small per-stain color key whenever more than one channel is composited.
# - **`row_label`** — short caption (panel letter, or a phrase). Also used as the saved filename stem (`split_example_<label>.pdf`).
# - **`note`** — optional one-line annotation under the label.
# - **`arrow_um`** — optional `(x, y)` in microns; draws a red arrow on the image panel pointing at the feature of interest. Leave `None` until you have eyeballed the crop (section 5 prints crop bboxes to help).
#
# Each example chooses exactly the channels that make *its* case and they are merged into one panel — there is no shared column count, so a DAPI-only example costs nothing extra next to a multi-stain one.

# %%
# Channel labels — must match ctx.channels exactly (see section 2 output).
CH_18S        = '18S rRNA'
CH_ASMA_VIM   = 'αSMA / Vimentin'

examples = [
    # ---- DAPI-evidence group: nucleus visible, platform segmentation drew no boundary -------
    # DAPI alone carries the case; the composite is just the DAPI channel.
    SinglePanelExample(
        parent_cell_id='dkkomnhe-1',
        channels=[],                       # DAPI only
        row_label='a',
        note='Fibroblast → Tumor + Fibroblast',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='feolalgp-1',
        channels=[],
        row_label='b',
        note='Fibroblast → Tumor + Fibroblast',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='fhglndii-1',
        channels=[],
        row_label='c',
        note='Fibroblast → Tumor + Fibroblast',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='lehbpjcd-1',
        channels=[],
        row_label='d',
        note='Fibroblast → Tumor + Fibroblast',
        arrow_um=None,
    ),
    # ---- DAPI-evidence group (cont.): 15 hand-picked cervical_atera -----
    # examples. DAPI-only (channels=[]); row labels continue after the
    # stain group's e/f so the row_label=='e' lookup is unaffected. note follows the platform-segmentation type -> d0 + d1 daughter order.
    SinglePanelExample(
        parent_cell_id='nmehbbom-1',
        channels=[],
        row_label='g',
        note='Endothelial → Endothelial + Fibroblast',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='klodkibo-1',
        channels=[],
        row_label='h',
        note='Endothelial → Tumor + Endothelial',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='ikohjpap-1',
        channels=[],
        row_label='i',
        note='Endothelial → Endothelial + Fibroblast',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='ejefejlp-1',
        channels=[],
        row_label='j',
        note='Endothelial → Endothelial + Plasma',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='mnmahafa-1',
        channels=[],
        row_label='k',
        note='Macrophage → Macrophage + Plasma',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='jiobafbh-1',
        channels=[],
        row_label='l',
        note='Macrophage → Plasma + Macrophage',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='jadhoplo-1',
        channels=[],
        row_label='m',
        note='Macrophage → Tumor + Macrophage',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='imlkdcpm-1',
        channels=[],
        row_label='n',
        note='Macrophage → Fibroblast + Macrophage',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='nkkgmdnd-1',
        channels=[],
        row_label='o',
        note='Fibroblast → Tumor + Fibroblast',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='ipliikkp-1',
        channels=[],
        row_label='p',
        note='Fibroblast → Tumor + CD4T',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='hdnollbo-1',
        channels=[],
        row_label='q',
        note='Fibroblast → Fibroblast + CD4T',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='ofgpfmle-1',
        channels=[],
        row_label='r',
        note='Fibroblast → SMC + Fibroblast',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='ocpobmfb-1',
        channels=[],
        row_label='s',
        note='CD4T → Macrophage + CD4T',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='ocondiki-1',
        channels=[],
        row_label='t',
        note='Fibroblast → Fibroblast + Macrophage',
        arrow_um=None,
    ),
    # SinglePanelExample(
    #     parent_cell_id='kfabllmc-1',
    #     channels=[],
    #     row_label='u',
    #     note='Tumor → Macrophage + Tumor',
    #     arrow_um=None,
    # ),
    # ---- Vibes+stain group: stain corroborates daughter identity --------
    # 18S rRNA (cytoplasmic mass) + αSMA/Vimentin (mesenchymal) are
    # composited with DAPI into a single merge panel.
    SinglePanelExample(
        parent_cell_id='dnmjbiao-1',
        channels=[CH_18S, CH_ASMA_VIM],
        row_label='e',
        note='Fibroblast → Tumor + Macrophage',
        arrow_um=None,
    ),
    SinglePanelExample(
        parent_cell_id='ebbchfpm-1',
        channels=[CH_18S, CH_ASMA_VIM],
        row_label='f',
        note='Fibroblast → Macrophage + Tumor',
        arrow_um=None,
    ),
]

print(f'{len(examples)} examples defined.')
for ex in examples:
    extra = ex.channels if ex.channels else ['(DAPI only)']
    print(f'  {ex.row_label}: {ex.parent_cell_id:14s} channels={extra}')

# %% [markdown]
# ## 4d. Choose a uniform crop window
#
# For a tiled multi-panel manuscript figure every sub-panel must render at an
# identical size, so the text, scale bars and micron scale match across panels.
# `render_single_example` supports this via `fixed_window_um`: when set, every
# crop is an identical square window of that many µm, centred on the parent
# bounding-box centre — instead of the default per-cell padded bbox, which
# varies in size cell to cell.
#
# The cell below measures every parent in `examples` and **recommends** a frozen
# window size: the largest parent's extent plus a margin, rounded up to a clean
# number. Read the printed value, then pass it as an explicit literal to
# `render_single_examples` in section 5.
#
# It is deliberately a *recommendation*, not wired directly into rendering: if
# the recommended value fed rendering automatically, swapping or adding one
# example could silently change the window — and hence resize and rescale every
# panel. A frozen literal in the render call is stable across example-list edits
# during revision; if a future swap introduces a larger cell, the renderer warns
# rather than silently rescaling.

# %%
# Measure all parents; recommend a frozen fixed_window_um.
# Read the printed value and paste it into section 5's render call.
import numpy as np

def suggest_fixed_window_um(ctx, examples, margin_frac=0.25, round_to=5.0):
    """Largest parent extent + margin, rounded up to a clean number.

    margin_frac : headroom on EACH side, as a fraction of the cell extent.
    round_to    : round the result up to a multiple of this (clean number).
    """
    spans = []
    for ex in examples:
        pid = str(ex.parent_cell_id)
        gdf = (ctx.cell_boundary_gdf
               if (ctx.cell_boundary_gdf is not None
                   and pid in ctx.cell_boundary_gdf.index)
               else ctx.nucleus_gdf)
        minx, miny, maxx, maxy = gdf.geometry.loc[pid].bounds
        spans.append((ex.row_label, pid,
                      max(maxx - minx, maxy - miny)))
    spans.sort(key=lambda r: r[2], reverse=True)
    largest = spans[0][2]
    needed = largest * (1.0 + 2 * margin_frac)
    window = float(np.ceil(needed / round_to) * round_to)

    print("parent extent (max of width, height), largest first:")
    for lbl, pid, s in spans:
        print(f"  {lbl:>2s}  {pid:14s}  {s:6.1f} um")
    print(f"\nlargest parent : {largest:.1f} um  ({spans[0][0]}, {spans[0][1]})")
    print(f"+ {margin_frac:.0%} margin each side : {needed:.1f} um")
    print(f"recommended fixed_window_um = {window:.0f}")
    print(f"\n-> paste fixed_window_um={window:.0f} into render_single_examples below")
    return window

FIXED_WINDOW_UM = suggest_fixed_window_um(ctx, examples)

# %% [markdown]
# ## 5. Render each example individually (Fig. 3j-m)
#
# `render_single_examples` renders **one 2-panel figure per example** and saves each to its own file: `split_example_<row_label>.{pdf,png}` in `FIGDIR`. PDF is for the manuscript; PNG is a quick-view copy.
#
# Key parameters of `render_single_example` (forwarded as `**render_kwargs`):
#
# - `panel_size_in` — width of each panel (default 1.9″).
# - `metric_strip_in` — width of the right-edge metric strip (default 2.7″).
# - `show_neighbor_polygons` — faint outlines of neighbouring platform-segmentation cells.
# - `show_titles` — panel-column titles above each panel.
# - `gamma` — uniform display-gamma override for *all* composited channels (overrides the `_STAIN_GAMMA` defaults). Leave `None` to keep the per-channel defaults (DAPI lifted to 0.6).
# - `gamma_overrides` — `{channel_label: gamma}` to lift *one* stain (e.g. `{'DAPI': 0.5}` for a stronger DAPI lift) while leaving the rest at their defaults.
#
# If the faint DAPI signal still looks washed out, drop the DAPI gamma (0.6 → 0.5 → 0.4 brightens progressively) — but watch for the background picking up a blue tint, which means the lift is reaching noise as well as signal.

# %%
# Render each example individually, routing to main/ or supplemental/
# based on the MAIN_FIGURES set.
saved = []
for ex in examples:
    _, figs = render_single_examples(
        ctx, [ex],
        output_dir=tables_dir('figure_2'),
        fname_prefix='split_example',
        panel_size_in=1.9,
        metric_strip_in=2.7,
        show_neighbor_polygons=True,
        show_titles=True,
        show_marker_tx=False,
        fixed_window_um=FIXED_WINDOW_UM,
        save_pdf=False,
        save_png=False,
        return_figs=True,
    )
    for _, fig in figs:                  # empty if the example failed to render
        # fixed window: every page at the declared figsize, so no tight bbox
        saved.extend(save(fig, f'split_example_{ex.row_label}', bbox_inches=None, dpi=300))
        show_figures()

print(f'saved {len(saved)} files:')
for p in saved:
    print(f'  {p}')
