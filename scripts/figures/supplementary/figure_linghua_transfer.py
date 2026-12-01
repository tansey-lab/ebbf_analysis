# %% [markdown]
# # Lung-cohort transfer-comparator figures
#
# Supp. Fig. 5a-d: four Fig. 2 panels redrawn on the **12 lung-cohort datasets** (all Xenium),
# with one extra comparator — **cross-dataset EBB&Flow, averaged per unit** —
# slotted in alongside the usual four methods.
#
# **Panels**
#
# | Panel | Metric | View |
# |---|---|---|
# | `fig_bar_enrichment_normalized_linghua` | `contamination_enrichment` | normalized bar (method / platform segmentation) |
# | `fig_bar_ratio_normalized_linghua` | `contamination_to_marker_ratio` | normalized bar (method / platform segmentation) |
# | `fig_rankbar_de_linghua` | `de_concordance` | mean within-unit rank + Wilcoxon brackets |
# | `fig_rankbar_specificity_linghua` | `marker_specificity` | mean within-unit rank + Wilcoxon brackets |
#
# **Methods (fixed order):** Platform segmentation, Proseg, Segger, **EBB&Flow (transfer)**, EBB&Flow.
#
# **EBB&Flow (transfer).** For a target dataset $X$, take cross-applied EBB&Flow
# `EBB&Flow (cross) @ v7/from_Y` evaluated on $X$ for every source $Y \neq X$, and
# **average per analytic unit** (cell type, DE pair, or (cell type, marker)) across
# those sources. The resulting per-unit frame is treated as one more method: it is
# mean-aggregated for the normalized bars, and ranked / paired-Wilcoxon'd for the
# rank bars, exactly like a single-model method. Averaging *per unit* (rather than
# pooling raw source rows) keeps it paired against the other methods on a common
# unit set.
#
# **Significance.** On the rank-bar panels the Wilcoxon brackets compare **EBB&Flow
# (rightmost) against each of the other four methods**, one-sided paired signed-rank
# on the raw values (paired by the metric's unit columns), identical test to the
# Fig. 2 rank bars (`figure_1_all_cancers.py`).
#
# All caches this script reads are already populated by
# `analyses.contamination` (the 4-method benchmark on each lung-cohort dataset, plus
# the full source×target cross grid — `compute_all_metrics` writes all four metrics
# per cross task). This script therefore only reads parquet files.

# %% [markdown]
# ## Setup — imports, Nature Biotech style, PDF output router

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, save, show_figures, tables_dir
configure()

# %%
# =============================================================================
# Shared setup
# =============================================================================
#
# Font resolution, Nature Biotech rcParams, and the PDF output routers are
# the same as in figure_1_all_cancers so these panels sit at
# identical font metrics / line weights when laid out beside the Fig. 2 panels.

import os
import warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from scipy import stats

from ebbf_analysis.analyses.contamination import (contamination_enrichment, contamination_to_marker_ratio, de_concordance, marker_specificity)
from ebbf_analysis.registry import LINGHUA_CANCERS

# -----------------------------------------------------------------------------
# Font: prefer Arial, fall back through metric-compatible / bundled options.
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
FIG_ROOT = Path(tables_dir("figure_linghua_transfer"))
MAIN_DIR = Path(tables_dir("figure_linghua_transfer"))
SUPP_DIR = Path(tables_dir("figure_linghua_transfer"))
MAIN_DIR.mkdir(parents=True, exist_ok=True)
SUPP_DIR.mkdir(parents=True, exist_ok=True)

MAIN_FIGURES = {
    "fig_bar_enrichment_normalized_linghua",
    "fig_bar_ratio_normalized_linghua",
    "fig_rankbar_de_linghua",
    "fig_rankbar_specificity_linghua",
}


def _save(fig, name):
    """Write panel `name` into its paper figure folder(s)."""
    save(fig, name)


# =============================================================================
# Exact-size PDF output (uniform vector scaling of the finished page)
# =============================================================================
# Identical to `_save_exact` in figure_1_all_cancers.py: render at native
# (reference-proportioned) size, then apply ONE uniform affine scale to the
# finished PDF page so fonts / lines / pads shrink together and the media box
# lands exactly on (w_pt x h_pt) with no glyph stretching.

PT_PER_IN = 72.0


def _save_exact(fig, name, w_pt, h_pt):
    """Exact (w_pt x h_pt) page; see ebbf_analysis.figures.output."""
    save(fig, name, size_pt=(w_pt, h_pt))


# Exact target sizes (points). The widths are set for 12 datasets at the same
# per-dataset spacing as the Fig. 2 bars and rank bars (338 / 306 pt for 8
# datasets), at the same heights; _save_exact vector-scales to these boxes.
EXACT_SIZES_PT = {
    "fig_bar_enrichment_normalized_linghua": (468, 144),
    "fig_bar_ratio_normalized_linghua":      (468, 144),
    "fig_rankbar_de_linghua":                (432, 140),
    "fig_rankbar_specificity_linghua":       (432, 140),
}


def _save_maybe_exact(fig, name):
    if name in EXACT_SIZES_PT:
        w_pt, h_pt = EXACT_SIZES_PT[name]
        _save_exact(fig, name, w_pt, h_pt)
    else:
        _save(fig, name)

# %% [markdown]
# ## Config — methods, colors, datasets, labels
#
# `METHODS_ORDER` fixes the plotting order: platform segmentation, Proseg, Segger,
# EBB&Flow (transfer), then EBB&Flow last. Putting EBB&Flow last makes it the
# "chosen" method that the paired-Wilcoxon helper compares every other method
# against — no change to the stats code needed.
#
# The transfer comparator gets its own color, a lighter purple than EBB&Flow so
# the two read as related but distinct.
#
# All 12 lung-cohort datasets are Xenium, so there is **no technology axis** — no
# bands, no bracket strip, no tech-gap spacing. Datasets are evenly spaced.

# %%
# =============================================================================
# (0) Config
# =============================================================================

from ebbf_analysis.registry import RELEASE
HEADLINE_VERSION = RELEASE

# Method identity for the transfer comparator. It is materialized as a synthetic
# per-unit-averaged frame (see the loader below) and tagged with this
# (method, version) so it flows through every (method, version)-keyed helper
# unchanged.
TRANSFER_METHOD  = "EBB&Flow (transfer)"
TRANSFER_VERSION = HEADLINE_VERSION

# Plotting order. EBB&Flow LAST so it is the "chosen" method the paired
# Wilcoxon and the bracket loop compare all others against.
METHODS_ORDER = [
    ("MM Segmentation",  None),
    ("Proseg",           None),
    ("Segger",           None),
    (TRANSFER_METHOD,    TRANSFER_VERSION),
    ("EBB&Flow",         HEADLINE_VERSION),
]

# The four real methods whose caches exist on disk per lung-cohort dataset. The
# transfer comparator is NOT loaded from a per-method cache; it is synthesized
# from the cross grid, so it is excluded here and appended afterwards.
BENCHMARK_METHODS = [
    ("MM Segmentation", None),
    ("Proseg",          None),
    ("Segger",          None),
    ("EBB&Flow",        HEADLINE_VERSION),
]

METHOD_COLORS = {
    "MM Segmentation":     "#d62728",
    "Proseg":              "#1f77b4",
    "Segger":              "#2ca02c",
    "EBB&Flow (transfer)": "#c39bd3",  # lighter purple, EBB&Flow-adjacent
    "EBB&Flow":            "#9467bd",
}
BASELINE_METHOD = "MM Segmentation"

# Cohort: the 12 lung-cohort datasets, all Xenium. No technology sorting.
LINGHUA_DATASETS = list(LINGHUA_CANCERS)


def prettify_cancer(code):
    """Publication label for a lung-cohort dataset code. Lung-cohort codes are
    mixed-case patient IDs (e.g. 'P4_LUAD'), so only underscores are replaced;
    the all-lowercase upper/title rules never fire on them.
    """
    s = code.replace('_', ' ')
    if s.islower():
        s = s.upper() if len(s) <= 5 else s.title()
    return s


DATASET_LABELS = {c: prettify_cancer(c) for c in LINGHUA_DATASETS}

# X-axis geometry (no tech gaps): even integer spacing, fixed outer pad.
DATASET_STEP = 1.0
OUTER_PAD = 0.12
TICK_LABEL_PAD_PT = 8

print(f"Linghua datasets ({len(LINGHUA_DATASETS)}): "
      f"{[DATASET_LABELS[c] for c in LINGHUA_DATASETS]}")


# -----------------------------------------------------------------------------
# Method-matching + label helpers (as in figure_1_all_cancers.py).
# -----------------------------------------------------------------------------

def _method_version_mask(df, method, version):
    """Boolean mask for (method, version) rows, NaN-safe on version."""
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
    """Display string: version is intentionally dropped (a method comparison,
    not a version sweep). 'EBB&Flow' and 'EBB&Flow (transfer)' stay distinct
    because their method names already differ.
    """
    return METHOD_DISPLAY_NAMES.get(method, method)

# %% [markdown]
# ## Metric registries
#
# Same `value_col` / `loader` / direction conventions as figure_1_all_cancers.py.
# `pair_cols` is the analytic unit used for both the transfer-comparator averaging
# and the paired Wilcoxon / ranking:
#
# - `contamination_enrichment`, `contamination_to_marker_ratio` → `cell_type` (lower is better)
# - `de_concordance` → `pair` (higher is better)
# - `marker_specificity` → `(cell_type, marker)` (higher is better)

# %%
# =============================================================================
# Metric registries
# =============================================================================

# Contamination metrics: lower-is-better, normalized bar view.
CONT_METRICS = {
    'contamination_enrichment': {
        'value_col':        'enrichment_rate',
        'loader':           contamination_enrichment,
        'pair_cols':        ['cell_type'],
        'higher_is_better': False,
        'unit':             'contamination rate',
        'title':            'Contamination enrichment',
        'short':            'enrichment',
    },
    'contamination_to_marker_ratio': {
        'value_col':        'ratio',
        'loader':           contamination_to_marker_ratio,
        'pair_cols':        ['cell_type'],
        'higher_is_better': False,
        'unit':             'contamination-to-marker ratio',
        'title':            'Contamination-to-marker ratio',
        'short':            'ratio',
    },
}

# DE / specificity metrics: higher-is-better, rank-bar view with paired Wilcoxon.
DE_METRICS = {
    'de_concordance': {
        'value_col':        'spearman',
        'loader':           de_concordance,
        'pair_cols':        ['pair'],
        'higher_is_better': True,
        'unit':             'DE concordance',
        'title':            'DE concordance',
        'short':            'de',
    },
    'marker_specificity': {
        'value_col':        'specificity',
        'loader':           marker_specificity,
        'pair_cols':        ['cell_type', 'marker'],
        'higher_is_better': True,
        'unit':             'marker specificity',
        'title':            'Marker specificity',
        'short':            'specificity',
    },
}

ALL_METRICS = {**CONT_METRICS, **DE_METRICS}

# %% [markdown]
# ## Load long-form data
#
# Two loaders, then a merge:
#
# 1. **`load_benchmark_metric`** — the four real methods (platform segmentation, Proseg, Segger,
#    EBB&Flow) on each lung-cohort dataset, straight from the per-method caches. This
#    is the Fig. 2 `load_metric`, restricted to the lung cohort.
#
# 2. **`load_transfer_metric`** — synthesizes the **EBB&Flow (transfer)** frame.
#    For each target $X$ it loads `EBB&Flow (cross) @ v7/from_Y` on $X$ for every
#    source $Y \neq X$, concatenates them, and averages the value column **per
#    analytic unit** (the metric's `pair_cols`) across sources. The result is
#    stamped `method="EBB&Flow (transfer)"` and given the same schema as a real
#    method's frame, so the two concatenate cleanly.
#
# `de_concordance` doesn't take `include_scrna`; the other three are called with
# `include_scrna=False` (spatial methods only). Everything is a cache read.

# %%
# =============================================================================
# (1) Load benchmark + transfer data per metric
# =============================================================================

def _loader_kwargs(metric_key):
    """de_concordance is a scRNAseq-comparison metric and takes no
    include_scrna; the other three do and we want spatial methods only.
    """
    if metric_key == 'de_concordance':
        return {}
    return {'include_scrna': False}


def _safe_load(loader, extra_kwargs, **kwargs):
    """Load one (cancer, method, version) frame; return None on failure/empty."""
    try:
        df = loader(recompute=False, **extra_kwargs, **kwargs)
        return df if (df is not None and not df.empty) else None
    except Exception as e:
        kw = ', '.join(f'{k}={v}' for k, v in kwargs.items())
        print(f"  !! load failed ({kw}): {e}")
        return None


def load_benchmark_metric(metric_key, datasets, methods):
    """Concatenate per-(cancer, method) frames for the real benchmark methods."""
    meta = ALL_METRICS[metric_key]
    loader = meta['loader']
    extra = _loader_kwargs(metric_key)
    frames = []
    for cancer in datasets:
        for (method, version) in methods:
            df = _safe_load(loader, extra, cancer=cancer,
                            method=method, version=version)
            if df is None:
                continue
            df = df.copy()
            df['cancer'] = cancer
            df['method'] = method
            df['version'] = version
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_transfer_metric(metric_key, datasets):
    """Synthesize the EBB&Flow (transfer) frame: per target X, the per-unit mean
    over all sources Y != X of cross-applied EBB&Flow evaluated on X.

    Unit = the metric's pair_cols. For each target we load
    `EBB&Flow (cross) @ v7/from_Y` (the cache the cross grid populated) for every
    Y != X, stack them, and group by (cancer, *pair_cols) taking the mean of the
    value column. The output carries the SAME columns a real method's frame
    would for these keys, plus method/version identity, so it concatenates with
    load_benchmark_metric's output.
    """
    meta = ALL_METRICS[metric_key]
    loader = meta['loader']
    value_col = meta['value_col']
    pair_cols = meta['pair_cols']
    extra = _loader_kwargs(metric_key)

    frames = []
    for target in datasets:
        src_frames = []
        for source in datasets:
            if source == target:
                continue
            cross_version = f"{HEADLINE_VERSION}/from_{source}"
            df = _safe_load(loader, extra, cancer=target,
                            method="EBB&Flow (cross)", version=cross_version)
            if df is None:
                continue
            keep = pair_cols + [value_col]
            sub = df[keep].copy()
            sub['source'] = source
            src_frames.append(sub)

        if not src_frames:
            print(f"  !! {metric_key}: no cross sources for target {target}")
            continue

        stacked = pd.concat(src_frames, ignore_index=True)
        # Per-unit mean across sources. n_sources tracks how many source models
        # contributed to each unit's average (diagnostic; not plotted).
        agg = (stacked.groupby(pair_cols, dropna=False)[value_col]
                      .agg(['mean', 'count']).reset_index())
        agg = agg.rename(columns={'mean': value_col, 'count': 'n_sources'})
        agg['cancer'] = target
        agg['method'] = TRANSFER_METHOD
        agg['version'] = TRANSFER_VERSION
        frames.append(agg)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


print("Loading benchmark + transfer data...")
data_by_metric = {}
for metric_key in ALL_METRICS:
    bench = load_benchmark_metric(metric_key, LINGHUA_DATASETS,
                                  BENCHMARK_METHODS)
    transfer = load_transfer_metric(metric_key, LINGHUA_DATASETS)
    combined = pd.concat([f for f in (bench, transfer) if not f.empty],
                         ignore_index=True)
    data_by_metric[metric_key] = combined

    if combined.empty:
        print(f"  {metric_key}: EMPTY")
        continue
    counts = (combined.assign(method_label=[
                  _method_label(m, v)
                  for m, v in zip(combined['method'], combined['version'])])
                      .groupby('method_label').size())
    print(f"  {metric_key}: {len(combined):,} rows total")
    for lbl, n in counts.items():
        print(f"    {lbl}: {n:,} rows")

# %% [markdown]
# ## Normalized grouped bar plots — contamination
#
# One group per lung-cohort dataset, one bar per method, height = mean across cell
# types divided by platform segmentation's mean on the same dataset. A dashed `y = 1`
# reference marks the baseline; platform segmentation's own bars sit at exactly 1. No technology
# bands (all Xenium), no significance markers (matches the Fig. 2 normalized
# bars). The legend is a horizontal strip reserved at the top so nothing is
# clipped by the exact-size save.

# %%
# =============================================================================
# (2) Normalized grouped bar plot: contamination metrics
# =============================================================================

def _dataset_method_aggregate(df, value_col):
    """Mean across cell types per (cancer, method, version)."""
    if df.empty:
        return pd.DataFrame()
    return (df.groupby(['cancer', 'method', 'version'], dropna=False)
              [value_col].mean().reset_index())


def _normalize_to_baseline(agg, value_col, baseline_method):
    """Divide value_col by the baseline method's value on the same dataset.
    Baseline rows become 1.0; platform segmentation == 0 -> NaN (renders as a gap, not inf).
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


def grouped_bar_plot_normalized(df, metric_key, datasets_order=None,
                                methods_order=None, figsize=None):
    """Grouped bar plot in units of method / BASELINE_METHOD per dataset."""
    meta = CONT_METRICS[metric_key]
    value_col = meta['value_col']
    if methods_order is None:
        methods_order = list(METHODS_ORDER)
    if datasets_order is None:
        datasets_order = list(LINGHUA_DATASETS)

    agg = _dataset_method_aggregate(df, value_col)
    if agg.empty:
        print(f"  !! no data for {metric_key} normalized bar plot")
        return None
    agg = _normalize_to_baseline(agg, value_col, BASELINE_METHOD)

    # Even integer spacing: no technology gaps (all Xenium).
    x_centers = np.arange(len(datasets_order), dtype=float) * DATASET_STEP

    if figsize is None:
        # Native working size at the target bar AR (468x144 pt), scaled up to
        # the reference font proportion; _save_exact vector-scales to the box.
        figsize = (1000 / 72.0, 308 / 72.0)
    fig, ax = plt.subplots(figsize=figsize)

    n_methods = len(methods_order)
    group_width = 0.92
    bar_width = group_width / n_methods

    # Track the tallest bar so we can reserve headroom for the value labels.
    max_height = 1.0
    for k, (method, version) in enumerate(methods_order):
        offset = (k - (n_methods - 1) / 2) * bar_width
        x_positions = x_centers + offset
        heights = []
        for ds in datasets_order:
            row = agg[(agg['cancer'] == ds)
                      & _method_version_mask(agg, method, version)]
            heights.append(float(row[value_col].iloc[0])
                           if not row.empty else np.nan)
        ax.bar(x_positions, heights, bar_width,
               color=METHOD_COLORS[method],
               edgecolor='black', linewidth=0.4,
               label=_method_label(method, version), zorder=3)

        finite = [h for h in heights if np.isfinite(h)]
        if finite:
            max_height = max(max_height, max(finite))

        # Value labels above every bar EXCEPT the baseline (platform segmentation),
        # which is 1.0 by construction. Rotated 90 deg, 2 decimals, sitting just
        # above the bar top -- matching the Fig. 2c ratio panel.
        if method != BASELINE_METHOD:
            for xi, hi in zip(x_positions, heights):
                if np.isfinite(hi):
                    ax.annotate(f"{hi:.2f}", xy=(xi, hi),
                                xytext=(0, 2), textcoords='offset points',
                                rotation=90, ha='center', va='bottom',
                                fontsize=6, color='black',
                                zorder=4, clip_on=False)

    # Reserve headroom so the rotated value labels clear the top spine and the
    # legend strip; data-driven so an occasional >1.2 bar still fits.
    ax.set_ylim(0.0, max(1.0, max_height) + 0.20)

    # y=1 baseline reference between grid and bars.
    ax.axhline(1.0, color='black', lw=0.6, ls='--', alpha=0.6, zorder=2)

    ax.set_xticks(x_centers)
    _half_group = group_width / 2.0
    ax.set_xlim(x_centers[0] - _half_group - OUTER_PAD,
                x_centers[-1] + _half_group + OUTER_PAD)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets_order],
                       rotation=35, ha='center', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    ax.set_ylabel(f"Normalized {meta['title'].lower()}")
    ax.grid(axis='y', alpha=0.25, lw=0.4, zorder=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Legend: horizontal strip reserved at the top (inside the media box, so it
    # survives the exact-size save which drops the tight bbox).
    method_handles = [
        mpatches.Patch(facecolor=METHOD_COLORS[m], edgecolor='black',
                       label=_method_label(m, v))
        for (m, v) in methods_order
    ]
    fig.legend(handles=method_handles, loc='upper center',
               bbox_to_anchor=(0.5, 0.98),
               ncol=len(method_handles), frameon=False, fontsize=7,
               columnspacing=1.2, handlelength=1.4, handletextpad=0.5)

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    attach_data(fig, df[['cancer', 'method', *meta['pair_cols'], value_col]], 'per_cell_type')
    attach_data(fig, agg.rename(columns={value_col: f'{value_col}_normalized'}), 'bars')
    return fig


for metric_key in CONT_METRICS:
    fig = grouped_bar_plot_normalized(data_by_metric[metric_key], metric_key)
    if fig is not None:
        short = CONT_METRICS[metric_key]['short']
        _save_maybe_exact(
            fig, f"fig_bar_{short}_normalized_linghua")
        show_figures()

# %% [markdown]
# ## Rank-bar plots — DE concordance + marker specificity
#
# Bar height = **mean within-unit rank score** across the dataset's fully-paired
# units, where on each unit the best method scores 1 and the worst 0 (linear in
# rank, per-unit method count). Error bars = percentile bootstrap CI (B = 2000)
# over units. Brackets = one-sided paired Wilcoxon signed-rank on the **raw
# values**, **EBB&Flow vs each of the other four methods**, paired by the metric's
# `pair_cols` — identical test to the Fig. 2 rank bars (stars turn red if
# EBB&Flow is significantly *worse*).
#
# The transfer comparator participates like any method: on each unit it is one of
# the five ranked values, and it is one of the four baselines EBB&Flow is tested
# against. Because its value on a unit is a mean over source models, its
# within-unit variance is compressed relative to a single-model method — worth
# noting when reading its CI, though the ranking is unaffected (rank uses only the
# ordering on each unit).

# %%
# =============================================================================
# (3) Rank-bar plot: DE / specificity metrics
# =============================================================================

# ---- Stats helpers (as in figure_1_all_cancers.py) ----

def _make_unit_column(df, pair_cols):
    """Unit string for pairing. Single col -> passthrough; multi -> ' | '-join."""
    if len(pair_cols) == 1:
        return df[pair_cols[0]].astype(str)
    return df[pair_cols].astype(str).agg(' | '.join, axis=1)


def _wilcoxon_paired(values_a, values_b, alternative='greater'):
    """One-sided paired Wilcoxon signed-rank. Returns (n_paired, p). NaN-safe;
    p=NaN when n<5 or scipy raises (e.g. all paired differences zero).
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
    """Map p to (label, color). Red flags significance in the OPPOSITE direction
    (EBB&Flow worse).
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


def _paired_wilcoxon_per_dataset(df, value_col, pair_cols, methods_order,
                                 alternative):
    """Per dataset, paired Wilcoxon vs the LAST method in methods_order
    (EBB&Flow). Returns {(cancer, baseline_label): p}.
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
            _, p = _wilcoxon_paired(sub[chosen_label].values,
                                    sub[base_label].values,
                                    alternative=alternative)
            out[cancer, base_label] = p
    return out


# ---- Ranking + bootstrap CI helpers ----

def _per_unit_ranks_for_dataset(df_ds, value_col, pair_cols, methods_order,
                                higher_is_better):
    """Per-unit rank -> [0,1] score (1=best, 0=worst) wide frame, units x method.
    Units missing any plotted method are dropped so scores are comparable.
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
    present = [m for m in method_labels if m in pivot.columns]
    pivot = pivot[present].dropna(how='any')
    if pivot.empty:
        return pivot

    ascending = not higher_is_better
    ranks = pivot.rank(axis=1, method='average', ascending=ascending)
    n = ranks.shape[1]
    if n == 1:
        scores = ranks * 0 + 1.0
    else:
        scores = (n - ranks) / (n - 1)
    return scores


def _bootstrap_rank_ci(ranks_wide, n_boot=2000, ci=0.95, seed=0):
    """Percentile bootstrap CI for mean score per method. Returns (mean, lo, hi)
    dicts keyed by method label.
    """
    rng = np.random.default_rng(seed)
    n = len(ranks_wide)
    cols = list(ranks_wide.columns)
    arr = ranks_wide.values

    means = {c: float(np.mean(arr[:, j])) for j, c in enumerate(cols)}
    if n < 3:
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


# ---- Plot ----

def grouped_rank_bar_plot(df, metric_key, datasets_order=None,
                          methods_order=None, figsize=None,
                          bar_width=0.35, bar_pad=0.05, group_gap=0.40,
                          n_boot=2000, ci=0.95, seed=0,
                          bracket_height_pt=5, step_pt=14, text_pad_pt=3.5,
                          asterisk_drop_pt=2.5, bracket_fontsize=8,
                          bracket_color='k', bracket_linewidth=0.9):
    """Grouped bar plot of mean within-unit rank score, per (dataset, method),
    with bootstrap CIs and EBB&Flow-vs-each-baseline paired Wilcoxon brackets.
    No technology axis (all Xenium).
    """
    meta = DE_METRICS[metric_key]
    value_col = meta['value_col']
    pair_cols = meta['pair_cols']
    higher_is_better = meta['higher_is_better']
    alternative = 'greater' if higher_is_better else 'less'

    if methods_order is None:
        methods_order = list(METHODS_ORDER)
    if datasets_order is None:
        datasets_order = list(LINGHUA_DATASETS)
    if df.empty:
        print(f"  !! no data for {metric_key} rank bar plot")
        return None

    if figsize is None:
        # Native working size at the target rankbar AR (432x140 pt), scaled to
        # the reference font proportion; _save_exact vector-scales to the box.
        figsize = (1000 / 72.0, 324 / 72.0)
    fig, ax = plt.subplots(figsize=figsize)

    method_labels_ordered = [_method_label(m, v) for (m, v) in methods_order]

    # ---- Per-dataset ranks + bootstrap CIs ----
    per_ds_stats = {}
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
        means, lo, hi = _bootstrap_rank_ci(ranks, n_boot=n_boot, ci=ci, seed=seed)
        per_ds_stats[ds] = (means, lo, hi)

    # ---- Paired Wilcoxon per dataset (same test as the Fig. 2 rank bars) ----
    mw_lookup = _paired_wilcoxon_per_dataset(
        df, value_col, pair_cols, methods_order, alternative)

    # ---- Draw bars + error bars (even group spacing, no tech gaps) ----
    offset = 0.0
    x_ticks = []
    all_pos = []
    for ds in datasets_order:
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
            mean_r = means[label]
            yerr_lo = max(0.0, mean_r - lo[label])
            yerr_hi = max(0.0, hi[label] - mean_r)
            ax.bar(x_pos, mean_r, bar_width,
                   color=METHOD_COLORS[m], edgecolor='black', linewidth=0.6,
                   zorder=2)
            ax.errorbar(x_pos, mean_r,
                        yerr=np.array([[yerr_lo], [yerr_hi]]),
                        fmt='none', ecolor='black',
                        elinewidth=0.7, capsize=2.0, capthick=0.7, zorder=4)
        all_pos.append(pos_group)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap

    ax.set_xticks(x_ticks)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets_order],
                       rotation=35, ha='center', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
    _title = meta['title']
    _title_lc = (_title[0].lower() + _title[1:]
                 if len(_title) >= 2 and _title[1].islower()
                 else _title)
    ax.set_ylabel(f"Ranked {_title_lc}")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis='y', alpha=0.25, lw=0.4, zorder=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ---- Bracket geometry (axes-height-aware, in points) ----
    fig.canvas.draw()
    fig_height_in = fig.get_size_inches()[1]
    ax_height_pt = fig_height_in * 72 * ax.get_position().height

    def _upper_ref(ds, label):
        if ds not in per_ds_stats:
            return None
        means, lo, hi = per_ds_stats[ds]
        if label not in means:
            return None
        return hi[label]  # bracket sits above the error-bar cap

    upper = {(ds, label): _upper_ref(ds, label)
             for ds in datasets_order for label in method_labels_ordered}
    upper = {k: v for k, v in upper.items() if v is not None}
    ymax_data = max(upper.values()) if upper else 1.0

    n_brackets = len(methods_order) - 1
    total_pt_needed = n_brackets * step_pt + bracket_height_pt + text_pad_pt + 12
    scale = total_pt_needed / ax_height_pt
    ymin_cur, ymax_cur = ax.get_ylim()
    if scale < 0.9:
        ymax_new = (ymax_data - scale * ymin_cur) / (1 - scale)
        ax.set_ylim(ymin_cur, max(ymax_new, ymax_cur))

    ymin_f, ymax_f = ax.get_ylim()
    data_range = ymax_f - ymin_f
    h = (bracket_height_pt / ax_height_pt) * data_range
    step = (step_pt / ax_height_pt) * data_range
    text_pad = (text_pad_pt / ax_height_pt) * data_range
    asterisk_drop = (asterisk_drop_pt / ax_height_pt) * data_range

    # ---- Draw brackets: EBB&Flow (last) vs each other method, per dataset ----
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
            txt, color = ('ns', 'tab:gray') if np.isnan(p) else _p_to_stars(p)
            cur_pad = text_pad - (asterisk_drop if '*' in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                    lw=bracket_linewidth, color=bracket_color)
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt, ha='center',
                    va='bottom', color=color, fontsize=bracket_fontsize)
            tests.append({'cancer': ds, 'method': chosen_label, 'vs': base_label,
                          'test': f'one-sided paired Wilcoxon ({alternative})',
                          'p': p, 'label': txt})

    # Legend: horizontal strip reserved at the top (survives the exact save).
    method_handles = [
        mpatches.Patch(facecolor=METHOD_COLORS[m], edgecolor='black',
                       label=_method_label(m, v))
        for (m, v) in methods_order
    ]
    fig.legend(handles=method_handles, loc='upper center',
               bbox_to_anchor=(0.5, 0.98),
               ncol=len(method_handles), frameon=False, fontsize=7,
               columnspacing=1.2, handlelength=1.4, handletextpad=0.5)

    fig.tight_layout(rect=(0, 0, 1, 0.90))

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
    fig = grouped_rank_bar_plot(data_by_metric[metric_key], metric_key)
    if fig is not None:
        short = DE_METRICS[metric_key]['short']
        _save_maybe_exact(fig, f"fig_rankbar_{short}_linghua")
        show_figures()
