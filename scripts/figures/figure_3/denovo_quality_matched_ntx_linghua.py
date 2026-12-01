# %% [markdown]
# # De novo cell quality vs platform segmentation, matched by transcript count (lung-cohort LUAD)
#
# Paper-ready comparator figures. For each cell, three populations are scored on
# the same scref per-cell metrics and binned by transcript count (`n_total_tx`):
#
# - **EBB&Flow de novo** — cells EBB&Flow places without a nucleus anchor.
# - **EBB&Flow anchored** — EBB&Flow cells on a detected nucleus.
# - **Platform Segmentation** — the nucleus-anchored baseline (cross-method scale bar).
#
# Metrics (per-cell, scored against the reference marker / wrong-gene sets):
#
# | metric | direction |
# |---|---|
# | `marker_enrichment` (own-type marker fraction) | higher = better |
# | `contamination_enrichment` (wrong-gene fraction) | higher = worse |
# | `contam_to_marker_ratio` | higher = worse |
#
# Four figure families per metric — by cell type (supplement), aggregated, by
# tissue sample, and method×{cell type|sample} heatmaps.

# %% [markdown]
# ## Setup

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import (attach_data, page_pt, page_type, panel_canvas, save, top_legend,
                                   show_figures, tables_dir)
configure()

# %%
# =============================================================================
# Imports / style (shared with the other Fig. 4 scripts so the panels compose
# into the same manuscript figure)
# =============================================================================
import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm

from ebbf_analysis.registry import LINGHUA_CANCERS

_available = {f.name for f in fm.fontManager.ttflist}
for candidate in ('Arial', 'Liberation Sans', 'DejaVu Sans'):
    if candidate in _available:
        _FONT = candidate
        break
else:
    _FONT = mpl.rcParams['font.family'][0]
print(f"Using font: {_FONT}")
warnings.filterwarnings('ignore')

# %% [markdown]
# ## Config

# %%
# =============================================================================
# Config — params MUST match the reference defaults (`ebbf_analysis.references.build`) so the cohort-shared scref
# reference cache (LuCA on the lung cohort) is reused, not rebuilt.
# =============================================================================
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [_FONT, 'Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
})

from ebbf_analysis.registry import RELEASE
HEADLINE_VERSION = RELEASE

_STAGE_RANK = {'AAH': 0, 'AIS': 1, 'LUAD': 2}
def _stage_of(cancer):
    for s, r in _STAGE_RANK.items():
        if cancer.endswith(s):
            return r
    return len(_STAGE_RANK)
CANCERS = sorted(LINGHUA_CANCERS, key=_stage_of)

# ---- scref scoring params (the reference defaults) ---------------------------
DENOVO_MIN_NTX = 50
LFC_FLOOR = 2.0
SCORE_Q = 0.50
MAX_MARKERS = 50
PVAL_CUTOFF = 0.01
MIN_MARKERS_BEFORE_FALLBACK = 5
MIN_SCRNA_CELLS = 50
ANNOTATION_COL = 'harmonized_annotation'
SCRNA_REFERENCE = None          # -> per-cancer default (LuCA on the lung cohort)
SCREF_MIN_CELLS = 50            # scref per-cell `min_cells` gate (per type)

# ---- figure parameters (read side; no recompute on change) ------------------
# A (group, population, bin) cell enters a figure only with >= MIN_PER_BIN
# cells, so medians aren't read into thin tails.
MIN_PER_BIN = 30
# Only show cell types with at least this many pooled de novo cells.
MIN_DENOVO_PER_CELLTYPE = 50

# Metric metadata: (column, label, higher_is_better, short axis label)
METRICS = [
    ('marker_enrichment',        'Marker enrichment',        True,
     'own-marker fraction'),
    ('contamination_enrichment', 'Contamination enrichment', False,
     'wrong-gene fraction'),
    ('contam_to_marker_ratio',   'Contamination / marker',   False,
     'wrong / own-marker'),
]

print(f"Cohort ({len(CANCERS)} samples, AAH->AIS->LUAD):")
print("  " + ", ".join(CANCERS))

# %% [markdown]
# ## Load the three-population comparator table (cached)

# %%
# =============================================================================
# (8) Load cohort comparator tables (ef_denovo / ef_anchored / mm_anchored)
# =============================================================================
from ebbf_analysis.analyses.denovo_cell import denovo_quality_comparator_table

CMP_REBUILD = False
MM_METHOD = 'MM Segmentation'

# Fixed n_total_tx bins — the split-cell-analysis edges, shared across all three
# populations and every cell type so strata are identical everywhere. Binning is
# on n_total_tx (method-agnostic metric denominator), not obs['n_tx'].
N_TX_BIN_EDGES = [0, 250, 500, 1000, 1500, np.inf]
N_TX_BIN_LABELS = ['<250', '250\u2013499', '500\u2013999', '1000\u20131499', '\u22651500']

_cmp_kwargs = dict(
    mm_method=MM_METHOD,
    denovo_min_ntx=DENOVO_MIN_NTX, min_cells=SCREF_MIN_CELLS,
    lfc_floor=LFC_FLOOR, score_quantile=SCORE_Q, max_markers=MAX_MARKERS,
    pval_cutoff=PVAL_CUTOFF,
    min_markers_before_fallback=MIN_MARKERS_BEFORE_FALLBACK,
    min_scrna_cells=MIN_SCRNA_CELLS,
    annotation_col=ANNOTATION_COL, scrna_reference=SCRNA_REFERENCE,
    recompute=CMP_REBUILD,
)

_frames, missing = [], []
for cancer in CANCERS:
    try:
        t = denovo_quality_comparator_table(cancer=cancer,
                                            version=HEADLINE_VERSION, **_cmp_kwargs)
    except (FileNotFoundError, ValueError) as e:
        print(f"  [skip] {cancer}: {type(e).__name__}: {e}")
        missing.append(cancer); continue
    t['sample'] = cancer
    _frames.append(t)
    vc = t['population'].value_counts()
    print(f"  {cancer}: ef_denovo={vc.get('ef_denovo',0):,} "
          f"ef_anchored={vc.get('ef_anchored',0):,} "
          f"mm_anchored={vc.get('mm_anchored',0):,}")

cmp = pd.concat(_frames, ignore_index=True) if _frames else pd.DataFrame()
print(f"\nLoaded {len(CANCERS)-len(missing)}/{len(CANCERS)} samples; "
      f"{len(cmp):,} scored cells")
print("  population totals:", dict(cmp['population'].value_counts()))

# Fixed-edge bin assignment on n_total_tx (shared by all three populations).
cmp['ntx_bin'] = pd.cut(cmp['n_total_tx'], bins=N_TX_BIN_EDGES,
                        labels=N_TX_BIN_LABELS, right=False,
                        include_lowest=True, ordered=True)
# de novo <250 bin starts at the floor (50), not 0 — flag it as partially
# floor-truncated so the first bar for de novo is read with that caveat.
print(f"\nNote: the '<250' bin for ef_denovo is floor-truncated at "
      f"n_tx>={DENOVO_MIN_NTX} (de novo cells below the floor are dropped), "
      f"while ef_anchored / mm_anchored '<250' starts near 0. The other four "
      f"bins are clean cross-population strata.")

# Cell types shown: enough pooled de novo cells, ordered by descending de novo
# count (the types EBB&Flow most augments come first). Derived from the
# comparator table directly so no separate quality-table load is needed.
_by_ct = (cmp[cmp['population'] == 'ef_denovo'].groupby('cell_type').size()
          .sort_values(ascending=False))
CELL_TYPES = [ct for ct, n in _by_ct.items() if n >= MIN_DENOVO_PER_CELLTYPE]
print(f"\nCell types shown ({len(CELL_TYPES)}, by descending pooled de novo "
      f"count):\n  {CELL_TYPES}")

# %% [markdown]
# ## Three-curve comparator figure (per metric, per type) — paper-ready
#
# Median per-cell metric in each fixed transcript-count bin, for all three
# populations (**EBB&Flow de novo**, **EBB&Flow anchored**, **Platform Segmentation**).
# Platform is the cross-method scale bar: read **de novo − EBB-anchored** against
# **EBB-anchored − Platform**. Error bars are 95% bootstrap CIs on the median
# (B=1000); a (group, population, bin) cell is shown only with ≥ `MIN_PER_BIN`
# cells.
#
# Four figure families are drawn per metric, no suptitles (only B_aggregated is in
# Fig. 4e and A_supp_by_celltype / C_by_sample in Supp. Figs. 11-12):
#
# - **A_supp_by_celltype** — small-multiples by cell type (supplement).
# - **B_aggregated** — single panel, all cells pooled.
# - **C_by_sample** — small-multiples by tissue sample.
# - **D_heatmap_{celltype,sample}** — columns = methods, rows = cell type or
#   sample; absolute-median coloring plus a row-normalized variant (within-row
#   z-score) for method contrast when row baselines differ.

# %%
# =============================================================================
# (9) Paper-ready comparator figures — shared scaffolding
# -----------------------------------------------------------------------------
# Three populations (EBB&Flow de novo / EBB&Flow anchored / Platform Segmentation),
# median per-cell metric in fixed n_tx bins. Everything below reads the cached
# `cmp` table; no recompute. Four figure families are produced per metric:
#   (A) supplement   : small-multiples by cell type   [grouped bars vs n_tx bin]
#   (B) aggregated   : single panel, all cells pooled
#   (C) by sample    : small-multiples by tissue sample
#   (D) heatmaps     : columns = methods, rows = cell type | sample
# Output: paper-ready PDF (vector) + PNG. No suptitles.
# =============================================================================
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

_POP_ORDER = ['ef_denovo', 'ef_anchored', 'mm_anchored']
_POP_LABEL = {'ef_denovo': 'EBB&Flow de novo',
              'ef_anchored': 'EBB&Flow anchored',
              'mm_anchored': 'Platform Segmentation'}
_POP_SHORT = {'ef_denovo': 'EBB de novo',
              'ef_anchored': 'EBB anchored',
              'mm_anchored': 'Platform Seg'}
_POP_COLOR = {'ef_denovo': '#332288',     # indigo (de novo, recovery color)
              'ef_anchored': '#000000',   # black  (anchored baseline)
              'mm_anchored': '#CC6677'}   # rose   (comparator method)

# y-axis labels requested for the paper (per metric column)
_YLABEL = {
    'marker_enrichment':        'Marker enrichment',
    'contamination_enrichment': 'Contamination enrichment',
    'contam_to_marker_ratio':   'Contamination-to-marker ratio',
}
_XLABEL = '# of assigned transcripts'

N_BOOT_CMP = 1000

PAPER_FIGDIR = Path(tables_dir("denovo_quality_matched_ntx_linghua"))
PAPER_FIGDIR.mkdir(parents=True, exist_ok=True)
def _save_paper(fig, name, metric=None, summ=None, keep=None):
    """`summ` is the drawn summary; `keep` restricts the per-cell values to the
    cells it was computed from."""
    if summ is not None:
        cells = cmp if keep is None else cmp[keep]
        attach_data(fig, cells[['sample', 'cell_type', 'population', 'n_total_tx', 'ntx_bin',
                                metric]], 'per_cell')
        attach_data(fig, summ, 'bars_median_ci')
    save(fig, f'{name}', bbox_inches='tight', dpi=300)
    print(f"  {PAPER_FIGDIR}/{name}.{{pdf,png}}")


def _median_ci(vals, n_boot=N_BOOT_CMP, seed=0):
    """Median + 95% bootstrap CI; NaN if fewer than MIN_PER_BIN finite values."""
    vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
    if len(vals) < MIN_PER_BIN:
        return np.nan, np.nan, np.nan, len(vals)
    rng = np.random.default_rng(seed)
    med = float(np.median(vals))
    boots = [np.median(vals[rng.integers(0, len(vals), len(vals))])
             for _ in range(n_boot)]
    return (med, float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)), len(vals))


def _summary_by(metric, group_col):
    """median + CI per (group, population, ntx_bin) for one metric.
    group_col is 'cell_type' or 'sample' (or None -> pooled, group='ALL')."""
    rows = []
    if group_col is None:
        groups = [('ALL', cmp)]
    else:
        order = CELL_TYPES if group_col == 'cell_type' else SAMPLE_ORDER
        groups = [(g, cmp[cmp[group_col] == g]) for g in order]
    for g, sub in groups:
        for pop in _POP_ORDER:
            sp = sub[sub['population'] == pop]
            for b in N_TX_BIN_LABELS:
                v = sp.loc[sp['ntx_bin'] == b, metric].to_numpy()
                med, lo, hi, n = _median_ci(v)
                rows.append(dict(group=g, population=pop, ntx_bin=b,
                                 median=med, ci_lo=lo, ci_hi=hi, n=n))
    return pd.DataFrame(rows)


# Value labels on bars: the median, printed just above the CI whisker.
BAR_LABELS = True
BAR_LABEL_FMT = '{:#.2g}'       # 2 sig figs, keeps trailing zeros ('0.30');
                                # use '{:.3f}' to match the heatmap annotations
BAR_LABEL_FONTSIZE = 4.5
BAR_LABEL_HEADROOM = 1.22       # y-top multiplier so labels don't hit the frame
BAR_LABEL_ROTATION = 0          # 0 = horizontal, 90 = vertical
BAR_LABEL_DROP_LEADING_ZERO = True   # '0.096' -> '.096' (narrower horizontally)
# Small-multiple panel width (in). Horizontal labels need ~3.0 to stay legible
# at 15 bars/panel; 2.6 was the original width with vertical labels.
PANEL_W = 3.0
# Width of each bar in x units (bins are 1 apart, 3 bars per bin). 0.26 was
# the original; 1/3 makes the groups touch.
BAR_WIDTH = 0.30


def _fmt_bar_label(v):
    t = BAR_LABEL_FMT.format(v).rstrip('.')
    if BAR_LABEL_DROP_LEADING_ZERO:
        if t.startswith('0.'):
            t = t[1:]
        elif t.startswith('-0.'):
            t = '-' + t[2:]
    return t


def _draw_panel(ax, s, axlab, show_xlab=True, show_ylab=True, tick_fs=6, label_fs=7):
    """Grouped-bar panel: 3 populations across the fixed n_tx bins. Pass
    tick_fs / label_fs = None to take the sizes from rcParams."""
    x = np.arange(len(N_TX_BIN_LABELS)); w = BAR_WIDTH
    for j, pop in enumerate(_POP_ORDER):
        sp = (s[s['population'] == pop]
              .set_index('ntx_bin').reindex(N_TX_BIN_LABELS))
        y = sp['median'].to_numpy()
        lo = sp['ci_lo'].to_numpy(); hi = sp['ci_hi'].to_numpy()
        err = np.vstack([y - lo, hi - y])
        xs = x + (j - 1) * w
        ax.bar(xs, y, w, color=_POP_COLOR[pop],
               label=_POP_LABEL[pop], yerr=err, capsize=1.5,
               error_kw=dict(lw=0.6), linewidth=0)
        if BAR_LABELS:
            for xi, yi, hii in zip(xs, y, hi):
                if not np.isfinite(yi):
                    continue
                top = hii if np.isfinite(hii) else yi
                a = ax.annotate(_fmt_bar_label(yi), xy=(xi, top),
                                xytext=(0, 1.0), textcoords='offset points',
                                ha='center', va='bottom',
                                rotation=BAR_LABEL_ROTATION,
                                fontsize=BAR_LABEL_FONTSIZE,
                                color=_POP_COLOR[pop],
                                path_effects=[pe.withStroke(linewidth=1.0,
                                                            foreground='white')])
                ax.__dict__.setdefault('_bar_labels', []).append(a)
    if BAR_LABELS:
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y0 + (y1 - y0) * BAR_LABEL_HEADROOM)
    ax.set_xticks(x)
    tick_kw = {} if tick_fs is None else {'fontsize': tick_fs}
    label_kw = {} if label_fs is None else {'fontsize': label_fs}
    ax.set_xticklabels(N_TX_BIN_LABELS, rotation=45, ha='right', **tick_kw)
    ax.set_ylabel(axlab if show_ylab else '', **label_kw)
    ax.set_xlabel(_XLABEL if show_xlab else '', **label_kw)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(length=2.5)


def _declutter_bar_labels(fig, pad_pt=0.4, max_bumps=4):
    """Nudge colliding bar labels upward. Call AFTER tight_layout (final axes
    geometry). Greedy, left to right: a label that overlaps an already-placed
    label is raised one text-height at a time. Mostly hits the middle bar of a
    group when neighbours have near-equal heights."""
    if not BAR_LABELS:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px2pt = 72.0 / fig.dpi
    for ax in fig.axes:
        labs = sorted(ax.__dict__.get('_bar_labels', []),
                      key=lambda a: a.xy[0])
        placed = []
        for a in labs:
            for _ in range(max_bumps):
                bb = a.get_window_extent(r)
                hit = [p for p in placed
                       if bb.x0 < p.x1 + pad_pt / px2pt
                       and p.x0 < bb.x1 + pad_pt / px2pt
                       and bb.y0 < p.y1 + pad_pt / px2pt
                       and p.y0 < bb.y1 + pad_pt / px2pt]
                if not hit:
                    break
                dy = (max(p.y1 for p in hit) - bb.y0) * px2pt + pad_pt
                a.xyann = (a.xyann[0], a.xyann[1] + dy)
            placed.append(a.get_window_extent(r))


def _pop_legend(fig, ncol=3, y=1.0):
    handles = [Patch(facecolor=_POP_COLOR[p], label=_POP_LABEL[p])
               for p in _POP_ORDER]
    fig.legend(handles=handles, loc='upper center', ncol=ncol,
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, y),
               handlelength=1.1, columnspacing=1.6)


def _bin_summary(metric):
    """Back-compat shim for the downstream gap-ratio cell: per
    (cell_type, population, ntx_bin) median+CI. Wraps _summary_by, renaming the
    generic 'group' column back to 'cell_type'."""
    return (_summary_by(metric, 'cell_type')
            .rename(columns={'group': 'cell_type'}))

# %%
# =============================================================================
# (10) Figure families A–D, looped over the three metrics
# =============================================================================

# ---- (A) Supplement: small-multiples by cell type ---------------------------
def fig_by_celltype(metric):
    axlab = _YLABEL[metric]
    summ = _summary_by(metric, 'cell_type')
    cts = CELL_TYPES
    ncol = min(4, len(cts)); nrow = int(np.ceil(len(cts) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(PANEL_W * ncol, 2.1 * nrow),
                             squeeze=False)
    for k, ct in enumerate(cts):
        ax = axes[k // ncol][k % ncol]
        _draw_panel(ax, summ[summ['group'] == ct], axlab,
                    show_xlab=(k // ncol == nrow - 1),
                    show_ylab=(k % ncol == 0))
        ax.set_title(ct, fontsize=8)
    for k in range(len(cts), nrow * ncol):
        axes[k // ncol][k % ncol].axis('off')
    _pop_legend(fig, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    _declutter_bar_labels(fig)
    _save_paper(fig, f"A_supp_by_celltype_{metric}", metric, summ,
                cmp['cell_type'].isin(cts))
    show_figures()
    plt.close(fig)


# ---- (B) Aggregated: single panel, all cells pooled -------------------------
# Exact size (w, h in pt) of the combined panel in figure_3, and the scale of the
# native canvas it is drawn on: inside page_type(scale) the tick labels, axis
# labels and legend print at TYPE_PT (ebbf_analysis.figures.output).
AGG_BOX_PT, AGG_SCALE = (308, 127), 1.59
AGG_METRICS = ('contamination_enrichment', 'marker_enrichment')
AGG_NAME = 'B_aggregated_contamination_marker_enrichment'


def fig_aggregated_pair(metrics=AGG_METRICS):
    """All cells pooled: one grouped-bar axes per metric, side by side, under a
    single population legend."""
    with page_type(AGG_SCALE):
        fig, axes = plt.subplots(1, len(metrics), figsize=panel_canvas(AGG_BOX_PT, AGG_SCALE))
        for ax, metric in zip(axes, metrics):
            summ = _summary_by(metric, None)
            # two-line y label: the axes are short
            _draw_panel(ax, summ[summ['group'] == 'ALL'], _YLABEL[metric].replace(' ', '\n', 1),
                        tick_fs=None, label_fs=None)
            attach_data(fig, cmp[['sample', 'cell_type', 'population', 'n_total_tx', 'ntx_bin',
                                  metric]], f'{metric}_per_cell')
            attach_data(fig, summ, f'{metric}_bars_median_ci')
        top = top_legend(fig, [Patch(facecolor=_POP_COLOR[p], label=_POP_LABEL[p])
                               for p in _POP_ORDER])
        fig.tight_layout(rect=(0, 0, 1, 1 - top))
        _declutter_bar_labels(fig)
        save(fig, AGG_NAME, size_pt=AGG_BOX_PT, dpi=300)
    show_figures()
    plt.close(fig)


# ---- (C) By tissue sample: small-multiples ----------------------------------
def fig_by_sample(metric):
    axlab = _YLABEL[metric]
    summ = _summary_by(metric, 'sample')
    samps = SAMPLE_ORDER
    ncol = min(4, len(samps)); nrow = int(np.ceil(len(samps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(PANEL_W * ncol, 2.1 * nrow),
                             squeeze=False)
    for k, sm in enumerate(samps):
        ax = axes[k // ncol][k % ncol]
        _draw_panel(ax, summ[summ['group'] == sm], axlab,
                    show_xlab=(k // ncol == nrow - 1),
                    show_ylab=(k % ncol == 0))
        ax.set_title(sm, fontsize=8)
    for k in range(len(samps), nrow * ncol):
        axes[k // ncol][k % ncol].axis('off')
    _pop_legend(fig, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    _declutter_bar_labels(fig)
    _save_paper(fig, f"C_by_sample_{metric}", metric, summ,
                cmp['sample'].isin(samps))
    show_figures()
    plt.close(fig)


# ---- (D) Heatmaps: rows = cell type | sample, cols = methods ----------------
def _method_matrix(metric, group_col):
    """One scalar per (group, population): median over all cells of that group
    & population (n_tx-pooled; the bin-resolved view is panels A/C). Returns a
    (groups x 3) frame in _POP_ORDER column order."""
    order = CELL_TYPES if group_col == 'cell_type' else SAMPLE_ORDER
    M = np.full((len(order), len(_POP_ORDER)), np.nan)
    N = np.zeros_like(M, dtype=int)
    for i, g in enumerate(order):
        sub = cmp[cmp[group_col] == g]
        for j, pop in enumerate(_POP_ORDER):
            v = sub.loc[sub['population'] == pop, metric].to_numpy()
            v = v[np.isfinite(v)]
            if len(v) >= MIN_PER_BIN:
                M[i, j] = np.median(v); N[i, j] = len(v)
    return pd.DataFrame(M, index=order, columns=_POP_ORDER), \
           pd.DataFrame(N, index=order, columns=_POP_ORDER)


def fig_heatmap(metric, group_col, tag, row_normalize=False):
    """Heatmap of median metric: rows = group (cell type | sample),
    cols = methods. Cells annotated with the absolute median.
    row_normalize=False -> color on absolute scale (compare magnitudes across
    rows); True -> color each row by within-row z-score (compare methods within
    a row when row baselines differ a lot)."""
    axlab = _YLABEL[metric]
    higher_is_better = dict((m[0], m[2]) for m in METRICS)[metric]
    M, N = _method_matrix(metric, group_col)
    order = list(M.index)
    cmap = 'RdYlGn' if higher_is_better else 'RdYlGn_r'
    vals = M.to_numpy(float)
    if row_normalize:
        mu = np.nanmean(vals, axis=1, keepdims=True)
        sd = np.nanstd(vals, axis=1, keepdims=True)
        color_vals = (vals - mu) / np.where(sd == 0, np.nan, sd)
        cbar_lab = f"within-row z (median {axlab.lower()})"
    else:
        color_vals = vals
        cbar_lab = f"median {axlab.lower()}"
    fig_h = max(1.6, 0.30 * len(order) + 1.0)
    fig, ax = plt.subplots(figsize=(3.2, fig_h))
    im = ax.imshow(color_vals, aspect='auto', cmap=cmap)
    ax.set_xticks(range(len(_POP_ORDER)))
    ax.set_xticklabels([_POP_SHORT[p] for p in _POP_ORDER],
                       rotation=30, ha='right', fontsize=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=7)
    cfin = color_vals[np.isfinite(color_vals)]
    thr = (cfin.max() + cfin.min()) / 2 if cfin.size else 0
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i, j]):
                dark = np.isfinite(color_vals[i, j]) and color_vals[i, j] > thr
                ax.text(j, i, f"{vals[i, j]:.3f}", ha='center', va='center',
                        fontsize=6, color='white' if dark else 'black')
            else:
                ax.text(j, i, 'n/a', ha='center', va='center', fontsize=6,
                        color='0.5')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label(cbar_lab, fontsize=6.5)
    ax.set_xticks(np.arange(-.5, len(_POP_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(order), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(which='minor', length=0)
    ax.tick_params(which='major', length=0)
    fig.tight_layout()
    suffix = f"{tag}_rownorm" if row_normalize else tag
    _save_paper(fig, f"D_heatmap_{suffix}_{metric}")
    show_figures()
    plt.close(fig)


# ---- Drive all four families across the three metrics -----------------------
SAMPLE_ORDER = [c for c in CANCERS if c in set(cmp['sample'].unique())]
print(f"Samples in comparator table ({len(SAMPLE_ORDER)}): {SAMPLE_ORDER}\n")

for col, lab, hib, _ax in METRICS:
    print(f"=== {lab} ===")
    fig_by_celltype(col)
    fig_by_sample(col)
    fig_heatmap(col, 'cell_type', 'celltype')
    fig_heatmap(col, 'cell_type', 'celltype', row_normalize=True)
    fig_heatmap(col, 'sample', 'sample')
    fig_heatmap(col, 'sample', 'sample', row_normalize=True)
    print()

fig_aggregated_pair()
