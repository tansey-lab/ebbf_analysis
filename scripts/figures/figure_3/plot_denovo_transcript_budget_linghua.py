# %% [markdown]
# # De novo cell transcript budget partition (lung cohort)
#
# Cell *count* is unconstrained — EBB&Flow can place as many de novo cells as it
# likes. The one hard constraint is the **transcript budget**: a region's
# transcripts are a fixed pool partitioned between nucleus-anchored cells and de
# novo cells, and the `DENOVO_MIN_NTX` floor sets the minimum a de novo cell must
# claim to exist.
#
# This script produces a single main-paper panel (Fig. 4d). For each cell type it plots
# the **de novo share of transcripts** against the **de novo share of cells** (at
# the operating floor). If de novo cells are full-bodied the two shares match and the point sits on the identity
# line; if they are transcript-poor (off-plane clipping or near-floor noise)
# the transcript share falls below the cell share. A fitted regression line and
# the Pearson correlation summarise how tightly the cohort tracks the diagonal.

# %% [markdown]
# ## Setup

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import (attach_data, page_pt, page_type, panel_canvas, save,
                                   show_figures, tables_dir)
configure()

# %%
import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from scipy import stats

# adjustText: force-directed label placement (pip install adjustText). Optional
# — the figure falls back to a simple offset if it isn't installed.
try:
    from adjustText import adjust_text
    _HAS_ADJUSTTEXT = True
except ImportError:
    _HAS_ADJUSTTEXT = False
    print("adjustText not found; using simple label offsets "
          "(pip install adjustText for automatic de-overlap).")

from ebbf_analysis.analyses.denovo_cell import denovo_cell_loads
from ebbf_analysis.registry import LINGHUA_CANCERS

# Font fallback chain identical to the other Fig. 4 scripts so the figures
# typeset with matching metrics.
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
# Config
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
EBB_METHOD = 'EBB&Flow'

# Sample ordering AAH -> AIS -> LUAD (progression axis explicit).
_STAGE_RANK = {'AAH': 0, 'AIS': 1, 'LUAD': 2}
def _stage_of(cancer):
    for s, r in _STAGE_RANK.items():
        if cancer.endswith(s):
            return r
    return len(_STAGE_RANK)
CANCERS = sorted(LINGHUA_CANCERS, key=_stage_of)

# Marker-construction params: identical to the reference defaults so the cohort-shared marker cache (and the denovo_cell_loads cache)
# is reused (LuCA on the lung cohort).
LFC_FLOOR = 2.0
SCORE_Q = 0.50
MAX_MARKERS = 50
PVAL_CUTOFF = 0.01
MIN_MARKERS_BEFORE_FALLBACK = 5
MIN_SCRNA_CELLS = 50
ANNOTATION_COL = 'harmonized_annotation'
SCRNA_REFERENCE = None

# Operating floor (the value the other de novo panels use).
DENOVO_MIN_NTX = 50

# EBB&Flow brand purple for the de novo points.
DENOVO_COLOR = '#534AB7'
_HALO = [pe.Stroke(linewidth=3.0, foreground='white'), pe.Normal()]

FIGDIR = Path(tables_dir("plot_denovo_transcript_budget_linghua"))
FIGDIR.mkdir(parents=True, exist_ok=True)
print(f"Cohort ({len(CANCERS)} samples, AAH->AIS->LUAD): " + ", ".join(CANCERS))

# %% [markdown]
# ## Load per-cell transcript loads
#
# `denovo_cell_loads` returns one row per EBB&Flow cell with **no de novo floor
# applied** — anchored and de novo cells alike. The floor is applied below as an
# in-memory filter on `n_tx`.

# %%
from tqdm import tqdm
# =============================================================================
# Load
# =============================================================================
frames, missing = [], []
for cancer in tqdm(CANCERS):
    try:
        df = denovo_cell_loads(
            cancer=cancer, version=HEADLINE_VERSION,
            lfc_floor=LFC_FLOOR, score_quantile=SCORE_Q, max_markers=MAX_MARKERS,
            pval_cutoff=PVAL_CUTOFF,
            min_markers_before_fallback=MIN_MARKERS_BEFORE_FALLBACK,
            min_scrna_cells=MIN_SCRNA_CELLS, annotation_col=ANNOTATION_COL,
            scrna_reference=SCRNA_REFERENCE, recompute=False)
    except (FileNotFoundError, ValueError) as e:
        print(f"  [skip] {cancer}: {type(e).__name__}: {e}")
        missing.append(cancer); continue
    df['stage'] = next((s for s in _STAGE_RANK if cancer.endswith(s)), 'NA')
    frames.append(df)

cells_df = pd.concat(frames, ignore_index=True)
print(f"\nLoaded {len(CANCERS) - len(missing)}/{len(CANCERS)} samples; "
      f"{len(cells_df):,} cells")

# Cell-type order by total abundance (most cells first).
_ct_tot = cells_df.groupby('cell_type').size().sort_values(ascending=False)
CELL_TYPES = list(_ct_tot.index)

# Check the columns the figure needs.
_need = {'cell_type', 'is_anchored', 'n_tx'}
assert _need <= set(cells_df.columns), f"missing columns: {_need - set(cells_df.columns)}"
assert cells_df['is_anchored'].dtype == bool
assert (cells_df['n_tx'] >= 0).all()

# %% [markdown]
# ## Figure: the transcript budget partition
#
# For each cell type, two shares (at the operating floor `DENOVO_MIN_NTX`):
#
# - **de novo share of cells** = de novo cells / all cells
# - **de novo share of transcripts** = Σ n_tx in de novo cells / Σ n_tx in all cells
#
# Points on the identity line carry an anchored-like transcript load; points
# below it are numerous-but-transcript-poor. The OLS fit and Pearson *r* (over
# cell types, weighted equally) quantify how tightly the cohort hugs the
# diagonal.

# %%
# =============================================================================
# Transcript budget partition: de novo share of transcripts vs of cells
# =============================================================================
_floor = DENOVO_MIN_NTX
cf = cells_df[cells_df['is_anchored'] | (cells_df['n_tx'] >= _floor)]

rows = []
for ct in CELL_TYPES:
    s = cf[cf['cell_type'] == ct]
    d = s[~s['is_anchored']]; a = s[s['is_anchored']]
    n_d, n_a = len(d), len(a)
    if n_d + n_a == 0:
        continue
    tx_tot = s['n_tx'].sum()
    rows.append({
        'cell_type': ct, 'n_denovo': n_d, 'n_anchored': n_a,
        'n_cells': n_d + n_a,
        'cell_share': n_d / (n_d + n_a),
        'tx_share': (d['n_tx'].sum() / tx_tot) if tx_tot > 0 else np.nan,
    })
share = pd.DataFrame(rows)

# Keep only finite points for the fit / correlation.
fit_df = share[np.isfinite(share['cell_share']) & np.isfinite(share['tx_share'])].copy()
x = fit_df['cell_share'].to_numpy()
y = fit_df['tx_share'].to_numpy()

# Pearson r (+ p) and an OLS regression line.
r, p_val = stats.pearsonr(x, y)
slope, intercept = np.polyfit(x, y, 1)
# scipy can underflow p to exactly 0.0 at very high |r|; recompute from the
# t-statistic so the scientific-notation value is always a real (tiny) number.
_n = len(fit_df)
if p_val == 0.0 and _n > 2 and abs(r) < 1.0:
    _t_stat = r * np.sqrt((_n - 2) / (1 - r**2))
    p_val = 2 * stats.t.sf(abs(_t_stat), _n - 2)
p_str = f'p = {p_val:.1e}' if p_val > 0 else 'p < 1e-300'
print(f"Pearson r = {r:.3f} ({p_str});  OLS: tx_share = "
      f"{slope:.3f}·cell_share + {intercept:.3f}  (n = {_n} types)")

# -----------------------------------------------------------------------------
# Figure
# -----------------------------------------------------------------------------
# Exact size (w, h in pt) of the panel in figure_3, and the scale of the native
# canvas it is drawn on: inside page_type(scale) its tick labels, axis labels and
# legends print at TYPE_PT (ebbf_analysis.figures.output).
PANEL_BOX_PT, PANEL_SCALE = (141, 140), 3.15
with page_type(PANEL_SCALE):
    fig, ax = plt.subplots(figsize=panel_canvas(PANEL_BOX_PT, PANEL_SCALE))

    # Axis limit: square, padded above the largest share (extra headroom so the
    # largest discs and their labels clear the frame).
    _lim = max(0.05, min(1.0, float(np.nanmax([x.max(), y.max()])) * 1.22))

    # (1) identity line.
    identity_line, = ax.plot([0, _lim], [0, _lim], ls='--', color='0.55', lw=1.2,
                             zorder=1)

    # (1) regression line, drawn across the visible x-range.
    _xx = np.array([0, _lim])
    reg_line, = ax.plot(_xx, slope * _xx + intercept, ls='-', color=DENOVO_COLOR,
                        lw=1.8, alpha=0.9, zorder=2)

    # (3) marker size as a readable function of total cell count (log scale).
    _logn = np.log10(fit_df['n_cells'].to_numpy())
    _lo, _hi = _logn.min(), _logn.max()
    _S_MIN, _S_MAX = 45, 430
    def _size_for_logn(v):
        t = 0.0 if _hi == _lo else (v - _lo) / (_hi - _lo)
        return _S_MIN + (_S_MAX - _S_MIN) * t
    sz = _size_for_logn(_logn)

    ax.scatter(x, y, s=sz, color=DENOVO_COLOR, alpha=0.85, edgecolor='white',
               linewidth=0.9, zorder=4)

    # Axes limits/aspect set BEFORE label placement so adjustText computes overlaps
    # in the final coordinate frame.
    ax.set_xlabel('De novo share of cells')
    ax.set_ylabel('De novo share of transcripts')
    ax.set_xlim(0, _lim); ax.set_ylim(0, _lim)
    ax.set_aspect('equal')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (2) legible cell-type labels with a white halo. adjustText runs a force-
    # directed layout that pushes labels off each other and off the markers, then
    # draws a thin leader back to each anchor. Falls back to a simple away-from-fit
    # offset if adjustText isn't installed.
    if _HAS_ADJUSTTEXT:
        texts = []
        for _, rr in fit_df.iterrows():
            t = ax.text(rr['cell_share'], rr['tx_share'], rr['cell_type'],
                        fontsize=page_pt('tick'), fontweight='medium', color='#1a1a1a', zorder=5)
            t.set_path_effects(_HALO)
            texts.append(t)
        adjust_text(
            texts, x=x, y=y, ax=ax,
            expand=(1.3, 1.6),
            force_text=(0.4, 0.6), force_static=(0.3, 0.5),
            min_arrow_len=3,
            arrowprops=dict(arrowstyle='-', color='0.6', lw=0.5),
        )
    else:
        for (_, rr), s_i in zip(fit_df.iterrows(), sz):
            cx, cy = rr['cell_share'], rr['tx_share']
            resid = cy - (slope * cx + intercept)
            rad = 0.5 * np.sqrt(s_i)
            pad = rad + 5
            if resid >= 0:
                dx, dy, ha, va = -pad, pad, 'right', 'bottom'
            else:
                dx, dy, ha, va = pad, -pad, 'left', 'top'
            txt = ax.annotate(
                rr['cell_type'], (cx, cy),
                xytext=(dx, dy), textcoords='offset points',
                fontsize=page_pt('tick'), fontweight='medium', color='#1a1a1a',
                ha=ha, va=va, zorder=5,
                arrowprops=dict(arrowstyle='-', color='0.6', lw=0.5,
                                shrinkA=0, shrinkB=rad + 1),
            )
            txt.set_path_effects(_HALO)

    # Pearson r annotation, top-left inside the axes.
    ax.text(0.035, 0.965,
            f"Pearson $r$ = {r:.2f}\n{p_str}",
            transform=ax.transAxes, ha='left', va='top', fontsize=page_pt('label'),
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='0.8', linewidth=0.6, alpha=0.95))

    # (1) line legend: identity + regression.
    line_handles = [
        Line2D([0], [0], ls='--', color='0.55', lw=1.2,
               label='Identity'),
        Line2D([0], [0], ls='-', color=DENOVO_COLOR, lw=1.8,
               label=f'OLS fit\n(slope {slope:.2f})'),
    ]
    leg1 = ax.legend(handles=line_handles, loc='lower right', frameon=False,
                     handlelength=1.6, borderaxespad=0.1)
    ax.add_artist(leg1)

    # (3) size legend: # of cells. Round the data range to clean log decades.
    _n_lo, _n_hi = fit_df['n_cells'].min(), fit_df['n_cells'].max()
    _ticks = [t for t in (1e2, 1e3, 1e4, 1e5, 1e6)
              if _n_lo * 0.5 <= t <= _n_hi * 2]
    if len(_ticks) < 2:
        _ticks = sorted({int(_n_lo), int(_n_hi)})
    def _fmt_n(v):
        v = float(v)
        if v >= 1e6: return f"{v/1e6:.0f}M"
        if v >= 1e3: return f"{v/1e3:.0f}k"
        return f"{v:.0f}"
    size_handles = [
        Line2D([], [], marker='o', linestyle='None',
               markersize=np.sqrt(_size_for_logn(np.log10(t))),
               markerfacecolor='0.45', markeredgecolor='white',
               markeredgewidth=0.8, alpha=0.7, label=_fmt_n(t))
        for t in _ticks
    ]
    leg2 = ax.legend(handles=size_handles, title='# of cells', loc='upper left',
                     bbox_to_anchor=(0.0, 0.86), frameon=False,
                     title_fontsize=mpl.rcParams['legend.fontsize'], labelspacing=0.5,
                     handletextpad=0.8,
                     borderaxespad=0.6)
    leg2._legend_box.align = 'left'
    ax.add_artist(leg2)

    fig.tight_layout()
    attach_data(fig, fit_df, 'per_cell_type')
    attach_data(fig, pd.DataFrame([{'pearson_r': r, 'p': p_val, 'ols_slope': slope,
                                    'ols_intercept': intercept, 'n_cell_types': _n}]), 'fit')
    save(fig, f'fig1_tx_budget_partition_floor{DENOVO_MIN_NTX}', size_pt=PANEL_BOX_PT, dpi=300)
show_figures()

# ---- compact table ----
print("\nTranscript budget partition per cell type (floor = "
      f"{DENOVO_MIN_NTX} tx):")
_t = fit_df.sort_values('cell_share', ascending=False).copy()
for c in ['cell_share', 'tx_share']:
    _t[c] = _t[c].map(lambda v: f"{v:.3f}")
print(_t[['cell_type', 'n_cells', 'n_denovo', 'n_anchored',
          'cell_share', 'tx_share']].to_string(index=False))
