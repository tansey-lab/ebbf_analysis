# %% [markdown]
# # De novo share vs cell size, per cell type (all samples)
#
# Per sample and cell type:
#
# - **Size**: the median, over the type's platform-segmentation cells, of the mean distance of each cell's
#   transcripts to their centroid. These platform-segmentation cells are typed and confirmed from their own platform-segmentation counts, so EBB&Flow
#   never enters the size axis.
# - **De novo share**: confirmed de novo / (confirmed de novo + confirmed anchored), among EBB&Flow cells.
# - **Confirmation**: a cell keeps its classifier label iff ≥ `MIN_MARKER_TX` of its transcripts are markers of
#   that label, and its marker share is ≥ `FOLD_MIN` × the pooled share in cells of other lineages. CD4T and CD8T
#   are treated as one lineage.
# - **Types reported**: only types with ≥ `MIN_CELLS` confirmed anchored EBB&Flow cells and ≥ `MIN_CELLS`
#   confirmed platform-segmentation cells.
#
# The per-cell caches are built by `ebbf-analysis denovo-size` (`ebbf_analysis.analyses.denovo_size`). This
# script only reads them (`cache_only=True`), and any sample without caches is skipped with a note.
#
# **Conventions follow `figure_1_all_cancers.py`.**
#
# - **Dataset labels:** `DATASET_LABEL_OVERRIDES` / `prettify_cancer` (COAD, HCC, OV, CESC, BRCA, ccRCC,
#   Pancreas, P17 LUAD, …).
# - **Platform axis:** Xenium 5K, CosMx 6K, CosMx WTx, MERFISH 2.0 and Atera, shown as background bands with a
#   labelled bracket strip below the x-axis.
# - **Ordering:** `ALL_CANCERS`, sorted by platform.
#
# The taxonomy and band helpers are copied from that script. If they are ever lifted into
# `ebbf_analysis.registry`, import them here instead.

# %% [markdown]
# ## Setup

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, save, show_figures, tables_dir
configure()

# %%
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from scipy import stats

from ebbf_analysis.analyses.denovo_size import (size_vs_denovo, DEFAULT_FOLD_MIN, DEFAULT_MIN_MARKER_TX, DEFAULT_MIN_CELLS)
from ebbf_analysis.registry import (SPATCH_CANCERS, LINGHUA_CANCERS, SPATCH_COSMX_CANCERS, PUBLIC_COSMX_CANCERS, PUBLIC_MERFISH_CANCERS, ALL_CANCERS)

_available = {f.name for f in fm.fontManager.ttflist}
_FONT = next((c for c in ('Arial', 'Liberation Sans', 'DejaVu Sans') if c in _available),
             mpl.rcParams['font.family'][0])
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': [_FONT, 'Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
})
warnings.filterwarnings('ignore')

# ---- analysis settings -------------------------------------------------------
from ebbf_analysis.registry import RELEASE
VERSION = RELEASE
FOLD_MIN, MIN_MARKER_TX = DEFAULT_FOLD_MIN, DEFAULT_MIN_MARKER_TX   # 2.0, 5
DENOVO_MIN_NTX = 50
MIN_CELLS = DEFAULT_MIN_CELLS                                       # 100
INCLUDE_LINGHUA = True

FIGDIR = Path(tables_dir("plot_denovo_share_vs_tx_radius"))
FIGDIR.mkdir(parents=True, exist_ok=True)
def _save(fig, name):
    save(fig, f'{name}', bbox_inches='tight', dpi=300)
    print(f"  {FIGDIR}/{name}.{{pdf,png}}")

# %% [markdown]
# ## Platform taxonomy, dataset labels, band helpers
#
# These are copied from `figure_1_all_cancers.py`, cell "(0) Config".

# %%
PLATFORM_XENIUM_5K, PLATFORM_COSMX_6K, PLATFORM_COSMX_WTX = "xenium_5k", "cosmx_6k", "cosmx_wtx"
PLATFORM_MERFISH_2, PLATFORM_ATERA = "merfish_2", "atera"
PLATFORM_ORDER = (PLATFORM_XENIUM_5K, PLATFORM_COSMX_6K, PLATFORM_COSMX_WTX,
                  PLATFORM_MERFISH_2, PLATFORM_ATERA)
_PLATFORM_MEMBERS = {
    PLATFORM_XENIUM_5K: set(SPATCH_CANCERS) | set(LINGHUA_CANCERS) | {"cervical_xenium"},
    PLATFORM_COSMX_6K:  set(SPATCH_COSMX_CANCERS),
    PLATFORM_COSMX_WTX: set(PUBLIC_COSMX_CANCERS),
    PLATFORM_MERFISH_2: set(PUBLIC_MERFISH_CANCERS),
    PLATFORM_ATERA:     {"cervical_atera"},
}
_CANCER_PLATFORM = {c: p for p, members in _PLATFORM_MEMBERS.items() for c in members}
_unmapped = [c for c in ALL_CANCERS if c not in _CANCER_PLATFORM]
if _unmapped:
    raise ValueError(f"No platform mapping for {_unmapped}")

def cancer2platform(cancer):
    return _CANCER_PLATFORM[cancer]

def sort_cancers_by_platform(cancers, platform_order=PLATFORM_ORDER):
    rank = {p: i for i, p in enumerate(platform_order)}
    return sorted(cancers, key=lambda c: rank.get(cancer2platform(c), len(rank)))

TECH_SUFFIXES = ('_cosmx', '_atera', '_xenium', '_merfish')
DATASET_LABEL_OVERRIDES = {
    "coad": "COAD", "hcc": "HCC", "ov": "OV", "cervical_xenium": "CESC",
    "coad_cosmx": "COAD", "hcc_cosmx": "HCC", "ov_cosmx": "OV",
    "breast_cosmx": "BRCA", "kidney_cosmx": "ccRCC",
    "pancreas_cosmx": "Pancreas",          # NORMAL pancreas -- tissue label, not a cancer code
    "breast_merfish": "BRCA", "colon_merfish": "COAD",
    "cervical_atera": "CESC",
}

def prettify_cancer(code):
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

PLATFORM_COLORS = {
    PLATFORM_XENIUM_5K: "#1b9e9c", PLATFORM_COSMX_6K: "#e6ab02", PLATFORM_COSMX_WTX: "#d95f02",
    PLATFORM_MERFISH_2: "#e7298a", PLATFORM_ATERA: "#66a61e",
}
PLATFORM_DISPLAY_NAMES = {
    PLATFORM_XENIUM_5K: "Xenium 5K", PLATFORM_COSMX_6K: "CosMx 6K", PLATFORM_COSMX_WTX: "CosMx WTx",
    PLATFORM_MERFISH_2: "MERFISH 2.0", PLATFORM_ATERA: "Atera",
}
TECH_BAND_ALPHA = 0.10
TECH_BLOCK_GAP_SCALE = 1.25
DATASET_STEP = 1.28
OUTER_PAD = 0.12
TICK_LABEL_PAD_PT = 8

def _technology_blocks(datasets_order):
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

def _draw_technology_bands(ax, x_centers, datasets_order, band_alpha=TECH_BAND_ALPHA,
                           draw_bracket=True, bracket_thickness_pt=3.0,
                           bracket_label_pad_pt=2.5, tick_label_clearance_pt=4.0):
    x_centers = np.asarray(x_centers, dtype=float)
    blocks = _technology_blocks(datasets_order)
    n_total = len(datasets_order)
    ymin, ymax = ax.get_ylim()
    cursor = 0
    for tech, block in blocks:
        bc = x_centers[cursor:cursor + len(block)]
        step = (float(np.diff(bc).mean()) if len(block) > 1
                else float(np.diff(x_centers).mean()) if n_total > 1 else 1.0)
        ax.axvspan(bc[0] - step / 2, bc[-1] + step / 2, facecolor=PLATFORM_COLORS[tech],
                   alpha=band_alpha, zorder=0, lw=0)
        cursor += len(block)
    ax.set_ylim(ymin, ymax)
    if not draw_bracket:
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ys = [t.get_window_extent(renderer=renderer).y0 for t in ax.get_xticklabels() if t.get_visible()]
    low = min(ys) if ys else ax.transAxes.transform((0.5, 0.0))[1]
    pt = fig.dpi / 72.0
    by = low - tick_label_clearance_pt * pt - bracket_thickness_pt * pt / 2
    ly = by - bracket_thickness_pt * pt / 2 - bracket_label_pad_pt * pt
    inv = ax.transData.inverted()
    by_d, ly_d = inv.transform((0, by))[1], inv.transform((0, ly))[1]
    cursor = 0
    for tech, block in blocks:
        bc = x_centers[cursor:cursor + len(block)]
        step = (float(np.diff(bc).mean()) if len(block) > 1
                else float(np.diff(x_centers).mean()) if len(x_centers) > 1 else 1.0)
        left, right = bc[0] - step * 0.35, bc[-1] + step * 0.35
        ax.plot([left, right], [by_d, by_d], color=PLATFORM_COLORS[tech], lw=bracket_thickness_pt,
                solid_capstyle='butt', clip_on=False, zorder=5)
        ax.text((left + right) / 2, ly_d, PLATFORM_DISPLAY_NAMES[tech], ha='center', va='top',
                color=PLATFORM_COLORS[tech], fontsize=7.5, fontweight='bold', clip_on=False)
        cursor += len(block)

def _x_positions_with_tech_gaps(datasets_order, base_step=1.0, tech_gap_scale=TECH_BLOCK_GAP_SCALE):
    pos, x, prev = [], 0.0, None
    for ds in datasets_order:
        tech = cancer2platform(ds)
        if prev is not None:
            x += base_step * (tech_gap_scale if tech != prev else 1.0)
        pos.append(x)
        prev = tech
    return np.asarray(pos, dtype=float)

_EXCLUDED = set() if INCLUDE_LINGHUA else set(LINGHUA_CANCERS)
DATASETS = sort_cancers_by_platform([c for c in ALL_CANCERS if c not in _EXCLUDED])
DATASET_LABELS = {c: prettify_cancer(c) for c in DATASETS}
PANEL_TITLES = {c: f"{DATASET_LABELS[c]} ({PLATFORM_DISPLAY_NAMES[cancer2platform(c)]})" for c in DATASETS}

# %% [markdown]
# ## Cell-type colours
#
# Points are coloured by lineage family (one colour per family, shared by every sample): **Lymphoid** (CD4T,
# CD8T, T, NK, B, Plasma), **Myeloid** (Neutrophil, Mast, Monocyte, Macrophage, DC), **Stromal** (Fibroblast, SMC,
# Endothelial, Schwann) and **Epithelial** (Tumor, Epithelial, and pancreas Acinar, Ductal and Endocrine). Any type
# not listed is drawn grey and reported when the tables load.

# %%
CELLTYPE_FAMILY = {
    'CD4T': 'Lymphoid', 'CD8T': 'Lymphoid', 'T': 'Lymphoid', 'NK': 'Lymphoid', 'B': 'Lymphoid',
    'Neutrophil': 'Myeloid', 'Mast': 'Myeloid',
    'Monocyte': 'Myeloid', 'Macrophage': 'Myeloid', 'DC': 'Myeloid',
    'Plasma': 'Lymphoid',
    'Fibroblast': 'Stromal', 'SMC': 'Stromal', 'Endothelial': 'Stromal', 'Schwann': 'Stromal',
    'Tumor': 'Epithelial', 'Epithelial': 'Epithelial',
    'Acinar': 'Epithelial', 'Ductal': 'Epithelial',
    'Endocrine': 'Epithelial',
}
FAMILY_COLORS = {'Lymphoid': '#d62728', 'Myeloid': '#ff7f0e', 'Stromal': '#1f77b4', 'Epithelial': '#2ca02c'}
UNKNOWN_COLOR = '#9aa0a6'
ct_color = lambda t: FAMILY_COLORS.get(CELLTYPE_FAMILY.get(t), UNKNOWN_COLOR)

# %% [markdown]
# ## Load per-type tables (cache only)

# %%
def load_tables(fold_min=FOLD_MIN, min_marker_tx=MIN_MARKER_TX,
                denovo_min_ntx=DENOVO_MIN_NTX, min_cells=MIN_CELLS, verbose=True):
    tabs, missing = {}, []
    for s in DATASETS:
        try:
            tabs[s] = size_vs_denovo(s, VERSION, fold_min=fold_min, min_marker_tx=min_marker_tx,
                                     denovo_min_ntx=denovo_min_ntx, min_cells=min_cells,
                                     cache_only=True)
        except FileNotFoundError:
            missing.append(s)
    if verbose and missing:
        print(f"[skip] no caches yet for: {missing}")
    return tabs

def per_sample_rho(tabs):
    rows = []
    for s, t in tabs.items():
        ok = len(t) >= 4
        rho, p = stats.spearmanr(t['radius_um'], t['dn_share']) if ok else (np.nan, np.nan)
        rows.append({'sample': s, 'label': PANEL_TITLES[s], 'n_types': len(t), 'rho': rho, 'p': p,
                     'min_anchored': int(t['n_anchored'].min()) if len(t) else 0,
                     'ef_confirmed': t.attrs.get('ef_confirmed_frac', np.nan),
                     'mm_confirmed': t.attrs.get('mm_confirmed_frac', np.nan)})
    return pd.DataFrame(rows).set_index('sample')

tabs = load_tables()
summary = per_sample_rho(tabs)
unknown = sorted({t for tb in tabs.values() for t in tb['cell_type'] if t not in CELLTYPE_FAMILY})
if unknown:
    print(f"[colour] cell types without an assigned colour (drawn grey): {unknown}")
print(f"FOLD_MIN={FOLD_MIN:g}, MIN_MARKER_TX={MIN_MARKER_TX}, DENOVO_MIN_NTX={DENOVO_MIN_NTX}, MIN_CELLS={MIN_CELLS}")
print(summary.to_string(float_format=lambda v: f"{v:.3g}"))

# %% [markdown]
# ## Per-sample Spearman ρ (size vs de novo share)
#
# One bar per sample, grouped by platform. Each bar is annotated with ρ, its two-sided Spearman p-value, and the
# number of cell types reported. No pooling and no multiple-comparison correction.

# %%
def _fmt_p(p):
    if not np.isfinite(p):
        return 'p=n/a'
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"p<10$^{{{e + 1}}}$"
    return f"p={p:.2g}" if p < 0.1 else f"p={p:.2f}"

order = [c for c in DATASETS if c in summary.index and np.isfinite(summary.loc[c, 'rho'])]
s = summary.loc[order]
x = _x_positions_with_tech_gaps(order, base_step=DATASET_STEP)
fig, ax = plt.subplots(figsize=(max(4.5, 0.36 * len(order) + 1.6), 3.8))
ax.bar(x, s['rho'], color='#8a8a8a', edgecolor='white', linewidth=0.6, width=0.9, zorder=3)
for xi, (_, r) in zip(x, s.iterrows()):
    up = r['rho'] >= 0
    ax.text(xi, r['rho'] + (0.02 if up else -0.02),
            f"$\\rho$={r['rho']:+.2f}\n{_fmt_p(r['p'])}\n$n$={int(r['n_types'])}",
            ha='center', va='bottom' if up else 'top', fontsize=5.0, linespacing=1.05, zorder=4)
ax.axhline(0, color='0.4', lw=0.8, zorder=1)
ax.set_xticks(x)
ax.set_xticklabels([DATASET_LABELS[c] for c in order], rotation=60, ha='right', fontsize=6.5)
ax.tick_params(axis='x', pad=TICK_LABEL_PAD_PT)
ax.set_xlim(x[0] - DATASET_STEP / 2 - OUTER_PAD, x[-1] + DATASET_STEP / 2 + OUTER_PAD)
ax.set_ylim(min(-0.2, s['rho'].min() * 1.35), max(1.0, s['rho'].max()) * 1.32)
ax.set_ylabel('Spearman $\\rho$\n(transcript radius vs de novo fraction)')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
_draw_technology_bands(ax, x, order)
attach_data(fig, pd.concat([tabs[c].assign(sample=c) for c in order], ignore_index=True),
            'per_cell_type')
attach_data(fig, s.assign(test='Spearman, transcript radius vs de novo fraction'), 'per_dataset_rho')
_save(fig, f'bars_rho_fold{FOLD_MIN:g}_mk{MIN_MARKER_TX}_dn{DENOVO_MIN_NTX}_min{MIN_CELLS}')
show_figures()

# %% [markdown]
# ## Per-sample scatter

# %%
names = [n for n in DATASETS if n in tabs and len(tabs[n])]
ncol = 5
nrow = int(np.ceil(len(names) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.4 * nrow + 0.4), squeeze=False,
                        layout='constrained')
for ax, name in zip(axs.flat, names):
    t = tabs[name]
    for _, r in t.iterrows():
        ax.scatter(r['radius_um'], r['dn_share'], s=16, c=ct_color(r['cell_type']), zorder=3,
                   edgecolors='white', linewidths=0.3)
        ax.annotate(r['cell_type'], (r['radius_um'], r['dn_share']), fontsize=4.5,
                    xytext=(2, 1), textcoords='offset points')
    rr = summary.loc[name]
    ax.set_title(f"{PANEL_TITLES[name]}   $\\rho$={rr['rho']:+.2f}, {_fmt_p(rr['p'])}", fontsize=6.5)
    ax.tick_params(labelsize=5.5)
    ax.spines[['top', 'right']].set_visible(False)
for ax in axs.flat[len(names):]:
    ax.set_visible(False)
fig.supxlabel('median transcript distance to centroid ($\\mu m$)', fontsize=7)
fig.supylabel('De novo fraction', fontsize=7)
handles = [Line2D([], [], marker='o', ls='', color=c, markersize=5, label=f)
           for f, c in FAMILY_COLORS.items()]
fig.legend(handles=handles, loc='outside upper center', ncol=len(handles), frameon=False, fontsize=7)
attach_data(fig, pd.concat([tabs[n].assign(sample=n) for n in names], ignore_index=True),
            'per_cell_type')
attach_data(fig, summary.loc[names].assign(test='Spearman'), 'per_dataset_rho')
_save(fig, f'scatter_fold{FOLD_MIN:g}_mk{MIN_MARKER_TX}_dn{DENOVO_MIN_NTX}_min{MIN_CELLS}')
show_figures()

# %%
# =============================================================================
# Cell types aggregated across datasets.
#   (a) pooled: one point per (dataset, cell type), all datasets together
#   (b) per cell type: median across datasets (bars = IQR), types in >= MIN_DATASETS datasets
# Spearman rho / p / n shown on each panel. Points in (a) are not independent (types repeat
# across datasets, and radius scales differ by platform), so treat its p-value as descriptive.
# =============================================================================
from adjustText import adjust_text   # pip install adjustText

MIN_DATASETS = 3
pooled = pd.concat([t.assign(sample=s) for s, t in tabs.items() if len(t)], ignore_index=True)
pooled['family'] = pooled['cell_type'].map(CELLTYPE_FAMILY).fillna('Other')

agg = (pooled.groupby('cell_type')
             .agg(n_datasets=('sample', 'nunique'),
                  radius=('radius_um', 'median'),
                  r_lo=('radius_um', lambda v: v.quantile(.25)), r_hi=('radius_um', lambda v: v.quantile(.75)),
                  dn=('dn_share', 'median'),
                  d_lo=('dn_share', lambda v: v.quantile(.25)), d_hi=('dn_share', lambda v: v.quantile(.75))))
agg = agg[agg['n_datasets'] >= MIN_DATASETS]

def _stat_text(x, y, unit):
    rho, p = stats.spearmanr(x, y)
    return f"$\\rho$={rho:+.2f}, {_fmt_p(p)}, $n$={len(x)} {unit}"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), layout='constrained')

ax1.scatter(pooled['radius_um'], pooled['dn_share'], s=12, c=[ct_color(t) for t in pooled['cell_type']],
            edgecolors='white', linewidths=0.3, alpha=0.85, zorder=3)
ax1.set_title(f"All datasets pooled\n{_stat_text(pooled['radius_um'], pooled['dn_share'], 'dataset × type pairs')}",
              fontsize=7.5)

for ct, r in agg.iterrows():
    ax2.errorbar(r['radius'], r['dn'], xerr=[[r['radius'] - r['r_lo']], [r['r_hi'] - r['radius']]],
                 yerr=[[r['dn'] - r['d_lo']], [r['d_hi'] - r['dn']]], fmt='none',
                 ecolor=ct_color(ct), elinewidth=0.6, alpha=0.5, zorder=2)
    ax2.scatter(r['radius'], r['dn'], s=26, c=ct_color(ct), edgecolors='white', linewidths=0.4, zorder=3)
ax2.set_title(f"Median across datasets (bars: IQR; types in ≥{MIN_DATASETS} datasets)\n"
              f"{_stat_text(agg['radius'], agg['dn'], 'cell types')}", fontsize=7.5)

for ax in (ax1, ax2):
    ax.set_xlabel('Median transcript distance to centroid ($\\mu m$)')
    ax.set_ylabel('De novo fraction')
    ax.spines[['top', 'right']].set_visible(False)
handles = [Line2D([], [], marker='o', ls='', color=c, markersize=5, label=f) for f, c in FAMILY_COLORS.items()]
fig.legend(handles=handles, loc='outside upper center', ncol=len(handles), frameon=False, fontsize=7)
# labels start offset from their dots; adjustText separates them and draws leaders to the dots
xs, ys = agg['radius'].to_numpy(), agg['dn'].to_numpy()
dx, dy = 0.04 * np.ptp(xs), 0.05 * np.ptp(ys)
texts = [ax2.text(x + dx, y + dy, f"{ct} ({int(n)})", fontsize=5.5)
         for ct, n, x, y in zip(agg.index, agg['n_datasets'], xs, ys)]
adjust_text(texts, x=xs, y=ys, target_x=xs, target_y=ys, ax=ax2, expand=(1.2, 1.5), min_arrow_len=0,
            arrowprops=dict(arrowstyle='-', color='0.45', lw=0.5))
_pooled_tests = []
for _what, _x, _y in (('dataset x type pairs', pooled['radius_um'], pooled['dn_share']),
                      ('cell-type medians', agg['radius'], agg['dn'])):
    _rho, _p = stats.spearmanr(_x, _y)
    _pooled_tests.append({'points': _what, 'test': 'Spearman', 'rho': _rho, 'p': _p, 'n': len(_x)})
attach_data(fig, pooled, 'left_dataset_x_type_pairs')
attach_data(fig, agg, 'right_cell_type_median_iqr')
attach_data(fig, pd.DataFrame(_pooled_tests), 'tests')
_save(fig, f'scatter_pooled_fold{FOLD_MIN:g}_mk{MIN_MARKER_TX}_dn{DENOVO_MIN_NTX}_min{MIN_CELLS}')
show_figures()
print(agg.round(3).sort_values('radius').to_string())

# %% [markdown]
# ## Sensitivity to the two depth-related thresholds
#
# ρ per sample for `MIN_MARKER_TX` ∈ {3, 5} and `DENOVO_MIN_NTX` ∈ {50, 100}, with `FOLD_MIN` and `MIN_CELLS`
# fixed. This runs in memory from the same caches.

# %%
sens = {}
for mk in (3, 5):
    for dn in (50, 100):
        sens[f"mk{mk}/dn{dn}"] = per_sample_rho(load_tables(min_marker_tx=mk, denovo_min_ntx=dn,
                                                            verbose=False))['rho']
sens = pd.DataFrame(sens).reindex([n for n in DATASETS if n in tabs])
sens.index = [PANEL_TITLES[n] for n in sens.index]
print(sens.to_string(float_format=lambda v: f"{v:+.2f}"))
