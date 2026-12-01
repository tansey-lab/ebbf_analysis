# %% [markdown]
# # Split-cell discriminant figures — cervical_atera
#
# Plot only: the statistics are computed and cached by
# `ebbf-analysis split-discriminant` (`ebbf_analysis.analyses.split_discriminant`).
#
# The panels:
#
# 1. A split-pair UMAP: split families on the anchored-singlet manifold, points
#    colored by the A↔B discriminant.
# 2. `bracket`: a per-pair waterfall showing daughters bracket their platform-segmentation parent on the
#    split axis more often than a count-shuffled permutation baseline, across all
#    eligible two-type split pairs, with a pooled "All pairs" row on top.

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, page_pt, page_type, save, tables_dir
configure()

# %% [markdown]
# ## Config

# %%
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.patheffects as pe
from scipy.stats import gaussian_kde

from ebbf_analysis.analyses import split_discriminant as sd

warnings.filterwarnings('ignore')

# Same font chain and embedded TrueType text as the other figure scripts (the
# matplotlib default Type 3 fonts reach Illustrator as outlines).
_available = {f.name for f in fm.fontManager.ttflist}
_FONT = next((c for c in ('Arial', 'Liberation Sans', 'DejaVu Sans') if c in _available),
             mpl.rcParams['font.family'][0])
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [_FONT, 'Arial', 'Liberation Sans', 'DejaVu Sans'],
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Both panels are saved at an exact size: (w, h) in pt as placed in figure_2.ai,
# and the scale of the native canvas they are drawn on. Drawn inside
# page_type(scale), their tick labels, axis labels, titles and legends print at
# TYPE_PT (ebbf_analysis.figures.output).
PANEL_BOXES = {
    'umap_Macrophage_Tumor': (245, 117, 3.4),
    'bracket':               (195, 245, 2.73),
}


def panel_figsize(name):
    w, h, k = PANEL_BOXES[name]
    return (w * k / 72, h * k / 72)


def save_panel(fig, name):
    save(fig, name, size_pt=PANEL_BOXES[name][:2], dpi=300)

CANCER  = 'cervical_atera'
from ebbf_analysis.registry import RELEASE
VERSION = RELEASE

FIG_DIR = Path(tables_dir("split_discriminant_figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

print(f'{CANCER} / {VERSION}')

_BUILT = None

def _get_built():
    """Lazily build (and keep) the split+anchored AnnData for this session."""
    global _BUILT
    if _BUILT is None:
        _BUILT = sd.build_split_and_anchored(CANCER, VERSION)
    return _BUILT

# %% [markdown]
# ## Compute (cached)
#
# `build_split_and_anchored` is the only expensive step that is *not* parquet-cached
# (it returns AnnData). Building it once here and passing it as `built=` means a
# cold run does one build instead of two; on a warm run both entry points hit their
# parquet caches and the build is skipped entirely.

# %%
TYPE_A, TYPE_B = 'Macrophage', 'Tumor'

emb_cached = sd.is_cached_embedding(CANCER, TYPE_A, TYPE_B, VERSION)
brk_cached = sd.is_cached_bracket(CANCER, VERSION)

def load_pair(type_a, type_b):
    """Discriminant embedding for one type pair; builds only on a cold cache."""
    built = None if sd.is_cached_embedding(CANCER, type_a, type_b, VERSION) else _get_built()
    return sd.discriminant_embedding(CANCER, type_a, type_b, VERSION, built=built)


fam_stats = sd.bracket_statistics(
    CANCER, VERSION,
    built=None if sd.is_cached_bracket(CANCER, VERSION) else _get_built(),
)

emb = load_pair(TYPE_A, TYPE_B)

_b = fam_stats.dropna(subset=['real_bracket'])
print(f"{len(emb):,} embedding rows "
      f"({(emb['role'] != 'anchored').sum():,} split cells, "
      f"{emb['n_families'].iloc[0]:,} families)")
print(f"{len(fam_stats):,} families ({fam_stats['pair'].nunique()} pairs); "
      f"bracket real={_b['real_bracket'].mean():.1%} "
      f"perm={_b['perm_bracket_frac'].mean():.1%} "
      f"(gap {_b['real_bracket'].mean() - _b['perm_bracket_frac'].mean():+.1%})")

# %% [markdown]
# ## Figure 1 — Fibroblast↔CD4T splits on the anchored manifold
#
# Anchored cells of each pole type are painted as a KDE in that pole's endpoint
# color; platform-segmentation parents (left) and daughters (right) are drawn on top, colored by the
# A↔B discriminant. Parents sit near the middle of the axis; daughters resolve
# toward the two poles.

# %%
DIVERGING = mpl.cm.coolwarm   # endpoints define the two pole colors

bg  = emb[emb['role'] == 'anchored']
par = emb[emb['role'] == 'mm_parent']
dau = emb[emb['role'] == 'daughter']
split = emb[emb['role'] != 'anchored']

norm = Normalize(vmin=-1, vmax=1)

# KDE grid window from the split cells.
sx, sy = split['umap_1'].values, split['umap_2'].values
xlo, xhi = np.percentile(sx, [.1, 99.9])
ylo, yhi = np.percentile(sy, [.1, 99.9])
pad_x, pad_y = 0.08 * (xhi - xlo), 0.08 * (yhi - ylo)
xlo, xhi, ylo, yhi = xlo - pad_x, xhi + pad_x, ylo - pad_y, yhi + pad_y
xx, yy = np.mgrid[xlo:xhi:200j, ylo:yhi:200j]
grid = np.vstack([xx.ravel(), yy.ravel()])

# Density quantile levels: contours enclose this fraction of the KDE mass.
MASS_LEVELS = [0.95, 0.85, 0.70, 0.55, 0.40, 0.25]

def _mass_levels(dens, fracs=MASS_LEVELS):
    """Density values whose superlevel sets contain `fracs` of the total mass."""
    flat = np.sort(dens.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    return np.sort([flat[np.searchsorted(cum, f)] for f in fracs])


# Compute each pole's anchored KDE once; identical contours on both panels.
pole_kde = {}
for t, c in [(TYPE_A, DIVERGING(0.0)), (TYPE_B, DIVERGING(1.0))]:
    pts = bg.loc[bg['cell_type'] == t, ['umap_1', 'umap_2']].values.T
    if pts.shape[1] < 10:
        continue
    dens = gaussian_kde(pts)(grid).reshape(xx.shape)
    peak = np.unravel_index(dens.argmax(), dens.shape)
    pole_kde[t] = dict(dens=dens, color=c, levels=_mass_levels(dens),
                       mode=(xx[peak], yy[peak]))


def bg_kde(ax):
    """Line contours at density quantiles."""
    for t, k in pole_kde.items():
        ax.contour(xx, yy, k['dens'], levels=k['levels'],
                   colors=[k['color']],
                   linewidths=np.linspace(0.4, 1.3, len(k['levels'])),
                   alpha=0.7, zorder=1)


def label_poles(ax, pts, n_grid=60, point_weight=10.0):
    """Name each pole near its density mode, at the spot that covers the fewest
    of the plotted points `pts` (n x 2, data units) and lies inside the axes.

    Every candidate on an n_grid x n_grid lattice is scored by the number of
    points under the label (each counting `point_weight`) plus its distance
    from the mode in label heights, so a label moves off the mode only as far
    as it takes to clear the points. Call after the layout is final.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer)
    pts_px = ax.transData.transform(pts)
    gx, gy = np.meshgrid(np.linspace(ax_bb.x0, ax_bb.x1, n_grid),
                         np.linspace(ax_bb.y0, ax_bb.y1, n_grid))
    cand = np.column_stack([gx.ravel(), gy.ravel()])
    taken = []                                  # boxes of labels already placed
    for t, k in pole_kde.items():
        txt = ax.text(*k['mode'], t, color=k['color'], fontsize=page_pt('label'),
                      fontweight='bold', ha='center', va='center', zorder=5,
                      path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])
        bb = txt.get_window_extent(renderer)
        hw, hh = bb.width / 2 + 2, bb.height / 2 + 2      # half size plus a margin
        inside = ((cand[:, 0] - hw >= ax_bb.x0) & (cand[:, 0] + hw <= ax_bb.x1)
                  & (cand[:, 1] - hh >= ax_bb.y0) & (cand[:, 1] + hh <= ax_bb.y1))
        for ox0, oy0, ox1, oy1 in taken:
            inside &= ~((cand[:, 0] + hw > ox0) & (cand[:, 0] - hw < ox1)
                        & (cand[:, 1] + hh > oy0) & (cand[:, 1] - hh < oy1))
        c = cand[inside]
        covered = ((np.abs(pts_px[None, :, 0] - c[:, None, 0]) < hw)
                   & (np.abs(pts_px[None, :, 1] - c[:, None, 1]) < hh)).sum(axis=1)
        mode_px = ax.transData.transform(k['mode'])
        dist = np.hypot(*(c - mode_px).T) / bb.height
        best = c[np.argmin(point_weight * covered + dist)]
        txt.set_position(ax.transData.inverted().transform(best))
        taken.append((best[0] - hw, best[1] - hh, best[0] + hw, best[1] + hh))


UMAP_PANEL = 'umap_{}_{}'.format(TYPE_A, TYPE_B)
with page_type(PANEL_BOXES[UMAP_PANEL][2]):
    fig, axes = plt.subplots(1, 2, figsize=panel_figsize(UMAP_PANEL), sharex=True,
                             sharey=True, layout='constrained')

    for i, (ax, d, title) in enumerate([(axes[0], par, 'Platform segmentation original'),
                                        (axes[1], dau, 'EBB&Flow split')]):
        bg_kde(ax)
        ax.scatter(d['umap_1'], d['umap_2'], s=16, c=d['discriminant'],
                   cmap=DIVERGING, norm=norm, alpha=0.75,
                   linewidths=0.3, edgecolors='black', zorder=3)
        ax.set_title(title)
        ax.set_xlabel('UMAP 1')
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)

    axes[0].set_ylabel('UMAP 2')

    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIVERGING),
                        ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label(f'Discriminant\n\u2190 {TYPE_A}    {TYPE_B} \u2192')

    # Pole names go in last, once the layout is final, clear of the points
    # and inside the left panel.
    fig.canvas.draw()
    label_poles(axes[0], par[['umap_1', 'umap_2']].values)

    attach_data(fig, split[['role', 'parent_cell_id', 'umap_1', 'umap_2', 'discriminant']],
                'split_cells')
    attach_data(fig, bg.loc[bg['cell_type'].isin(pole_kde), ['cell_type', 'umap_1', 'umap_2']],
                'background_contours_anchored_cells')
    save_panel(fig, UMAP_PANEL)

# %% [markdown]
# ## Figure 2 — Bracket waterfall (permutation baseline + EBB&Flow improvement)
#
# Per pair: grey bar = permutation bracket rate (value inside); purple = EBB&Flow
# improvement over that baseline (red where daughters are *less* extremal than
# chance), with the signed difference inside. Stars are per-pair Wilcoxon (real vs
# permutation), computed by `sd.bracket_summary`.
#
# The bold **All pairs** row pools every family drawn below (family-weighted).
# Its stars come from `sd.bracket_pooled`: an exact Poisson-binomial null in which
# each family brackets with its own permutation probability. Dotted lines carry
# the pooled permutation (grey) and pooled EBB&Flow (purple) rates through the
# per-pair rows.

# %%
MIN_FAM_PLOT = 25          # pairs with fewer split families are not drawn or pooled
PERM_COLOR = '#bfbfbf'
REAL_COLOR = '#332288'
NEG_COLOR  = '#CC6677'   # daughters LESS extremal than chance
STAR_PAD   = 0.012
LABEL_PAD  = 0.008       # min clearance around an in-bar value label
LABEL_FS   = 6.5

pp   = sd.bracket_summary(fam_stats, min_fam_plot=MIN_FAM_PLOT)
pool = sd.bracket_pooled(fam_stats, min_fam_plot=MIN_FAM_PLOT)


def _stars(p):
    """Black stars for improvement (one-sided greater)."""
    if not np.isfinite(p):
        return 'n.s.'
    for cut, s in [(1e-4, '****'), (1e-3, '***'), (1e-2, '**'), (5e-2, '*')]:
        if p < cut:
            return s
    return 'n.s.'


def _red_stars(p_less):
    """Red stars if daughters significantly LESS extremal than chance."""
    if not np.isfinite(p_less):
        return ''
    for cut, s in [(1e-4, '****'), (1e-3, '***'), (1e-2, '**'), (5e-2, '*')]:
        if p_less < cut:
            return s
    return ''


def _text_width(s, **kw):
    """Width of a string in x-data units."""
    t = ax.text(0, 0, s, fontsize=LABEL_FS, **kw)
    bb = t.get_window_extent(renderer).transformed(ax.transData.inverted())
    t.remove()
    return bb.width


def _label_row(yi, perm, real, *, bold=False):
    """Baseline % inside the grey, signed improvement % inside the coloured
    segment (just outside the bar if it doesn't fit). Returns the right-most
    x used, so the stars go after it."""
    kw = dict(fontweight='bold') if bold else {}
    excess = real - perm
    grey_right = min(perm, real)               # visible grey extent
    seg_lo, seg_hi = sorted([perm, real])      # coloured segment
    perm_s = f'{100 * perm:.0f}%'
    exc_s = f'{100 * excess:+.0f}%'.replace('-', '\u2212')
    xmax = max(perm, real)

    if _text_width(perm_s, **kw) + 2 * LABEL_PAD < grey_right:
        ax.text(grey_right / 2, yi, perm_s, ha='center', va='center',
                fontsize=LABEL_FS, color='black', **kw)
    w = _text_width(exc_s, **kw)
    if w + 2 * LABEL_PAD < seg_hi - seg_lo:
        ax.text((seg_lo + seg_hi) / 2, yi, exc_s, ha='center', va='center',
                fontsize=LABEL_FS, color='white', **kw)
    else:
        ax.text(xmax + LABEL_PAD, yi, exc_s, ha='left', va='center',
                fontsize=LABEL_FS,
                color=REAL_COLOR if excess >= 0 else NEG_COLOR, **kw)
        xmax += LABEL_PAD + w
    return xmax


def _star_text(xpos, yi, p_gt, p_lt):
    red = _red_stars(p_lt)
    if red:
        ax.text(xpos, yi, red, va='center', ha='left', fontsize=7,
                color='#CC0000', fontweight='bold')
    else:
        ax.text(xpos, yi, _stars(p_gt), va='center', ha='left',
                fontsize=7, color='black')


# The helpers above read the module-level `ax` and `renderer` made here.
with page_type(PANEL_BOXES['bracket'][2]):
    y = np.arange(len(pp))
    y_pool = len(pp) + 0.9                         # pooled row sits above a gap
    fig, ax = plt.subplots(figsize=panel_figsize('bracket'))
    ax.set_xlim(0, 1.14)                           # fixed before measuring labels
    ax.set_ylim(-0.5, y_pool + 0.6)
    renderer = fig.canvas.get_renderer()

    # ---- per-pair rows ----
    bar_kw = dict(edgecolor='k', linewidth=0.3, height=0.8)
    ax.barh(y, pp['perm'], color=PERM_COLOR, label='Permutation baseline', **bar_kw)
    ax.barh(y, pp['excess'].clip(lower=0), left=pp['perm'], color=REAL_COLOR,
            label='EBB&Flow improvement', **bar_kw)
    ax.barh(y, pp['excess'].clip(upper=0), left=pp['perm'], color=NEG_COLOR,
            **bar_kw)

    for yi, row in pp.iterrows():
        xpos = _label_row(yi, row['perm'], row['real']) + STAR_PAD
        _star_text(xpos, yi, row['p_gt'], row['p_lt'])

    # ---- pooled row (same bar language, heavier outline) ----
    pool_kw = {**bar_kw, 'linewidth': 0.6}
    ax.barh(y_pool, pool['perm'], color=PERM_COLOR, **pool_kw)
    ax.barh(y_pool, pool['excess'], left=pool['perm'],
            color=REAL_COLOR if pool['excess'] >= 0 else NEG_COLOR, **pool_kw)
    xpos = _label_row(y_pool, pool['perm'], pool['real'], bold=True) + STAR_PAD
    _star_text(xpos, y_pool, pool['p_gt'], pool['p_lt'])
    ax.axhline(len(pp) - 0.3, color='k', lw=0.5)

    # Pooled reference lines through the per-pair rows.
    for x, c in [(pool['perm'], '#7f7f7f'), (pool['real'], REAL_COLOR)]:
        ax.vlines(x, -0.5, len(pp) - 0.3, colors=c, linestyles=(0, (2, 2)),
                  lw=0.7, zorder=0)

    ax.set_yticks(list(y) + [y_pool])
    ax.set_yticklabels([f'{p}  (n={n})' for p, n in zip(pp['pair'], pp['n_fam'])]
                       + [f"All pairs  (n={pool['n_fam']:,})"], fontsize=page_pt('row'))
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.set_xlabel('Fraction of splits whose platform-\n'
                  'segmentation original lies between\n'
                  'its two EBB&Flow split cells')
    # Legend in a strip above the plot, clear of the bars.
    leg = fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2,
                     frameon=False, columnspacing=1.0, handlelength=1.2,
                     borderaxespad=0.2)
    fig.canvas.draw()
    legend_frac = leg.get_window_extent().height / fig.bbox.height

    for name, sp in ax.spines.items():
        sp.set_visible(name == 'bottom')
    ax.tick_params(axis='x', length=3)
    ax.tick_params(axis='y', length=0)

    print(f"pooled: {pool['k_real']:,}/{pool['n_fam']:,} = {pool['real']:.1%} vs "
          f"perm {pool['perm']:.1%} (expected {pool['k_perm_expected']:,.0f}; "
          f"null 95% {pool['perm_lo']:.1%}-{pool['perm_hi']:.1%}), "
          f"{pool['n_pairs']} pairs")

    plt.tight_layout(rect=(0, 0, 1, 1 - legend_frac))
    _drawn = fam_stats.dropna(subset=['real_bracket'])
    attach_data(fig, _drawn[_drawn['pair'].isin(pp['pair'])][['pair', 'family', 'real_bracket',
                                                              'perm_bracket_frac', 'n_perm']],
                'per_family')
    attach_data(fig, pp.assign(test='one-sided paired Wilcoxon, real vs permutation'), 'per_pair')
    attach_data(fig, pd.DataFrame([{**pool, 'test': 'Poisson-binomial permutation null'}]), 'all_pairs')
    save_panel(fig, 'bracket')
