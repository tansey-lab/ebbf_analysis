# %% [markdown]
# # Difficulty-driver scatter grid
#
# Supp. Fig. 5e (`fig_driver_grid`): a per-unit companion to the Fig. 2i
# `fig_gain_vs_difficulty_combined` panel. That figure
# collapses the per-unit (platform segmentation, EBB&Flow) relationship into per-dataset LOWESS
# curves; here we plot the underlying **atomic units** directly, one dot each,
# across five datasets, to see *what drives difficulty* in each metric.
#
# **Grid:** 5 rows (datasets: coad, hcc, ov, cervical_xenium, cervical_atera)
# × 2 columns (left = DE concordance, right = marker specificity). Every panel:
# x = platform segmentation, y = EBB&Flow, identity diagonal. Dots above the
# diagonal = EBB&Flow beats platform segmentation on that unit.
#
# - **DE concordance** — one dot per **cell-type pair**, drawn as a half-disc
#   split-marker (left = coarse class of `type_a`, right = `type_b`). A
#   same-coarse pair renders as a solid disc — the closely-related-type signal.
# - **Marker specificity** — one dot per **(cell_type, marker)** for markers of a
#   **single** cell type (k = 1, which removes the 1/k ceiling that promiscuous
#   markers place on specificity), colored by coarse cell-type class and sized by
#   the **reference margin**: the marker's mean log1p expression in its own type
#   minus that in the next-highest-expressing type, from the scRNA-seq reference
#   pseudobulk. Small margin = the reference itself separates the type poorly.
#
# No per-panel Spearman ρ, no OLS fit — this pass is about structure and
# legibility across datasets. Quantitative best/worst rankings are printed once
# at the end. No metric recompute: reads the same warm caches as the target
# figure, plus one warm reference pickle per dataset (marker lists + pseudobulk).

# %% [markdown]
# ## Setup — imports, fonts, Nature Biotech rcParams, save router

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, save, show_figures, tables_dir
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
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
from scipy import stats

from ebbf_analysis.analyses.contamination import (de_concordance, marker_specificity)
from ebbf_analysis.references import get_reference
from ebbf_analysis.references import resolve_scrna_reference

# adjustText drives the label placement (force-based repulsion so annotations
# avoid points, each other, and the axes edges). It is an extra dependency; if
# it is not in this kernel, install it with `pip install adjustText` (or
# `conda install -c conda-forge adjusttext`). We check here so the failure is a
# clear message at setup rather than deep inside the plotting cell.
try:
    from adjustText import adjust_text as _adjust_text  # noqa: F401
    _HAS_ADJUSTTEXT = True
except ImportError:
    _HAS_ADJUSTTEXT = False
    print("WARNING: adjustText not installed -- annotation placement will fail. "
          "Install with: pip install adjustText")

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

# %%
# =============================================================================
# Output routing: PDF only, split into main vs supplemental
# =============================================================================
FIG_ROOT = Path(tables_dir("figure_difficulty_drivers"))
MAIN_DIR = Path(tables_dir("figure_difficulty_drivers"))
SUPP_DIR = Path(tables_dir("figure_difficulty_drivers"))
MAIN_DIR.mkdir(parents=True, exist_ok=True)
SUPP_DIR.mkdir(parents=True, exist_ok=True)

MAIN_FIGURES = set()   # driver grid starts as supplemental

def _save(fig, name):
    """Write panel `name` into its paper figure folder(s)."""
    save(fig, name)

# %% [markdown]
# ## Config — datasets, methods, metric registry, coarse-type coloring
#
# Five datasets, one per row. `coad`/`hcc`/`ov` are Xenium (SPATCH);
# `cervical_xenium` and `cervical_atera` are the two cervical panels. EBB&Flow
# results are at the release version; platform segmentation is unversioned. The coarse-type
# map (including Neutrophil → Myeloid) and Paul Tol muted palette are copied from
# figure_2.py so the half-disc coloring matches the Fig. 3i type-pair panel
# (`fig3_observed_vs_expected`).

# %%
# =============================================================================
# Config
# =============================================================================
DATASETS = ['coad', 'hcc', 'ov', 'cervical_xenium', 'cervical_atera']
DATASET_LABELS = {
    'coad': 'COAD', 'hcc': 'HCC', 'ov': 'OV',
    'cervical_xenium': 'CESC (Xenium)',
    'cervical_atera': 'CESC (Atera)',
}
from ebbf_analysis.registry import RELEASE
HEADLINE_VERSION = RELEASE

BASELINE = ("MM Segmentation", None)
METHOD   = ("EBB&Flow", HEADLINE_VERSION)

# -----------------------------------------------------------------------------
# Metric registry: the two higher-is-better DE/specificity metrics.
# meta_cols carries the per-unit columns the coloring needs through the pivot
# (DE pairs on 'pair' but the half-disc needs type_a/type_b).
# -----------------------------------------------------------------------------
DE_METRICS = {
    'de_concordance': {
        'value_col':  'spearman',
        'loader':     de_concordance,
        'pair_cols':  ['pair'],
        'meta_cols':  ['type_a', 'type_b'],
        'unit':       'DE concordance',
        'title':      'DE concordance',
    },
    'marker_specificity': {
        'value_col':  'specificity',
        'loader':     marker_specificity,
        'pair_cols':  ['cell_type', 'marker'],
        'meta_cols':  ['cell_type', 'marker'],
        'unit':       'marker specificity',
        'title':      'Marker specificity',
    },
}

# -----------------------------------------------------------------------------
# Coarse cell-type classes + palette (as in figure_2.py, with
# Neutrophil -> Myeloid added).
# -----------------------------------------------------------------------------
COARSE_MAP = {
    'Tumor': 'Epithelial', 'Epithelial': 'Epithelial',
    'Fibroblast': 'Fibroblast', 'SMC': 'SMC', 'Endothelial': 'Endothelial',
    'Macrophage': 'Myeloid', 'Monocyte': 'Myeloid', 'DC': 'Myeloid',
    'Mast': 'Myeloid', 'Neutrophil': 'Myeloid',
    'CD4T': 'Lymphoid', 'CD8T': 'Lymphoid', 'B': 'Lymphoid',
    'Plasma': 'Lymphoid', 'NK': 'Lymphoid',
}
COARSE_ORDER = ['Epithelial', 'Fibroblast', 'SMC', 'Endothelial',
                'Myeloid', 'Lymphoid']
_TOL_MUTED = ['#332288', '#117733', '#88CCEE', '#DDCC77', '#CC6677', '#AA4499']
COARSE_COLOR = dict(zip(COARSE_ORDER, _TOL_MUTED))

def _coarse(fine_type):
    return COARSE_MAP.get(fine_type, 'Other')

def _method_label(method, version):
    return method

def _make_unit_column(df, pair_cols):
    if len(pair_cols) == 1:
        return df[pair_cols[0]].astype(str)
    return df[pair_cols].astype(str).agg(' | '.join, axis=1)

# %% [markdown]
# ## Load — paired per-unit frames (platform segmentation vs EBB&Flow) for every dataset
#
# For each (dataset, metric) we load the platform segmentation and EBB&Flow long-form frames (warm
# parquet cache), pivot to one row per unit with a column per method, and drop
# units missing either method — the same pairing the LOWESS curves and boxplot
# Wilcoxon use. Failures on any (dataset, metric) are logged and that cell is
# left empty in the grid rather than aborting the whole load.

# %%
# =============================================================================
# (1) Load + pair platform segmentation vs EBB&Flow, per (dataset, metric)
# =============================================================================

def _load_one(cancer, metric_key, method, version):
    meta = DE_METRICS[metric_key]
    loader = meta['loader']
    kwargs = {} if metric_key == 'de_concordance' else {'include_scrna': False}
    df = loader(cancer=cancer, method=method, version=version,
                recompute=False, **kwargs)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df['method'] = method
    df['version'] = version
    return df


def load_paired(cancer, metric_key):
    """Paired frame for one (dataset, metric): columns unit, mm, ebbf, +meta_cols.
    One row per atomic unit present for BOTH methods."""
    meta = DE_METRICS[metric_key]
    value_col = meta['value_col']
    pair_cols = meta['pair_cols']

    frames = []
    for (m, v) in (BASELINE, METHOD):
        f = _load_one(cancer, metric_key, m, v)
        if not f.empty:
            frames.append(f)
    if len(frames) < 2:
        return pd.DataFrame()
    long = pd.concat(frames, ignore_index=True)
    long['method_label'] = [
        _method_label(m, v) for m, v in zip(long['method'], long['version'])
    ]
    long['unit'] = _make_unit_column(long, pair_cols)

    mm_label   = _method_label(*BASELINE)
    ebbf_label = _method_label(*METHOD)

    meta_cols = meta.get('meta_cols', pair_cols)
    keep_cols = ['unit'] + [c for c in meta_cols if c in long.columns]
    unit_meta = long[keep_cols].drop_duplicates('unit').set_index('unit')

    pivot = long.pivot_table(index='unit', columns='method_label',
                             values=value_col, aggfunc='first')
    if mm_label not in pivot.columns or ebbf_label not in pivot.columns:
        return pd.DataFrame()
    paired = pivot[[mm_label, ebbf_label]].dropna()
    paired = paired.rename(columns={mm_label: 'mm', ebbf_label: 'ebbf'})
    paired = paired.join(unit_meta, how='left').reset_index()
    return paired


paired = {mk: {} for mk in DE_METRICS}
for cancer in DATASETS:
    for mk in DE_METRICS:
        p = load_paired(cancer, mk)
        paired[mk][cancer] = p
        print(f"  {cancer:16s} {mk:20s}: {len(p):4d} units")

# %% [markdown]
# ## Marker promiscuity (number of cell types a gene marks) from each dataset's reference
#
# For the specificity panels, each `(cell_type, marker)` dot is colored by how
# many cell types the *gene* is a marker for, read from that dataset's warm
# reference pickle: `ref.markers.genes` is `{cell_type: set[gene]}`, so
# promiscuity of `g` is `sum(g in ref.markers[ct] for ct in ...)`. Built once
# per dataset (warm pickle load, not a rebuild).

# %%
# =============================================================================
# (2) Marker promiscuity per dataset: {cancer: {gene: n_cell_types}}
# =============================================================================

def _promiscuity_for(cancer):
    scrna_ref = resolve_scrna_reference(cancer, None)
    ref, _ = get_reference(
        cancer, scrna_reference=scrna_ref,
        annotation_col='harmonized_annotation',
        recompute=False, recompute_references=False,
    )
    prom = {}
    for _ct, _genes in ref.markers.genes.items():
        for _g in _genes:
            prom[_g] = prom.get(_g, 0) + 1
    return prom


gene_promiscuity = {}
for cancer in DATASETS:
    try:
        gene_promiscuity[cancer] = _promiscuity_for(cancer)
        n_genes = len(gene_promiscuity[cancer])
        pmax = max(gene_promiscuity[cancer].values()) if n_genes else 0
        print(f"  {cancer:16s}: {n_genes} marker genes, max promiscuity {pmax}")
    except Exception as e:
        print(f"  !! {cancer}: promiscuity failed: {e}")
        gene_promiscuity[cancer] = {}

# Global promiscuity range, so the size scale is shared/comparable across rows.
_all_prom = [v for d in gene_promiscuity.values() for v in d.values()]
PROM_MIN = min(_all_prom) if _all_prom else 1
PROM_MAX = max(_all_prom) if _all_prom else 1
print(f"global promiscuity range: {PROM_MIN}..{PROM_MAX}")

# %% [markdown]
# ## Reference margin for single-cell-type markers
#
# Promiscuity is kept only to select **k = 1** markers (a gene marking k types
# splits its transcripts k ways, so its per-unit specificity is capped near 1/k).
# For each k = 1 `(cell_type, marker)` unit, the **reference margin** is the
# marker's pseudobulk mean (log1p-normalized) in its own type minus the highest
# mean among the other types the reference classifier can call. It is computed
# purely from the scRNA-seq reference — no spatial data, no segmentation — and is
# the a priori difficulty measure for the specificity column.

# %%
# =============================================================================
# (2b) Reference margin per (cell_type, marker), single-cell-type markers only
# =============================================================================

def _margin_for(cancer, units):
    """margin = own-type pseudobulk mean - runner-up mean (log1p scale)."""
    ref, _ = get_reference(
        cancer, scrna_reference=resolve_scrna_reference(cancer, None),
        annotation_col='harmonized_annotation',
        recompute=False, recompute_references=False,
    )
    pb = ref._reference_pseudobulk
    gidx = {g: i for i, g in enumerate(pb.genes)}
    cand = [t for t in ref.cell_types if t in pb.mean]   # callable types only
    out = []
    for ct, g in units[['cell_type', 'marker']].itertuples(index=False):
        if g not in gidx or ct not in pb.mean:
            out.append((ct, g, np.nan, None))
            continue
        j = gidx[g]
        ru_val, ru_type = max((pb.mean[t][j], t) for t in cand if t != ct)
        out.append((ct, g, float(pb.mean[ct][j] - ru_val), ru_type))
    return (pd.DataFrame(out, columns=['cell_type', 'marker', 'margin', 'runner_up'])
              .drop_duplicates(['cell_type', 'marker']))


# paired_ms_k1[cancer]: paired specificity frame restricted to k = 1 markers,
# with 'margin' and 'runner_up' columns. This is what the right column plots.
paired_ms_k1 = {}
for cancer in DATASETS:
    df = paired['marker_specificity'].get(cancer)
    if df is None or df.empty:
        paired_ms_k1[cancer] = pd.DataFrame()
        continue
    d = df.copy()
    d['k'] = d['marker'].map(gene_promiscuity.get(cancer, {}))
    d = d[d['k'] == 1]
    try:
        d = d.merge(_margin_for(cancer, d), on=['cell_type', 'marker'], how='left')
    except Exception as e:
        print(f"  !! {cancer}: margin failed: {e}")
        d['margin'] = np.nan
        d['runner_up'] = None
    d = d.dropna(subset=['margin']).reset_index(drop=True)
    paired_ms_k1[cancer] = d
    print(f"  {cancer:16s}: {len(d):4d} single-type marker units (of {len(df)} total)")

# Global margin range for the size scale (5th-95th percentile, so a few extreme
# markers don't compress everyone else), shared across rows.
_all_m = [d['margin'].to_numpy() for d in paired_ms_k1.values() if not d.empty]
_all_m = np.concatenate(_all_m) if _all_m else np.array([0.0, 1.0])
MARGIN_LO = float(np.percentile(_all_m, 5))
MARGIN_HI = float(np.percentile(_all_m, 95))
print(f"margin size range (5th-95th pct): {MARGIN_LO:.2f}..{MARGIN_HI:.2f}")

# %% [markdown]
# ## Shared drawing helpers — half-disc markers, panel framing
#
# `_half_disc` and the per-marker-zorder paint loop reproduce the split-marker
# encoding from `fig3_observed_vs_expected`. `_frame_square` applies the identity
# diagonal, `[0, 1]` square limits, equal aspect, spine removal, and grid — no ρ
# text, no OLS.

# %%
# =============================================================================
# (3) Shared drawing helpers
# =============================================================================

def _half_disc(side):
    """Unit semicircle Path. side='left' -> 90..270 deg, 'right' -> -90..90."""
    if side == 'left':
        theta = np.linspace(np.pi / 2, 3 * np.pi / 2, 60)
    else:
        theta = np.linspace(-np.pi / 2, np.pi / 2, 60)
    pts = np.column_stack([np.cos(theta), np.sin(theta)])
    pts = np.vstack([pts, pts[0]])
    return MplPath(pts)

_LEFT_MARKER = _half_disc('left')
_RIGHT_MARKER = _half_disc('right')

# Marker sizing tuned for the compact grid panels (see legibility prototype).
DE_MARKER_AREA = 38.0
DE_ALPHA = 0.8
MS_ALPHA = 0.65
# Marker-specificity dots are sized by reference margin: BIGGER = larger margin
# (the reference separates the type cleanly), linearly between these
# point-areas over the global [MARGIN_LO, MARGIN_HI] range (clipped).
MS_SIZE_MIN = 8.0
MS_SIZE_MAX = 46.0

# The four DE cell-type pairs labeled on every DE panel. Chosen from the
# cross-dataset rankings so each is present in all (or nearly all) datasets:
#   CD4T vs CD8T        -- worst same-coarse pair (cytotoxic-lymphocyte
#                          conflation; -0.048 mean gain across 5 datasets)
#   CD8T vs Endothelial -- easy for both methods (mean platform-segmentation rho ~0.82, on
#                          the diagonal); the "both do fine" anchor
#   CD4T vs Macrophage  -- most consistent gainer (+0.033 across all 5)
#   Macrophage vs Tumor -- consistent gainer (+0.022 across all 5)
# The unit string is "A vs B" in the order type_a, type_b as emitted by
# de_concordance; label keys must match that order to resolve.
DE_LABEL_PAIRS = {
    'CD4T vs CD8T':        'CD4T / CD8T',
    'CD8T vs Endothelial': 'CD8T / Endothelial',
    'CD4T vs Macrophage':  'CD4T / Macrophage',
    'Macrophage vs Tumor': 'Macrophage / Tumor',
}

# Marker-specificity annotations: (cell_type, marker) units labeled once at
# their dot. Chosen from the k = 1 candidate printout: each is a single-type
# marker in 4 of 5 datasets, and together they span the reference-margin range
# and the x-axis (cross-dataset means shown). Units absent from a dataset's
# k = 1 frame are skipped.
#   CD4T + CD28         -- hard: small margin (0.38), runner-up CD8T (same
#                          lineage, echoes CD4T / CD8T in the DE column); platform segmentation ~0.30
#   Macrophage + CSF1R  -- mid: margin 0.75, platform segmentation ~0.62; most consistent EBB&Flow
#                          gain (+0.18 mean, +0.16 in the worst dataset)
#   Endothelial + CDH5  -- easy: large margin (1.63), platform segmentation ~0.71
#   Fibroblast + THBS2  -- easiest: margin 1.46, platform segmentation ~0.85, near the diagonal
# (COL5A1 and CD163 were dropped: each marks 2 types in 2+ datasets, so they
#  appeared in only 2-3 rows of the k = 1 column.)
# MS_LABEL_GENES (collapsed centroid labels for promiscuous genes, e.g. EPAS1)
# is empty because the column shows k = 1 markers only; the code path is kept.
MS_LABEL_UNITS = {
    ('CD4T', 'CD28'):         'CD4T / CD28',
    ('Macrophage', 'CSF1R'):  'Macrophage / CSF1R',
    ('Endothelial', 'CDH5'):  'Endothelial / CDH5',
    ('Fibroblast', 'THBS2'):  'Fibroblast / THBS2',
}
MS_LABEL_GENES = set()

# Data-coordinate footprints (axes fraction) of the two pooled-test stats
# boxes, both anchored lower-right. The label placers reserve these rectangles
# so annotations never sit under a box. Boxes span roughly the right half of
# the bottom strip; measured from the rendered boxes plus a small margin.
# (x0, x1, y0, y1).
DE_STATBOX_REGION = (0.44, 0.99, 0.00, 0.22)
MS_STATBOX_REGION = (0.49, 0.99, 0.00, 0.22)


def _margin_size(m, mlo, mhi):
    """Linear map reference margin -> marker point-area (clipped to [mlo, mhi]).
    Bigger = larger margin (cleaner marker)."""
    m = np.asarray(m, dtype=float)
    if mhi <= mlo:
        return np.full_like(m, (MS_SIZE_MIN + MS_SIZE_MAX) / 2.0)
    frac = (np.clip(m, mlo, mhi) - mlo) / (mhi - mlo)
    return MS_SIZE_MIN + frac * (MS_SIZE_MAX - MS_SIZE_MIN)


def _frame_square(ax, lo=0.0, hi=1.0):
    """Identity diagonal + square [lo, hi] limits, equal aspect, spines, grid."""
    ax.plot([lo, hi], [lo, hi], ls='--', color='0.35', lw=0.9, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.2, linewidth=0.4)


def _resolve_pair_unit(unit, available):
    """Return the unit string present in `available` matching `unit` in either
    type order ('A vs B' or 'B vs A'), or None."""
    if unit in available:
        return unit
    if ' vs ' in unit:
        a, b = unit.split(' vs ', 1)
        rev = f"{b} vs {a}"
        if rev in available:
            return rev
    return None


def _place_labels(ax, all_xy, label_specs, fontsize=6.0, reserved_frac=None):
    """Position labels with adjustText, then draw our OWN leader lines.

    adjustText (1.4.x) only emits an arrow when a label moves far enough, and
    returns arrows as a separate list rather than attaching them to the Text
    objects -- so relying on its arrows gives inconsistent leaders (and, for a
    centroid-anchored label, a leader into empty space). Instead we call
    adjustText purely to POSITION the labels (no arrowprops, so it draws no
    lines), then the caller draws exactly the leaders it wants with
    `_draw_leader`. This keeps the leader count under our control.

    `all_xy` is every data point in the panel (labels are repelled from the
    cloud); `label_specs` is a list of (x, y, text) anchor points.

    `reserved_frac` optionally reserves a rectangle (x0, x1, y0, y1) in axes
    fraction for a fixed annotation (the stats box). After adjustText settles,
    any label whose axes-fraction position lands in that rectangle is nudged
    horizontally out of it (toward whichever side its anchor is on), so labels
    never sit under the box. This is a deterministic correction -- adjustText's
    force balance alone does not reliably keep the box clear.

    Returns the placed Text objects in the same order as `label_specs`.

    Requires the `adjustText` package.
    """
    from adjustText import adjust_text  # local import: optional dependency

    if not label_specs:
        return []
    pts = np.asarray(all_xy, dtype=float)
    texts = [ax.text(px, py, txt, fontsize=fontsize, color='0.1',
                     zorder=7, ha='center', va='center')
             for (px, py, txt) in label_specs]
    adjust_text(
        texts,
        x=pts[:, 0] if len(pts) else None,
        y=pts[:, 1] if len(pts) else None,
        ax=ax,
        # No arrowprops: adjustText only positions; we draw leaders ourselves.
        expand=(2.0, 2.4),
        force_text=(0.8, 1.2),
        force_static=(0.6, 0.9),
        ensure_inside_axes=True,
        max_move=60,
        iter_lim=300,
    )
    # Deterministic post-correction: move any label whose BOX overlaps the
    # reserved rectangle OUT of it. We push toward whichever side of the box has
    # more room (left if the box hugs the right edge, right if it hugs the
    # left); if a horizontal move can't fit, lift the label above the box
    # instead. Checking the full text bbox (not just the anchor point) is what
    # makes this reliable -- a label can sit past the region's edge yet still
    # extend into it.
    if reserved_frac is not None:
        fig = ax.figure
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        axbb = ax.get_window_extent(rend)
        rx0, rx1, ry0, ry1 = reserved_frac
        dx0 = axbb.x0 + rx0 * axbb.width
        dx1 = axbb.x0 + rx1 * axbb.width
        dy0 = axbb.y0 + ry0 * axbb.height
        dy1 = axbb.y0 + ry1 * axbb.height
        # Room to the left of the box vs to the right (in axes fraction).
        room_left = rx0
        room_right = 1.0 - rx1
        for t in texts:
            bb = t.get_window_extent(rend)
            overlaps = not (bb.x1 < dx0 or dx1 < bb.x0
                            or bb.y1 < dy0 or dy1 < bb.y0)
            if not overlaps:
                continue
            (fx, fy) = ax.transAxes.inverted().transform(
                ax.transData.transform(t.get_position()))
            moved = False
            if max(room_left, room_right) > 0.18:
                if room_left >= room_right:
                    # place to the LEFT of the box, right-anchored
                    new_fx = max(rx0 - 0.02, 0.03)
                    t.set_ha('right')
                else:
                    # place to the RIGHT of the box, left-anchored
                    new_fx = min(rx1 + 0.02, 0.97)
                    t.set_ha('left')
                new_xy = ax.transData.inverted().transform(
                    ax.transAxes.transform((new_fx, fy)))
                t.set_position((float(new_xy[0]), float(new_xy[1])))
                moved = True
            if not moved or (ry1 < 0.5):
                # Box is low: also make sure the label is lifted above it.
                if fy <= ry1:
                    new_fy = min(ry1 + 0.06, 0.97)
                    cur = ax.transAxes.inverted().transform(
                        ax.transData.transform(t.get_position()))
                    new_xy = ax.transData.inverted().transform(
                        ax.transAxes.transform((cur[0], new_fy)))
                    t.set_position((float(new_xy[0]), float(new_xy[1])))
    return texts


def _draw_leader(ax, text_obj, target_xy):
    """Draw one thin leader line from a placed label to a target data point."""
    from matplotlib.lines import Line2D
    tx, ty = text_obj.get_position()
    ex, ey = float(target_xy[0]), float(target_xy[1])
    ax.add_line(Line2D([tx, ex], [ty, ey], lw=0.35, color='0.55', zorder=6))


def _annotate_de_pairs(ax, df, lo, hi, reserve_statbox=False):
    """Label the DE_LABEL_PAIRS present in df, avoiding points and each other.
    Each label gets one leader line to its anchor dot. When `reserve_statbox`
    is set (bottom-row panel), labels are kept out of the Test 1 stats box."""
    lut = df.set_index('unit')
    available = set(lut.index)
    all_xy = df[['mm', 'ebbf']].values
    specs = []
    anchors = []
    for unit, short in DE_LABEL_PAIRS.items():
        resolved = _resolve_pair_unit(unit, available)
        if resolved is None:
            continue
        row = lut.loc[resolved]
        anchor = (float(row['mm']), float(row['ebbf']))
        specs.append((anchor[0], anchor[1], short))
        anchors.append(anchor)
    reserved = DE_STATBOX_REGION if reserve_statbox else None
    texts = _place_labels(ax, all_xy, specs, reserved_frac=reserved)
    for text_obj, anchor in zip(texts, anchors):
        _draw_leader(ax, text_obj, anchor)


def _draw_de_panel(ax, df, lo, hi, label=False, reserve_statbox=False):
    """DE half-disc scatter onto ax over shared limits [lo, hi]. Empty df ->
    blank frame. Labels the four DE_LABEL_PAIRS when label=True. When
    `reserve_statbox` is set (bottom row), labels dodge the Test 1 stats box."""
    _frame_square(ax, lo, hi)
    if df is None or df.empty:
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                ha='center', va='center', color='0.6', fontsize=7)
        return
    ca = [COARSE_COLOR.get(_coarse(t), '#999999') for t in df['type_a']]
    cb = [COARSE_COLOR.get(_coarse(t), '#999999') for t in df['type_b']]
    xv = df['mm'].values
    yv = df['ebbf'].values
    # Largest-|gain| first so near-diagonal points land on top.
    for rank, idx in enumerate(np.argsort(-np.abs(yv - xv))):
        z = 3 + rank * 1e-3
        ax.scatter([xv[idx]], [yv[idx]], s=DE_MARKER_AREA, marker=_LEFT_MARKER,
                   facecolors=[ca[idx]], edgecolors='black',
                   linewidths=0.3, alpha=DE_ALPHA, zorder=z)
        ax.scatter([xv[idx]], [yv[idx]], s=DE_MARKER_AREA, marker=_RIGHT_MARKER,
                   facecolors=[cb[idx]], edgecolors='black',
                   linewidths=0.3, alpha=DE_ALPHA, zorder=z)
    _annotate_de_pairs(ax, df, lo, hi, reserve_statbox=reserve_statbox)


def _annotate_ms_genes(ax, d, reserve_statbox=False):
    """Label the requested specificity units. `d` must already have the
    'coarse' column.

    Layout strategy (tuned on the real grid panel size):
      - Promiscuous genes (MS_LABEL_GENES, e.g. EPAS1) have dots clustered at
        low specificity in the lower-left. Their collapsed label is PINNED to a
        low-left position near those dots rather than positioned by adjustText,
        so it never competes for space with the mid/upper specific labels (that
        contention was what put CD163 and EPAS1 on top of each other in the
        cramped bottom-row panel). One leader per distinct cell type is drawn
        to that type's dot.
      - Specific (cell_type, marker) labels (COL5A1, CD163) are placed by
        adjustText, which repels them from the point cloud, from each other,
        and -- because the pinned EPAS1 label's position is added to the
        avoid-set -- from the EPAS1 label too. One leader each to their dot.

    All leaders are Line2D (see _draw_leader); adjustText draws no arrows, so
    the leader count is exactly one per specific label plus n_types per gene.
    """
    avoid_extra = []   # extra points adjustText must avoid (pinned labels)

    # --- promiscuous genes: pinned low-left label + per-type leaders ---
    for gene in MS_LABEL_GENES:
        sub = d[d['marker'] == gene]
        if sub.empty:
            continue
        reps = []
        for ct, g in sub.groupby('cell_type'):
            xy = g[['mm', 'ebbf']].to_numpy(dtype=float)
            if len(xy) == 1:
                reps.append(xy[0])
            else:
                c = xy.mean(axis=0)
                reps.append(xy[np.argmin(((xy - c) ** 2).sum(axis=1))])
        n_dup = len(sub) - len(reps)
        if n_dup > 0:
            print(f"  note: {gene} has {n_dup} duplicate (cell_type, marker) "
                  f"row(s) in this panel; keeping one dot per cell type "
                  f"({len(reps)} types)")
        dots = np.asarray(reps, dtype=float)
        # Pin the label to the far lower-LEFT, left-anchored, so its text grows
        # rightward from the edge and its right edge stays well clear of the
        # pooled-test stats box in the lower-right (MS_STATBOX_REGION). This is
        # also where the gene's own dots live (low specificity), so the leaders
        # stay short.
        lx, ly = 0.02, 0.5
        t = ax.text(lx, ly, f"{gene}\n({len(dots)} cell types)",
                    fontsize=6.0, color='0.1', ha='left', va='bottom',
                    zorder=7)
        for dot in dots:
            _draw_leader(ax, t, dot)
        # Reserve the label's approximate footprint so specific labels avoid it.
        avoid_extra.extend((lx + dx, ly + 0.03) for dx in (0.0, 0.15, 0.30))

    # --- specific (cell_type, marker) labels via adjustText ---
    specs, anchors = [], []
    for (ct, gene), short in MS_LABEL_UNITS.items():
        sub = d[(d['cell_type'] == ct) & (d['marker'] == gene)]
        for _, row in sub.iterrows():
            anchors.append((float(row['mm']), float(row['ebbf'])))
            specs.append((float(row['mm']), float(row['ebbf']), short))

    if specs:
        avoid_xy = d[['mm', 'ebbf']].to_numpy(dtype=float)
        if avoid_extra:
            avoid_xy = np.vstack([avoid_xy, np.asarray(avoid_extra)])
        # On the bottom row, reserve the Test 2 stats-box rectangle so specific
        # labels are nudged out of it after placement.
        reserved = MS_STATBOX_REGION if reserve_statbox else None
        texts = _place_labels(ax, avoid_xy, specs, reserved_frac=reserved)
        for text_obj, anchor in zip(texts, anchors):
            _draw_leader(ax, text_obj, anchor)


def _draw_ms_panel(ax, df, mlo, mhi, reserve_statbox=False):
    """Marker-specificity scatter for k = 1 markers (df from paired_ms_k1):
    color = coarse cell-type class, size = reference margin (bigger = larger
    margin). Fixed [0,1] limits (the specificity metric is bounded and the
    interesting structure spans the full range). Empty df -> blank frame. When
    `reserve_statbox` is set (bottom row), labels dodge the Test 2 stats box."""
    _frame_square(ax, 0.0, 1.0)
    if df is None or df.empty:
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                ha='center', va='center', color='0.6', fontsize=7)
        return
    d = df.copy()
    d['coarse'] = d['cell_type'].map(_coarse)
    # Largest margin (biggest dot) first so the small, low-margin dots land on
    # top and are not hidden under the big ones.
    d = d.sort_values('margin', ascending=False, kind='mergesort')
    colors = [COARSE_COLOR.get(c, '#999999') for c in d['coarse']]
    ax.scatter(d['mm'].values, d['ebbf'].values,
               s=_margin_size(d['margin'].values, mlo, mhi),
               c=colors, edgecolors='black', linewidths=0.2,
               alpha=MS_ALPHA, zorder=3)
    _annotate_ms_genes(ax, d, reserve_statbox=reserve_statbox)

# %% [markdown]
# ## Pooled difficulty tests
#
# Two statistical tests, each pooling atomic units across all five datasets and
# run on platform segmentation's performance (the x-axis value), i.e. the difficulty
# score used in `fig_gain_vs_difficulty_combined`. Both are annotated onto
# the bottom-row panels.
#
# **Test 1 — same-lineage DE is harder.** For each cell-type pair, group by
# whether the two types share a coarse lineage (same COARSE_MAP class) or not.
# One-sided Mann-Whitney U tests whether same-lineage pairs have *lower* platform segmentation
# DE concordance than different-lineage pairs. Effect size is the rank-biserial
# correlation.
#
# **Test 2 — markers the reference separates poorly are harder.** For each k = 1
# (cell type, marker), take its reference margin (the same value used for dot
# size). One-sided Spearman tests whether a larger margin goes with *higher* platform segmentation
# specificity. Also reported: per-dataset ρ, and a partial Spearman
# controlling for log cell-type abundance (fraction of typed cells under platform segmentation,
# from the DE-concordance cache's per-type cell counts), since
# abundance strongly drives specificity but is nearly uncorrelated with margin.
#
# (There is no test on the number of types a marker marks: per-gene specificities
# sum to ≤ 1, so a gene marking k types is capped at ~1/k per unit and a negative
# correlation would be definitional.)
#
# **Pooling caveat.** Units are pooled naively across
# datasets: the same cell-type pair or gene recurs across datasets, so the
# observations are not fully independent and the effective n is smaller than the
# raw count. These are therefore descriptive pooled effects, not N
# independent observations. The direction and effect size are the substantive
# result; the p-value is contextual.

# %%
# =============================================================================
# (3.5) Pooled difficulty tests (annotated on the bottom-row panels)
# =============================================================================
from scipy import stats as _spstats


def _fmt_p(p):
    """Compact p-value string for a panel annotation."""
    if p <= 0:
        return "p < 1e-300"
    if p < 1e-4:
        return f"p < 1e{int(np.floor(np.log10(p)))}"
    return f"p = {p:.3g}"


def _fmt_p_tex(p):
    """p-value with a mathtext superscript exponent, e.g. 'p < 10$^{-8}$'."""
    if p <= 0:
        return "p < 10$^{-300}$"
    if p < 1e-4:
        return f"p < 10$^{{{int(np.floor(np.log10(p)))}}}$"
    return f"p = {p:.3g}"


def pooled_same_vs_diff_lineage_de(paired_de, datasets):
    """Test 1: pooled one-sided Mann-Whitney that same-lineage cell-type pairs
    have LOWER platform-segmentation DE concordance (are harder) than different-lineage
    pairs. Returns a dict of stats, or None if too few units."""
    frames = []
    for ds in datasets:
        df = paired_de.get(ds)
        if df is None or df.empty:
            continue
        w = df.copy()
        w['same_lineage'] = (w['type_a'].map(_coarse)
                             == w['type_b'].map(_coarse))
        frames.append(w[['same_lineage', 'mm']])
    if not frames:
        return None
    alld = pd.concat(frames, ignore_index=True)
    same = alld.loc[alld['same_lineage'], 'mm'].to_numpy()
    diff = alld.loc[~alld['same_lineage'], 'mm'].to_numpy()
    if len(same) < 3 or len(diff) < 3:
        return None
    U, p = _spstats.mannwhitneyu(same, diff, alternative='less')
    rbc = 1.0 - 2.0 * U / (len(same) * len(diff))   # rank-biserial, +ve = same lower
    return dict(n_same=len(same), n_diff=len(diff),
                med_same=float(np.median(same)), med_diff=float(np.median(diff)),
                U=float(U), p=float(p), rank_biserial=float(rbc))


def _abundance_for(cancer):
    """Cell-type abundance (fraction of typed cells) under platform segmentation, from
    the warm DE-concordance cache's per-type cell counts."""
    de = de_concordance(cancer=cancer, method=BASELINE[0], version=BASELINE[1],
                        recompute=False)
    n = pd.concat([
        de[['type_a', 'n_cells_a']].set_axis(['cell_type', 'n'], axis=1),
        de[['type_b', 'n_cells_b']].set_axis(['cell_type', 'n'], axis=1),
    ]).drop_duplicates('cell_type')
    n['abundance'] = n['n'] / n['n'].sum()
    return dict(zip(n['cell_type'], n['abundance']))


def _partial_spearman(x, y, z):
    """Spearman(x, y) controlling for z: rank all three, regress the z-rank out
    of the x- and y-ranks, Pearson on the residuals. One-sided (positive) p."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    r, p2 = _spstats.pearsonr(res(rx), res(ry))
    return float(r), float(p2 / 2 if r > 0 else 1 - p2 / 2)


def pooled_margin_vs_specificity(paired_k1, datasets):
    """Test 2: pooled one-sided Spearman that a larger reference margin goes
    with HIGHER platform-segmentation specificity, over k = 1 markers. Also returns
    per-dataset rho and an abundance-controlled partial rho."""
    frames = []
    for ds in datasets:
        df = paired_k1.get(ds)
        if df is None or df.empty:
            continue
        w = df[['cell_type', 'margin', 'mm']].copy()
        w['dataset'] = ds
        try:
            w['abundance'] = w['cell_type'].map(_abundance_for(ds))
        except Exception as e:
            print(f"  !! {ds}: abundance failed: {e}")
            w['abundance'] = np.nan
        frames.append(w)
    if not frames:
        return None
    alld = pd.concat(frames, ignore_index=True)
    if len(alld) < 3:
        return None
    rho, p_two = _spstats.spearmanr(alld['margin'], alld['mm'])
    p_one = p_two / 2.0 if rho > 0 else 1.0 - p_two / 2.0
    per_ds = {ds: float(_spstats.spearmanr(d['margin'], d['mm'])[0])
              for ds, d in alld.groupby('dataset') if len(d) >= 3}
    a = alld.dropna(subset=['abundance'])
    a = a[a['abundance'] > 0]
    part_r, part_p = (_partial_spearman(a['margin'], a['mm'], np.log(a['abundance']))
                      if len(a) >= 4 else (np.nan, np.nan))
    return dict(n=int(len(alld)), rho=float(rho), p=float(p_one),
                p_two_sided=float(p_two), per_dataset=per_ds,
                n_pos=int(sum(r > 0 for r in per_ds.values())),
                n_ds=len(per_ds), partial_rho=part_r, partial_p=part_p,
                n_partial=int(len(a)))


TEST1 = pooled_same_vs_diff_lineage_de(paired['de_concordance'], DATASETS)
TEST2 = pooled_margin_vs_specificity(paired_ms_k1, DATASETS)

print("=== Test 1: same- vs different-lineage DE (MM Segmentation), pooled ===")
if TEST1:
    print(f"  same-lineage median {TEST1['med_same']:.3f} (n={TEST1['n_same']}) "
          f"vs different-lineage {TEST1['med_diff']:.3f} (n={TEST1['n_diff']})")
    print(f"  Mann-Whitney U={TEST1['U']:.0f}, one-sided {_fmt_p(TEST1['p'])}, "
          f"rank-biserial r={TEST1['rank_biserial']:.3f}")
else:
    print("  (insufficient data)")

print("=== Test 2: reference margin vs specificity (MM Segmentation, k=1), pooled ===")
if TEST2:
    print(f"  Spearman rho={TEST2['rho']:.3f}, one-sided {_fmt_p(TEST2['p'])}, "
          f"n={TEST2['n']}")
    print(f"  per-dataset rho > 0 in {TEST2['n_pos']}/{TEST2['n_ds']}: " +
          ", ".join(f"{ds} {r:+.3f}" for ds, r in TEST2['per_dataset'].items()))
    print(f"  partial rho | log abundance = {TEST2['partial_rho']:.3f}, "
          f"one-sided {_fmt_p(TEST2['partial_p'])}, n={TEST2['n_partial']}")
else:
    print("  (insufficient data)")

# %% [markdown]
# ## The 5×2 grid
#
# Rows = datasets, left = DE, right = specificity. Dataset labels are bold row
# headers on the far left. Column titles on the top row, axis labels on the
# bottom row only.
#
# DE panels share `[lo, hi]` limits (pooled observed min/max, padded) so the
# mid-range structure is legible and rows are directly comparable; four
# cell-type pairs are labeled on every DE panel. Specificity panels show k = 1
# markers only, use fixed `[0, 1]` limits, color by coarse cell-type class, and
# size dots by reference margin (bigger = larger margin). Two shared legends at
# the bottom: the coarse-class color key (used by both columns) and the margin
# size key.
#
# The pooled test results (Test 1 on the bottom-left DE panel, Test 2 on the
# bottom-right specificity panel) are annotated in a corner of each, since those
# tests summarize the whole column.

# %%
# =============================================================================
# (4) 5x2 grid figure
# =============================================================================
from matplotlib.lines import Line2D

n_rows = len(DATASETS)

# Shared DE axis limits: pooled observed min/max across all DE panels, padded,
# clamped to [0, 1]. Rows share these so the mid-range structure is legible
# and directly comparable. Falls back to [0, 1] if no DE data loaded.
_de_vals = []
for cancer in DATASETS:
    p = paired['de_concordance'].get(cancer)
    if p is not None and not p.empty:
        _de_vals.append(p['mm'].values)
        _de_vals.append(p['ebbf'].values)
if _de_vals:
    _de_cat = np.concatenate(_de_vals)
    DE_LO = max(0.0, float(np.nanmin(_de_cat)) - 0.03)
    DE_HI = min(1.0, float(np.nanmax(_de_cat)) + 0.03)
else:
    DE_LO, DE_HI = 0.0, 1.0
print(f"DE shared limits: [{DE_LO:.2f}, {DE_HI:.2f}]")

fig, axes = plt.subplots(n_rows, 2, figsize=(7.2, 3.05 * n_rows))
if n_rows == 1:
    axes = axes.reshape(1, 2)

for r, cancer in enumerate(DATASETS):
    axL = axes[r, 0]
    axR = axes[r, 1]

    _draw_de_panel(axL, paired['de_concordance'].get(cancer),
                   DE_LO, DE_HI, label=(r == 0),
                   reserve_statbox=(r == n_rows - 1))
    _draw_ms_panel(axR, paired_ms_k1.get(cancer),
                   MARGIN_LO, MARGIN_HI,
                   reserve_statbox=(r == n_rows - 1))

    axL.set_ylabel('EBB&Flow')
    axR.set_ylabel('EBB&Flow')
    # Bold dataset row header to the left of the DE panel.
    axL.annotate(DATASET_LABELS[cancer], xy=(-0.34, 0.5),
                 xycoords='axes fraction', rotation=90,
                 ha='center', va='center', fontsize=10, fontweight='bold')

    if r == 0:
        axL.set_title('DE concordance', fontsize=9, fontweight='bold')
        axR.set_title('Marker specificity', fontsize=9, fontweight='bold')
    if r == n_rows - 1:
        axL.set_xlabel('Platform segmentation')
        axR.set_xlabel('Platform segmentation')

        # Annotate the pooled tests on the bottom-row panels (they summarize
        # Both boxes sit lower-right; the label placers reserve DE_STATBOX_REGION
        # / MS_STATBOX_REGION on this row so annotations stay clear of them.
        _box = dict(boxstyle='round,pad=0.3', facecolor='white',
                    edgecolor='0.7', linewidth=0.4, alpha=0.9)
        if TEST1 is not None:
            axL.text(
                0.97, 0.03,
                "Same-lineage < Diff.-lineage\n"
                f"Rank-biserial r = {abs(TEST1['rank_biserial']):.2f}\n"
                f"{_fmt_p_tex(TEST1['p'])}, "
                f"n = {TEST1['n_same']} vs {TEST1['n_diff']}",
                transform=axL.transAxes, ha='right', va='bottom',
                fontsize=5.5, color='0.15', bbox=_box, zorder=8)
        if TEST2 is not None:
            axR.text(
                0.97, 0.03,
                "Ref. margin vs. specificity\n"
                f"Spearman \u03c1 = {TEST2['rho']:.2f}\n"
                f"{_fmt_p_tex(TEST2['p'])}, "
                f"n = {TEST2['n']}",
                transform=axR.transAxes, ha='right', va='bottom',
                fontsize=5.5, color='0.15', bbox=_box, zorder=8)

# Manual margins (no tight_layout, to keep room for the bottom legends).
fig.subplots_adjust(left=0.11, right=0.97, top=0.965, bottom=0.085,
                    wspace=0.16, hspace=0.20)

# --- shared legends at the bottom ---
# (1) coarse-class color key -- used by BOTH columns (DE half-disc halves
#     and specificity dot color).
_class_handles = [mpatches.Patch(facecolor=COARSE_COLOR[c], edgecolor='black',
                                 linewidth=0.4, label=c)
                  for c in COARSE_ORDER]
fig.legend(_class_handles, [h.get_label() for h in _class_handles],
           loc='lower left', bbox_to_anchor=(0.11, 0.01), ncol=3,
           frameon=False, fontsize=7.5,
           title='Cell-type class (color, both columns)', title_fontsize=7.5)

# (2) reference-margin size key for the specificity column. Marker sizes match
#     _margin_size; Line2D markersize is in points = sqrt(area). Four evenly
#     spaced levels across the clipped range; end levels read as "<=" / ">=".
_size_levels = np.linspace(MARGIN_LO, MARGIN_HI, 4)
_size_labels = ([f"\u2264{_size_levels[0]:.1f}"]
                + [f"{v:.1f}" for v in _size_levels[1:-1]]
                + [f"\u2265{_size_levels[-1]:.1f}"])
_size_handles = [
    Line2D([0], [0], marker='o', linestyle='',
           markersize=np.sqrt(_margin_size(v, MARGIN_LO, MARGIN_HI)),
           markerfacecolor='0.6', markeredgecolor='black',
           markeredgewidth=0.3, label=lab)
    for v, lab in zip(_size_levels, _size_labels)
]
fig.legend(_size_handles, _size_labels,
           loc='lower left', bbox_to_anchor=(0.62, 0.01), ncol=len(_size_levels),
           frameon=False, fontsize=7.5, handletextpad=0.4, columnspacing=1.0,
           title='Reference margin, single-type markers (size)',
           title_fontsize=7.5)

_points = lambda d, cols: pd.concat(
    {ds: p[cols] for ds, p in d.items() if p is not None and not p.empty}, names=['cancer'])
attach_data(fig, _points(paired['de_concordance'], ['type_a', 'type_b', 'mm', 'ebbf'])
            .rename(columns={'mm': 'platform_seg'}).droplevel(1), 'de_concordance')
attach_data(fig, _points(paired_ms_k1, ['cell_type', 'marker', 'margin', 'mm', 'ebbf'])
            .rename(columns={'mm': 'platform_seg', 'margin': 'reference_margin'}).droplevel(1),
            'marker_specificity')
_tests = []
if TEST1:
    _tests.append({'test': 'same- vs different-lineage DE concordance (platform seg), '
                           'one-sided Mann-Whitney U (less)', **TEST1})
if TEST2:
    _tests.append({'test': 'reference margin vs specificity (platform seg), one-sided Spearman',
                   **{k: v for k, v in TEST2.items() if k != 'per_dataset'}})
attach_data(fig, pd.DataFrame(_tests), 'tests')
_save(fig, f'fig_driver_grid')
show_figures()

# %% [markdown]
# ## Cross-dataset best/worst rankings
#
# One printout per metric, pooled across all five datasets. For DE we rank
# cell-type pairs by EBB&Flow gain (`ebbf − mm`) to find where EBB&Flow helps
# and hurts most, and separately tabulate the same-coarse (closely-related)
# pairs — the expectation is that pairs like CD4T vs CD8T recur at the bottom.
# For specificity we rank `(cell_type, marker)` units the same way and show the
# gain by promiscuity level, plus (for k = 1 markers) by reference-margin quartile.

# %%
# =============================================================================
# (5) Cross-dataset best/worst printouts
# =============================================================================
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 60)

# ---- pool DE across datasets ----
_de_frames = []
for cancer in DATASETS:
    p = paired['de_concordance'].get(cancer)
    if p is not None and not p.empty:
        q = p.copy()
        q['dataset'] = cancer
        q['gain'] = q['ebbf'] - q['mm']
        q['coarse_a'] = q['type_a'].map(_coarse)
        q['coarse_b'] = q['type_b'].map(_coarse)
        q['same_coarse'] = q['coarse_a'] == q['coarse_b']
        _de_frames.append(q)

print("=" * 78)
print("DE CONCORDANCE — cross-dataset")
print("=" * 78)
if _de_frames:
    de_all = pd.concat(_de_frames, ignore_index=True)
    _dc = ['dataset', 'unit', 'same_coarse', 'mm', 'ebbf', 'gain']

    print(f"\n{len(de_all)} (dataset, pair) units across "
          f"{de_all['dataset'].nunique()} datasets; "
          f"{int((de_all['gain'] < 0).sum())} below diagonal")

    print("\n--- WORST EBB&Flow gain (most negative), pooled ---")
    print(de_all.nsmallest(15, 'gain')[_dc].to_string(index=False))
    print("\n--- BEST EBB&Flow gain (most positive), pooled ---")
    print(de_all.nlargest(15, 'gain')[_dc].to_string(index=False))

    # Which PAIRS recur at the bottom across datasets? Mean gain per pair,
    # restricted to pairs seen in >= 2 datasets, sorted ascending.
    _pair_stats = (de_all.groupby('unit')
                   .agg(n_datasets=('dataset', 'nunique'),
                        mean_gain=('gain', 'mean'),
                        mean_mm=('mm', 'mean'),
                        same_coarse=('same_coarse', 'first'))
                   .reset_index())
    _recur = _pair_stats[_pair_stats['n_datasets'] >= 2]
    print("\n--- pairs recurring in >=2 datasets, WORST mean gain ---")
    print(_recur.nsmallest(15, 'mean_gain').to_string(index=False))
    print("\n--- pairs recurring in >=2 datasets, BEST mean gain ---")
    print(_recur.nlargest(15, 'mean_gain').to_string(index=False))

    print("\n--- same-coarse pairs only, WORST mean gain (recurring >=2) ---")
    _sc = _recur[_recur['same_coarse']]
    print(_sc.nsmallest(15, 'mean_gain').to_string(index=False))
else:
    print("no DE data")

# ---- pool specificity across datasets ----
_ms_frames = []
for cancer in DATASETS:
    p = paired['marker_specificity'].get(cancer)
    if p is not None and not p.empty:
        q = p.copy()
        q['dataset'] = cancer
        q['gain'] = q['ebbf'] - q['mm']
        q['promiscuity'] = q['marker'].map(
            gene_promiscuity.get(cancer, {})).fillna(1).astype(int)
        _ms_frames.append(q)

print("\n" + "=" * 78)
print("MARKER SPECIFICITY — cross-dataset")
print("=" * 78)
if _ms_frames:
    ms_all = pd.concat(_ms_frames, ignore_index=True)
    _mc = ['dataset', 'cell_type', 'marker', 'promiscuity', 'mm', 'ebbf', 'gain']

    print(f"\n{len(ms_all)} (dataset, cell type, marker) units across "
          f"{ms_all['dataset'].nunique()} datasets; "
          f"{int((ms_all['gain'] < 0).sum())} below diagonal")

    print("\n--- WORST EBB&Flow gain (most negative), pooled ---")
    print(ms_all.nsmallest(15, 'gain')[_mc].to_string(index=False))
    print("\n--- BEST EBB&Flow gain (most positive), pooled ---")
    print(ms_all.nlargest(15, 'gain')[_mc].to_string(index=False))

    print("\n--- median MM / EBB&Flow specificity + gain by promiscuity ---")
    _by = (ms_all.groupby('promiscuity')
           .agg(n=('marker', 'size'),
                mm_median=('mm', 'median'),
                ebbf_median=('ebbf', 'median'),
                gain_median=('gain', 'median'))
           .reset_index())
    print(_by.to_string(index=False))

    # k = 1 markers by reference-margin quartile (the variable the panels show).
    _k1 = [d.assign(dataset=c) for c, d in paired_ms_k1.items() if not d.empty]
    if _k1:
        _k1 = pd.concat(_k1, ignore_index=True)
        _k1['gain'] = _k1['ebbf'] - _k1['mm']
        _k1['margin_q'] = pd.qcut(_k1['margin'], 4,
                                  labels=['Q1 (smallest)', 'Q2', 'Q3', 'Q4 (largest)'])
        print("\n--- k=1 markers: median MM / EBB&Flow specificity + gain by margin quartile ---")
        print(_k1.groupby('margin_q', observed=True)
                 .agg(n=('marker', 'size'),
                      margin_median=('margin', 'median'),
                      mm_median=('mm', 'median'),
                      ebbf_median=('ebbf', 'median'),
                      gain_median=('gain', 'median'))
                 .round(3).to_string())

    # The specific units we annotate on the panels, so their
    # presence/values per dataset are auditable next to the figure.
    print("\n--- annotated specificity units, per dataset ---")
    _annot_rows = ms_all[
        (ms_all['marker'].isin([g for g in MS_LABEL_GENES]))
        | (ms_all.set_index(['cell_type', 'marker']).index.isin(
            list(MS_LABEL_UNITS.keys())))
    ].copy()
    if _annot_rows.empty:
        print("  (none of the annotated genes/units are present)")
    else:
        print(_annot_rows.sort_values(['marker', 'dataset'])[_mc]
              .to_string(index=False))
else:
    print("no specificity data")
