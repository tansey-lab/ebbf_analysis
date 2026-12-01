# %% [markdown]
# # De novo vs nucleus-anchored cells in a shared UMAP (the lung cohort)
#
# For each lung-cohort sample, one **joint** UMAP over a stratified, population-balanced
# draw of EBB&Flow cells, built twice:
#
# 1. **Full-cell profiles** — every transcript assigned to the cell.
# 2. **Extranuclear profiles** — only transcripts that do **not** overlap a platform
#    nucleus (`overlaps_nucleus == 0`), for anchored **and** de novo cells alike.
#
# Why the second version: in full-cell profiles the two populations separate, and
# the per-gene de novo vs anchored differences track each gene's nuclear enrichment
# almost perfectly (most depleted in de novo: nuclear-retained transcripts such as
# MEG3, MIAT, SNHG15). A de novo cell is a cell whose nucleus lies outside the
# section, so it carries only cytoplasmic transcripts. Restricting both populations
# to their extranuclear transcripts compares like with like.
#
# Pipeline (identical for both profiles):
#
# * **Populations.** Nucleus-anchored (`cell_category == 'nucleus_anchored'`) vs de novo
#   (everything else), floor `DENOVO_MIN_NTX` on the profile's own depth.
# * **Typing.** `reference.predict` (scref reference, LuCA default) on the profile
#   itself, so both populations are typed from the same kind of profile.
# * **Stratified, balanced draw.** Strata = predicted fine type × transcript bin; in
#   every stratum the same number of anchored and de novo cells.
# * **Embedding.** `split_embedding._fit_standalone_umap` (normalize → log1p → scale →
#   PCA → kNN → UMAP, module defaults) on the full panel minus QC-excluded genes.
# * **Mixing (UMAP space).** Per cell, fraction of its `MIX_K` nearest UMAP neighbours
#   from the other population; null = labels permuted within (type × transcript bin)
#   strata with the embedding fixed. Reported per transcript bin (the Fig. 4e bins) as
#   `ratio = observed / null mean` (1 = exchangeable, 0 = fully segregated).
#
# Outputs: one figure per profile (rows = samples; columns = population, predicted
# type, mixing), a paired full-vs-extranuclear ratio plot, and summary tables. Embeddings, strata and permutation draws are cached per sample.
#
# > **2D caveat.** `overlaps_nucleus` is a mask test in the projected plane:
# > cytoplasm above/below a nucleus is dropped and nuclear transcripts just outside
# > the mask are kept, so the extranuclear control is imperfect in both directions.

# %% [markdown]
# ## Setup

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import (attach_data, page_pt, page_type, save, top_legend,
                                   show_figures, tables_dir)
configure()
from ebbf_analysis.analyses.denovo_umap import (
    stratified_draw, build_profile, embedding_params, compute_embedding,
    compute_mixing, summarize_mixing)

# %%
import os
import json
import hashlib
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
import anndata as ad
import scipy.sparse as sp
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pypdf import PdfReader
from sklearn.neighbors import NearestNeighbors

from ebbf_analysis.io import (load_adata, load_tx_lazyframe)
from ebbf_analysis.cache import get_cache_folder
from ebbf_analysis.references import resolve_scrna_reference
from ebbf_analysis.registry import LINGHUA_CANCERS
from ebbf_analysis.references import get_reference
from ebbf_analysis.references.build import QC_EXCLUSION_GENES
from ebbf_analysis.analyses.split_embedding import (_fit_standalone_umap, _FINE_PALETTE_13, DEFAULT_N_PCS, DEFAULT_N_NEIGHBORS, DEFAULT_EMBED_SEED)

# Font fallback chain identical to figure_1_all_cancers.py so the figures typeset
# with matching metrics.
_available = {f.name for f in fm.fontManager.ttflist}
for candidate in ('Arial', 'Liberation Sans', 'DejaVu Sans'):
    if candidate in _available:
        _FONT = candidate
        break
else:
    _FONT = mpl.rcParams['font.family'][0]
print(f"Using font: {_FONT}")
warnings.filterwarnings('ignore')

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [_FONT, 'Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
})

# %% [markdown]
# ## §0 Config

# %%
# =============================================================================
# Data
# =============================================================================
from ebbf_analysis.registry import RELEASE
VERSION = RELEASE
EBB_METHOD = 'EBB&Flow'
SAMPLES = list(LINGHUA_CANCERS)
SCRNA_REFERENCE = None              # None -> dataset default (LuCA on the lung cohort)
ANNOTATION_COL = 'harmonized_annotation'
DENOVO_MIN_NTX = 50                 # floor on the profile's own depth, both populations

# Profiles, in the order they are run and drawn.
PROFILE_FULL = 'full'
PROFILE_XN = 'extranuclear'
PROFILES = (PROFILE_FULL, PROFILE_XN)
PROFILE_TITLES = {PROFILE_FULL: 'Full-cell profiles',
                  PROFILE_XN: 'Extranuclear profiles'}

# Extranuclear profiles: random pool of eligible cells per population (full-cell
# n_tx >= DENOVO_MIN_NTX) before the floor is re-applied to extranuclear depth.
XN_POOL_PER_POPULATION = 60_000
XN_POOL_SEED = 0

# =============================================================================
# Stratified draw
# =============================================================================
# Stratification bins, left-closed [lo, hi). Must start at DENOVO_MIN_NTX.
STRAT_NTX_EDGES = (50, 100, 200, 500, 1000, np.inf)
STRAT_NTX_LABELS = ('50–99', '100–199', '200–499', '500–999', '≥1000')

N_PER_POPULATION = 10_000   # target cells per population (UMAP has 2x this)
MIN_PER_STRATUM = 20        # per population; strata with fewer available cells are dropped
MIN_PER_TYPE = 50           # per population, summed over surviving strata; rarer types dropped
SAMPLE_SEED = 0

# =============================================================================
# UMAP (split_embedding module defaults)
# =============================================================================
N_PCS = DEFAULT_N_PCS
N_NEIGHBORS = DEFAULT_N_NEIGHBORS
UMAP_MIN_DIST = 0.5
UMAP_SCALE = True
UMAP_SEED = DEFAULT_EMBED_SEED

# =============================================================================
# Mixing metric (UMAP space)
# =============================================================================
MIX_K = 15
N_PERM = 1000
PERM_SEED = 0
PERM_CHUNK = 50             # permutations per vectorized batch (bounds memory)
# Reporting bins = the Fig. 4e transcript bins. With the floor, '<250' is 50–249.
REPORT_NTX_EDGES = (0, 250, 500, 1000, 1500, np.inf)
REPORT_NTX_LABELS = ('<250', '250–499', '500–999', '1000–1499', '≥1500')
ALL_LABEL = 'All'

# =============================================================================
# Output / plotting
# =============================================================================
RECOMPUTE = False
FIGDIR = Path(tables_dir("denovo_umap_linghua"))
FIGDIR.mkdir(parents=True, exist_ok=True)
FIG_NAME = f'denovo_vs_anchored_umap_linghua'
FIG_NAMES = {PROFILE_FULL: FIG_NAME, PROFILE_XN: f'{FIG_NAME}_extranuclear'}
RASTER_DPI = 600

DENOVO_COLOR = '#534AB7'     # EBB&Flow purple
ANCHORED_COLOR = '#B8B8C4'   # muted grey (matches the de novo fraction panels)
NULL_COLOR = '#bfbfbf'       # permutation-null grey
FULL_COLOR = '#9A9AAE'       # full-cell points in the paired comparison
POINT_SIZE = 0.6
MIX_YLIM = (0.0, 0.6)
POPULATION_LABELS = {
    PROFILE_FULL: ('De novo', 'Nucleus-anchored'),
    PROFILE_XN:   ('De novo (extranuclear)', 'Anchored (extranuclear)'),
}

# Fine palette: the Fig. 3 UMAP palette + the three LuCA classes it lacks.
FINE_PALETTE = dict(_FINE_PALETTE_13)
FINE_PALETTE.update({
    'NK':         '#BBCC33',   # pear
    'Neutrophil': '#663300',   # brown
    'Tprolif':    '#FFAABB',   # pink
})
FINE_TYPE_ORDER = ('Tumor', 'Epithelial', 'Fibroblast', 'SMC', 'Endothelial',
                   'Macrophage', 'Monocyte', 'DC', 'Neutrophil', 'Mast',
                   'CD4T', 'CD8T', 'Tprolif', 'NK', 'B', 'Plasma')
FALLBACK_COLOR = '#555555'   # any type not in FINE_PALETTE (printed as a warning)

assert STRAT_NTX_EDGES[0] == DENOVO_MIN_NTX
assert len(STRAT_NTX_LABELS) == len(STRAT_NTX_EDGES) - 1
assert len(REPORT_NTX_LABELS) == len(REPORT_NTX_EDGES) - 1

# %% [markdown]
# ## §1 Caching
#
# Parquet per (sample, analysis) under `get_cache_folder(cancer, 'EBB&Flow', VERSION)`,
# filename `<analysis>_<sha1(params)[:12]>.parquet` with a JSON sidecar holding the
# full params. Writes are atomic (tmp → `os.replace`). On load, the sidecar's params
# must equal the expected params, otherwise the entry is treated as stale.
# The scref reference hash (`refh`) is part of every key.

# %%
def _canon(params: dict) -> dict:
    """JSON round-trip so tuples/inf/numpy scalars compare equal to the sidecar."""
    return json.loads(json.dumps(params, sort_keys=True, default=str))


def _key(params: dict) -> str:
    return hashlib.sha1(json.dumps(_canon(params), sort_keys=True).encode()).hexdigest()[:12]


def _cache_paths(cancer: str, analysis: str, params: dict):
    folder = get_cache_folder(cancer, EBB_METHOD, VERSION, create=True)
    stem = os.path.join(folder, f"{analysis}_{_key(params)}")
    return stem + '.parquet', stem + '.json'


def _load_cached(cancer: str, analysis: str, params: dict):
    pq, js = _cache_paths(cancer, analysis, params)
    if RECOMPUTE or not (os.path.isfile(pq) and os.path.isfile(js)):
        return None
    with open(js) as f:
        side = json.load(f)
    if side.get('params') != _canon(params):
        print(f"  [stale] {os.path.basename(pq)}: sidecar params differ, recomputing")
        return None
    return pd.read_parquet(pq)


def _write_cached(df: pd.DataFrame, cancer: str, analysis: str, params: dict):
    pq, js = _cache_paths(cancer, analysis, params)
    tmp_pq, tmp_js = pq + '.tmp', js + '.tmp'
    df.to_parquet(tmp_pq, index=False)
    with open(tmp_js, 'w') as f:
        json.dump({'params': _canon(params), 'n_rows': int(len(df)),
                   'written': datetime.now().isoformat(timespec='seconds')},
                  f, indent=1, sort_keys=True)
    os.replace(tmp_pq, pq)
    os.replace(tmp_js, js)

# %% [markdown]
# ## §2 Stratified, population-balanced draw
#
# Strata are (predicted type × `STRAT_NTX` bin). Per stratum, the matchable count is
# `m = min(n_anchored, n_denovo)`. Strata with `m < MIN_PER_STRATUM` are dropped; then
# types whose surviving `m` sums below `MIN_PER_TYPE` are dropped. If the surviving
# `Σm` exceeds `N_PER_POPULATION`, per-stratum draws are allocated proportionally to
# `m` (largest-remainder rounding), so the draw keeps the composition of the
# matchable pool. Each stratum then contributes exactly `n` anchored **and** `n`
# de novo cells, sampled without replacement.

# %% [markdown]
# ## §3 Profiles
#
# Each profile builder returns an AnnData of raw counts over the full panel with
# `obs['is_anchored']` and `obs['n_tx']`, already floored at `DENOVO_MIN_NTX`:
#
# * **Full cell.** The EBB&Flow AnnData as written by post-processing.
# * **Extranuclear.** A random pool of `XN_POOL_PER_POPULATION` eligible cells per
#   population (full-cell `n_tx >= DENOVO_MIN_NTX`), rebuilt from one lazy pass over
#   the EBB&Flow transcript table keeping only `overlaps_nucleus == 0` transcripts
#   (pulled from the platform-segmentation transcript table if `ef.parquet` lacks the column). Only the
#   per-(cell, gene) aggregate is collected. The floor is then re-applied to the
#   extranuclear depth. The pool is far larger than `N_PER_POPULATION`, so the draw
#   is not pool-limited.

# %% [markdown]
# ## §4 Per-sample embedding + mixing
#
# `compute_embedding(cancer, profile)` builds the profile, types every eligible cell
# with `reference.predict` on that profile, draws, drops QC genes, and fits the joint
# UMAP. `compute_mixing` holds the UMAP fixed and runs the within-stratum label
# permutation. Both are cached; the cache keys of the two profiles are disjoint.

# %% [markdown]
# ## §5 Run all samples, both profiles
#
# One sample at a time (each loads a full `ef.h5ad`; the extranuclear profile also
# makes one lazy pass over the transcript table). Everything lands in the cache, so
# re-running after a restyle is cheap. `results[profile][cancer]` holds the
# embedding, strata table, permutation draws and summary.

# %%
results = {p: {} for p in PROFILES}
for profile in PROFILES:
    for cancer in SAMPLES:
        print(f"\n=== {cancer} | {PROFILE_TITLES[profile]} ===")
        try:
            emb, strata, emb_params = compute_embedding(cancer, profile, recompute=RECOMPUTE)
        except (FileNotFoundError, ValueError) as e:
            print(f"  [skip] {type(e).__name__}: {e}")
            continue
        mix = compute_mixing(cancer, emb, emb_params, recompute=RECOMPUTE)
        summ = summarize_mixing(mix, emb)
        results[profile][cancer] = dict(emb=emb, strata=strata, mix=mix, summary=summ,
                                        params=emb_params)

        kept = strata.loc[strata['keep']]
        dropped_types = sorted(set(strata['cell_type']) - set(kept['cell_type']))
        print(f"  drawn: {int(kept['n_drawn'].sum()):,} per population across "
              f"{int((kept['n_drawn'] > 0).sum())} strata, "
              f"{kept['cell_type'].nunique()} types; dropped types: {dropped_types or 'none'}")
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

for profile in PROFILES:
    missing = [c for c in SAMPLES if c not in results[profile]]
    print(f"{PROFILE_TITLES[profile]}: {len(results[profile])}/{len(SAMPLES)} samples"
          + (f"; skipped: {missing}" if missing else ''))

# %% [markdown]
# ## §6 Figures: one row per sample, one PDF per profile
#
# Left: joint UMAP coloured by population (draw order shuffled so neither
# population is painted on top). Middle: same coordinates, coloured by predicted
# fine type. Right: cross-population neighbour fraction per transcript bin;
# grey violins are the within-stratum permutation null, the purple bar is the
# observed value, and the number above is `observed / null mean`. Scatter layers
# are rasterized at `RASTER_DPI`; text and axes stay vector. Page size equals the
# figure size exactly (no tight bbox), checked with pypdf.

# %%
def _save_exact(fig, path):
    """Page == figure size; see ebbf_analysis.figures.output."""
    save(fig, Path(path).stem, bbox_inches=None, dpi=RASTER_DPI, check_page_size=True)


def _sample_label(c: str) -> str:
    return c.replace('_', ' ')


def _type_color(t: str) -> str:
    return FINE_PALETTE.get(t, FALLBACK_COLOR)


def _draw_umap(ax, emb, colors, rng):
    order = rng.permutation(len(emb))
    ax.scatter(emb['umap1'].to_numpy()[order], emb['umap2'].to_numpy()[order],
               c=np.asarray(colors)[order], s=POINT_SIZE, lw=0, rasterized=True)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel('UMAP 1', fontsize=6, labelpad=1)
    ax.set_ylabel('UMAP 2', fontsize=6, labelpad=1)


def _draw_mixing(ax, res):
    summ = res['summary'].set_index('group')
    mix = res['mix']
    groups = list(summ.index)
    x = np.arange(len(groups))
    null_sets = [mix.loc[(mix['group'] == g) & (mix['draw'] >= 0), 'value'].to_numpy()
                 for g in groups]
    vp = ax.violinplot(null_sets, positions=x, widths=0.7, showextrema=False)
    for body in vp['bodies']:
        body.set_facecolor(NULL_COLOR); body.set_edgecolor('none'); body.set_alpha(1.0)
    obs = summ['observed'].to_numpy()
    ax.hlines(obs, x - 0.32, x + 0.32, color=DENOVO_COLOR, lw=1.6, zorder=3)
    tops = np.maximum(obs, summ['null_hi'].to_numpy())
    for xi, top, r in zip(x, tops, summ['ratio'].to_numpy()):
        ax.text(xi, top + 0.015, f"{r:.2f}", ha='center', va='bottom',
                fontsize=6, color=DENOVO_COLOR)
    ax.axhline(0.5, color='0.6', lw=0.5, ls=':', zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\nn={summ.loc[g, 'n_cells']:,}" for g in groups],
                       fontsize=5.5)
    ax.tick_params(axis='x', length=0, pad=2)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(*MIX_YLIM)
    ax.set_ylabel('Cross-population\nneighbour fraction', fontsize=6.5)
    ax.tick_params(axis='y', labelsize=6)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)


def build_figure(res_by_cancer: dict, pop_labels: tuple):
    samples = [c for c in SAMPLES if c in res_by_cancer]
    denovo_label, anchored_label = pop_labels
    # ---- geometry (inches) ----
    UMAP_W = 1.9; MIX_W = 2.5; ROW_H = 1.9
    LEFT = 0.5; GAP_UU = 0.25; GAP_UM = 0.65; RIGHT = 0.12
    ROW_GAP = 0.55; TOP = 1.05; BOTTOM = 0.4
    W = LEFT + 2 * UMAP_W + GAP_UU + GAP_UM + MIX_W + RIGHT
    H = TOP + len(samples) * ROW_H + (len(samples) - 1) * ROW_GAP + BOTTOM
    fig = plt.figure(figsize=(W, H))
    def _ax(x0, y_top, w, h):           # y measured from the top of the page
        return fig.add_axes([x0 / W, 1 - (y_top + h) / H, w / W, h / H])

    x_u1 = LEFT; x_u2 = x_u1 + UMAP_W + GAP_UU; x_m = x_u2 + UMAP_W + GAP_UM
    for i, c in enumerate(samples):
        res = res_by_cancer[c]; emb = res['emb']
        y = TOP + i * (ROW_H + ROW_GAP)
        rng = np.random.default_rng(0)
        a1 = _ax(x_u1, y, UMAP_W, ROW_H)
        _draw_umap(a1, emb, np.where(emb['is_anchored'], ANCHORED_COLOR, DENOVO_COLOR), rng)
        a1.text(-0.2, 0.5, _sample_label(c), transform=a1.transAxes, rotation=90,
                ha='center', va='center', fontsize=8, fontweight='bold')
        n_pop = int((~emb['is_anchored']).sum())
        a1.text(0.0, 1.0, f"{n_pop:,} per population", transform=a1.transAxes,
                ha='left', va='bottom', fontsize=5.5, color='0.35')
        a2 = _ax(x_u2, y, UMAP_W, ROW_H)
        _draw_umap(a2, emb, [_type_color(t) for t in emb['cell_type']], rng)
        a3 = _ax(x_m, y, MIX_W, ROW_H)
        _draw_mixing(a3, res)

    # ---- legend strip ----
    def _legend_ax(x0, w):
        a = _ax(x0, 0.05, w, TOP - 0.25); a.axis('off'); return a
    pop = [Line2D([0], [0], marker='o', ls='None', ms=4, mfc=DENOVO_COLOR, mec='none',
                  label=denovo_label),
           Line2D([0], [0], marker='o', ls='None', ms=4, mfc=ANCHORED_COLOR, mec='none',
                  label=anchored_label)]
    _legend_ax(x_u1, UMAP_W).legend(handles=pop, loc='lower left', frameon=False,
                                    title='Population', title_fontsize=7,
                                    alignment='left', handletextpad=0.2)
    seen = set().union(*(set(res_by_cancer[c]['emb']['cell_type']) for c in samples))
    unknown = sorted(seen - set(FINE_PALETTE))
    if unknown:
        print(f"  [warn] no palette entry for {unknown}; drawn in {FALLBACK_COLOR}")
    types = [t for t in FINE_TYPE_ORDER if t in seen] + unknown
    th = [Line2D([0], [0], marker='o', ls='None', ms=4, mfc=_type_color(t), mec='none',
                 label=t) for t in types]
    _legend_ax(x_u2, UMAP_W).legend(handles=th, loc='lower left', frameon=False,
                                    ncol=3, title='Predicted cell type', title_fontsize=7,
                                    alignment='left', fontsize=6, handletextpad=0.1,
                                    columnspacing=0.6, labelspacing=0.25)
    mh = [Patch(facecolor=NULL_COLOR, edgecolor='none',
                label='Within-stratum permutation null'),
          Line2D([0], [0], color=DENOVO_COLOR, lw=1.6,
                 label='Observed (number = observed / null mean)')]
    _legend_ax(x_m, MIX_W).legend(handles=mh, loc='lower left', frameon=False,
                                  title=f'UMAP mixing (k = {MIX_K})', title_fontsize=7,
                                  alignment='left', fontsize=6)
    attach_data(fig, pd.concat({c: res_by_cancer[c]['emb'][['is_anchored', 'cell_type', 'umap1',
                                                            'umap2']] for c in samples},
                               names=['cancer']).droplevel(1), 'umap_cells')
    attach_data(fig, pd.concat({c: res_by_cancer[c]['mix'][['group', 'draw', 'value']]
                                for c in samples}, names=['cancer']).droplevel(1),
                'mixing_observed_and_null_draws')
    attach_data(fig, pd.concat({c: res_by_cancer[c]['summary'] for c in samples},
                               names=['cancer']).droplevel(1), 'mixing_summary')
    return fig

# %% [markdown]
# ### §6a Full-cell profiles

# %%
fig = build_figure(results[PROFILE_FULL], POPULATION_LABELS[PROFILE_FULL])
_save_exact(fig, FIGDIR / f'{FIG_NAMES[PROFILE_FULL]}.pdf')
show_figures()

# %% [markdown]
# ### §6b Extranuclear profiles

# %%
fig = build_figure(results[PROFILE_XN], POPULATION_LABELS[PROFILE_XN])
_save_exact(fig, FIGDIR / f'{FIG_NAMES[PROFILE_XN]}.pdf')
show_figures()

# %% [markdown]
# ## §7 Full-cell vs extranuclear mixing
#
# Per-sample mixing ratios for the two profiles, paired by sample, in each
# transcript bin. The two profiles are drawn independently, so bin membership
# differs (extranuclear depths are lower); the pairing is by sample, not by cell.

# %%
both = [c for c in SAMPLES if c in results[PROFILE_FULL] and c in results[PROFILE_XN]]
groups = [ALL_LABEL] + list(REPORT_NTX_LABELS)
cmp = pd.concat([results[p][c]['summary'].assign(cancer=c, profile=p)
                 for c in both for p in PROFILES], ignore_index=True)

print("Mixing ratio: full cell -> extranuclear (median over samples)")
_w = cmp.pivot_table(index='cancer', columns=['group', 'profile'], values='ratio')
for g in groups:
    if (g, PROFILE_FULL) in _w.columns and (g, PROFILE_XN) in _w.columns:
        f, x = _w[(g, PROFILE_FULL)], _w[(g, PROFILE_XN)]
        ok = f.notna() & x.notna()
        print(f"  {g:>10}: {f.median():.2f} -> {x.median():.2f}  "
              f"(range {f.min():.2f}-{f.max():.2f} -> {x.min():.2f}-{x.max():.2f}; "
              f"improved in {int((x > f)[ok].sum())}/{int(ok.sum())})")

# ---- Fig. 4h,i -----------------------------------------------------------------
# This plot (Fig. 4i) and the All-types nuclear-enrichment scatter (§9c, Fig. 4h)
# sit side by side. Both use this script's font sizes and the same axes top/bottom
# margins, so their axes line up when both PDFs are placed at the same scale. Fig. 4
# places the pair at ~0.695x into a box of about 4.17 x 1.77 in, i.e. 6.0 x 2.55 in
# at native size.
H_SLOT_SIZE = (6.0, 2.55)          # inches, both panels together (native size)
H_SLOT_SPLIT = 3.6                 # inches of that width for the mixing plot
H_AX_TOP, H_AX_BOTTOM = 0.36, 0.76  # inches above (i's legend) / below (ticks, x label) the axes


# The h + i slot is drawn at H_SLOT_SIZE and placed at 1 / H_SLOT_SCALE of it
# (about 309 x 131 pt in figure_3): panels drawn inside page_type(H_SLOT_SCALE)
# and saved with _save_scaled print their text at TYPE_PT.
H_SLOT_SCALE = 1.4


def _save_scaled(fig, path, scale=H_SLOT_SCALE):
    """Exact page of the figure size / `scale` (see ebbf_analysis.figures.output)."""
    w_in, h_in = fig.get_size_inches()
    save(fig, Path(path).stem, size_pt=(72 * w_in / scale, 72 * h_in / scale), dpi=RASTER_DPI)


def _slot_axes(width, left, right):
    """Figure of width x H_SLOT_SIZE[1] with one axes at the shared slot margins."""
    h = H_SLOT_SIZE[1]
    fig = plt.figure(figsize=(width, h))
    ax = fig.add_axes([left / width, H_AX_BOTTOM / h,
                       (width - left - right) / width, (h - H_AX_TOP - H_AX_BOTTOM) / h])
    return fig, ax


# Rotated: bins are rows (All on top), mixing ratio runs along x. Within each
# row the full-cell profile sits above the extranuclear one.
with page_type(H_SLOT_SCALE):
    fig, ax = _slot_axes(H_SLOT_SPLIT, left=0.95, right=0.08)
    present = [g for g in groups if g in set(cmp['group'])]
    for i, g in enumerate(present):
        d = (cmp.loc[cmp['group'] == g]
                .pivot(index='cancer', columns='profile', values='ratio').dropna())
        if d.empty or PROFILE_FULL not in d or PROFILE_XN not in d:
            continue
        for _, r in d.iterrows():
            ax.plot([r[PROFILE_FULL], r[PROFILE_XN]], [i - 0.17, i + 0.17],
                    color='0.75', lw=0.5, zorder=1)
        ax.scatter(d[PROFILE_FULL], np.full(len(d), i - 0.17), s=7, color=FULL_COLOR,
                   lw=0, zorder=2)
        ax.scatter(d[PROFILE_XN], np.full(len(d), i + 0.17), s=7, color=DENOVO_COLOR,
                   lw=0, zorder=2)
        for y0, col in ((i - 0.17, PROFILE_FULL), (i + 0.17, PROFILE_XN)):
            ax.vlines(d[col].median(), y0 - 0.1, y0 + 0.1, color='k', lw=1.0, zorder=3)
    ax.axvline(1.0, color='0.6', lw=0.5, ls=':')
    ax.set_yticks(range(len(present))); ax.set_yticklabels(present)
    ax.set_ylim(len(present) - 0.5, -0.5)                       # All at the top
    ax.set_ylabel('# of assigned transcripts')
    ax.set_xlabel('Mixing ratio (observed / null mean)')
    shown = cmp.loc[cmp['group'].isin(present), 'ratio']
    x_hi = max(1.0, float(shown.max()))
    x_lo = np.floor(10 * float(shown.min()) - 0.5) / 10    # one tenth below the data
    ax.set_xlim(x_lo, x_hi + 0.06)
    ax.set_xticks(np.arange(x_lo, x_hi + 0.06 + 1e-9, 0.1).round(1))
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    # Legend in the band above the axes (H_AX_TOP), clear of the points.
    top_legend(fig, [Line2D([0], [0], marker='o', ls='None', ms=3.5, mfc=FULL_COLOR,
                            mec='none', label='Full-cell'),
                     Line2D([0], [0], marker='o', ls='None', ms=3.5, mfc=DENOVO_COLOR,
                            mec='none', label='Extranuclear'),
                     Line2D([0], [0], marker='|', ls='None', ms=5, mew=1.0, color='k',
                            label='Median')], labelspacing=0.3)
    attach_data(fig, cmp.loc[cmp['group'].isin(present)], 'per_sample_mixing')
    _save_scaled(fig, FIGDIR / f'{FIG_NAMES[PROFILE_XN]}_vs_full.pdf')
show_figures()

# %% [markdown]
# ## §8 Tables

# %%
for profile in PROFILES:
    res = results[profile]
    if not res:
        continue
    summary_all = pd.concat([r['summary'].assign(cancer=c) for c, r in res.items()],
                            ignore_index=True)
    strata_all = pd.concat([r['strata'].assign(cancer=c) for c, r in res.items()],
                           ignore_index=True)
    summary_all.to_csv(FIGDIR / f'{FIG_NAMES[profile]}_mixing_summary.csv', index=False)
    strata_all.to_csv(FIGDIR / f'{FIG_NAMES[profile]}_strata.csv', index=False)
    print(f"\n{PROFILE_TITLES[profile]}: mixing ratio by sample x transcript bin")
    print(summary_all.pivot(index='cancer', columns='group', values='ratio')
          .reindex(index=[c for c in SAMPLES if c in res],
                   columns=[g for g in [ALL_LABEL] + list(REPORT_NTX_LABELS)
                            if g in set(summary_all['group'])])
          .round(3).to_string())
cmp.to_csv(FIGDIR / f'{FIG_NAMES[PROFILE_XN]}_vs_full_mixing.csv', index=False)

# %% [markdown]
# ## §9 Why full-cell profiles separate: per-gene LFC vs nuclear enrichment
#
# Backs the statement that genes depleted in de novo cells are those most enriched in
# the nuclei of anchored cells (and motivates the extranuclear profiles). Uses the
# **full-cell** draw from §5.
#
# * **LFC.** For each (sample, type), log2(de novo / anchored) pseudobulk proportion
#   over the drawn cells; genes with ≥ `DE_MIN_GENE_COUNTS` counts; cohort median over
#   samples (gene kept if it passes in ≥ `DE_MIN_SAMPLES` samples).
# * **Nuclear enrichment (NE).** Anchored cells only, pooled over samples. Each
#   transcript's `overlaps_nucleus` flag (platform nucleus mask, 2D) gives a gene's
#   nucleus-overlapping count; the expected count is the gene's total × its cell
#   type's overall nuclear fraction (indirect standardization, so genes of
#   big-nucleus cell types are not called nuclear). NE = log2((obs + 0.5)/(exp + 0.5)).
# * **Statistic.** Spearman ρ between NE and median LFC across genes; "All" pools
#   types (composition is matched by the stratified draw).
# * **Split-half check.** NE and LFC share the anchored counts, so sampling noise
#   could couple them. Patient-disjoint splits (paired samples of a patient stay
#   together): NE from one half, LFC from the other, every split in both directions.
#
# * **Panels (§9c).** A standalone all-types scatter, and a vertical stack (all types, then each cell type, shared y-axis) sized to the §6 UMAP figures' height so it can sit beside them as a third column. The nuclear-retained transcripts named in the text (`NE_HIGHLIGHT`) are ringed and labelled in a de-overlapped column.

# %%
# =============================================================================
# §9a Pseudobulk counts per (population, type, gene) over the drawn full-cell
#     cells, with how many of those transcripts overlap a platform nucleus.
#     One lazy pass over each sample's EBB&Flow transcript table; cached under
#     the full-cell embedding key.
# =============================================================================
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu
from itertools import combinations

DE_MIN_GENE_COUNTS = 20     # per (sample, type): anchored + de novo pseudobulk counts
DE_MIN_SAMPLES = 6          # samples a gene must pass in to get a cohort LFC
NE_MIN_COUNTS = 50          # pooled anchored counts for a gene's nuclear enrichment
DE_TYPES = (ALL_LABEL, 'Tumor', 'Epithelial', 'SMC', 'Plasma',
            'Fibroblast', 'Macrophage', 'Endothelial')
DE_TOP_N = 15               # genes printed per direction (All only)
DE_TOP_K = 25               # top-K depleted genes for the NE enrichment summary
CONTROL_PREFIXES = ('NegControl', 'BLANK', 'Unassigned', 'Deprecated',
                    'Intergenic', 'antisense')
DE_NAME = f'{FIG_NAME}_nuclear_enrichment'


def tx_pseudobulk(cancer: str, emb: pd.DataFrame, emb_params: dict) -> pd.DataFrame:
    """(is_anchored, cell_type, feature_name) -> n, n_nuc over the drawn cells."""
    params = dict(analysis='denovo_umap_tx_pseudobulk', embedding_key=_key(emb_params))
    hit = _load_cached(cancer, 'denovo_umap_tx_pseudobulk', params)
    if hit is not None:
        print(f"  [cache] pseudobulk {_key(params)}")
        return hit
    lf = load_tx_lazyframe(cancer=cancer, method=EBB_METHOD, version=VERSION)
    if 'overlaps_nucleus' not in lf.collect_schema().names():
        mm = (load_tx_lazyframe(cancer=cancer, method='MM Segmentation')
              .select(['transcript_id', 'overlaps_nucleus']))
        lf = (lf.select(['transcript_id', 'ef_cell_id', 'feature_name'])
              .join(mm, on='transcript_id', how='inner'))
    cells = pl.DataFrame({
        'ef_cell_id': emb['cell_id'].astype(str).to_numpy(),
        'is_anchored': emb['is_anchored'].to_numpy(),
        'cell_type': emb['cell_type'].astype(str).to_numpy(),
    }).lazy()
    agg = (lf.select(['ef_cell_id', 'feature_name', 'overlaps_nucleus'])
             .with_columns(pl.col('ef_cell_id').cast(pl.Utf8),
                           pl.col('feature_name').cast(pl.Utf8))
             .join(cells, on='ef_cell_id', how='inner')
             .group_by(['is_anchored', 'cell_type', 'feature_name'])
             .agg(pl.len().alias('n'),
                  (pl.col('overlaps_nucleus') == 1).sum().alias('n_nuc'))
             .collect()
             .to_pandas())
    agg['n'] = agg['n'].astype(np.int64); agg['n_nuc'] = agg['n_nuc'].astype(np.int64)
    _write_cached(agg, cancer, 'denovo_umap_tx_pseudobulk', params)
    return agg


def _drop_features(df: pd.DataFrame, cancer: str) -> pd.DataFrame:
    qc = {g for (g, c) in QC_EXCLUSION_GENES if c == cancer}
    bad = df['feature_name'].str.startswith(CONTROL_PREFIXES) | df['feature_name'].isin(qc)
    return df.loc[~bad]


pb = {}
for cancer, res in results[PROFILE_FULL].items():
    print(f"=== {cancer} ===")
    agg = _drop_features(tx_pseudobulk(cancer, res['emb'], res['params']), cancer)
    pb[cancer] = agg
    emb = res['emb']
    tot = agg.groupby('is_anchored')[['n', 'n_nuc']].sum()
    for anch, lab in ((True, 'anchored'), (False, 'de novo')):
        exp_tx = int(emb.loc[emb['is_anchored'] == anch, 'n_tx'].sum())
        n, nn = int(tot.loc[anch, 'n']), int(tot.loc[anch, 'n_nuc'])
        print(f"  {lab:>8}: {n:,} tx ({n / exp_tx:.3f} of h5ad n_tx), "
              f"nucleus-overlapping {nn / n:.3f}")

# %%
# =============================================================================
# §9b Per-gene LFC (de novo vs anchored) vs nuclear enrichment (NE)
#   LFC = log2(de novo / anchored) pseudobulk proportion per (sample, type), then
#         the cohort median. Strata are population-balanced, so composition and
#         depth bins are matched by design.
#   NE  = anchored cells only, pooled over samples: observed nucleus-overlapping
#         count vs expected from the gene's count x its cell type's overall
#         nuclear fraction (indirect standardization), log2((obs+.5)/(exp+.5)).
# =============================================================================
def _subset_type(df: pd.DataFrame, t: str) -> pd.DataFrame:
    return df if t == ALL_LABEL else df.loc[df['cell_type'] == t]


def _lfc(d: pd.DataFrame) -> pd.Series:
    """log2(de novo / anchored) pseudobulk proportion for one (sample, type)."""
    w = (d.pivot_table(index='feature_name', columns='is_anchored', values='n',
                       aggfunc='sum', fill_value=0)
          .reindex(columns=[True, False], fill_value=0))
    n_a, n_d = w[True].astype(float), w[False].astype(float)
    g = len(w)
    p_a = (n_a + 0.5) / (n_a.sum() + 0.5 * g)
    p_d = (n_d + 0.5) / (n_d.sum() + 0.5 * g)
    return np.log2(p_d / p_a)[(n_a + n_d) >= DE_MIN_GENE_COUNTS]


def _ne_from(samples, t) -> pd.Series:
    """Type-standardized nuclear enrichment from anchored cells of `samples`."""
    a = pd.concat([pb[c].loc[pb[c]['is_anchored']] for c in samples])
    a = a.groupby(['cell_type', 'feature_name'], as_index=False)[['n', 'n_nuc']].sum()
    frac = a.groupby('cell_type')['n_nuc'].sum() / a.groupby('cell_type')['n'].sum()
    a['n_nuc_exp'] = a['n'] * a['cell_type'].map(frac)
    g = (_subset_type(a, t).groupby('feature_name')[['n', 'n_nuc', 'n_nuc_exp']].sum())
    g = g[g['n'] >= NE_MIN_COUNTS]
    return np.log2((g['n_nuc'] + 0.5) / (g['n_nuc_exp'] + 0.5))


def _lfc_matrix(samples, t) -> pd.DataFrame:
    per = {}
    for c in samples:
        d = _subset_type(pb[c], t)
        if d['is_anchored'].nunique() == 2:
            per[c] = _lfc(d)
    return pd.DataFrame(per)


# ---- cohort table per type ----
de_rows, ne_rows = [], []
for t in DE_TYPES:
    m = _lfc_matrix(list(pb), t)
    if m.empty:
        continue
    m = m.loc[m.notna().sum(axis=1) >= min(DE_MIN_SAMPLES, m.shape[1])]
    med = m.median(axis=1)
    ne = _ne_from(list(pb), t)
    same = (np.sign(m).eq(np.sign(med), axis=0) & m.notna()).sum(axis=1)
    pw = {}
    for gname, row in m.iterrows():
        try:
            pw[gname] = wilcoxon(row.dropna().to_numpy()).pvalue
        except ValueError:
            pw[gname] = np.nan
    d = pd.DataFrame({'cell_type': t, 'gene': m.index, 'median_lfc': med.to_numpy(),
                      'n_samples': m.notna().sum(axis=1).to_numpy(),
                      'n_same_sign': same.to_numpy(),
                      'wilcoxon_p': pd.Series(pw).reindex(m.index).to_numpy(),
                      'nuclear_enrichment': ne.reindex(m.index).to_numpy()})
    de_rows.append(d)
    dd = d.dropna(subset=['nuclear_enrichment'])
    rho, p = spearmanr(dd['nuclear_enrichment'], dd['median_lfc'])
    down = dd.nsmallest(DE_TOP_K, 'median_lfc')
    ne_rows.append({
        'cell_type': t, 'n_genes': len(dd), 'spearman_rho': rho, 'spearman_p': p,
        f'ne_median_top{DE_TOP_K}_down': down['nuclear_enrichment'].median(),
        'ne_median_all': dd['nuclear_enrichment'].median(),
        'mannwhitney_p_down_vs_rest': mannwhitneyu(
            down['nuclear_enrichment'], dd.drop(down.index)['nuclear_enrichment'],
            alternative='greater').pvalue})
de = pd.concat(de_rows, ignore_index=True)
ne_summary = pd.DataFrame(ne_rows)

# ---- patient-disjoint split halves: NE from one half, LFC from the other ----
def _patient(c: str) -> str:
    return c.split('_')[0]

units = sorted({_patient(c) for c in pb})
unit_of = _patient
if len(units) < 2:                                  # degenerate cohort: split samples
    units, unit_of = sorted(pb), (lambda c: c)
halves = [set(h) for h in combinations(units, len(units) // 2)]
sh_rows = []
for t in DE_TYPES:
    for half in halves:
        ne_s = [c for c in pb if unit_of(c) in half]
        lfc_s = [c for c in pb if unit_of(c) not in half]
        if not ne_s or not lfc_s:
            continue
        m = _lfc_matrix(lfc_s, t)
        if m.empty:
            continue
        lfc = m.loc[m.notna().sum(axis=1) >= int(np.ceil(m.shape[1] / 2))].median(axis=1)
        ne = _ne_from(ne_s, t)
        j = ne.index.intersection(lfc.index)
        if len(j) >= 20:
            sh_rows.append({'cell_type': t, 'ne_units': ','.join(sorted(half)),
                            'rho': spearmanr(ne.loc[j], lfc.loc[j])[0]})
sh = pd.DataFrame(sh_rows)
if len(sh):
    agg_sh = sh.groupby('cell_type')['rho'].agg(['median', 'min', 'max'])
    ne_summary = ne_summary.join(
        agg_sh.rename(columns=lambda c: f'splithalf_rho_{c}'), on='cell_type')

de.to_csv(FIGDIR / f'{DE_NAME}.csv', index=False)
ne_summary.to_csv(FIGDIR / f'{DE_NAME}_summary.csv', index=False)
sh.to_csv(FIGDIR / f'{DE_NAME}_splithalf.csv', index=False)

# ---- report (the text's statement is the All row) ----
print(f"{len(units)} split units -> {len(halves)} directed patient-disjoint splits\n")
print(ne_summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
a = de.loc[de['cell_type'] == ALL_LABEL]
cols = ['gene', 'median_lfc', 'n_same_sign', 'n_samples', 'nuclear_enrichment']
fmt = lambda v: f"{v:+.2f}"
print(f"\nAll types — lower in de novo (top {DE_TOP_N}):")
print(a.nsmallest(DE_TOP_N, 'median_lfc')[cols].to_string(index=False, float_format=fmt))
print(f"\nAll types — higher in de novo (top {DE_TOP_N}):")
print(a.nlargest(DE_TOP_N, 'median_lfc')[cols].to_string(index=False, float_format=fmt))
r = ne_summary.set_index('cell_type').loc[ALL_LABEL]
print(f"\n>>> All types: Spearman rho = {r['spearman_rho']:.2f} over {int(r['n_genes'])} genes "
      f"(p = {r['spearman_p']:.1e})"
      + (f"; patient-disjoint split halves median {r['splithalf_rho_median']:.2f} "
         f"[{r['splithalf_rho_min']:.2f}, {r['splithalf_rho_max']:.2f}]"
         if 'splithalf_rho_median' in r else ''))

# %%
# =============================================================================
# §9c Panels: per-gene LFC vs nuclear enrichment
#   * standalone "All types" panel, sized to sit beside the Fig. 4i mixing plot
#     (H_SLOT_SIZE / H_SLOT_SPLIT / _slot_axes, defined in §7)
#   * vertical stack, All types then each cell type, sized to the height of the
#     §6 UMAP figures so it can sit beside them in Supp. Fig. 14 (panel b)
# Labelled genes, all in one column to the right of the cloud with leader lines,
# spaced so labels never overlap (and kept clear of the rho / n-genes text):
#   * NE_HIGHLIGHT: nuclear-retained lncRNAs named in the text -- filled, dark ring.
#     If none is present in a panel, the NE_N_FALLBACK most-depleted genes are
#     labelled instead.
#   * NE_HIGHLIGHT_CYTO: cytoplasmic controls (ER-targeted / cytoskeletal mRNAs we
#     expect outside the nucleus) -- hollow, dark ring. Only drawn where present.
# =============================================================================
NE_STACK_WIDTH = 2.9                # inches, vertical stack
NE_STACK_HEIGHT = None              # None -> same height as the §6 UMAP figures
NE_HIGHLIGHT = ('MEG3', 'MIAT', 'CRNDE')
NE_HIGHLIGHT_CYTO = ('MYH11', 'MARCO', 'CCL18')
NE_N_FALLBACK = 4
NE_LABEL_FONTSIZE = 6
NE_X_LABEL = 'Nuclear enrichment in anchored cells\n(log$_2$ observed / expected)'
NE_Y_LABEL = 'Fold change, de novo / anchored\n(log$_2$, median over samples)'
NE_TYPE_TITLES = {ALL_LABEL: 'All cell types'}

_ne_rc = {'mathtext.fontset': 'custom', 'mathtext.default': 'regular',
          'mathtext.rm': _FONT, 'mathtext.sf': _FONT, 'mathtext.cal': _FONT,
          'mathtext.it': f'{_FONT}:italic', 'mathtext.bf': f'{_FONT}:bold'}


def _minus(s: str) -> str:
    return s.replace('-', '\u2212')


def _label_column(ax, pts, x_text, fontsize, top_reserve_lines=0.0):
    """Label (gene, x, y) points in a column at x_text, de-overlapped vertically,
    with straight leader lines. Call after the axis limits are final."""
    if not pts:
        return
    y0, y1 = ax.get_ylim()
    h_in = ax.get_position().height * ax.figure.get_size_inches()[1]
    gap = (fontsize * 1.35 / 72) * (y1 - y0) / h_in        # one text line, data units
    pts = sorted(pts, key=lambda p: -p[2])                  # top to bottom
    ys = [p[2] for p in pts]
    ys[0] = min(ys[0], y1 - gap * (0.6 + top_reserve_lines))   # clear corner text
    for i in range(1, len(ys)):                             # push down
        ys[i] = min(ys[i], ys[i - 1] - gap)
    lo = y0 + gap * 0.6                                     # keep inside the axes
    if ys[-1] < lo:
        shift = lo - ys[-1]
        ys = [y + shift for y in ys]
        for i in range(len(ys) - 2, -1, -1):                # re-separate upward
            ys[i] = max(ys[i], ys[i + 1] + gap)
    for (gene, x, y), yt in zip(pts, ys):
        ax.annotate(gene, xy=(x, y), xytext=(x_text, yt), textcoords='data',
                    fontsize=fontsize, fontstyle='italic', ha='left', va='center',
                    color='0.1',
                    arrowprops=dict(arrowstyle='-', lw=0.4, color='0.45',
                                    shrinkA=1.5, shrinkB=1.5))


def draw_ne_panel(ax, t, ylim=None, title=True, fontsize=NE_LABEL_FONTSIZE, label_fs=None,
                  label_room=0.42, x_label=NE_X_LABEL, y_label=NE_Y_LABEL):
    """`fontsize` sets ticks, gene labels and the rho text; `label_fs` the axis
    labels (default fontsize + 0.5); `label_room` the x range kept right of the
    data for the gene-label column, as a fraction of the data's x range."""
    label_fs = fontsize + 0.5 if label_fs is None else label_fs
    d = de.loc[de['cell_type'] == t].dropna(subset=['nuclear_enrichment'])
    s = ne_summary.set_index('cell_type').loc[t]
    part = 'all_types' if t == ALL_LABEL else str(t).replace(' ', '_')
    attach_data(ax.figure, d.assign(highlighted=d['gene'].isin(NE_HIGHLIGHT),
                                    highlighted_cytoplasmic=d['gene'].isin(NE_HIGHLIGHT_CYTO)),
                f'{part}_genes')
    attach_data(ax.figure, ne_summary.loc[ne_summary['cell_type'] == t], f'{part}_spearman')
    color = DENOVO_COLOR if t == ALL_LABEL else _type_color(t)
    ax.scatter(d['nuclear_enrichment'], d['median_lfc'], s=2, lw=0, alpha=0.45,
               color=color, rasterized=True, zorder=1)
    hl = d.loc[d['gene'].isin(NE_HIGHLIGHT)]
    if hl.empty:
        hl = d.nsmallest(NE_N_FALLBACK, 'median_lfc')
    ax.scatter(hl['nuclear_enrichment'], hl['median_lfc'], s=9, facecolor=color,
               edgecolor='0.1', lw=0.6, zorder=3)
    hc = d.loc[d['gene'].isin(NE_HIGHLIGHT_CYTO)]
    ax.scatter(hc['nuclear_enrichment'], hc['median_lfc'], s=9, facecolor='white',
               edgecolor='0.1', lw=0.6, zorder=3)
    ax.axhline(0, color='0.6', lw=0.5, ls=':', zorder=0)
    ax.axvline(0, color='0.6', lw=0.5, ls=':', zorder=0)

    # limits: room on the right for the label column
    x_lo, x_hi = d['nuclear_enrichment'].min(), d['nuclear_enrichment'].max()
    xr = x_hi - x_lo
    x_text = x_hi + 0.06 * xr
    ax.set_xlim(x_lo - 0.04 * xr, x_hi + label_room * xr)
    if ylim is None:
        y_lo, y_hi = d['median_lfc'].min(), d['median_lfc'].max()
        ylim = (y_lo - 0.06 * (y_hi - y_lo), y_hi + 0.06 * (y_hi - y_lo))
    ax.set_ylim(*ylim)

    rho_txt = _minus(f"{s['spearman_rho']:.2f}")
    txt = f"ρ = {rho_txt}"
    # if 'splithalf_rho_median' in s and pd.notna(s['splithalf_rho_median']):
    #     sh_txt = _minus(f"{s['splithalf_rho_median']:.2f}")
    #     txt += f"\nsplit-half ρ = {sh_txt}"
    txt += f"\n{int(s['n_genes']):,} genes"
    ax.text(0.97, 0.97, txt, transform=ax.transAxes, ha='right', va='top',
            fontsize=fontsize)
    if title:
        ax.set_title(NE_TYPE_TITLES.get(t, t), fontsize=fontsize + 1, loc='left', pad=3)
    ax.set_xlabel(x_label, fontsize=label_fs)
    ax.set_ylabel(y_label, fontsize=label_fs)
    ax.tick_params(labelsize=fontsize)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    lab = pd.concat([hl, hc])
    _label_column(ax, list(zip(lab['gene'], lab['nuclear_enrichment'], lab['median_lfc'])),
                  x_text, fontsize, top_reserve_lines=txt.count('\n') + 1.2)


types_plot = [t for t in DE_TYPES if t in set(ne_summary['cell_type'])]
shared_ylim = (de.loc[de['cell_type'].isin(types_plot), 'median_lfc'].quantile(0.0) - 0.2,
               de.loc[de['cell_type'].isin(types_plot), 'median_lfc'].quantile(1.0) + 0.2)

with mpl.rc_context(_ne_rc):
    # ---- standalone All-types panel ----
    with page_type(H_SLOT_SCALE):
        fig, ax = _slot_axes(H_SLOT_SIZE[0] - H_SLOT_SPLIT, left=0.75, right=0.05)
        draw_ne_panel(ax, ALL_LABEL, title=False, fontsize=page_pt('tick'),
                      label_fs=page_pt('label'), label_room=0.62,
                      x_label='Nuclear enrichment in\nanchored cells\n(log$_2$ observed / expected)',
                      y_label='Fold change, de novo /\nanchored (log$_2$, median\nover samples)')
        _save_scaled(fig, FIGDIR / f'{DE_NAME}_scatter.pdf')
    show_figures()

    # ---- vertical stack: All types, then each cell type ----
    n_umap = len(results[PROFILE_FULL])
    H = NE_STACK_HEIGHT or (1.05 + n_umap * 1.9 + (n_umap - 1) * 0.55 + 0.4)  # = §6 geometry
    W = NE_STACK_WIDTH
    TOP, BOTTOM, LEFT, RIGHT = 1.05, 0.4, 0.62, 0.08
    slot = (H - TOP - BOTTOM) / len(types_plot)
    ax_w = W - LEFT - RIGHT
    NE_STACK_ASPECT = 1.15                        # max axes height / width
    ax_h = min(ax_w * NE_STACK_ASPECT, slot - 0.8)  # leave room for title + x label
    pad = (slot - ax_h - 0.55) / 2                # centre each panel in its slot
    fig = plt.figure(figsize=(W, H))
    for i, t in enumerate(types_plot):
        y_top = TOP + i * slot + max(pad, 0.2)
        ax = fig.add_axes([LEFT / W, 1 - (y_top + ax_h) / H, ax_w / W, ax_h / H])
        draw_ne_panel(ax, t, ylim=shared_ylim)
    _save_exact(fig, FIGDIR / f'{DE_NAME}_scatter_stack.pdf')
    show_figures()
