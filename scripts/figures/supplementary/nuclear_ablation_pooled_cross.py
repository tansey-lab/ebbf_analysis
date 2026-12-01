# %% [markdown]
# # Nucleus ablation, cross-inference — POOLED over all lung-cohort pairs + transfer heatmaps
#
# Pools the nucleus-ablation experiments over model/data pairs (Fig. 4b, Supp. Figs. 8-9). It (1) **pools**
# every ordered pair of the lung cohort
# datasets (a model trained on one dataset applied to a different dataset — the diagonal, a
# model applied to its own dataset, is never included) and draws the ablation figures on the
# pooled cells, and (2) draws **transfer heatmaps**: one number per (trained-on, applied-to)
# pair, laid out as a matrix.
#
# All heavy compute is already cached per pair by `ebbf_analysis.analyses.nuclear_ablation`
# (`ebbf-analysis nuclear-ablation --build --all-pairs`). This script is CPU-only: it re-points the cache to each pair,
# reads the small reduced artifacts, tags each row with its pair, and concatenates.

# %% [markdown]
# ## 0 · Imports + figure style

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import (attach_data, page_pt, page_type, panel_canvas, save,
                                   show_figures, tables_dir)
configure()

# %%
# =============================================================================
# Imports + figure style (Nature Biotech). No compute here — the cached frames are
# read in the next cell. This script never needs a GPU.
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib, matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats as st

def _first_font(cands, d="DejaVu Sans"):
    have = {f.name for f in _fm.fontManager.ttflist}
    for c in cands:
        if c in have:
            return c
    return d

matplotlib.rcParams.update({
    "font.size": 8, "font.family": "sans-serif",
    "font.sans-serif": [_first_font(["Arial", "Liberation Sans", "Helvetica"]),
                        "DejaVu Sans"],
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})

# Figure output dir. The COMPUTE cache lives elsewhere, under the module's
# NUCLEAR_ABLATION_CACHE_DIR; this is only for the PDFs/PNGs written here.
OUT_DIR = tables_dir("nuclear_ablation_pooled_cross")
os.makedirs(OUT_DIR, exist_ok=True)

def save_fig(fig, name):
    save(fig, f'{name}', dpi=200, bbox_inches='tight')
# ---- palette: Paul Tol "muted" (colourblind- and print-safe; project convention)
TOL_MUTED = ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
             "#DDCC77", "#CC6677", "#882255", "#AA4499", "#666666"]
def tol_palette(n):
    return [TOL_MUTED[i % len(TOL_MUTED)] for i in range(n)]

DENSITY_ORDER  = ["low", "medium", "high"]
DENSITY_COLORS = {"low": "#332288", "medium": "#DDCC77", "high": "#44AA99"}
DENSITY_LABEL  = {"low": "Low", "medium": "Medium", "high": "High"}

COL_EBBF = "#534AB7"   # EBB&Flow (project convention)
COL_MED  = "#88CCEE"   # null-median gap
COL_MIN  = "#DDCC77"   # null-minimum gap

XLABEL_K    = "# of held-out nuclei"
XLABEL_FRAC = "Held-out nuclei to observed nuclei ratio"
# gL1_per_tx is the Hungarian-matched gene-count L1 between the two clusterings,
# divided by the transcript count — i.e. the average number of per-transcript
# gene-count reassignments needed to reconcile them. That reads more concretely
# than the raw "L1" name.
METRIC_LABEL = {"ari": "Adjusted Rand index",
                "gL1_per_tx": "Gene reassignments per transcript"}
REF_LABEL = "Full vs. MM Seg."

# %% [markdown]
# ## 1 · Plotting helpers + plain-language labels
#
# The label constants are overridden here with plain-language labels for every axis title,
# legend and heatmap label. The exact metric each label refers to is spelled out in the final
# section.

# %%
# ---- helpers ------------------------------------------------------------------
def _agg_median_iqr(df, x, y):
    return (df.dropna(subset=[y]).groupby(x)
              .agg(med=(y, 'median'),
                   p25=(y, lambda s: s.quantile(0.25)),
                   p75=(y, lambda s: s.quantile(0.75)),
                   n=(y, 'size'))
              .reset_index().sort_values(x))

def plot_curve(ax, agg, x, color, label=None):
    if len(agg) == 0:
        return
    yerr = np.vstack([agg['med'] - agg['p25'], agg['p75'] - agg['med']])
    yerr = np.clip(yerr, 0, None)
    ax.errorbar(agg[x], agg['med'], yerr=yerr, color=color, label=label,
                marker='o', linestyle='-', capsize=3, elinewidth=1.3,
                capthick=1.3, zorder=3)

def density_legend(ax, include_reference=True, **kw):
    h = [Line2D([0], [0], color=DENSITY_COLORS[d], marker='o',
                label=DENSITY_LABEL[d]) for d in DENSITY_ORDER]
    if include_reference:
        h.append(Line2D([0], [0], color='0.4', linestyle='--', label=REF_LABEL))
    ax.legend(handles=h, title='Local density', loc='best', **kw)

def p_stars(p):
    if not np.isfinite(p):  return ''
    if p < 1e-4:  return '****'
    if p < 1e-3:  return '***'
    if p < 1e-2:  return '**'
    if p < 0.05:  return '*'
    return 'ns'

def p_numeric(p):
    if not np.isfinite(p):  return 'n/a'
    if p < 1e-99:           return '<1e-99'
    return f'{p:.0e}'

def wilcoxon_less(gap):
    g = np.asarray(gap, float); g = g[np.isfinite(g)]
    if len(g) > 10 and np.any(g != 0):
        return st.wilcoxon(g, alternative='less', zero_method='zsplit').pvalue
    return np.nan

# ---- plain-language label overrides (no method jargon) ----------------------
OUT_DIR = tables_dir("nuclear_ablation_pooled_cross")
os.makedirs(OUT_DIR, exist_ok=True)

XLABEL_K    = 'Number of nuclei removed'
XLABEL_FRAC = 'Ratio of removed to observed nuclei'
REF_LABEL   = 'Baseline (nothing removed)'
# short y-axis / colorbar labels
METRIC_LABEL = {'ari': 'Clustering agreement',
                'gL1_per_tx': 'Gene reassignments per transcript'}
# longer descriptive titles (heatmap suptitles)
METRIC_TITLE = {'ari': 'Clustering agreement before vs. after removing nuclei',
                'gL1_per_tx': 'Gene reassignments per transcript'}
# 'higher is better?' per metric -> fixes colour direction on the heatmaps
METRIC_HIGHER_BETTER = {'ari': True, 'gL1_per_tx': False}

SUBSET_ORDER = ['all', 'nuclear', 'mmseg_target', 'mmseg_tgt_nuc']
SUBSET_LABEL = {'all': 'All transcripts',
                'nuclear': 'Transcripts over nuclei',
                'mmseg_target': 'Removed cells',
                'mmseg_tgt_nuc': 'Removed cells (over nuclei)'}

# %% [markdown]
# ## 2 · Pooled cached read
#
# Every ordered pair from `linghua_pairs()` (model != data): re-point the module
# globals with `configure_pair`, read that pair's cached `ablation` / `recovery` / `manifest`,
# tag the rows with `model_cancer` / `data_cancer`, and concatenate. The module globals are
# restored afterwards.
#
# **Two density stratifications.** `density_bin` is the tertile computed *within each dataset*
# (relative). `density_bin_abs` is a single tertile computed *across the pooled cohort*
# (absolute). The pooled degradation figures below are drawn with both.
#
# `REC_ALL` keeps the raw per-cell null vectors so the pooled null CDF and the Wilcoxon tests
# stay exact; it is the one heavy frame. If memory is tight, reduce per pair instead.

# %%
import ebbf_analysis.analyses.nuclear_ablation as NA
from ebbf_analysis.analyses.nuclear_ablation import (configure_pair, linghua_pairs, cache_status, load_manifest, load_ablation, load_recovery, ablation_main, ablation_drift, mmseg_reference, recovery_scored, recovery_pooled_null, recovery_by_k, RECOVERY_RADIUS)

_ORIG_PAIR = (NA.MODEL_CANCER, NA.DATA_CANCER)   # restore after the sweep

def load_pooled(which):
    """Concatenate one cached artifact across every ordered lung-cohort pair."""
    loaders = {'manifest': load_manifest, 'ablation': load_ablation,
               'recovery': load_recovery}
    frames, missing = [], []
    pairs = linghua_pairs()
    for m, d in pairs:
        configure_pair(m, d)
        try:
            df = loaders[which]()
        except FileNotFoundError:
            missing.append((m, d)); continue
        frames.append(df.assign(model_cancer=m, data_cancer=d))
    configure_pair(*_ORIG_PAIR)
    if missing:
        print(f'  [{which}] {len(missing)} pair(s) had no cache and were skipped: '
              f'{missing[:6]}{" ..." if len(missing) > 6 else ""}')
    return pd.concat(frames, ignore_index=True)

MANIFEST_ALL = load_pooled('manifest')
ABL_ALL      = load_pooled('ablation')
REC_ALL      = load_pooled('recovery')

# ---- absolute density tertile: one global cut over the pooled per-experiment density
try:
    _, ABS_EDGES = pd.qcut(MANIFEST_ALL['local_density'], q=3,
                           retbins=True, labels=False)
    ABS_EDGES = ABS_EDGES.astype(float).copy()
except ValueError:  # heavily tied densities
    _q = MANIFEST_ALL['local_density'].quantile([1/3, 2/3]).values
    ABS_EDGES = np.array([MANIFEST_ALL['local_density'].min(), _q[0], _q[1],
                          MANIFEST_ALL['local_density'].max()], dtype=float)
ABS_EDGES[0], ABS_EDGES[-1] = -np.inf, np.inf

def _abs_bin(s):
    return pd.cut(s, bins=ABS_EDGES, labels=['low', 'medium', 'high'],
                  include_lowest=True)

for _df in (ABL_ALL, REC_ALL):
    _df['density_bin_abs'] = _abs_bin(_df['local_density'])

# ---- aliases so every VERBATIM single-pair figure cell runs on the pooled frames
ABL, REC, MANIFEST = ABL_ALL, REC_ALL, MANIFEST_ALL
MAIN   = ablation_main(ABL_ALL)                 # full patch (box_W = -1.0), diagnostics dropped
K_LIST = sorted(MAIN['k'].dropna().unique().astype(int).tolist())
KMAX   = max(K_LIST)

# ---- read-side parameters (not cache keys)
RECOVERY_PCTL_THRESH = 0.05
N_NULL_MIN_POOL      = 3

# ---- cohort
CANCERS = sorted(set(ABL_ALL['model_cancer']) | set(ABL_ALL['data_cancer']))
N_PAIRS = len(ABL_ALL[['model_cancer', 'data_cancer']].drop_duplicates())
N_EXP   = len(MAIN[['model_cancer', 'data_cancer', 'experiment_id']].drop_duplicates())

print(f'cohort: {len(CANCERS)} datasets -> {N_PAIRS} ordered off-diagonal pairs loaded')
print(f'pooled experiments: {N_EXP:,}   ablation rows: {len(ABL_ALL):,}   '
      f'held-out cells: {len(REC_ALL):,}')
print(f'k values: {K_LIST}   RECOVERY_RADIUS={RECOVERY_RADIUS} um')
print('absolute-density tertile edges (nuclei within radius):',
      [round(float(e), 1) for e in ABS_EDGES[1:-1]])

print(MANIFEST_ALL.groupby('data_cancer')['experiment_id'].nunique())   # expect ~539 each, identical across models
print(MANIFEST_ALL[['data_cancer', 'anchor_cid']].drop_duplicates().shape[0])   # distinct patch centres

# %% [markdown]
# ## 3 · Clustering agreement after ablation, pooled (Supp. Fig. 9a,b)
#
# Solid curves: agreement between the model's clustering **before vs. after** removing k nuclei,
# pooled over all transfer pairs, split by local density. Dashed line: the baseline disagreement
# between the two segmentations when nothing is removed. Left panel is against k; right panel is
# against the removed/observed ratio. Each metric is drawn twice — once with **relative**
# (within-dataset) density tertiles, once with **absolute** (cohort-wide) tertiles.

# %%
SUBSET = 'all'
COL_POOLED = '0.15'   # pooled-over-density curve + baseline

def _ratio_agg(sub, metric):
    # binned removed/observed ratio -> median + IQR per bin (same binning as before)
    sub = sub.dropna(subset=[metric]).copy()
    if len(sub) == 0:
        return sub
    sub['ratio'] = sub['k'] / sub['local_density'].clip(lower=1)
    edges = np.linspace(0, sub['ratio'].max(), 10)
    sub['bin'] = pd.cut(sub['ratio'], bins=edges, include_lowest=True)
    agg = (sub.groupby('bin', observed=True)
              .agg(**{'k': ('ratio', 'mean'), 'med': (metric, 'median'),
                      'p25': (metric, lambda s: s.quantile(0.25)),
                      'p75': (metric, lambda s: s.quantile(0.75)),
                      'n': (metric, 'size')})
              .reset_index().dropna(subset=['k']).sort_values('k'))
    return agg[agg['n'] >= 3]

def degradation_panel(metric, dcol, dlabel, fname):
    ref = mmseg_reference(ABL, metric=metric, subset=SUBSET, by=dcol)
    base = MAIN[(MAIN.comparison == 'full_vs_abl') & (MAIN.subset == SUBSET)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    curves = []

    for ax, xmode in zip(axes, ['k', 'ratio']):
        # ---- per-density curves + per-density baselines
        for d in DENSITY_ORDER:
            color = DENSITY_COLORS[d]
            sub = base[base[dcol] == d]
            agg = (_agg_median_iqr(sub, 'k', metric) if xmode == 'k'
                   else _ratio_agg(sub, metric))
            curves.append(agg.assign(x_axis=xmode, density=d))
            plot_curve(ax, agg, 'k', color, label=DENSITY_LABEL[d])
            if np.isfinite(ref.get(d, np.nan)):
                ax.axhline(ref[d], color=color, linestyle='--', linewidth=1.5,
                           alpha=0.9, zorder=2)
        # ---- pooled over all densities (curve + baseline)
        agg = (_agg_median_iqr(base, 'k', metric) if xmode == 'k'
               else _ratio_agg(base, metric))
        curves.append(agg.assign(x_axis=xmode, density='pooled'))
        if len(agg):
            yerr = np.clip(np.vstack([agg['med'] - agg['p25'],
                                      agg['p75'] - agg['med']]), 0, None)
            ax.errorbar(agg['k'], agg['med'], yerr=yerr, color=COL_POOLED,
                        marker='s', linestyle='-', linewidth=2.2, capsize=3,
                        elinewidth=1.3, capthick=1.3, zorder=4, label='Pooled')
        if np.isfinite(ref.get('__pooled__', np.nan)):
            ax.axhline(ref['__pooled__'], color=COL_POOLED, linestyle='--',
                       linewidth=1.8, zorder=2)

        # ---- left panel only: write the pooled medians (and pooled baseline) in.
        # Labels sit on the open side of the curve: below the IQR for agreement
        # (near 1), above it for reassignments (near 0). k=1 and k=2 are close on
        # the x-axis, so k=2's label is staggered further out.
        if xmode == 'k':
            below = METRIC_HIGHER_BETTER[metric]
            for i, r in enumerate(agg.itertuples()):
                dy = (14 if i == 1 else 3) * (-1 if below else 1)
                ax.annotate(f'{r.med:.2f}', xy=(r.k, r.p25 if below else r.p75),
                            xytext=(0, dy), textcoords='offset points',
                            ha='center', va=('top' if below else 'bottom'),
                            fontsize=7, fontweight='bold', color=COL_POOLED,
                            bbox=dict(boxstyle='round,pad=0.15', fc='white',
                                      ec='none', alpha=0.85), zorder=5)
            if np.isfinite(ref.get('__pooled__', np.nan)):
                ax.text(0.98, ref['__pooled__'], f"{ref['__pooled__']:.2f}",
                        transform=ax.get_yaxis_transform(), ha='right',
                        va='bottom', fontsize=7, fontweight='bold',
                        color=COL_POOLED, zorder=5)

        ax.set_ylabel(METRIC_LABEL[metric]); ax.set_title(f'{dlabel} density')
        if xmode == 'k':
            ax.set_xlabel(XLABEL_K); ax.set_xticks(K_LIST)
        else:
            ax.set_xlabel(XLABEL_FRAC)

    h = [Line2D([0], [0], color=DENSITY_COLORS[d], marker='o', label=DENSITY_LABEL[d])
         for d in DENSITY_ORDER]
    h += [Line2D([0], [0], color=COL_POOLED, marker='s', linewidth=2.2, label='Pooled'),
          Line2D([0], [0], color='0.4', linestyle='--', label=REF_LABEL)]
    axes[0].legend(handles=h, title='Local density', loc='best')
    fig.tight_layout()
    attach_data(fig, base[['model_cancer', 'data_cancer', 'experiment_id', 'k',
                           'local_density', dcol, metric]], 'per_experiment')
    attach_data(fig, pd.concat(curves, ignore_index=True).drop(columns='bin', errors='ignore')
                .rename(columns={'k': 'x'}), 'curves_median_iqr')
    attach_data(fig, pd.Series(ref, name=f'{metric}_full_vs_platform_seg_median')
                .rename_axis('density'), 'platform_seg_reference')
    save_fig(fig, fname); show_figures()

for _metric, _tag in [('ari', 'ari'), ('gL1_per_tx', 'gl1')]:
    for _dcol, _dlab, _dtag in [('density_bin', 'Relative (within-dataset)', 'relative'),
                                ('density_bin_abs', 'Absolute (cohort-wide)', 'absolute')]:
        degradation_panel(_metric, _dcol, _dlab,
                          f'pooled_headline1_{_tag}_density_{_dtag}')

# ---- the pooled numbers to quote in the text
_base = MAIN[(MAIN.comparison == 'full_vs_abl') & (MAIN.subset == SUBSET)]
for _metric in ('ari', 'gL1_per_tx'):
    _ref = mmseg_reference(ABL, metric=_metric, subset=SUBSET, by='density_bin_abs')
    print(f"\n{METRIC_LABEL[_metric]} — pooled over density "
          f"(baseline, nothing removed: {_ref['__pooled__']:.3f})")
    print(_agg_median_iqr(_base, 'k', _metric).round(3).to_string(index=False))

# %% [markdown]
# ## 4 · Agreement by transcript subset, pooled (not in the paper)
#
# The same before/after agreement, faceted by transcript subset (all transcripts; transcripts
# sitting over a nucleus; the removed cells' own transcripts; the removed cells' nuclear
# transcripts). Each metric is drawn once per density definition (relative and absolute).

# %%
def subset_panel(metric, dcol, dlabel, fname):
    fig, axes = plt.subplots(1, len(SUBSET_ORDER),
                             figsize=(3.6 * len(SUBSET_ORDER), 3.8), sharey=True)
    for ax, ss in zip(axes, SUBSET_ORDER):
        ref_ss = mmseg_reference(ABL, metric=metric, subset=ss, by=dcol)
        for d in DENSITY_ORDER:
            color = DENSITY_COLORS[d]
            sub = MAIN[(MAIN.comparison == 'full_vs_abl') & (MAIN.subset == ss) &
                       (MAIN[dcol] == d)]
            plot_curve(ax, _agg_median_iqr(sub, 'k', metric), 'k', color,
                       label=DENSITY_LABEL[d])
            if np.isfinite(ref_ss.get(d, np.nan)):
                ax.axhline(ref_ss[d], color=color, linestyle='--', linewidth=1.3,
                           alpha=0.9, zorder=2)
        ax.set_title(SUBSET_LABEL[ss]); ax.set_xlabel(XLABEL_K); ax.set_xticks(K_LIST)
    axes[0].set_ylabel(METRIC_LABEL[metric])
    density_legend(axes[-1])
    fig.suptitle(f'{dlabel} density', y=1.03)
    fig.tight_layout(); save_fig(fig, fname); show_figures()

for _metric, _tag in [('ari', 'ari'), ('gL1_per_tx', 'gl1')]:
    for _dcol, _dlab, _dtag in [('density_bin', 'Relative (within-dataset)', 'relative'),
                                ('density_bin_abs', 'Absolute (cohort-wide)', 'absolute')]:
        subset_panel(_metric, _dcol, _dlab,
                     f'pooled_headline2_{_tag}_by_subset_{_dtag}')

# %% [markdown]
# ## 5 · Recovery above chance, pooled (Fig. 4b, Supp. Fig. 8a)
#
# Recovery on the pooled `REC`: a p-value strip, violins, and a free y-scale. One figure per
# comparator. Files are written with a `pooled_` prefix. Note the pooled n is very large, so the
# p-values will saturate; the median gaps carry the effect size.

# %%
# =============================================================================
# Recovery — one figure PER NULL. Each is self-contained (its own legends, its
# own n, its own y-scale) so it can stand alone in a main-text/supplement split.
#
# EXACT throughout: the pooled ECDF and every per-cell min/median come straight from
# the cached raw null vectors — no quantile reconstruction anywhere.
# =============================================================================
from matplotlib.patches import Rectangle

# NULLS is defined here and reused below.
NULLS = [("o3", "Target-cell null"),        # does recovery beat the neighbouring cells?
         ("o1", "Recovered-cell null")]     # is the recovered cell specific to its target?

# Figure-file names. The o3/o1 prefixes must stay — they are the
# o3_null_d / o1_null_d column names in the cached recovery parquet and the
# `prefix` arg to recovery_scored — so they stay as-is in code and are mapped to
# readable names only at save time.
NULL_FNAME = {"o3": "target_null", "o1": "recovered_null"}

# The recovered-cell null is undefined without a de novo candidate, so it cannot see
# the ceiling failures the target-cell null penalises. Quantify that up front.
_n_o3 = len(recovery_scored(REC, prefix="o3", min_pool=N_NULL_MIN_POOL))
_n_o1 = len(recovery_scored(REC, prefix="o1", min_pool=N_NULL_MIN_POOL))
print(f"Scored cells: target-cell null n={_n_o3:,}; recovered-cell null n={_n_o1:,}")
print(f"  -> {_n_o3 - _n_o1:,} cells ({(_n_o3 - _n_o1) / max(_n_o3, 1):.1%}) are scored "
      f"by the target-cell null but NOT by the recovered-cell null:")
print("     the model produced no de novo candidate, so 'is the recovery promiscuous?'")
print("     has no referent. They are ceiling failures (d_obs = 1.0) for the target-cell")
print("     null.")

# Exact size (w, h in pt) of the panel in its paper figure, and the scale of the native
# canvas it is drawn on: inside page_type(scale) its tick labels, axis labels and
# legends print at TYPE_PT (ebbf_analysis.figures.output).
PANEL_BOXES = {'pooled_headline3b_recovery_raw_recovered_null': ((300, 114), 2.88)}


def plot_null_figure(prefix):
    name = f"pooled_headline3b_recovery_raw_{NULL_FNAME[prefix]}"
    if name in PANEL_BOXES:
        box, scale = PANEL_BOXES[name]
        with page_type(scale):
            fig = _null_figure(prefix, panel_canvas(box, scale), compact=True)
            save(fig, name, size_pt=box, dpi=200)
    else:
        save_fig(_null_figure(prefix, (12, 4.6)), name)
    show_figures()


def _null_figure(prefix, figsize, compact=False):
    # the full 2-panel raw-distance figure for ONE null. compact: the small
    # figure-panel layout -- legends above the axes with text sizes from
    # rcParams (call inside page_type), and no cell counts under the ticks.
    legend_kw = (dict(loc="lower center", bbox_to_anchor=(0.5, 1.02), borderaxespad=0,
                      handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
                 if compact else dict(fontsize=7))
    S = recovery_scored(REC, prefix=prefix, min_pool=N_NULL_MIN_POOL,
                        pctl_thresh=RECOVERY_PCTL_THRESH)
    pooled = recovery_pooled_null(REC, prefix=prefix, min_pool=N_NULL_MIN_POOL)
    kcolors = plt.cm.viridis(np.linspace(0.1, 0.9, len(K_LIST)))

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # ---- left: CDF of d_obs by k, against the pooled null
    ax = axes[0]
    for kk, color in zip(K_LIST, kcolors):
        d = np.sort(S.loc[S.k == kk, "d_obs"].to_numpy(float))
        if len(d) == 0:
            continue
        ax.plot(d, np.arange(1, len(d) + 1) / len(d), color=color, linewidth=2.0,
                zorder=3)
    if pooled.size:
        xs = np.sort(pooled)
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color="0.25",
                linewidth=2.0, linestyle="--", zorder=4)
    ax.set_xlabel("Cosine distance")
    ax.set_ylabel(f"Cumulative fraction\nof cells (n = {len(S):,})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    # every k-curve LEFT of the dashed pooled null = recovery beating chance
    k_handles = ([Line2D([0], [0], color=c, label=f"k={kk}")
                  for kk, c in zip(K_LIST, kcolors)]
                 + [Line2D([0], [0], color="0.25", linestyle="--", label="Pooled null")])
    if compact:
        # 3 columns, filled so the rows read k=1, k=2, k=5 / k=10, k=20, pooled null
        ax.legend(handles=[h for c in range(3) for h in k_handles[c::3]], ncol=3,
                  title="Held-out count",
                  title_fontsize=matplotlib.rcParams["legend.fontsize"], **legend_kw)
    else:
        ax.legend(handles=k_handles, title="Held-out count", loc="lower right", **legend_kw)

    # ---- right: per-cell gap violins (d_obs - its OWN null), by k
    ax = axes[1]
    gap_med, gap_min, n_k = [], [], []
    for kk in K_LIST:
        g = S[S.k == kk]
        gap_med.append(g["gap_median"].dropna().to_numpy(float))
        gap_min.append(g["gap_min"].dropna().to_numpy(float))
        n_k.append(len(g))

    pos, w = np.arange(len(K_LIST)), 0.36
    finite = (np.concatenate([a for a in gap_med + gap_min if len(a)])
              if any(len(a) for a in gap_med + gap_min) else np.array([0.0]))
    lo, hi = float(np.min(finite)), float(np.max(finite))
    pad = 0.08 * max(hi - lo, 0.1)
    y_data_lo, y_data_hi = lo - pad, hi + pad
    span = y_data_hi - y_data_lo
    y_lo = y_data_lo - 0.14 * span       # bottom band: the % strip
    y_hi = y_data_hi + (0.04 if compact else 0.14) * span   # top band: the legend
    ax.set_ylim(y_lo, y_hi)

    def split_violin(data, positions, color):
        # drawn twice: full strength below 0 (gain), faded above 0 (no gain);
        # each violin clipped to its data range so KDE tails cannot imply
        # mass where there are no cells
        for alpha, (c_lo, c_hi) in [(0.85, (y_lo, 0.0)), (0.25, (0.0, y_hi))]:
            vp = ax.violinplot(data, positions=positions, widths=w,
                               showmedians=True, showextrema=False)
            clip = Rectangle((-10, c_lo), 1000, c_hi - c_lo, transform=ax.transData)
            for body, d in zip(vp["bodies"], data):
                if len(d):
                    v = body.get_paths()[0].vertices
                    v[:, 1] = np.clip(v[:, 1], np.min(d), np.max(d))
                body.set_facecolor(color); body.set_alpha(alpha)
                body.set_edgecolor("none"); body.set_clip_path(clip)
            vp["cmedians"].set_color("0.15"); vp["cmedians"].set_linewidth(1.8)

    split_violin(gap_med, pos - w / 2, COL_MED)
    split_violin(gap_min, pos + w / 2, COL_MIN)
    ax.axhline(0, color="0.4", linestyle="--", linewidth=1.5, zorder=1)

    # fraction of cells below 0, in the bottom band under each violin
    y_txt = y_data_lo - 0.07 * span
    for xi in range(len(K_LIST)):
        for off, g, c in [(-w / 2, gap_med[xi], COL_MED), (w / 2, gap_min[xi], COL_MIN)]:
            if len(g) == 0:
                continue
            ax.text(pos[xi] + off, y_txt, f"{(g < 0).mean():.0%}", ha="center",
                    va="center", fontsize=7, color="0.15", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc=c, ec="none", alpha=0.6))
    ax.set_xlim(pos[0] - 0.6, pos[-1] + 0.6)

    ax.set_xticks(pos)
    # Counts stay off the ticks on the small figure panel (too tight at 5 pt).
    ax.set_xticklabels([str(k) if compact else f"{k}\n(n={n:,})"
                        for k, n in zip(K_LIST, n_k)])
    ax.set_xlabel(XLABEL_K)
    ax.set_ylabel("$\\Delta$ cosine distance\n(observed $-$ null)")
    ax.legend(handles=[Patch(facecolor=COL_MED, alpha=0.85, label="vs. null median"),
                       Patch(facecolor=COL_MIN, alpha=0.85, label="vs. null minimum")],
              ncol=2, **(legend_kw if compact else dict(loc="upper center", fontsize=7)))

    fig.tight_layout()
    attach_data(fig, S[['model_cancer', 'data_cancer', 'k', 'd_obs', 'null_min', 'null_median',
                        'gap_median', 'gap_min']], 'per_cell')
    attach_data(fig, {'pooled_null_cosine_distance': pooled}, 'pooled_null')
    return fig

for _prefix, _ in NULLS:
    plot_null_figure(_prefix)

# ---- the strict test, per k and per null: beat the closest neighbouring cell in the patch?
print("\nSign test — d_obs < null_min (beats the single closest neighbouring cell):")
for prefix, label in NULLS:
    S = recovery_scored(REC, prefix=prefix, min_pool=N_NULL_MIN_POOL)
    print(f"  [{label}]  n={len(S):,}")
    for kk in K_LIST:
        gap = S.loc[S.k == kk, "gap_min"].dropna().to_numpy(float)
        if len(gap) == 0:
            continue
        nb = int((gap < 0).sum())
        pv = st.binomtest(nb, len(gap), 0.5, alternative="greater").pvalue
        print(f"    k={kk:>2}: {nb}/{len(gap)} ({nb/len(gap):.1%}) beat the toughest "
              f"imposter, p={pv:.1e}")

# %% [markdown]
# ## 6 · Transfer heatmaps — infrastructure
#
# Each heatmap is a matrix over the cohort: **rows = the dataset the model was trained on**,
# **columns = the dataset it was applied to**. The diagonal (a model applied to its own dataset)
# is never computed and is drawn grey. One scalar per pair is produced by running the *same*
# reducer used above on that pair's slice, so a heatmap cell and the pooled figure share one
# code path. Matrices are asymmetric on purpose: transfer A->B is a different experiment from
# B->A.

# %%
from matplotlib.colors import TwoSlopeNorm

CIDX = {c: i for i, c in enumerate(CANCERS)}
NC   = len(CANCERS)

# per-pair slices, grouped once
main_groups = {key: g for key, g in MAIN.groupby(['model_cancer', 'data_cancer'])}
rec_groups  = {key: g for key, g in REC.groupby(['model_cancer', 'data_cancer'])}

def build_matrix(groups, cell_fn):
    """cell_fn(pair_slice) -> scalar OR (scalar, p_value). Returns (M, P)."""
    M = np.full((NC, NC), np.nan)
    P = np.full((NC, NC), np.nan)
    for (m, d), g in groups.items():
        out = cell_fn(g)
        v, p = out if isinstance(out, tuple) else (out, np.nan)
        M[CIDX[m], CIDX[d]] = v
        P[CIDX[m], CIDX[d]] = p
    return M, P

def stars_only(p):
    s = p_stars(p)
    return '' if s in ('', 'ns') else s

def _text_color(im, v):
    r, g, b, _ = im.cmap(im.norm(v))
    return 'white' if (0.299 * r + 0.587 * g + 0.114 * b) < 0.5 else 'black'

def draw_heatmap(ax, M, title, cmap, norm=None, vmin=None, vmax=None,
                 stars=None, fmt='{:.2f}', annotate=True):
    cm = plt.get_cmap(cmap).copy(); cm.set_bad('0.88')
    Mm = np.ma.masked_invalid(M)
    if norm is not None:
        im = ax.imshow(Mm, cmap=cm, norm=norm, aspect='equal')
    else:
        im = ax.imshow(Mm, cmap=cm, vmin=vmin, vmax=vmax, aspect='equal')
    ax.set_xticks(range(NC)); ax.set_yticks(range(NC))
    ax.set_xticklabels(CANCERS, rotation=90, fontsize=5)
    ax.set_yticklabels(CANCERS, fontsize=5)
    ax.set_title(title, fontsize=8)
    if annotate:
        for i in range(NC):
            for j in range(NC):
                v = M[i, j]
                if not np.isfinite(v):
                    continue
                s = '' if stars is None else stars[i, j]
                lab = fmt.format(v) if not s else f'{fmt.format(v)}\n{s}'
                ax.text(j, i, lab, ha='center', va='center', fontsize=4.5,
                        color=_text_color(im, v), linespacing=0.9)
    return im

def _save_matrix_csv(M, fname):
    pd.DataFrame(M, index=CANCERS, columns=CANCERS).to_csv(
        os.path.join(OUT_DIR, fname + '.csv'))

# %% [markdown]
# ## 7 · Clustering-agreement heatmaps across the cohort (Supp. Fig. 9c,d)
#
# One row of heatmaps per metric, one panel per number of nuclei removed. Cell value = the median
# (over that pair's experiments, pooled over density) before/after agreement at that k. Colour
# scale is shared across the row so the left-to-right darkening *is* the degradation. Colour is
# oriented so brighter = better (higher agreement; fewer gene reassignments). No significance
# stars here — the before/after agreement has no per-cell null.

# %%
def h1_cell(g, metric, kk):
    sel = g[(g['comparison'] == 'full_vs_abl') & (g['subset'] == 'all') & (g['k'] == kk)]
    v = sel[metric].dropna()
    return float(v.median()) if len(v) else np.nan

def heatmap_over_k(metric, fname_stem):
    cmap = 'viridis' if METRIC_HIGHER_BETTER[metric] else 'viridis_r'
    mats = {}
    for kk in K_LIST:
        M, _ = build_matrix(main_groups, lambda g, kk=kk: h1_cell(g, metric, kk))
        mats[kk] = M
        _save_matrix_csv(M, f'{fname_stem}_k{kk}')
    vmin = float(np.nanmin([np.nanmin(m) for m in mats.values()]))
    vmax = float(np.nanmax([np.nanmax(m) for m in mats.values()]))
    fig, axes = plt.subplots(1, len(K_LIST), figsize=(2.7 * len(K_LIST) + 1.2, 3.4))
    ims = []
    for ax, kk in zip(axes, K_LIST):
        im = draw_heatmap(ax, mats[kk], f'{kk} removed', cmap, vmin=vmin, vmax=vmax)
        ims.append(im)
        ax.set_xlabel('Target')
        if ax is not axes[0]:
            ax.set_yticklabels([])
    axes[0].set_ylabel('Source')
    cb = fig.colorbar(ims[-1], ax=list(axes), fraction=0.02, pad=0.02)
    cb.set_label(METRIC_LABEL[metric], fontsize=8)
    sel = MAIN[(MAIN['comparison'] == 'full_vs_abl') & (MAIN['subset'] == 'all')]
    attach_data(fig, sel[['model_cancer', 'data_cancer', 'experiment_id', 'k', metric]]
                .rename(columns={'model_cancer': 'source', 'data_cancer': 'target'}),
                'per_experiment')
    attach_data(fig, pd.concat({kk: pd.DataFrame(M, index=CANCERS, columns=CANCERS)
                                .rename_axis(index='source', columns='target').stack()
                                for kk, M in mats.items()}, names=['k'])
                .rename(f'median_{metric}'), 'medians')
    save_fig(fig, fname_stem); show_figures()

heatmap_over_k('ari',        'heatmap_headline1_ari')
heatmap_over_k('gL1_per_tx', 'heatmap_headline1_gl1')

# %% [markdown]
# ## 8 · Transcript-subset heatmaps across the cohort (not in the paper)
#
# Fixed at the heaviest load (the largest number of nuclei removed), one panel per transcript
# subset. Same value and colour convention as section 7. This shows, for every transfer pair,
# whether the damage concentrates on the removed cells themselves.

# %%
def h2_cell(g, metric, ss, kk):
    sel = g[(g['comparison'] == 'full_vs_abl') & (g['subset'] == ss) & (g['k'] == kk)]
    v = sel[metric].dropna()
    return float(v.median()) if len(v) else np.nan

def heatmap_over_subset(metric, fname_stem, kk=KMAX):
    cmap = 'viridis' if METRIC_HIGHER_BETTER[metric] else 'viridis_r'
    mats = {}
    for ss in SUBSET_ORDER:
        M, _ = build_matrix(main_groups, lambda g, ss=ss: h2_cell(g, metric, ss, kk))
        mats[ss] = M
        _save_matrix_csv(M, f'{fname_stem}_{ss}_k{kk}')
    vmin = float(np.nanmin([np.nanmin(m) for m in mats.values()]))
    vmax = float(np.nanmax([np.nanmax(m) for m in mats.values()]))
    fig, axes = plt.subplots(2, 2, figsize=(9, 9.5),
                             gridspec_kw={'hspace': 0.40, 'wspace': 0.12})
    axes = axes.ravel(); ims = []
    for idx, (ax, ss) in enumerate(zip(axes, SUBSET_ORDER)):
        im = draw_heatmap(ax, mats[ss], SUBSET_LABEL[ss], cmap, vmin=vmin, vmax=vmax)
        ims.append(im)
        if idx < 2:                      # top row: columns are repeated below
            ax.set_xticklabels([])
        else:
            ax.set_xlabel('Target')
        ax.set_ylabel('Source' if idx % 2 == 0 else '')
    cb = fig.colorbar(ims[-1], ax=list(axes), fraction=0.02, pad=0.02)
    cb.set_label(METRIC_LABEL[metric], fontsize=8)
    save_fig(fig, fname_stem); show_figures()

heatmap_over_subset('ari',        'heatmap_headline2_ari_by_subset')
heatmap_over_subset('gL1_per_tx', 'heatmap_headline2_gl1_by_subset')

# %% [markdown]
# ## 9 · Recovery effect-size heatmaps across the cohort (Supp. Fig. 8b-e)
#
# Recovery is far above chance almost everywhere, so a percentile heatmap saturates; these heatmap
# the **effect size** that the right panel of the section-5 figure shows as
# violins: the Δ cosine distance (observed − null). **Negative** means the reconstructed cell is
# closer to the removed cell than the null is — i.e. recovery beats the null.
#
# Two comparators × two null summaries × the five removal counts:
#
# - **Recovery vs. neighbouring cells** — does the reconstruction match the removed cell better
#   than a nearby real cell used as a stand-in? — and **Recovery specificity** — is the
#   reconstruction a specific match rather than a generic blob?
# - against **a typical neighbouring cell** (the median of the nearby cells) and against **the most
#   similar neighbouring cell** (the single closest one — the hardest bar).
#
# Cell value = that pair's **median Δ cosine distance** at that k (negative = better; diverging
# colour centred on 0). Stars = one-sided Wilcoxon signed-rank test that the per-cell gap is below
# 0 (the same test as the figure's p-strip): `*` p<0.05, `**` p<0.01, `***` p<0.001, `****` p<1e-4.

# %%
from matplotlib.colors import Normalize

RECOVERY_TITLE = {'o3': 'Recovery vs. neighbouring cells',
                  'o1': 'Recovery specificity'}
RECOVERY_FNAME = {'o3': 'target_null', 'o1': 'recovered_null'}
GAP_COL   = {'median': 'gap_median', 'min': 'gap_min'}
GAP_FNAME = {'median': 'vs_median', 'min': 'vs_min'}

def _empty_str():
    S = np.empty((NC, NC), dtype=object); S[:] = ''
    return S

def build_gap_matrices(prefix):
    # one recovery_scored per pair (it scores every k at once), then split by k / gap type.
    # value = median over that pair's held-out cells of the per-cell Delta cosine distance;
    # star = one-sided Wilcoxon that those per-cell gaps sit below 0 (recovery beats the null).
    res = {gt: {kk: [np.full((NC, NC), np.nan), _empty_str()] for kk in K_LIST}
           for gt in ('median', 'min')}
    per_cell, cells = [], []
    for (m, d), g in rec_groups.items():
        i, j = CIDX[m], CIDX[d]
        S = recovery_scored(g, prefix=prefix, min_pool=N_NULL_MIN_POOL,
                            pctl_thresh=RECOVERY_PCTL_THRESH)
        per_cell.append(S[['model_cancer', 'data_cancer', 'k', 'gap_median', 'gap_min']])
        for kk in K_LIST:
            gg = S[S['k'] == kk]
            for gt in ('median', 'min'):
                vals = gg[GAP_COL[gt]].dropna().to_numpy(float)
                if len(vals):
                    p = wilcoxon_less(vals)
                    res[gt][kk][0][i, j] = float(np.median(vals))
                    res[gt][kk][1][i, j] = stars_only(p)
                    cells.append({'source': m, 'target': d, 'k': kk, 'gap': gt,
                                  'median_gap': float(np.median(vals)), 'n': len(vals),
                                  'p': p, 'test': 'one-sided Wilcoxon signed-rank (less than 0)',
                                  'label': stars_only(p)})
    return res, pd.concat(per_cell, ignore_index=True), pd.DataFrame(cells)

def _sym_norm(mats):
    # symmetric linear diverging scale centred on 0 (0 = the null); regular ticks.
    fin = [m[np.isfinite(m)] for m in mats]
    fin = np.concatenate(fin) if any(a.size for a in fin) else np.array([0.0])
    vabs = max(float(np.abs(fin).max()), 1e-3)
    return Normalize(vmin=-vabs, vmax=vabs)

def heatmap_gap(prefix, gaptype, res, per_cell, cells):
    panels = res[gaptype]                       # {k: [M, star_M]}
    norm = _sym_norm([panels[kk][0] for kk in K_LIST])
    fig, axes = plt.subplots(1, len(K_LIST), figsize=(2.7 * len(K_LIST) + 1.2, 3.4))
    ims = []
    for ax, kk in zip(axes, K_LIST):
        M, Sm = panels[kk]
        im = draw_heatmap(ax, M, f'{kk} removed', 'RdBu_r', norm=norm, stars=Sm)
        ims.append(im)
        ax.set_xlabel('Target')
        if ax is not axes[0]:
            ax.set_yticklabels([])
        _save_matrix_csv(
            M, f'heatmap_headline3b_{RECOVERY_FNAME[prefix]}_{GAP_FNAME[gaptype]}_k{kk}')
    axes[0].set_ylabel('Source')
    cb = fig.colorbar(ims[-1], ax=list(axes), fraction=0.02, pad=0.02)
    cb.set_label('\u0394 cosine distance (observed \u2212 null)', fontsize=8)
    attach_data(fig, per_cell[['model_cancer', 'data_cancer', 'k', GAP_COL[gaptype]]]
                .rename(columns={'model_cancer': 'source', 'data_cancer': 'target'}), 'per_cell')
    attach_data(fig, cells[cells['gap'] == gaptype].drop(columns='gap'), 'medians_and_tests')
    save_fig(fig,
             f'heatmap_headline3b_recovery_{RECOVERY_FNAME[prefix]}_{GAP_FNAME[gaptype]}')
    show_figures()

# 2 comparators x 2 null summaries x 5 removal counts = 20 heatmaps
for _prefix in ('o3', 'o1'):
    _res, _per_cell, _cells = build_gap_matrices(_prefix)
    for _gt in ('median', 'min'):
        heatmap_gap(_prefix, _gt, _res, _per_cell, _cells)
