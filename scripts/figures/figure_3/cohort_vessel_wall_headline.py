# %% [markdown]
# # Vessel-wall architecture across the lung cohort — coverage, structure score, and αSMA/Vimentin residual enrichment
#
# The vessel-wall panels of Fig. 4 (k-m). Two vessel analyses (radial ordering metric +
# αSMA/Vimentin coverage) run across **every lung-cohort sample with a curated vessel set**,
# each result reported **pooled** (all vessels) and **stratified by sample**.
#
# **Three quantities, per vessel, EBB&Flow vs platform segmentation:**
#
# 1. **Vessel wall coverage** — fraction of marker-present, marker-*ordered* wall sectors a
#    method resolves (≥2 layers with enough cells). Method-independent denominator, so a
#    method that fails to resolve a demonstrably-present wall scores low instead of being
#    dropped.
# 2. **Vessel wall structure score** — `coverage × rectified-ordering`: does the method both
#    *resolve* the wall and *order* it (Endothelial→SMC→Fibroblast outward)? Calibrated against a within-vessel label-permutation null.
# 3. **αSMA/Vimentin stain residual enrichment** — of the αSMA/Vimentin-positive wall protein
#    that platform segmentation **misses**, do EBB&Flow **de novo** polygons cover it more than the *same polygons
#    randomly placed in platform-segmentation-uncovered wall area* would? A shape-preserving spatial null; the
#    enrichment is the observed residual coverage over the null mean. This measures protein,
#    not transcripts, so it is independent of the transcript assignment.
#
# **Statistical stance on "combined".** Pooling vessels across samples violates independence
# (patient/sample structure). So each pooled result is reported **two ways**: (i) a
# **sample-level** summary — the denominator is the number of samples, via a sign test /
# median-of-per-sample-medians — as the primary test, and (ii) a pooled-vessel paired Wilcoxon
# as a secondary view whose p-values are inflated by the non-independence.
#
# **Conventions:**
# - `is_denovo = (cell_category != "nucleus_anchored")`.
# - de novo polygons are built from `x_initial`/`y_initial` (measured tx positions); `x`/`y`
#   collapse to centroids post-flow and give degenerate hulls.
# - µm/px read from the morphology NGFF zarr scale; fallback 0.2125 (flagged).

# %% [markdown]
# ## 0 · Cached read
#
# The compute lives in `ebbf_analysis.analyses.vessel_wall` (see the module docstring). This script only reads the three merged per-vessel frames — `ORD_ALL`, `PERM_ALL`, `ASMA_ALL` — and plots. Each quantity is cached independently, so re-tuning the αSMA null doesn't invalidate the ordering scores, and vice versa.

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, page_type, panel_canvas, save, tables_dir, top_legend
configure()

# %%
# =============================================================================
# Imports + figure style (Nature Biotech). No compute here —
# the three per-vessel frames are read from the cache in the next cell.
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib, matplotlib.pyplot as plt
from matplotlib import font_manager as _fm

def _first_font(cands, d="DejaVu Sans"):
    have = {f.name for f in _fm.fontManager.ttflist}
    for c in cands:
        if c in have:
            return c
    return d

matplotlib.rcParams.update({
    "font.size": 8, "font.family": "sans-serif",
    "font.sans-serif": [_first_font(["Arial", "Liberation Sans", "Helvetica"]), "DejaVu Sans"],
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42})

# Figure output dir (the compute cache lives elsewhere, under the module's
# VESSEL_WALL_CACHE_DIR; this is only for the tables this script writes).
OUT_DIR = tables_dir("cohort_vessel_wall_headline")
os.makedirs(OUT_DIR, exist_ok=True)

# Palette used by the plotting cells.
COL_EBBF = "#534AB7"; COL_MM = "#888888"
COL_EF_NULL = "#c9c6ef"; COL_MM_NULL = "#dddddd"
LAYER_ORDER = ["Endothelial", "SMC", "Fibroblast"]
N_PERM = None  # informational; the real value is pinned in the cache module

# %%
# =============================================================================
# Cached read — the three per-vessel frames
# =============================================================================
#
# All heavy per-vessel computation (ordering scores, the permutation null, and
# the αSMA placement null across the cohort) is precomputed on the cluster and
# cached PER QUANTITY by ebbf_analysis.analyses.vessel_wall. Each quantity is
# keyed by a params-hash of only its own parameters, so re-tuning one does not
# invalidate the others. To (re)generate the cache:
#
#     ebbf-analysis vessel-wall --build \
#         --n-workers $SLURM_ARRAY_TASK_COUNT --worker-id $SLURM_ARRAY_TASK_ID
#     ebbf-analysis vessel-wall --merge
#
# If a load_* call raises FileNotFoundError, the precompute has not been run
# (or VESSEL_WALL_CACHE_DIR differs from the cluster run).

from ebbf_analysis.analyses.vessel_wall import (load_ordering, load_permnull, load_asma, cache_status)

print("Cached vessel-wall data status:")
print(cache_status().to_string(index=False))

ORD_ALL  = load_ordering()    # per-vessel coverage + structure score (EBB&Flow vs platform segmentation)
PERM_ALL = load_permnull()    # per-vessel within-vessel permutation null
ASMA_ALL = load_asma()        # per-vessel αSMA/Vimentin residual enrichment

print(f"\nORD_ALL={len(ORD_ALL)} rows, PERM_ALL={len(PERM_ALL)} rows, "
      f"ASMA_ALL={len(ASMA_ALL)} rows")
print("samples:", sorted(ORD_ALL["sample"].unique()) if len(ORD_ALL) else "[]")

# %% [markdown]
# ## 7 · Aggregation helpers (sample-level primary + pooled secondary)
#
# `paired_summary` computes, for a paired EBB&Flow / platform segmentation column pair: the **sample-level** primary summary
# (per-sample median Δ, then a sign test across samples and the median-of-per-sample-medians)
# and the **pooled-vessel** secondary (paired Wilcoxon over all vessels, flagged as
# independence-violating). Both are returned so figures can show them side by side.

# %%
from scipy.stats import wilcoxon, binomtest

def paired_summary(df, col_ef, col_mm, sample_col="sample"):
    d = df.dropna(subset=[col_ef, col_mm]).copy()
    d["delta"] = d[col_ef] - d[col_mm]
    # sample-level
    per_sample = d.groupby(sample_col)["delta"].median()
    n_samp = len(per_sample)
    n_pos = int((per_sample > 0).sum()); n_neg = int((per_sample < 0).sum())
    sign_p = binomtest(n_pos, n_pos + n_neg, 0.5).pvalue if (n_pos + n_neg) > 0 else np.nan
    samp_median = float(per_sample.median()) if n_samp else np.nan
    # pooled vessel (inflated)
    pooled_p = wilcoxon(d[col_ef], d[col_mm]).pvalue if len(d) >= 6 else np.nan
    return dict(
        n_vessels=len(d), n_samples=n_samp,
        sample_median_delta=samp_median, n_pos=n_pos, n_neg=n_neg, sign_p=sign_p,
        pooled_median_delta=float(d["delta"].median()) if len(d) else np.nan,
        pooled_wilcoxon_p=pooled_p, per_sample=per_sample)

def print_headline(name, s):
    print(f"\n=== {name} ===")
    print(f"  samples={s['n_samples']}  vessels={s['n_vessels']}")
    print(f"  HEADLINE (sample-level): median per-sample Δ(EF−Platform) = {s['sample_median_delta']:+.3f}")
    print(f"    sign test across samples: {s['n_pos']}+ / {s['n_neg']}−  p={s['sign_p']:.3g}")
    print(f"  secondary (pooled vessels, inflated n): median Δ = {s['pooled_median_delta']:+.3f}"
          f"  Wilcoxon p={s['pooled_wilcoxon_p']:.2e}")
print("aggregation helpers defined.")

# %% [markdown]
# ## 7b · Wall figure helpers (scatter + grouped box, shared style)
#
# Shared helpers for the coverage and structure-score figures below: `wall_scatter` (paired per-vessel EBB&Flow-vs-platform-segmentation scatter) and `wall_grouped_box` (per-sample platform segmentation / EBB&Flow boxes, points behind transparent boxes, paired-Wilcoxon star brackets). Method colors and star thresholds match the other figures.

# %%
# =============================================================================
# 7b · Shared style + helpers for the wall figures
# =============================================================================
# Wall coverage and structure score are each drawn as TWO figures:
#   (a) a paired EBB&Flow-vs-platform-segmentation per-vessel SCATTER (y=x line), and
#   (b) a per-sample GROUPED BOX PLOT (platform segmentation, then EBB&Flow): method-colored boxes, jittered points
#       BEHIND transparent boxes, and a paired-Wilcoxon significance bracket
#       (stars) between platform segmentation and EBB&Flow for every sample.
# Colors and star thresholds match the other figures.
from matplotlib.patches import Rectangle
from scipy.stats import wilcoxon as _wilcoxon

# method colors — identical to plot_combined_figures METHOD_COLORS
COL_EF = "#9467bd"    # EBB&Flow
COL_MM = "#d62728"    # platform segmentation
METHOD_ORDER = ["Platform Segmentation", "EBB&Flow"]   # baseline-first
METHOD_FILL  = {"Platform Segmentation": COL_MM, "EBB&Flow": COL_EF}

# patient-then-stage sample order
_PATIENTS = ["P4", "P11", "P17", "P19", "P21", "P24"]
_STAGES   = ["AAH", "AIS", "LUAD"]
def sample_sort_key(s):
    pat, _, stage = s.partition("_")
    pi = _PATIENTS.index(pat) if pat in _PATIENTS else len(_PATIENTS)
    si = _STAGES.index(stage) if stage in _STAGES else len(_STAGES)
    return (pi, si, s)
def order_samples(samples):
    return sorted(samples, key=sample_sort_key)


def _wilcoxon_paired(a, b, alternative="two-sided"):
    """Paired Wilcoxon signed-rank. Returns (n_paired, p). NaN-safe; p=NaN
    when n<5 or scipy raises (e.g. all paired diffs zero)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b)); a, b = a[m], b[m]
    if len(a) < 5:
        return len(a), np.nan
    try:
        return len(a), float(_wilcoxon(a, b, alternative=alternative,
                                       zero_method="wilcox").pvalue)
    except ValueError:
        return len(a), np.nan


def _p_to_stars(p):
    """(label, color). Two-sided test, so no opposite-direction red case."""
    if pd.isna(p):    return "ns", "tab:gray"
    if p < 1e-4:      return "****", "black"
    if p < 1e-3:      return "***",  "black"
    if p < 1e-2:      return "**",   "black"
    if p < 5e-2:      return "*",    "black"
    return "ns", "tab:gray"


def wall_scatter(df, ef_col, mm_col, label, fname):
    """Paired per-vessel EBB&Flow-vs-platform-segmentation scatter with y=x identity line."""
    d = df.dropna(subset=[ef_col, mm_col])
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=0.7, zorder=1)
    ax.scatter(d[mm_col], d[ef_col], s=12, alpha=0.5, color=COL_EF,
               edgecolor="none", zorder=2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel(f"Platform Segmentation · {label}")
    ax.set_ylabel(f"EBB&Flow · {label}")
    ax.spines[["top", "right"]].set_visible(False)
    n_above = int((d[ef_col] > d[mm_col]).sum())
    ax.set_title(f"pooled vessels (n={len(d)}, {n_above} above y=x)", fontsize=8)
    fig.tight_layout()
    save(fig, f'{fname}', dpi=200, bbox_inches='tight')


# Exact size (w, h in pt) of the panel in figure_3, and the scale of the native
# canvas it is drawn on: inside page_type(scale) its tick labels, axis labels and
# legends print at TYPE_PT (ebbf_analysis.figures.output).
VW_BOXES = {
    'headline2_wall_structure_box':            ((291, 115), 2.5),
    'headline3_asma_residual_coverage_compact': ((142, 137), 2.63),
    'headline3b_asma_vessel_scatter':           ((142, 137), 2.63),
}


def wall_grouped_box(df, ef_col, mm_col, label, fname,
                     box_range=(25, 75), whisker_range=(5, 95),
                     box_width=0.34, group_gap=1.0, point_size=7,
                     point_alpha=0.5, point_jitter=0.09,
                     bracket_pad_frac=0.04, bracket_step_frac=0.05,
                     box_alpha=0.35, box=None):
    """Per-sample grouped box plot: two boxes (platform segmentation, EBB&Flow) per sample, jittered
    points behind transparent boxes, paired-Wilcoxon star bracket per sample.
    Samples ordered patient-then-stage. Boxes = box_range percentiles,
    whiskers = whisker_range, center line = median. `box` = ((w, h) pt, scale)
    saves at that exact size, with tick and legend text from rcParams (call
    inside page_type(scale))."""
    d = df.dropna(subset=[ef_col, mm_col]).copy()
    samples = order_samples(d["sample"].unique())
    col_of = {"Platform Segmentation": mm_col, "EBB&Flow": ef_col}

    n = len(samples)
    fs = {'fontsize': 7} if box is None else {}     # exact size: sizes from rcParams
    fig, ax = plt.subplots(figsize=(max(6.0, 0.95 * n + 1.5), 4.0) if box is None
                           else panel_canvas(*box))
    centers = np.arange(n) * group_gap
    off = {"Platform Segmentation": -box_width / 2 - 0.03,
           "EBB&Flow":         box_width / 2 + 0.03}

    ymax_data = -np.inf; ymin_data = np.inf
    for si, s in enumerate(samples):
        g = d[d["sample"] == s]
        for meth in METHOD_ORDER:
            vals = g[col_of[meth]].dropna().values
            if len(vals) == 0:
                continue
            x = centers[si] + off[meth]
            # jittered points BEHIND (lower zorder)
            jx = x + (np.random.default_rng(abs(hash((s, meth))) % 2**32)
                      .uniform(-point_jitter, point_jitter, len(vals)))
            ax.scatter(jx, vals, s=point_size, color=METHOD_FILL[meth],
                       alpha=point_alpha, edgecolor="none", zorder=1)
            # transparent box ON TOP
            qlo, qhi = np.percentile(vals, box_range)
            wlo, whi = np.percentile(vals, whisker_range)
            med = np.median(vals)
            ax.add_patch(Rectangle(
                (x - box_width / 2, qlo), box_width, qhi - qlo,
                facecolor=METHOD_FILL[meth], edgecolor=METHOD_FILL[meth],
                alpha=box_alpha, linewidth=0.9, zorder=3))
            ax.plot([x - box_width / 2, x + box_width / 2], [med, med],
                    color=METHOD_FILL[meth], lw=1.4, zorder=4)
            # whiskers: black, with end caps at the 5th/95th percentiles
            cap = box_width * 0.32
            ax.plot([x, x], [wlo, qlo], color="black", lw=0.8, zorder=4)
            ax.plot([x, x], [qhi, whi], color="black", lw=0.8, zorder=4)
            ax.plot([x - cap, x + cap], [wlo, wlo], color="black", lw=0.8, zorder=4)
            ax.plot([x - cap, x + cap], [whi, whi], color="black", lw=0.8, zorder=4)
            ymax_data = max(ymax_data, whi); ymin_data = min(ymin_data, wlo)

    # significance brackets (paired Wilcoxon EBB&Flow vs platform segmentation, paired by vessel)
    span = ymax_data - ymin_data if np.isfinite(ymax_data) else 1.0
    pad = span * bracket_pad_frac
    n_pos = 0
    tests = []
    for si, s in enumerate(samples):
        g = d[d["sample"] == s]
        _, p = _wilcoxon_paired(g[ef_col].values, g[mm_col].values)
        star, col = _p_to_stars(p)
        tests.append({'sample': s, 'test': 'two-sided paired Wilcoxon, EBB&Flow vs platform seg',
                      'p': p, 'label': star})
        x0 = centers[si] + off["Platform Segmentation"]
        x1 = centers[si] + off["EBB&Flow"]
        gmax = max(np.percentile(g[mm_col].dropna(), whisker_range[1]),
                   np.percentile(g[ef_col].dropna(), whisker_range[1]))
        yb = gmax + pad
        ax.plot([x0, x0, x1, x1], [yb, yb + pad * 0.4, yb + pad * 0.4, yb],
                color="k", lw=0.9, zorder=5)
        ax.text((x0 + x1) / 2, yb + pad * 0.5, star, ha="center", va="bottom",
                fontsize=8, color=col, zorder=5)
        if g[ef_col].median() > g[mm_col].median():
            n_pos += 1

    ax.set_ylim(ymin_data - span * 0.04, ymax_data + span * 0.22)
    ax.set_xticks(centers)
    ax.set_xticklabels([s.replace("_", " ") for s in samples],
                       rotation=45, ha="right", **fs)
    ax.set_ylabel(label)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=METHOD_FILL[m],
                         edgecolor=METHOD_FILL[m], alpha=box_alpha, label=m)
               for m in METHOD_ORDER]
    if box is None:
        ax.legend(handles=handles, frameon=False, loc="upper right", ncol=2, **fs)
        fig.tight_layout()
    else:                                   # in a strip above the plot, clear of the boxes
        fig.tight_layout(rect=(0, 0, 1, 1 - top_legend(fig, handles)))
    ids = [c for c in ('sample', 'vessel_id') if c in d.columns]
    attach_data(fig, d.loc[d['sample'].isin(samples), ids + [mm_col, ef_col]], 'per_vessel')
    attach_data(fig, pd.DataFrame(tests), 'tests')
    if box is None:
        save(fig, f'{fname}', dpi=200, bbox_inches='tight')
    else:
        save(fig, f'{fname}', size_pt=box[0], dpi=200)
    return n_pos, len(samples)

print("wall figure helpers defined.")

# %% [markdown]
# ## 8 · Vessel wall coverage (EBB&Flow vs platform segmentation)
#
# Split into two figures: a paired per-vessel **scatter** (EBB&Flow vs platform segmentation, y=x line) and a per-sample **grouped box plot** (platform segmentation, then EBB&Flow; jittered points behind transparent boxes; paired-Wilcoxon star bracket per sample; samples ordered patient-then-stage). Not in the paper.

# %%
# =============================================================================
# Vessel wall coverage (EBB&Flow vs platform segmentation): scatter + grouped box (split)
# =============================================================================
s_cov = paired_summary(ORD_ALL, "wall_coverage_ef", "wall_coverage_mm")
print_headline("Vessel wall coverage", s_cov)

# (a) paired per-vessel scatter
wall_scatter(ORD_ALL, "wall_coverage_ef", "wall_coverage_mm",
             "Vessel wall coverage", "headline1_wall_coverage_scatter")

# (b) per-sample grouped box (platform segmentation, then EBB&Flow), jittered points behind transparent
#     boxes, paired-Wilcoxon star bracket per sample, patient-then-stage order
n_pos, n_tot = wall_grouped_box(
    ORD_ALL, "wall_coverage_ef", "wall_coverage_mm",
    "Vessel wall coverage", "headline1_wall_coverage_box")
print(f"box: {n_pos}/{n_tot} samples with EF median > Platform median "
      f"(sample-level sign test p={s_cov['sign_p']:.3g})")

# %% [markdown]
# ## 9 · Vessel wall structure score (EBB&Flow vs platform segmentation; box = Fig. 4k)
#
# Split into two figures: a paired per-vessel **scatter** (EBB&Flow vs platform segmentation, y=x line) and a per-sample **grouped box plot** (platform segmentation, then EBB&Flow; jittered points behind transparent boxes; paired-Wilcoxon star bracket per sample; samples ordered patient-then-stage).

# %%
# =============================================================================
# Vessel wall structure score (EBB&Flow vs platform segmentation): scatter + grouped box
# =============================================================================
s_str = paired_summary(ORD_ALL, "wall_structure_ef", "wall_structure_mm")
print_headline("Vessel wall structure score", s_str)

# (a) paired per-vessel scatter
wall_scatter(ORD_ALL, "wall_structure_ef", "wall_structure_mm",
             "Vessel wall structure score", "headline2_wall_structure_scatter")

# (b) per-sample grouped box (platform segmentation, then EBB&Flow)
with page_type(VW_BOXES["headline2_wall_structure_box"][1]):
    n_pos, n_tot = wall_grouped_box(
        ORD_ALL, "wall_structure_ef", "wall_structure_mm",
        "Vessel wall\nstructure score", "headline2_wall_structure_box",
        box=VW_BOXES["headline2_wall_structure_box"])
print(f"box: {n_pos}/{n_tot} samples with EF median > Platform median "
      f"(sample-level sign test p={s_str['sign_p']:.3g})")

# %% [markdown]
# ## 10 · Structure score vs within-vessel permutation null
#
# Two standalone figures. **(i)** Per-sample **violin** in the same style as the αSMA panel: grey = the permutation null, magenta bar = EBB&Flow observed. The sample-level statistic is the **median** of the sample's per-vessel structure scores; the violin is that same statistic recomputed on each of the N_PERM draws (`null[k]` = median across vessels of `null_draws[:, k]`). Because the permutation is independent per vessel, the draw-k diagonal is a valid joint sample-level null draw. The structure score has no denominator to pool over (unlike αSMA residual coverage), hence the median rather than an area weighting. Empirical p floor = 1/(N_PERM+1); at N_PERM=1000 that is < 0.001. **(ii)** the per-sample excess-over-null line plot (EBB&Flow vs platform segmentation).

# %%
# =============================================================================
# (i) EBB&Flow structure score vs within-vessel permutation null
# Per-sample violin (permutation null, grey) + EBB&Flow observed (horizontal
# bar), styled to match the αSMA residual-coverage panel. EBB&Flow only.
#
# Sample-level statistic = MEDIAN of the sample's per-vessel structure scores.
#   bar    = that median on the REAL labels
#   violin = the SAME statistic recomputed on each of the N_PERM draws
#            (null[k] = median across the sample's vessels of null_draws[:, k])
# The permutation is independent per vessel, so the draw-k diagonal is a valid
# joint sample-level null draw. Unlike αSMA residual coverage (a ratio of areas,
# additive across vessels) the structure score has no denominator to pool over,
# so we aggregate by median rather than area-weighting.
# Empirical p floor = 1/(N_PERM+1); with N_PERM=1000 that is < 0.001.
# =============================================================================
from ebbf_analysis.analyses.vessel_wall import permnull_sample_null

SAMPLE_ORDER = ["P4_AAH","P4_LUAD","P11_AAH","P11_LUAD","P17_AIS","P17_LUAD",
                "P19_AIS","P19_LUAD","P21_AIS","P21_LUAD","P24_AAH","P24_LUAD"]
COL_NULL_P = "#C5C5C5"   # permutation null (grey)
COL_EF_BAR = "#AA4499"   # EBB&Flow bar

S = permnull_sample_null(PERM_ALL, method="EF")

if len(S) == 0:
    print("No EF permutation-null data — skipping headline 2b(i).")
else:
    S = S.set_index("sample")
    order = [s for s in SAMPLE_ORDER if s in S.index]
    null_draws = [np.asarray(S.loc[s, "null"], float) for s in order]
    obs_pts    = [float(S.loc[s, "obs"]) for s in order]
    pvals      = [float(S.loc[s, "p"]) for s in order]
    n_tot      = len(order)

    n_pos = int(sum(o > np.mean(nd) for o, nd in zip(obs_pts, null_draws)))
    from scipy.stats import binomtest as _bt
    print("=== EBB&Flow structure score vs permutation null (per sample) ===")
    print(f"  samples={n_tot}  n_perm={int(S['n_perm'].min())}  "
          f"p floor={1/(int(S['n_perm'].min())+1):.2e}")
    print(f"  HEADLINE: {n_pos}/{n_tot} samples observed > null  "
          f"sign-test p={_bt(n_pos, n_tot, 0.5).pvalue:.3g}")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    xs = np.arange(n_tot)
    vp = ax.violinplot(null_draws, positions=xs, widths=0.7,
                       showextrema=False, showmedians=False)
    for b in vp["bodies"]:
        b.set_facecolor(COL_NULL_P); b.set_edgecolor("none"); b.set_alpha(1.0)
    half = 0.28
    for i, o in enumerate(obs_pts):
        ax.hlines(o, i - half, i + half, color=COL_EF_BAR, linewidth=3.2, zorder=3)
    span = max(max(obs_pts), max(np.percentile(nd, 99) for nd in null_draws))
    for i, (o, p) in enumerate(zip(obs_pts, pvals)):
        txt = "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"
        ax.text(i, o + span * 0.03, txt, ha="center", va="bottom",
                fontsize=7, color=COL_EF_BAR)

    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("_", " ") for s in order], rotation=45, ha="right")
    ax.set_ylabel("Median vessel wall structure score")
    ax.set_ylim(0, span * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(facecolor=COL_NULL_P, edgecolor="none",
                             label="Permutation null"),
                       Line2D([0], [0], color=COL_EF_BAR, lw=3.2, label="EBB&Flow")],
              frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, f'headline2b_permnull_ef_violin', dpi=200, bbox_inches='tight')

# %% [markdown]
# ### (ii) Per-sample excess over null (EBB&Flow vs platform segmentation)
#
# Median (real − null_mean) per sample for both methods, samples ordered patient-then-stage. Separated from the violin panel above.

# %%
# =============================================================================
# (ii) Per-sample excess over null (EBB&Flow vs platform segmentation), standalone
# =============================================================================
# Median (real − null_mean) per sample, EBB&Flow vs platform segmentation. Samples ordered
# patient-then-stage (via order_samples). Positive = structure above chance.
P = PERM_ALL.copy()
ex = (P.dropna(subset=["excess"])
        .groupby(["sample", "method"])["excess"].median().unstack("method")
        .dropna())
ex = ex.loc[order_samples(ex.index)]
xs = np.arange(len(ex))

fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(xs, ex["EF"], "-o", color=COL_EF, ms=4, label="EBB&Flow")
ax.plot(xs, ex["MM"], "-o", color=COL_MM, ms=4, label="Platform Segmentation")
ax.axhline(0, color="#999", ls="--", lw=0.8)
ax.set_xticks(xs)
ax.set_xticklabels([s.replace("_", " ") for s in ex.index], rotation=45,
                   ha="right", fontsize=7)
ax.set_ylabel("median excess over null (real − null)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
save(fig, f'headline2b_permnull_excess', dpi=200, bbox_inches='tight')

if len(ex) >= 2:
    from scipy.stats import binomtest as _bt
    n_pos = int((ex["EF"] > ex["MM"]).sum()); n_tot = len(ex)
    print(f"samples where EF excess > Platform excess: {n_pos}/{n_tot}  "
          f"(sign test p={_bt(n_pos, n_tot, 0.5).pvalue:.3g})")

# %% [markdown]
# ## 11 · αSMA/Vimentin residual coverage vs geometric null
#
# Per **sample**: EBB&Flow observed **residual coverage** — the fraction of platform-segmentation-missed αSMA/Vimentin wall protein that de novo polygons cover — plotted as a horizontal bar against the **shape-preserving geometric null** (grey violin: the same de novo polygons randomly rotated/translated within the platform-segmentation-open wall area). Y-axis is coverage on its native scale, so the bar sitting above its own null *is* the enrichment claim. `MODE="A"` is the area-weighted sample-level statistic; per-sample empirical p annotates each bar (floor 1/(N+1)).

# %%
# =============================================================================
# αSMA/Vimentin residual coverage vs shape-preserving geometric null
# Per-sample violin (geometric placement null, grey) + EBB&Flow observed residual
# coverage (horizontal bar). Y-axis is RESIDUAL COVERAGE (fraction of platform-segmentation-missed
# αSMA/Vimentin wall protein de novo polygons cover) — native scale, NOT a ratio.
#
# MODE "A": sample-level, AREA-WEIGHTED (Σ_v cover / Σ_v residual); one bar+violin
#           per sample; null_k = Σ_v cover_k / Σ_v residual.
# MODE "B": vessel-level; violin = pooled per-vessel null draws, bar = median
#           per-vessel obs. Both from the same cache, no recompute.
# =============================================================================
from ebbf_analysis.analyses.vessel_wall import (asma_sample_null, asma_vessel_null)

MODE = "A"

SAMPLE_ORDER = ["P4_AAH","P4_LUAD","P11_AAH","P11_LUAD","P17_AIS","P17_LUAD",
                "P19_AIS","P19_LUAD","P21_AIS","P21_LUAD","P24_AAH","P24_LUAD"]
COL_NULL_G = "#C5C5C5"   # geometric null (grey)
COL_EF_BAR = "#AA4499"   # EBB&Flow (Paul Tol muted purple/magenta)

if len(ASMA_ALL) == 0:
    print("No αSMA results (morphology channel unavailable) — skipping headline 3.")
else:
    if MODE == "A":
        S = asma_sample_null(ASMA_ALL).set_index("sample")
        ylab = "Residual αSMA/Vimentin coverage"
        get = lambda s: (np.asarray(S.loc[s, "null"], float),
                         float(S.loc[s, "obs"]), float(S.loc[s, "p"]))
        present = S.index
    else:
        V = asma_vessel_null(ASMA_ALL)
        ylab = "Residual αSMA/Vimentin coverage (per vessel)"
        def get(s):
            g = V[V["sample"] == s]
            nd = np.concatenate([np.asarray(x, float) for x in g["null"]])
            o = float(g["obs"].median())
            return nd, o, (np.sum(nd >= o) + 1) / (len(nd) + 1)
        present = set(V["sample"])

    order = [s for s in SAMPLE_ORDER if s in present]
    null_draws, obs_pts, pvals = zip(*(get(s) for s in order))
    null_draws, obs_pts, pvals = list(null_draws), list(obs_pts), list(pvals)

    n_pos = int(sum(o > np.mean(nd) for o, nd in zip(obs_pts, null_draws)))
    n_tot = len(order)
    from scipy.stats import binomtest as _bt
    print("=== αSMA/Vimentin residual coverage vs geometric null ===")
    print(f"  mode={MODE}  samples with enrichment>1: {n_pos}/{n_tot}"
          f"  sign-test p={_bt(n_pos, n_tot, 0.5).pvalue:.3g}")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    xs = np.arange(n_tot)
    vp = ax.violinplot(null_draws, positions=xs, widths=0.7,
                       showextrema=False, showmedians=False)
    for b in vp["bodies"]:
        b.set_facecolor(COL_NULL_G); b.set_edgecolor("none"); b.set_alpha(1.0)
    half = 0.28
    for i, o in enumerate(obs_pts):
        ax.hlines(o, i - half, i + half, color=COL_EF_BAR, linewidth=3.2, zorder=3)
    span = max(max(obs_pts), max(np.percentile(nd, 99) for nd in null_draws))
    for i, (o, p) in enumerate(zip(obs_pts, pvals)):
        txt = "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"
        ax.text(i, o + span * 0.03, txt, ha="center", va="bottom",
                fontsize=7, color=COL_EF_BAR)

    ax.set_xticks(xs); ax.set_xticklabels([s.replace("_", " ") for s in order],
                                          rotation=45, ha="right")
    ax.set_ylabel(ylab)
    ax.set_ylim(0, span * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(facecolor=COL_NULL_G, edgecolor="none", label="Geometric null"),
                       Line2D([0], [0], color=COL_EF_BAR, lw=3.2, label="EBB&Flow")],
              frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, f'headline3_asma_residual_coverage_violin', dpi=200, bbox_inches='tight')

# %% [markdown]
# ## 11a · Residual coverage, compact (Fig. 4l)
#
# Same data and statistic as section 11 (MODE A, area-weighted), rotated so it fits beside the vessel-level scatter (Fig. 4m): samples top to bottom (patient-then-stage), grey horizontal violin = geometric null, magenta tick = EBB&Flow observed, faint connector from the null's upper edge to the observed value. Per-sample p-values are collapsed into the legend title when all sit at the 1/(N+1) floor. It shares the vessel-level scatter's box and scale (`VW_BOXES`), so both panels print identically; set `J_XMAX` to share the vessel-level scatter's axis range.

# %%
# =============================================================================
# Residual coverage, compact (Fig. 4l) — αSMA/Vimentin residual coverage vs
# geometric null, rotated to sit beside the vessel-level scatter (Fig. 4m).
#
# Same data and statistic as section 11, MODE "A" (sample-level, area-weighted):
#   * one row per sample (patient-then-stage, top to bottom)
#   * grey horizontal violin = shape-preserving geometric null
#   * magenta tick = EBB&Flow observed residual coverage
#   * faint connector from the null's upper edge to observed, so the gap reads
#   * per-sample p-values collapsed to one note when they are all at the floor
# Figure size defaults to the vessel-level scatter's figsize so the two panels shrink by the
# same factor when placed side by side and their text ends up the same size.
# =============================================================================
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from ebbf_analysis.analyses.vessel_wall import asma_sample_null

J_XMAX = None                 # None -> auto; set to the vessel-level scatter's axis max to share scale
J_CONNECT = False              # thin line from the null's upper edge to observed
J_VIOLIN_WIDTH = 0.7
J_TICK_HALF = 0.32            # half-height of the observed tick, in row units
SAMPLE_ORDER = ["P4_AAH", "P4_LUAD", "P11_AAH", "P11_LUAD", "P17_AIS", "P17_LUAD",
                "P19_AIS", "P19_LUAD", "P21_AIS", "P21_LUAD", "P24_AAH", "P24_LUAD"]
COL_NULL_G = "#C5C5C5"        # geometric null (grey)
COL_EF_BAR = "#AA4499"        # EBB&Flow (Paul Tol muted purple/magenta)


def _hviolin(ax, data, positions, widths):
    """Horizontal violins across matplotlib versions (orientation= is 3.10+)."""
    try:
        return ax.violinplot(data, positions=positions, widths=widths,
                             showextrema=False, showmedians=False,
                             orientation="horizontal")
    except TypeError:
        return ax.violinplot(data, positions=positions, widths=widths,
                             showextrema=False, showmedians=False, vert=False)


if len(ASMA_ALL) == 0:
    print("No αSMA results — skipping compact headline 3.")
else:
    S = asma_sample_null(ASMA_ALL).set_index("sample")
    order = [s for s in SAMPLE_ORDER if s in S.index]
    null_draws = [np.asarray(S.loc[s, "null"], float) for s in order]
    obs = np.array([float(S.loc[s, "obs"]) for s in order])
    pvals = np.array([float(S.loc[s, "p"]) for s in order])
    n_null = int(S.loc[order, "n_null"].min())
    p_floor = 1.0 / (n_null + 1)

    n = len(order)
    ys = np.arange(n)[::-1]            # first sample on top
    box, scale = VW_BOXES['headline3_asma_residual_coverage_compact']
    with page_type(scale):
        fig, ax = plt.subplots(figsize=panel_canvas(box, scale))
        vp = _hviolin(ax, null_draws, ys, J_VIOLIN_WIDTH)
        for b in vp["bodies"]:
            b.set_facecolor(COL_NULL_G); b.set_edgecolor("none"); b.set_alpha(1.0)
        if J_CONNECT:
            for y, nd, o in zip(ys, null_draws, obs):
                ax.plot([np.percentile(nd, 99.5), o], [y, y], color="#BBBBBB",
                        lw=0.8, zorder=2)
        ax.vlines(obs, ys - J_TICK_HALF, ys + J_TICK_HALF, color=COL_EF_BAR,
                  linewidth=3.2, zorder=3)

        xmax = J_XMAX if J_XMAX is not None else 1.12 * max(
            obs.max(), max(np.percentile(nd, 99.5) for nd in null_draws))
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(ys)
        ax.set_yticklabels([s.replace("_", " ") for s in order])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Residual αSMA/Vimentin coverage")
        ax.spines[["top", "right"]].set_visible(False)

        if (pvals <= p_floor + 1e-12).all():
            p_note = f"All samples p < {1 / n_null:.3g}"
        else:
            p_note = f"p ≤ {pvals.max():.2g} (per-sample max)"
        # Legend, titled with the p-value note, in a strip above the plot.
        top = top_legend(
            fig, [Patch(facecolor=COL_NULL_G, edgecolor="none", label="Geometric null"),
                  Line2D([0], [0], color=COL_EF_BAR, lw=3.2, label="EBB&Flow")],
            title=p_note, title_fontsize=matplotlib.rcParams["legend.fontsize"])

        print("=== compact headline 3 ===")
        print(f"  samples={n}  enrichment>1: {int((obs > [nd.mean() for nd in null_draws]).sum())}/{n}"
              f"  max p={pvals.max():.3g} (floor {p_floor:.3g}, n_null={n_null})")
        fig.tight_layout(rect=(0, 0, 1, 1 - top))
        attach_data(fig, pd.concat({s: pd.Series(nd, name='null_residual_coverage')
                                    for s, nd in zip(order, null_draws)}, names=['sample', 'draw']),
                    'null_draws')
        attach_data(fig, S.loc[order].drop(columns='null'), 'observed')
        save(fig, f'headline3_asma_residual_coverage_compact', size_pt=box, dpi=200)

# %% [markdown]
# ## 11b · Vessel-level residual coverage vs geometric null (Fig. 4m)
#
# The area-weighted panel collapses each sample to one number. This vessel-level scatter shows the same effect **without weighting**: one dot per scored vessel, x = its geometric-null mean residual coverage, y = its EBB&Flow observed coverage. Dashed line is y = x. Dots colored by progression **stage**, sized by **vessel wall area** (legend rounded to nearest 500 µm²), so the enrichment is visibly not driven by a few large-residual vessels. Null central tendency = mean (consistent with the area-weighted panel).

# %%
# =============================================================================
# Vessel-level (Fig. 4m): EBB&Flow observed residual coverage vs per-vessel
# GEOMETRIC-NULL MEAN. One dot per scored vessel; y=x identity line (above =
# EBB&Flow beats its own geometric null). Colored by stage, dot size ∝ wall area.
# Complements the area-weighted sample panel: shows the effect is not carried
# by a few large-residual vessels. Null central tendency = MEAN (consistent
# with the enrichment ratio and the area-weighted panel).
# =============================================================================
from ebbf_analysis.analyses.vessel_wall import asma_vessel_null

STAGE_COL = {"AAH": "#4477AA", "AIS": "#CCBB44", "LUAD": "#EE6677"}
def _stage(sample):
    for k in STAGE_COL:
        if sample.endswith(k):
            return k
    return "Unknown"

if len(ASMA_ALL) == 0:
    print("No αSMA results — skipping headline 3b.")
else:
    V = asma_vessel_null(ASMA_ALL).copy()
    V["null_mean"] = V["null"].apply(lambda v: float(np.mean(v)))
    wa = ASMA_ALL.set_index(["sample", "vessel_id"])["wall_area_um2"]
    V["wall_area_um2"] = V.set_index(["sample", "vessel_id"]).index.map(wa)
    V["stage"] = V["sample"].map(_stage)

    wmin, wmax = V["wall_area_um2"].min(), V["wall_area_um2"].max()
    smin, smax = 12.0, 180.0
    span = max(wmax - wmin, 1e-9)
    V["msize"] = smin + (smax - smin) * np.sqrt(
        (V["wall_area_um2"] - wmin) / span)

    n_above = int((V["obs"] > V["null_mean"]).sum())
    n_tot = len(V)
    from scipy.stats import wilcoxon as _wil
    wil_p = _wil(V["obs"], V["null_mean"]).pvalue if n_tot >= 6 else np.nan
    print("=== αSMA/Vimentin residual coverage — vessel-level scatter ===")
    print(f"  scored vessels={n_tot}  above y=x (obs>null): {n_above}/{n_tot} "
          f"({100*n_above/max(n_tot,1):.0f}%)  paired Wilcoxon p={wil_p:.2e}")

    box, scale = VW_BOXES['headline3b_asma_vessel_scatter']
    with page_type(scale):
        fig, ax = plt.subplots(figsize=panel_canvas(box, scale))
        hi = float(max(V["obs"].max(), V["null_mean"].max())) * 1.05
        ax.plot([0, hi], [0, hi], "--", color="#999", lw=0.8, zorder=1)
        for st in ["AAH", "AIS", "LUAD"]:
            g = V[V["stage"] == st]
            if len(g):
                ax.scatter(g["null_mean"], g["obs"], s=g["msize"], color=STAGE_COL[st],
                           alpha=0.6, edgecolor="white", linewidth=0.4, label=st, zorder=2)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.set_xlabel("Geometric-null mean residual\ncoverage (per vessel)")
        ax.set_ylabel("EBB&Flow residual\ncoverage (per vessel)")
        ax.spines[["top", "right"]].set_visible(False)

        # Stage legend in a strip above the plot (points fill the upper left);
        # the wall-area legend sits in the sparse lower-right triangle.
        top = top_legend(fig, ax.get_legend_handles_labels()[0])
        from matplotlib.lines import Line2D
        qs = np.percentile(V["wall_area_um2"], [10, 50, 90])
        qs_round = np.maximum(500, np.round(qs / 500) * 500)   # nearest 500 µm², floor 500
        _seen, keep = set(), []
        for qr in qs_round:
            if qr not in _seen:
                _seen.add(qr); keep.append(qr)
        size_handles = [
            Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#bbb",
                   markeredgecolor="white",
                   markersize=np.sqrt(smin + (smax - smin) *
                       np.sqrt(np.clip((qr - wmin) / span, 0, 1))),
                   label=f"{qr:,.0f} µm²")
            for qr in keep]
        ax.legend(handles=size_handles, title="Wall area", frameon=False,
                  title_fontsize=matplotlib.rcParams["legend.fontsize"],
                  loc="lower right", labelspacing=0.5, borderpad=0.1, borderaxespad=0.1,
                  handletextpad=0.3)
        fig.tight_layout(rect=(0, 0, 1, 1 - top))
        attach_data(fig, V[['sample', 'vessel_id', 'stage', 'wall_area_um2', 'null_mean', 'obs']]
                    .rename(columns={'null_mean': 'null_mean_residual_coverage',
                                     'obs': 'ebbf_residual_coverage'}), 'per_vessel')
        attach_data(fig, pd.DataFrame([{'test': 'two-sided paired Wilcoxon, observed vs null mean',
                                        'p': wil_p, 'n_vessels': n_tot,
                                        'n_above_identity': n_above}]), 'tests')
        save(fig, f'headline3b_asma_vessel_scatter', size_pt=box, dpi=200)

# %% [markdown]
# ## 12 · Cohort summary table
#
# One row per sample: vessel counts and the three deltas/enrichments, plus the pooled
# "combined" line.

# %%
def _per_sample_table():
    rows = []
    for s in sorted(ORD_ALL["sample"].unique()):
        o = ORD_ALL[ORD_ALL["sample"] == s]
        oc = o.dropna(subset=["wall_coverage_ef", "wall_coverage_mm"])
        os_ = o.dropna(subset=["wall_structure_ef", "wall_structure_mm"])
        a = ASMA_ALL[(ASMA_ALL["sample"] == s)] if len(ASMA_ALL) else ASMA_ALL
        a = a.dropna(subset=["enrichment"]) if len(a) else a
        rows.append(dict(
            sample=s, n_vessels=len(o), n_scored=len(os_),
            d_coverage=float((oc.wall_coverage_ef - oc.wall_coverage_mm).median()) if len(oc) else np.nan,
            d_structure=float((os_.wall_structure_ef - os_.wall_structure_mm).median()) if len(os_) else np.nan,
            asma_enrichment=float(a.enrichment.median()) if len(a) else np.nan,
            n_asma_vessels=len(a) if len(a) else 0))
    T = pd.DataFrame(rows)
    # combined line
    oc = ORD_ALL.dropna(subset=["wall_coverage_ef", "wall_coverage_mm"])
    os_ = ORD_ALL.dropna(subset=["wall_structure_ef", "wall_structure_mm"])
    a = ASMA_ALL.dropna(subset=["enrichment"]) if len(ASMA_ALL) else ASMA_ALL
    combined = dict(
        sample="COMBINED", n_vessels=len(ORD_ALL), n_scored=len(os_),
        d_coverage=float((oc.wall_coverage_ef - oc.wall_coverage_mm).median()) if len(oc) else np.nan,
        d_structure=float((os_.wall_structure_ef - os_.wall_structure_mm).median()) if len(os_) else np.nan,
        asma_enrichment=float(a.enrichment.median()) if len(a) else np.nan,
        n_asma_vessels=len(a) if len(a) else 0)
    return pd.concat([T, pd.DataFrame([combined])], ignore_index=True)

SUMMARY = _per_sample_table()
print(SUMMARY.to_string(index=False))
SUMMARY.to_parquet(os.path.join(OUT_DIR, "cohort_summary.parquet"), index=False)
SUMMARY.to_csv(os.path.join(OUT_DIR, "cohort_summary.csv"), index=False)

# %% [markdown]
# ## 13 · Panels in the paper
#
# - Fig. 4k: per-sample structure-score box plot (section 9).
# - Fig. 4l: sample-level αSMA/Vimentin residual coverage vs geometric null (section 11a).
# - Fig. 4m: vessel-level residual coverage vs geometric null (section 11b).
#
# The permutation-null violin (section 10) and the residual-coverage violin (section 11) are
# written to the figure folder but carry no panel letter; the remaining figures are drawn only.
