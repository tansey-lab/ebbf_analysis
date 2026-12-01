# %% [markdown]
# # De novo recovery of 10x anuclear cells (the lung cohort) — figures
#
# Plot only: the results (the KDE null takes ~25 min per sample) are computed and
# cached by `ebbf-analysis orphan-recovery`.
#
# **Statistic — recall.** Fraction of nucleus-free cells (cell polygon, no nucleus)
# that contain at least one de novo predicted-nucleus centroid. Multiplicity-invariant:
# several de novo cells mapping to one nucleus-free cell (the out-of-plane case) count that nucleus-free cell
# once, so de novo stacking cannot inflate it. Tested against a density-matched KDE null
# fit on the de novo centroids only.
# The `area_ratio_rec_unrec` column flags whether recovered nucleus-free cells are systematically
# larger than unrecovered ones (a size confound to watch; ~1.0 means no confound).

# %% [markdown]
# ## 0. Setup — plotting conventions (NBT rcParams, Paul Tol muted)

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import (attach_data, page_pt, page_type, panel_canvas, save, top_legend,
                                   show_figures, tables_dir)
configure()

# %%
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.stats import wilcoxon
import matplotlib as mpl
import matplotlib.pyplot as plt

import ebbf_analysis.analyses.orphan_recovery as ora
from ebbf_analysis.analyses.orphan_recovery import (orphan_recovery, pool_results)
from ebbf_analysis.registry import LINGHUA_CANCERS

import os
# All panels are written here as PNGs (in addition to displaying inline).
FIG_DIR = tables_dir("denovo_orphan_recovery_linghua")
os.makedirs(FIG_DIR, exist_ok=True)
def _savefig(fig, name):
    save(fig, os.path.splitext(name)[0], dpi=300, bbox_inches="tight")

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})

TOL_MUTED = {
    "indigo": "#332288", "cyan": "#88CCEE", "teal": "#44AA99",
    "green": "#117733", "olive": "#999933", "sand": "#DDCC77",
    "rose": "#CC6677", "wine": "#882255", "purple": "#AA4499", "grey": "#BBBBBB",
}
# Reserved roles
C_OBS, C_NULL = TOL_MUTED["wine"], TOL_MUTED["grey"]
C_EBBF = TOL_MUTED["purple"]  # EBB&Flow method identity (observed recovery)
C_HIT, C_MISS = TOL_MUTED["rose"], TOL_MUTED["indigo"]
C_ORPHAN, C_REF = TOL_MUTED["sand"], TOL_MUTED["teal"]

SAMPLES = list(LINGHUA_CANCERS)
from ebbf_analysis.registry import RELEASE
METHOD, VERSION = "EBB&Flow", RELEASE

# %% [markdown]
# ## 1. Load cached per-sample results
#
# `orphan_recovery(...)` returns instantly on a cache hit and attaches the
# M-length `null_rates` vector to the row. If a sample raises, its cache hasn't
# been built yet — run the module for it.

# %%
results = {}
for s in SAMPLES:
    try:
        results[s] = orphan_recovery(s, method=METHOD, version=VERSION)
    except Exception as e:
        print(f"{s:14s}  NO CACHE / FAILED: {type(e).__name__}: {e}")

rk = list(results.keys())
summary = pd.concat([results[s] for s in rk], ignore_index=True)
print(summary[["cancer","n_orphans","obs_covered","obs_rate",
               "null_mean","enrichment","p_emp","area_ratio_rec_unrec"]].to_string())

# %% [markdown]
# ## 2. Pooled statistics

# %%
pooled = pool_results([results[s] for s in rk])
for k, v in pooled.items():
    print(f"{k:22s}: {v:.4f}" if isinstance(v, float) else f"{k:22s}: {v}")

# Paired across-slide test (magnitude-aware companion to the sign count).
obs_arr  = summary["obs_rate"].to_numpy()
null_arr = summary["null_mean"].to_numpy()
try:
    w_stat, w_p = wilcoxon(obs_arr, null_arr, alternative="greater")
    print(f"\nPaired Wilcoxon (one-sided obs>null): stat={w_stat:.1f}, p={w_p:.2e}")
except ValueError as e:
    print("\nWilcoxon skipped:", e)

# %% [markdown]
# ## 3. Panel 1 — null distributions as violins, observed overlaid
#
# One violin per sample = that sample's KDE null distribution (gray). The purple
# tick on each violin is the EBB&Flow observed recovery rate. Shared y-axis, so
# the vertical gap between the purple tick and its gray violin is the effect,
# directly comparable across samples. No title (panel letter/caption external).

# %%
# Order samples for a readable x-axis: keep cohort order (or sort by enrichment).
order = list(rk)  # or: summary.sort_values("enrichment")["cancer"].tolist()
null_by_sample = [results[s]["null_rates"].iloc[0] for s in order]
obs_by_sample  = [results[s].iloc[0]["obs_rate"]   for s in order]
xpos = np.arange(len(order))

# Exact size (w, h in pt) of the panel in figure_3, and the scale of the native
# canvas it is drawn on: inside page_type(scale) its tick labels, axis labels and
# legends print at TYPE_PT (ebbf_analysis.figures.output).
PANEL_BOX_PT, PANEL_SCALE = (248, 120), 1.92
with page_type(PANEL_SCALE):
    fig, ax = plt.subplots(figsize=panel_canvas(PANEL_BOX_PT, PANEL_SCALE))

    # --- gray violins = KDE null ---
    vp = ax.violinplot(null_by_sample, positions=xpos, widths=0.8,
                       showextrema=False, showmeans=False, showmedians=False)
    for body in vp["bodies"]:
        body.set_facecolor(C_NULL)
        body.set_edgecolor("none")
        body.set_alpha(0.85)

    # --- purple tick = EBB&Flow observed recovery rate, with p-value above it ---
    half = 0.34  # half-width of the observed tick, matched to violin width
    p_floor = 1.0 / (results[order[0]].iloc[0]["m_null"] + 1)  # empirical p floor
    for x, s in zip(xpos, order):
        obs = results[s].iloc[0]["obs_rate"]
        p = results[s].iloc[0]["p_emp"]
        ax.hlines(obs, x - half, x + half, color=C_EBBF, linewidth=2.0, zorder=5)
        p_txt = "p < 0.001" if p <= p_floor + 1e-12 else f"p = {p:.3f}"
        ax.text(x, obs + 0.012, p_txt, ha="center", va="bottom",
                fontsize=5, color=C_EBBF)

    ax.set_xticks(xpos)
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylabel("Nucleus-free cell\nrecovery rate")
    ax.set_xlim(-0.7, len(order) - 0.3)

    # --- legend ---
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    # Legend in a strip above the plot, clear of the violins.
    top = top_legend(fig, [
        Patch(facecolor=C_NULL, edgecolor="none", label="KDE null"),
        Line2D([0], [0], color=C_EBBF, linewidth=2.0, label="EBB&Flow"),
    ])

    fig.tight_layout(rect=(0, 0, 1, 1 - top))
    attach_data(fig, pd.concat({s: pd.Series(np.asarray(v, float), name='null_recovery_rate')
                                for s, v in zip(order, null_by_sample)}, names=['cancer', 'draw']),
                'null_draws')
    attach_data(fig, summary.set_index('cancer').loc[order, ['n_orphans', 'obs_covered', 'obs_rate',
                                                           'null_mean', 'p_emp', 'm_null']],
                'observed')
    save(fig, "panel1_null_violins", size_pt=PANEL_BOX_PT, dpi=300)
show_figures()

# %% [markdown]
# ## 4. Panel 2 — pooled per-sample recovery enrichment

# %%
enrich = summary.set_index("cancer")["enrichment"]
order = enrich.sort_values().index.tolist()
ypos = np.arange(len(order))
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.axvline(1.0, color=C_REF, linewidth=1.0, zorder=1)
ax.scatter([enrich[s] for s in order], ypos, color=C_EBBF, s=14, zorder=3)
ax.axvline(pooled["pooled_enrichment"], color=C_EBBF, linewidth=1.0,
           linestyle=":", zorder=2)
ax.set_yticks(ypos); ax.set_yticklabels(order)
ax.set_xlabel("Recovery enrichment over null")
ax.text(pooled["pooled_enrichment"], len(order) - 0.5,
        f" pooled {pooled['pooled_enrichment']:.1f}x",
        color=C_EBBF, fontsize=6, va="top")
_savefig(fig, "panel3_recall_enrichment.pdf")
show_figures()
