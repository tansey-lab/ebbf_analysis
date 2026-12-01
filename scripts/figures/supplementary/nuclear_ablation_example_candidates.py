# %% [markdown]
# # Nuclear-ablation examples — top robust 5/5 examples from the seed search
#
# Fig. 4a and the more-examples supplement.
#
# Plots the top-ranked seeds from `ebbf_analysis.analyses.nuclear_ablation_example_search`
# in the style of the nuclear-ablation example panel. Reads only the search's
# `ranked_hits.csv` and hit pickles — no GPU, no model, no raw spatial data.
#
# Each hit was 5/5 (de novo, unshared matches) in three runs: base, repeat, and ODE tol 1e-7.
# Ranking: smooth-density polygons first, then worst-cell IoU(ablated, full), then mean
# IoU(ablated, platform-segmentation cell).
#
# Cell types are coloured from **one shared palette** across all candidates (built from
# every ranked hit), so the same type has the same colour in every figure.

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, save, show_figures, tables_dir
configure()

# %%
# =============================================================================
# Imports + figure style (same as the nuclear-ablation panels)
# =============================================================================
import os, pickle
import numpy as np
import pandas as pd
import matplotlib, matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.lines import Line2D

from ebbf_analysis.analyses.nuclear_ablation_example_search import (search_dir, hit_dir, _safe, rank)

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

OUT_DIR = tables_dir("nuclear_ablation_example_candidates")
os.makedirs(OUT_DIR, exist_ok=True)

def save_fig(fig, name):
    save(fig, f'{name}', dpi=200, bbox_inches='tight')

# %%
# =============================================================================
# Ranked hits. Re-ranks from the shards so partial / newly finished search
# results are picked up (also refreshes ranked_hits.csv + the contact sheet).
# =============================================================================
TOP_N = 6

RANKED = rank()
show = ["seed_cid", "annots", "min_iou_abl_full", "mean_iou_abl_full",
        "mean_iou_abl_plat", "min_size_ratio", "all_smooth", "min_sep_um"]
# ---- ONE cell-type palette for every candidate figure. Built from the ablated cell
# types of ALL ranked hits (not just the top N), sorted, so a type keeps its colour
# when TOP_N changes. Only the ablated (focal) cells are type-coloured; context
# transcripts stay grey. Paul Tol muted minus red / blue /
# orange, which are reserved for the run identities in the right panel.
_PAL = ["#117733", "#882255", "#88CCEE", "#DDCC77", "#AA4499", "#44AA99",
        "#332288", "#999933", "#CC6677", "#6699CC", "#555555"]
_types = sorted({t for s in RANKED["annots"] for t in s.split(",")} - {"Unassigned"})
if len(_types) > len(_PAL):
    print(f"WARNING: {len(_types)} cell types but {len(_PAL)} colours — "
          f"colours will repeat across types.")
TYPE_COLOR = {t: _PAL[i % len(_PAL)] for i, t in enumerate(_types)}
TYPE_COLOR["Unassigned"] = (0.55, 0.55, 0.55)

fig, ax = plt.subplots(figsize=(1.6 * min(len(_types), 6), 0.35 * (1 + (len(_types) - 1) // 6)))
ax.legend(handles=[Line2D([0], [0], marker="o", linestyle="", markersize=7,
                          markerfacecolor=TYPE_COLOR[t], markeredgecolor="black",
                          markeredgewidth=0.6, label=t) for t in _types],
          ncol=min(len(_types), 6), loc="center", frameon=False)
ax.set_axis_off(); show_figures()

print(RANKED[show].head(TOP_N).round(3).to_string())

# %%
# =============================================================================
# The two-panel example figure as a function, parameterised on the example dict.
# =============================================================================
def plot_example(E, save_name=None, suptitle=None, type_color=None):
    """The two-panel example figure for one example dict — the cached `example` artifact
    or a search hit pickle. `type_color` is a {cell type: colour} map shared
    across examples."""
    sub_df   = E["sub_df"]
    extent   = E["paper_extent"]
    abl_cids = set(E["ablated_cids"])
    target   = E["target_cid"]
    N_AB     = E["n_ablate"]

    print(f"example: seed={target}, {N_AB} nuclei ablated simultaneously")
    print(f"  min pairwise separation : {E['min_pairwise_sep_um']:.1f} um")
    print(f"  cell types spanned      : {', '.join(sorted(set(E['ablated_annots'])))}")
    print(f"  boundaries reconstructed: {len(E['boundaries_full'])} full, "
          f"{len(E['boundaries_abl'])} ablated")

    # ---- type palette. Deliberately avoids the hues reserved for the right panel's
    # run identity (red / blue / orange), so a CELL TYPE can never be misread as a RUN.
    # Paul Tol muted, minus those three, ordered for pairwise contrast.
    _PAL = ["#117733", "#882255", "#88CCEE", "#DDCC77", "#AA4499", "#44AA99",
            "#332288", "#999933", "#CC6677", "#6699CC", "#555555"]
    types_present = sorted(set(sub_df["tx_annot"]) | set(E["ablated_annots"]))
    types_ordered = [t for t in types_present if t != "Unassigned"]
    if "Unassigned" in types_present:
        types_ordered += ["Unassigned"]
    if type_color is not None:
        # shared palette (consistent across examples); unseen types fall back to grey
        TYPE_COLOR = {t: type_color.get(t, (0.55, 0.55, 0.55)) for t in types_ordered}
    else:
        # original per-example assignment (colours depend on which types are present)
        TYPE_COLOR, _i = {}, 0
        for t in types_ordered:
            if t == "Unassigned":
                TYPE_COLOR[t] = (0.55, 0.55, 0.55)
            else:
                TYPE_COLOR[t] = _PAL[_i % len(_PAL)]; _i += 1

    # ---- styling
    CELL_EDGE, CELL_LW = "0.35", 1.0
    NUC_FILL, NUC_EDGE, NUC_ALPHA = "0.80", "0.55", 0.45
    COL_MMSEG = "#c62828"   # Platform Segmentation / ground-truth outline (red)
    COL_FULL  = "#1f77b4"   # EBB&Flow, full run (blue)
    COL_ABL   = "#ff7f0e"   # EBB&Flow, ablated run (orange)
    LS_FULL, LS_ABL, LS_MM = "-", (0, (5, 3)), (0, (1.2, 1.8))
    BND_LW, BND_LINE_ALPHA, BND_FILL_ALPHA = 2.2, 0.65, 0.05
    NONFOCAL_C, NONFOCAL_S, NONFOCAL_A = "0.35", 2.5, 0.55
    FOCAL_S, FOCAL_A = 16, 0.95

    def draw_context(ax, skip_ablated_cells):
        """Nuclei (fill) + cell outlines. `skip_ablated_cells` omits the ablated cells'
        Platform outlines, which the right panel draws itself in red dotted."""
        for cid, ring in E["nuc_rings"].items():
            if skip_ablated_cells and cid in abl_cids:
                continue
            ax.fill(ring[:, 0], ring[:, 1], color=NUC_FILL, edgecolor=NUC_EDGE,
                    linewidth=0.5, alpha=NUC_ALPHA, zorder=2)
        for cid, ring in E["cell_rings"].items():
            if cid in abl_cids:
                continue
            ax.plot(ring[:, 0], ring[:, 1], color=CELL_EDGE, linewidth=CELL_LW, zorder=3)
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    def add_scale_bar(ax, length_um=10):
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        xs, ys = xlim[1] - xlim[0], ylim[1] - ylim[0]
        x1 = xlim[1] - 0.06 * xs; x0 = x1 - length_um
        y0 = ylim[0] + 0.06 * ys
        ax.plot([x0, x1], [y0, y0], color="black", linewidth=2.5, zorder=10)
        ax.text((x0 + x1) / 2, y0 + 0.015 * ys, f"{length_um} \u00b5m", ha="center",
                va="bottom", fontsize=8, zorder=10)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    abl_mask = sub_df["is_ablated_tx"].values
    in_box = ((sub_df["x"].values >= extent[0]) & (sub_df["x"].values <= extent[1]) &
              (sub_df["y"].values >= extent[2]) & (sub_df["y"].values <= extent[3]))

    # ---- LEFT: the observed transcripts
    ax = axes[0]
    draw_context(ax, skip_ablated_cells=False)
    m0 = in_box & ~abl_mask                       # context: grey, no type colour
    if m0.any():
        ax.scatter(sub_df.loc[m0, "x"], sub_df.loc[m0, "y"], s=NONFOCAL_S,
                   c=NONFOCAL_C, alpha=NONFOCAL_A, linewidths=0, zorder=5)
    m1 = in_box & abl_mask                        # focal: type-coloured, black ring
    if m1.any():
        ax.scatter(sub_df.loc[m1, "x"], sub_df.loc[m1, "y"], s=FOCAL_S,
                   c=[TYPE_COLOR[a] for a in sub_df.loc[m1, "tx_annot"]],
                   alpha=FOCAL_A, edgecolors="black", linewidths=0.45, zorder=6)
    # the cells whose nuclei we delete — drawn ON TOP of the transcripts
    for cid in abl_cids:
        ring = E["cell_rings"].get(cid)
        if ring is None:
            continue
        ax.plot(ring[:, 0], ring[:, 1], color=COL_MMSEG,
                linewidth=2.3 if cid == target else 1.6, zorder=8)
    ax.set_title("Observed transcripts", fontsize=11)
    add_scale_bar(ax)

    # ---- RIGHT: what EBB&Flow reconstructs, full vs ablated
    ax = axes[1]
    draw_context(ax, skip_ablated_cells=True)
    # ground truth (red dotted), drawn UNDER the inferred polygons so blue/orange read
    # as "the answer" rather than as annotation on top of it
    for cid in abl_cids:
        ring = E["cell_rings"].get(cid)
        if ring is None:
            continue
        ax.plot(ring[:, 0], ring[:, 1], color=COL_MMSEG,
                linewidth=2.0 if cid == target else 1.4, linestyle=LS_MM,
                alpha=BND_LINE_ALPHA, zorder=5)
    for i in range(N_AB):
        for rec, color, ls, z in [(E["boundaries_full"].get(i), COL_FULL, LS_FULL, 6),
                                  (E["boundaries_abl"].get(i),  COL_ABL,  LS_ABL,  7)]:
            if rec is None:
                continue
            xs, ys = rec["poly"].exterior.xy
            ax.plot(xs, ys, color=color, linewidth=BND_LW, linestyle=ls,
                    alpha=BND_LINE_ALPHA, zorder=z)
            ax.fill(xs, ys, color=color, alpha=BND_FILL_ALPHA, zorder=3)
    # cluster centers as X markers: two overlapping X's cross THROUGH each other, so a
    # full/ablated pair that lands in the same place stays readable (a filled dot would
    # simply hide one of them).
    for i in range(N_AB):
        for rec, color, z in [(E["boundaries_full"].get(i), COL_FULL, 9),
                              (E["boundaries_abl"].get(i),  COL_ABL, 10)]:
            if rec is None:
                continue
            ax.scatter([rec["init_centroid"][0]], [rec["init_centroid"][1]], s=90,
                       c=color, marker="x", linewidths=2.4, alpha=0.75, zorder=z)
    ax.set_title("EBB&Flow reconstructed boundaries: Full vs. ablated", fontsize=11)
    add_scale_bar(ax)

    # ---- legend: focal cell types, then the three run identities
    focal_types = [t for t in types_ordered
                   if t in set(sub_df.loc[in_box & abl_mask, "tx_annot"])]
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7,
                      markerfacecolor=TYPE_COLOR[t], markeredgecolor="black",
                      markeredgewidth=0.6, label=t) for t in focal_types]
    handles += [
        Line2D([0], [0], color=COL_MMSEG, linewidth=1.8, linestyle=LS_MM,
               alpha=BND_LINE_ALPHA, label="Platform Segmentation"),
        Line2D([0], [0], color=COL_FULL, linewidth=BND_LW, linestyle=LS_FULL,
               alpha=BND_LINE_ALPHA, label="EBB&Flow (full)"),
        Line2D([0], [0], color=COL_ABL, linewidth=BND_LW, linestyle=LS_ABL,
               alpha=BND_LINE_ALPHA, label="EBB&Flow (ablated)"),
        Line2D([0], [0], marker="x", linestyle="", markersize=9,
               markeredgecolor="black", markeredgewidth=2.0, label="Cluster center"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5),
               frameon=False, bbox_to_anchor=(0.5, 0.02), fontsize=8)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    if suptitle:
        fig.suptitle(suptitle, fontsize=10, y=1.02)
    if "search_per_cell" in E:              # the IoUs in the title, per ablated cell
        attach_data(fig, E["search_per_cell"][per_cols], "per_ablated_cell")
    if save_name:
        save_fig(fig, save_name)
    show_figures()

# %%
# =============================================================================
# Top-N examples: per-cell metrics, then the two-panel example figure for each
# =============================================================================
per_cols = ["annot", "cid", "iou_abl_full", "iou_abl_plat", "iou_full_plat",
            "size_full", "size_abl", "method_abl", "d_abl"]

# The paper's candidates, pinned by seed cell. The search ranking can shift between
# runs (inference is not bit-reproducible); the number is the rank each seed had in
# the paper's search and is kept in the filename.
PAPER_CANDIDATES = [(3, "kbbhgkbc-1"), (4, "lbebnahd-1"), (6, "ejoomhjd-1"),
                    (8, "mmjfpcom-1"), (9, "ipffpnpf-1"), (13, "lefgapbn-1"),
                    (19, "glldafec-1"), (20, "icjpnjoo-1")]
_BY_SEED = RANKED.set_index("seed_cid", drop=False)
for r, seed in PAPER_CANDIDATES:
    if seed not in _BY_SEED.index:
        raise LookupError(f"seed {seed} (paper candidate {r:02d}) is not among this search's "
                          f"robust hits; see analyses/nuclear_ablation_example_search.py")
    row = _BY_SEED.loc[seed]
    with open(os.path.join(hit_dir(), f"{_safe(row['seed_cid'])}.pkl"), "rb") as fh:
        E = pickle.load(fh)
    print(f"\n{'=' * 88}\n#{r}  seed={row['seed_cid']}")
    if "search_per_cell" in E:
        print(E["search_per_cell"][per_cols].round(2).to_string(index=False))
    plot_example(
        E,
        save_name=f"candidate{r:02d}_{_safe(row['seed_cid'])}",
        type_color=TYPE_COLOR,
        suptitle=(f"#{r}  seed {row['seed_cid']}  ·  "
                  f"min IoU(abl, full) = {row['min_iou_abl_full']:.2f}  ·  "
                  f"mean IoU(abl, Platform) = {row['mean_iou_abl_plat']:.2f}"))
