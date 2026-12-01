# %% [markdown]
# # Split-cell figures — per-dataset stacks
#
# Row-per-dataset ("small multiples") versions of the single-dataset split-cell
# panels from `figure_2.py` (Supp. Figs. 6-7). Each single-dataset Fig. 3 panel becomes one **row** in a
# stack spanning the whole cohort (`ALL_CANCERS` minus the lung cohort, platform-sorted),
# keeping every n_tx bin / cell type, all four variants, and every significance
# test, rather than one summary scalar per dataset.
#
# A **pure reader**, gated on the sibling
# `is_cached_*` probe. A dataset whose cache is absent is dropped from the stack
# with a warning rather than recomputed. Run the split-cell analyses first.
#
# Drawing logic is imported from `ebbf_analysis.figures.split_multidataset`; the per-dataset
# math/colours/brackets are the same as in `figure_2.py`, so one row of a
# stack is the same analysis as the corresponding single-dataset PDF.

# %% [markdown]
# ## Setup — imports, style

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import save, show_figures, tables_dir
configure()

# %%
# =============================================================================
# Shared setup
# =============================================================================
import warnings
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

import ebbf_analysis.figures.split_multidataset as scm
from ebbf_analysis.registry import (SPATCH_CANCERS, LINGHUA_CANCERS, SPATCH_COSMX_CANCERS, PUBLIC_COSMX_CANCERS, PUBLIC_MERFISH_CANCERS, ALL_CANCERS)

warnings.filterwarnings("ignore")

_available = {f.name for f in fm.fontManager.ttflist}
for candidate in ("Arial", "Liberation Sans", "DejaVu Sans"):
    if candidate in _available:
        _FONT = candidate
        break
else:
    _FONT = mpl.rcParams["font.family"][0]
print(f"Using font: {_FONT}")

# Nature Biotech rcParams — shared by every figure script.
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [_FONT, "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

# %% [markdown]
# ## Config — cohort, platform taxonomy, split-family thresholds
#
# Taxonomy copied from `figure_1_all_cancers.py` so the stacks typeset identically — same band
# colours, labels and ordering. Keep in sync if that taxonomy changes.

# %%
# =============================================================================
# Run config
# =============================================================================
from ebbf_analysis.registry import RELEASE
HEADLINE_VERSION = RELEASE
METHOD           = "EBB&Flow"

FAMILY = dict(
    min_split_fraction=0.30,
    min_daughter_n_tx=50,
    min_parent_n_tx=50,
    min_daughters=2,
)

# ---- Platform taxonomy (copied from figure_1_all_cancers.py) ------------
PLATFORM_XENIUM_5K = "xenium_5k"
PLATFORM_COSMX_6K  = "cosmx_6k"
PLATFORM_COSMX_WTX = "cosmx_wtx"
PLATFORM_MERFISH_2 = "merfish_2"
PLATFORM_ATERA     = "atera"
PLATFORM_ORDER = (PLATFORM_XENIUM_5K, PLATFORM_COSMX_6K, PLATFORM_COSMX_WTX,
                  PLATFORM_MERFISH_2, PLATFORM_ATERA)

_PLATFORM_MEMBERS = {
    PLATFORM_XENIUM_5K: set(SPATCH_CANCERS) | set(LINGHUA_CANCERS) | {"cervical_xenium"},
    PLATFORM_COSMX_6K:  set(SPATCH_COSMX_CANCERS),
    PLATFORM_COSMX_WTX: set(PUBLIC_COSMX_CANCERS),
    PLATFORM_MERFISH_2: set(PUBLIC_MERFISH_CANCERS),
    PLATFORM_ATERA:     {"cervical_atera"},
}
_CANCER_PLATFORM = {}
for _plat, _members in _PLATFORM_MEMBERS.items():
    for _c in _members:
        _CANCER_PLATFORM[_c] = _plat


def cancer2platform(cancer):
    return _CANCER_PLATFORM[cancer]


def sort_cancers_by_platform(cancers, platform_order=PLATFORM_ORDER):
    rank = {p: i for i, p in enumerate(platform_order)}
    return sorted(cancers, key=lambda c: rank.get(cancer2platform(c), len(rank)))


TECH_SUFFIXES = ("_cosmx", "_atera", "_xenium", "_merfish")
DATASET_LABEL_OVERRIDES = {
    "coad": "COAD", "hcc": "HCC", "ov": "OV", "cervical_xenium": "CESC",
    "coad_cosmx": "COAD", "hcc_cosmx": "HCC", "ov_cosmx": "OV",
    "breast_cosmx": "BRCA", "kidney_cosmx": "ccRCC", "pancreas_cosmx": "Pancreas",
    "breast_merfish": "BRCA", "colon_merfish": "COAD", "cervical_atera": "CESC",
}


def prettify_cancer(code):
    if code in DATASET_LABEL_OVERRIDES:
        return DATASET_LABEL_OVERRIDES[code]
    s = code
    for suf in TECH_SUFFIXES:
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
            break
    s = s.replace("_", " ")
    if s.islower():
        s = s.upper() if len(s) <= 5 else s.title()
    return s


PLATFORM_COLORS = {
    PLATFORM_XENIUM_5K: "#1b9e9c", PLATFORM_COSMX_6K: "#e6ab02",
    PLATFORM_COSMX_WTX: "#d95f02", PLATFORM_MERFISH_2: "#e7298a",
    PLATFORM_ATERA: "#66a61e",
}

# ---- Cohort: ALL_CANCERS minus the lung cohort, sorted by platform -----------------
DATASETS = [c for c in ALL_CANCERS if c not in set(LINGHUA_CANCERS)]
DATASETS = sort_cancers_by_platform(DATASETS)
DATASET_LABELS = {c: prettify_cancer(c) for c in DATASETS}
print(f"Cohort: {len(DATASETS)} datasets across "
      f"{len({cancer2platform(c) for c in DATASETS})} platforms")

# Bundle the taxonomy the stack drivers expect.
COHORT = dict(dataset_labels=DATASET_LABELS,
              platform_of=cancer2platform,
              platform_colors=PLATFORM_COLORS)

# %% [markdown]
# ## Output directories and save helper

# %%
FIG_ROOT = Path(tables_dir("split_cell_multidataset_figures"))
MAIN_DIR = Path(tables_dir("split_cell_multidataset_figures"))
SUPP_DIR = Path(tables_dir("split_cell_multidataset_figures"))
for _d in (MAIN_DIR, SUPP_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MAIN_FIGURES = set()   # supplemental by default; add names here to promote


def _save(fig, name):
    d = MAIN_DIR if name in MAIN_FIGURES else SUPP_DIR
    # bbox_inches=None (NOT "tight") so every figure keeps its exact
    # set height -> all stacks share one total height. Tight-cropping
    # would re-trim margins unequally and break that guarantee.
    save(fig, f'{name}', bbox_inches=None, dpi=300)
    print(f"  {d}/{name}.pdf")

# %% [markdown]
# ## Loaders (cache-gated, pure readers)
#
# `metrics` and `marker` share one metrics parquet per dataset; `geometry`
# re-runs the scref classifier over all platform-segmentation cells to attach `predicted_annotation`
# (as in the geometry section of `figure_2.py`) and returns `None` for datasets without cell
# boundaries (CosMx); `neighbor` reads the cached consistency parquet.

# %%
load_metrics  = scm.loaders.metrics_loader(HEADLINE_VERSION, FAMILY)
load_geometry = scm.loaders.geometry_loader(HEADLINE_VERSION, FAMILY)
load_table    = scm.loaders.neighbor_table_loader(HEADLINE_VERSION)

# %% [markdown]
# ## n_tx-stratified metric bars, one figure per metric (Supp. Fig. 6a-c)
#
# Row = dataset; within a row, the single-dataset Fig. 3a-c panel intact (5 n_tx bins × 4 variants,
# per-bin parent-normalized, bootstrap-median CI, daughter-vs-null brackets).
# Per-row autoscale.

# %%
for metric_key in ("entropy", "enrichment", "ratio"):
    fig = scm.stack_ntx_bars(DATASETS, metric_key, load_metrics, **COHORT)
    if fig is not None:
        _save(fig, f"stack_bars_{metric_key}_by_n_tx_all_cancers")
        show_figures()

# %% [markdown]
# ## Per-cell-type cell:nucleus ratio, split vs not, stacked (Supp. Fig. 6d)
#
# CosMx datasets have no cell boundaries and are dropped automatically.

# %%
fig = scm.stack_geometry_ratio(DATASETS, load_geometry, **COHORT)
if fig is not None:
    _save(fig, f"stack_geometry_by_celltype_ratio_all_cancers")
    show_figures()

# %% [markdown]
# ## Neighbour-label consistency, stacked (Supp. Fig. 6e)
#
# Matches the single-dataset Fig. 3o panel (`split_daughter_by_kind=False`).
# `umap`/`fine` is the panel in the paper; other (space, granularity) combos are drawn but not written.

# %%
for space, gran in (("umap", "fine"), ("pca", "fine")):     # PCA + UMAP, fine granularity
    fig = scm.stack_neighbor_consistency(
        DATASETS, load_table, space=space, granularity=gran, **COHORT)
    if fig is not None:
        _save(fig, f"stack_neighbor_consistency_all_cancers_{space}_{gran}")
        show_figures()

# %% [markdown]
# ## Pooled cell-type × n_tx stacks (all datasets)
#
# Rows are **cell types**, not datasets: every dataset's cells are pooled into a
# single population, and each variant's cell is placed in the row of its own
# `predicted_annotation` at the x-position of the n_tx bin its own `n_tx` falls
# into — an own-type / own-n_tx comparison, so a daughter fibroblast is only ever
# compared with a parent / sum-of-daughters fibroblast in the same n_tx bin. Only
# the three concrete variants participate; the permutation variants keep just a
# per-cell mean over draws (with a modal label), so there is no per-draw typing to
# bin apples-to-apples and they are dropped.
#
# Pooling is **raw** — the per-dataset panels are the n_tx-stratified bars above — and
# within each (cell type, n_tx bin) box the pooled values are then normalized by
# the pooled `mm_parent` median, so the parent sits at ~1.0 in every box. A cell
# type is drawn iff **≥3 datasets** each contribute **≥50 cells** of that type in
# at least one of the three variants. Same pure-reader contract as the rest of the
# script: reads the `split_cell_metrics` parquet (the one the stacks above
# use), populates no cache.

# %%
# Pool every dataset's split-cell metrics into one population. Cache-gated:
# datasets without a metrics parquet are dropped with a warning. Adds marker_frac
# (= marker_tx / total_tx, the marker-enrichment value col) and n_tx_bin. No
# recompute — this is the same parquet the stacks above read.
POOLED, POOLED_DATASETS = scm.pool_metrics(DATASETS, load_metrics)
if POOLED is None:
    print("No datasets cached; run `ebbf-analysis split-cells` first.")
else:
    print(f"Pooled {len(POOLED):,} cells from {len(POOLED_DATASETS)} datasets:")
    print(f"  {POOLED_DATASETS}")

# %%
# Cell types kept as rows: present (>=50 cells in any of mm_parent /
# sum_of_daughters / daughter) in >=3 datasets. Ordered by pooled daughter
# abundance; POOLED_N_DATASETS gives the dataset count behind the gate (shown
# as the row-label n=).
POOLED_CELL_TYPES, POOLED_N_DATASETS = scm.qualifying_cell_types(
    POOLED, min_datasets=3)
print(f"{len(POOLED_CELL_TYPES)} cell types pass the >=3-dataset gate:")
for ct in POOLED_CELL_TYPES:
    print(f"  {ct:30s} {int(POOLED_N_DATASETS.get(ct, 0))} datasets")

# %%
# Four figures (one per metric), each the same total height / point-based fonts
# as every other stack (fixed-total-height layout; saved with bbox_inches=None
# via _save — no tight layout, no per-figure re-cropping). Row-label n= reports
# the number of datasets each cell type appears in. Bracket direction is per
# metric from the Style registry: entropy / enrichment / ratio test daughter <
# null (lower is better); marker_enrichment tests daughter > null.
for metric_key in ("entropy", "enrichment", "ratio"):
    fig = scm.stack_celltype_ntx_bars(
        POOLED, metric_key, POOLED_CELL_TYPES, n_datasets=POOLED_N_DATASETS)
    if fig is not None:
        _save(fig,
              f"stack_pooled_celltype_by_n_tx_{metric_key}_all_cancers")
        show_figures()

# %% [markdown]
# ## Pooled cell-type × n_tx Δ heatmaps, one heatmap per metric (Supp. Fig. 7)
#
# An alternate rendering of the pooled cell-type stacks. Instead of a bar
# panel per cell type, each **(cell type, n_tx bin)** box is collapsed to a single
# parent-vs-daughter **Δ**, laid out as a heatmap — rows = cell types (same
# ≥3-dataset gate and daughter-abundance order as the stacks), columns = n_tx bins.
# **One figure per metric.**
#
# Δ is oriented from the metric's `higher_is_better` so **positive = EBB&Flow
# daughter is better**: `parent − daughter` for entropy / enrichment / ratio
# (lower-is-better), `daughter − parent` for marker enrichment. Each side is
# first reduced to one mean per dataset; Δ is the difference of the two
# across-dataset means (an unpaired contrast that weights datasets equally). A
# `(cell type, n_tx bin, dataset)` box must clear `min_cells_per_box` (30) to
# contribute to its side; a cell is drawn only where **≥2 datasets** contribute
# to each side (`min_datasets_per_cell=2`).
#
# Colour is keyed to the variant palette (parent red ↔ daughter purple), so a
# purple cell means the daughter is better there; the scale is symmetric about
# 0. Significance stars are off (`show_stars=False`). Same pure-reader contract
# as the rest of the script: reads `POOLED` (the `split_cell_metrics` parquet
# the stacks above use), populates no cache. These
# are single-axes figures sized by row count, so they sit outside the shared
# `FIG_TOTAL_H_IN` family; `_save`'s `bbox_inches=None` still applies.

# %%
# One figure per metric. Rows/order from the pooled-stack gate (POOLED_CELL_TYPES);
# cell = difference of the across-dataset parent and daughter means, oriented so
# + = daughter better; drawn where >=2 datasets contribute to each side.
for metric_key in ("entropy", "enrichment", "ratio", "marker_enrichment"):
    out = scm.celltype_ntx_delta_heatmap(
        POOLED, metric_key, POOLED_CELL_TYPES, panel_w=5.4,
        matrix_kwargs=dict(min_datasets_per_cell=2), 
        show_stars=False, 
        show_support=True)
    if out is not None:
        fig, dm = out
        _save(fig,
              f"heatmap_pooled_celltype_delta_{metric_key}_all_cancers")
        show_figures()
