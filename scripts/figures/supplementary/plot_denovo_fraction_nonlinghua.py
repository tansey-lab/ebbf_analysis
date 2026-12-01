# %% [markdown]
# # De novo vs nucleus-anchored cell fraction (cohorts other than the lung cohort)
#
# A single bar figure across every dataset **except** the lung adenocarcinoma progression
# cohort — SPATCH (Xenium + CosMx), public 10x, public CosMx, and public MERFISH.
# For each dataset it shows the partition of EBB&Flow cells into
# **nucleus-anchored** (`cell_category == 'nucleus_anchored'`) and **de novo**
# (`cell_category != 'nucleus_anchored'`), as stacked fractions summing to 1.
#
# Anchored cells are always kept. De novo cells are gated by a transcript
# cutoff, and the figure is rendered once per **cutoff strategy** (`CUTOFFS`):
#
# - **Fixed floor** — `n_tx >= DENOVO_MIN_NTX` (50), the current operating point.
# - **Anchored percentile** — per dataset, `n_tx >=` the *q*-th percentile of the
#   nucleus-anchored cells' `n_tx`, for *q* in `ANCHORED_PCTS` (5, 10, …, 30).
#   The cutoff therefore adapts to each dataset's transcript budget (CosMx WTx
#   and Xenium 5K cells carry very different loads).
#
# > **Conventions.** The platform taxonomy (`cancer2platform` / `PLATFORM_ORDER`:
# > Xenium 5K, CosMx 6K, CosMx WTx, MERFISH 2.0, Atera), `PLATFORM_COLORS`, the
# > background-band + bracket-strip platform axis, and the dataset labels
# > (`DATASET_LABEL_OVERRIDES` / `prettify_cancer`) are copied from
# > `figure_1_all_cancers.py`, so this panel reads identically to the Fig. 2
# > benchmark panels. rcParams and font chain also match. Keep the copied block
# > in sync with that script.

# %% [markdown]
# ## Setup

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, save, show_figures, tables_dir
configure()
from ebbf_analysis.cells import is_anchored as _is_anchored

# %%
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D

from ebbf_analysis.io import load_adata
from ebbf_analysis.registry import (SPATCH_CANCERS, LINGHUA_CANCERS, SPATCH_COSMX_CANCERS, PUBLIC_10x_CANCERS, PUBLIC_COSMX_CANCERS, PUBLIC_MERFISH_CANCERS, ALL_CANCERS)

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

# %% [markdown]
# ## §0 Config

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

# -----------------------------------------------------------------------------
# De novo gating strategies. Anchored cells are always kept; a de novo cell
# counts only if n_tx >= the strategy's threshold (>=, matching
# the de novo floor used by the analyses).
#   ('fixed', N) -> absolute floor of N transcripts, same for every dataset
#   ('pct',   q) -> per-dataset q-th percentile (np.percentile, linear interp)
#                   of the nucleus-anchored cells' n_tx
# -----------------------------------------------------------------------------
DENOVO_MIN_NTX = 50
ANCHORED_PCTS = (5, 10, 15, 20, 25, 30)
CUTOFFS = [('fixed', DENOVO_MIN_NTX)] + [('pct', q) for q in ANCHORED_PCTS]

def cutoff_key(kind, val):
    """Short id used in filenames and table columns: floor50, p05, p10, ..."""
    return f"floor{val}" if kind == 'fixed' else f"p{val:02d}"

def cutoff_desc(kind, val):
    """Human-readable description for printouts and the figure note."""
    if kind == 'fixed':
        return f"n_tx \u2265 {val}"
    return f"n_tx \u2265 P{val} of anchored"

CUTOFF_KEYS = [cutoff_key(k, v) for k, v in CUTOFFS]
print("Cutoff strategies: " + ", ".join(CUTOFF_KEYS))

# Brand purple = de novo; muted grey = nucleus-anchored.
DENOVO_COLOR = '#534AB7'
ANCHORED_COLOR = '#B8B8C4'

FIGDIR = Path(tables_dir("plot_denovo_fraction_nonlinghua"))
FIGDIR.mkdir(parents=True, exist_ok=True)
def _save(fig, name):
    save(fig, f'{name}', bbox_inches='tight', dpi=300)
    print(f"  {FIGDIR}/{name}.{{pdf,png}}")

# %% [markdown]
# ## §1 Platform axis + dataset labels (from `figure_1_all_cancers.py`)
#
# Copy of the platform taxonomy, colors, label table, and band/bracket
# helpers. The partition is validated against the full `ALL_CANCERS` (the lung cohort
# included, on Xenium 5K) so a new cancer in the registry fails loudly here exactly
# as it does in figure_1; the lung cohort is only dropped afterwards, from `DATASETS`.

# %%
# =============================================================================
# Platform (technology) taxonomy -- copied from figure_1_all_cancers.py
# =============================================================================
PLATFORM_XENIUM_5K = "xenium_5k"
PLATFORM_COSMX_6K  = "cosmx_6k"
PLATFORM_COSMX_WTX = "cosmx_wtx"
PLATFORM_MERFISH_2 = "merfish_2"
PLATFORM_ATERA     = "atera"

PLATFORM_ORDER = (
    PLATFORM_XENIUM_5K,
    PLATFORM_COSMX_6K,
    PLATFORM_COSMX_WTX,
    PLATFORM_MERFISH_2,
    PLATFORM_ATERA,
)

_PLATFORM_MEMBERS = {
    PLATFORM_XENIUM_5K: set(SPATCH_CANCERS) | set(LINGHUA_CANCERS) | {"cervical_xenium"},
    PLATFORM_COSMX_6K:  set(SPATCH_COSMX_CANCERS),
    PLATFORM_COSMX_WTX: set(PUBLIC_COSMX_CANCERS),
    PLATFORM_MERFISH_2: set(PUBLIC_MERFISH_CANCERS),
    PLATFORM_ATERA:     {"cervical_atera"},
}

_CANCER_PLATFORM = {}
_dupes = []
for _plat, _members in _PLATFORM_MEMBERS.items():
    for _c in _members:
        if _c in _CANCER_PLATFORM:
            _dupes.append(_c)
        _CANCER_PLATFORM[_c] = _plat
if _dupes:
    raise ValueError(f"cancer(s) assigned to >1 platform: {sorted(set(_dupes))}")
_unmapped = [c for c in ALL_CANCERS if c not in _CANCER_PLATFORM]
if _unmapped:
    raise ValueError(
        f"No platform mapping for {_unmapped}. Add them to _PLATFORM_MEMBERS "
        f"(and, if a new public_10x cancer, name it explicitly)."
    )


def cancer2platform(cancer: str) -> str:
    """Fine-grained platform label for a cancer (see PLATFORM_ORDER)."""
    try:
        return _CANCER_PLATFORM[cancer]
    except KeyError:
        raise ValueError(
            f"No platform mapping for cancer={cancer!r}. "
            f"Add it to _PLATFORM_MEMBERS in this cell."
        )


def sort_cancers_by_platform(cancers, platform_order=PLATFORM_ORDER):
    """Stable-sort cancers so same-platform entries are contiguous, in
    PLATFORM_ORDER. Within a platform block the original relative order is
    preserved (so the ALL_CANCERS ordering carries through)."""
    rank = {p: i for i, p in enumerate(platform_order)}
    return sorted(cancers, key=lambda c: rank.get(cancer2platform(c), len(rank)))


# -----------------------------------------------------------------------------
# Cohort: everything except the lung cohort, platform-sorted (same order as the
# Fig. 2 benchmark panels).
# -----------------------------------------------------------------------------
DATASETS = sort_cancers_by_platform(
    [c for c in ALL_CANCERS if c not in set(LINGHUA_CANCERS)])

# -----------------------------------------------------------------------------
# Dataset labels -- copied from figure_1_all_cancers.py.
# Tumors get TCGA-style codes (or ccRCC); the same tumor on multiple platforms
# shares a label (the bracket strip disambiguates the assay). pancreas_cosmx is
# NORMAL pancreas, so it keeps a tissue label -- do not "correct" to PAAD/PDAC.
# -----------------------------------------------------------------------------
TECH_SUFFIXES = ('_cosmx', '_atera', '_xenium', '_merfish')

DATASET_LABEL_OVERRIDES = {
    # --- Xenium 5K ---
    "coad":            "COAD",
    "hcc":             "HCC",
    "ov":              "OV",
    "cervical_xenium": "CESC",
    # --- CosMx 6K ---
    "coad_cosmx":      "COAD",
    "hcc_cosmx":       "HCC",
    "ov_cosmx":        "OV",
    # --- CosMx WTx ---
    "breast_cosmx":    "BRCA",
    "kidney_cosmx":    "ccRCC",
    "pancreas_cosmx":  "Pancreas",
    # --- MERFISH 2.0 ---
    "breast_merfish":  "BRCA",
    "colon_merfish":   "COAD",
    # --- Atera ---
    "cervical_atera":  "CESC",
}

def prettify_cancer(code):
    """Publication-ready label for a cancer dataset code (see figure_1)."""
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

DATASET_LABELS = {c: prettify_cancer(c) for c in DATASETS}

# -----------------------------------------------------------------------------
# Platform colors / display names / band geometry -- copied from figure_1.
# -----------------------------------------------------------------------------
PLATFORM_COLORS = {
    PLATFORM_XENIUM_5K: "#1b9e9c",
    PLATFORM_COSMX_6K:  "#e6ab02",
    PLATFORM_COSMX_WTX: "#d95f02",
    PLATFORM_MERFISH_2: "#e7298a",
    PLATFORM_ATERA:     "#66a61e",
}
PLATFORM_DISPLAY_NAMES = {
    PLATFORM_XENIUM_5K: "Xenium 5K",
    PLATFORM_COSMX_6K:  "CosMx 6K",
    PLATFORM_COSMX_WTX: "CosMx WTx",
    PLATFORM_MERFISH_2: "MERFISH 2.0",
    PLATFORM_ATERA:     "Atera",
}
TECH_BAND_ALPHA = 0.10
TECH_BLOCK_GAP_SCALE = 1.25
DATASET_STEP = 1.28
OUTER_PAD = 0.12
TICK_LABEL_PAD_PT = 8


def _technology_blocks(datasets_order):
    """Group a dataset order list into contiguous platform runs."""
    blocks = []
    cur_tech, cur_block = None, []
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


def _draw_technology_bands(ax, x_centers, datasets_order,
                            band_alpha=TECH_BAND_ALPHA,
                            draw_bracket=True,
                            bracket_thickness_pt=3.0,
                            bracket_label_pad_pt=2.5,
                            tick_label_clearance_pt=4.0):
    """Render the platform-band background and labeled bracket strip.
    The bracket is placed by measuring the rendered rotated tick labels."""
    x_centers = np.asarray(x_centers, dtype=float)
    blocks = _technology_blocks(datasets_order)
    n_total = len(datasets_order)

    # --- background bands ------------------------------------------------
    ymin, ymax = ax.get_ylim()
    cursor = 0
    for tech, block_datasets in blocks:
        block_size = len(block_datasets)
        block_centers = x_centers[cursor:cursor + block_size]
        if block_size > 1:
            inner_step = float(np.diff(block_centers).mean())
        elif n_total > 1:
            inner_step = float(np.diff(x_centers).mean())
        else:
            inner_step = 1.0
        left = block_centers[0] - inner_step / 2
        right = block_centers[-1] + inner_step / 2
        ax.axvspan(left, right, facecolor=PLATFORM_COLORS[tech],
                   alpha=band_alpha, zorder=0, lw=0)
        cursor += block_size
    ax.set_ylim(ymin, ymax)

    # --- bracket strip + label -------------------------------------------
    if not draw_bracket:
        return

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_y_displays = []
    for tick_label in ax.get_xticklabels():
        if not tick_label.get_visible():
            continue
        bbox = tick_label.get_window_extent(renderer=renderer)
        label_y_displays.append(bbox.y0)
    if label_y_displays:
        lowest_label_y_display = min(label_y_displays)
    else:
        lowest_label_y_display = ax.transAxes.transform((0.5, 0.0))[1]

    pt_to_px = fig.dpi / 72.0
    clearance_px = tick_label_clearance_pt * pt_to_px
    label_pad_px = bracket_label_pad_pt * pt_to_px
    bracket_lw_px = bracket_thickness_pt * pt_to_px

    bracket_y_display = lowest_label_y_display - clearance_px - bracket_lw_px / 2
    label_y_display = bracket_y_display - bracket_lw_px / 2 - label_pad_px

    inv = ax.transData.inverted()
    bracket_y_data = inv.transform((0, bracket_y_display))[1]
    label_y_data = inv.transform((0, label_y_display))[1]

    cursor = 0
    for tech, block_datasets in blocks:
        block_size = len(block_datasets)
        block_centers = x_centers[cursor:cursor + block_size]
        if block_size > 1:
            inner_step = float(np.diff(block_centers).mean())
        elif len(x_centers) > 1:
            inner_step = float(np.diff(x_centers).mean())
        else:
            inner_step = 1.0
        left = block_centers[0] - inner_step * 0.35
        right = block_centers[-1] + inner_step * 0.35
        ax.plot([left, right], [bracket_y_data, bracket_y_data],
                color=PLATFORM_COLORS[tech], lw=bracket_thickness_pt,
                solid_capstyle='butt', clip_on=False, zorder=5)
        ax.text((left + right) / 2, label_y_data,
                PLATFORM_DISPLAY_NAMES[tech],
                ha='center', va='top',
                color=PLATFORM_COLORS[tech], fontsize=7.5, fontweight='bold',
                clip_on=False)
        cursor += block_size


def _x_positions_with_tech_gaps(datasets_order, base_step=1.0,
                                 tech_gap_scale=TECH_BLOCK_GAP_SCALE):
    """x-positions with enlarged gaps between platform blocks."""
    positions = []
    x = 0.0
    prev_tech = None
    for ds in datasets_order:
        tech = cancer2platform(ds)
        if prev_tech is None:
            positions.append(x)
        elif tech != prev_tech:
            x += base_step * tech_gap_scale
            positions.append(x)
        else:
            x += base_step
            positions.append(x)
        prev_tech = tech
    return np.asarray(positions, dtype=float)


print(f"{len(DATASETS)} datasets (Linghua excluded):")
for _p, _blk in _technology_blocks(DATASETS):
    print(f"  {PLATFORM_DISPLAY_NAMES[_p]:>11}: "
          + ", ".join(f"{DATASET_LABELS[c]} ({c})" for c in _blk))

# %% [markdown]
# ## §2 Count anchored vs de novo per dataset, for every cutoff
#
# Each dataset is loaded **once** with `load_adata(..., restrict_to_anchored=False)`;
# all cutoff strategies are then evaluated on the same `obs`. Anchored cells are
# `cell_category == 'nucleus_anchored'` (always kept); de novo cells are everything else,
# kept when `n_tx >=` the strategy's threshold. Percentile thresholds are computed
# per dataset from the anchored cells only.
#
# The result is a long frame `frac_df` with one row per (dataset, cutoff), keyed
# by raw dataset code (display labels repeat across platforms).

# %%
# =============================================================================
# Load once per dataset, evaluate every cutoff strategy
# =============================================================================
rows, missing = [], []
for cancer in DATASETS:
    try:
        adata = load_adata(cancer=cancer, method=EBB_METHOD,
                           version=HEADLINE_VERSION,
                           restrict_to_anchored=False)
    except (FileNotFoundError, ValueError) as e:
        print(f"  [skip] {cancer}: {type(e).__name__}: {e}")
        missing.append(cancer); continue

    obs = adata.obs
    is_anchored = _is_anchored(obs['cell_category'])
    n_tx = obs['n_tx'].to_numpy()
    n_anchored = int(is_anchored.sum())
    if n_anchored == 0:
        # Percentile cutoffs are undefined without anchored cells.
        print(f"  [skip] {cancer}: no anchored cells")
        missing.append(cancer); continue
    anchored_ntx = n_tx[is_anchored]
    denovo_ntx = n_tx[~is_anchored]

    platform = cancer2platform(cancer)
    for kind, val in CUTOFFS:
        thr = (float(val) if kind == 'fixed'
               else float(np.percentile(anchored_ntx, val)))
        n_denovo = int((denovo_ntx >= thr).sum())
        n_tot = n_anchored + n_denovo
        rows.append({
            'cutoff': cutoff_key(kind, val),
            'platform': PLATFORM_DISPLAY_NAMES[platform],
            'cancer': cancer,
            'label': DATASET_LABELS[cancer],
            'threshold': thr,
            'n_anchored': n_anchored,
            'n_denovo': n_denovo,
            'n_denovo_ungated': int(denovo_ntx.size),
            'n_total': n_tot,
            'frac_anchored': n_anchored / n_tot,
            'frac_denovo': n_denovo / n_tot,
        })
    print(f"  {PLATFORM_DISPLAY_NAMES[platform]:>11} {DATASET_LABELS[cancer]:>8} "
          f"({cancer:>15}): {n_anchored:>8,} anchored | "
          f"{denovo_ntx.size:>8,} de novo before gating")

frac_df = pd.DataFrame(rows)
_loaded = frac_df['cancer'].unique()
print(f"\nLoaded {len(_loaded)}/{len(DATASETS)} datasets"
      + (f"; skipped {len(missing)}: {', '.join(missing)}" if missing else ''))

# ---- side-by-side summaries across strategies ----
def _pivot(col, fmt):
    p = (frac_df.pivot(index='cancer', columns='cutoff', values=col)
         .reindex(index=[c for c in DATASETS if c in set(_loaded)],
                  columns=CUTOFF_KEYS))
    p.index = [f"{DATASET_LABELS[c]} ({PLATFORM_DISPLAY_NAMES[cancer2platform(c)]})"
               for c in p.index]
    return p.map(fmt.format)

print("\nTranscript threshold applied to de novo cells (tx):")
print(_pivot('threshold', '{:.1f}').to_string())
print("\nDe novo share of cells:")
print(_pivot('frac_denovo', '{:.3f}').to_string())

# %% [markdown]
# ## §3 Figures: stacked anchored / de novo fraction, one per cutoff
#
# Same x-axis machinery as the Fig. 2 benchmark bars: platform-gapped
# x-positions, tinted platform bands behind the bars, and a colored, labeled
# bracket strip below the rotated dataset labels. The y-range is extended a
# little above 1 so the de novo share annotations sit inside their platform band.
# The cutoff strategy is noted under the legend, since otherwise only the
# filename distinguishes the versions. One figure is saved per strategy:
# `fig_denovo_fraction_nonlinghua_<cutoff>.{pdf,png}`.

# %%
# =============================================================================
# Stacked bar: nucleus-anchored vs de novo fraction, platform axis
# =============================================================================
def plot_denovo_fraction(sub, kind, val):
    """One stacked-bar panel for a single cutoff strategy. `sub` is the slice
    of frac_df for that strategy (one row per dataset)."""
    plot_order = [c for c in DATASETS if c in set(sub['cancer'])]
    plot_df = sub.set_index('cancer').loc[plot_order].reset_index()
    x = _x_positions_with_tech_gaps(plot_order, base_step=DATASET_STEP)
    f_anch = plot_df['frac_anchored'].to_numpy()
    f_deno = plot_df['frac_denovo'].to_numpy()

    _W = 0.74
    _fig_w = max(5.5, 0.42 * len(plot_order) + 1.6)
    fig, ax = plt.subplots(figsize=(_fig_w, 3.0))

    ax.bar(x, f_anch, _W, color=ANCHORED_COLOR, edgecolor='white',
           linewidth=0.5, label='Nucleus-anchored', zorder=3)
    ax.bar(x, f_deno, _W, bottom=f_anch, color=DENOVO_COLOR,
           edgecolor='white', linewidth=0.5, label='De novo', zorder=3)

    # De novo share annotated above each bar.
    for xi, fd in zip(x, f_deno):
        ax.text(xi, 1.012, f"{fd:.2f}", ha='center', va='bottom',
                fontsize=6.0, color=DENOVO_COLOR, fontweight='medium',
                zorder=4)

    ax.set_ylim(0, 1.075)
    ax.set_xlim(x[0] - _W / 2 - OUTER_PAD, x[-1] + _W / 2 + OUTER_PAD)
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[c] for c in plot_order],
                       rotation=35, ha='center', rotation_mode='anchor')
    ax.tick_params(axis='x', length=0, pad=TICK_LABEL_PAD_PT)
    ax.set_ylabel('Fraction of cells')
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_bounds(0, 1.0)

    # Platform bands + bracket strip, drawn AFTER tick setup so the bracket
    # can measure the rendered tick-label extents (same order as figure_1).
    _draw_technology_bands(ax, x, plot_order)

    # Legend outside on the right: the stacked bars fill the axes, and the
    # space below holds the platform bracket strip. De novo first = top of
    # stack. The cutoff strategy is noted beneath it.
    handles = [
        Line2D([0], [0], marker='s', linestyle='None', markersize=8,
               markerfacecolor=DENOVO_COLOR, markeredgecolor='white',
               label='De novo'),
        Line2D([0], [0], marker='s', linestyle='None', markersize=8,
               markerfacecolor=ANCHORED_COLOR, markeredgecolor='white',
               label='Nucleus-anchored'),
    ]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 0.93),
              frameon=False, fontsize=7.5, handletextpad=0.4,
              borderaxespad=0.0)
    ax.text(1.02, 0.66, "De novo kept if\n" + cutoff_desc(kind, val),
            transform=ax.transAxes, ha='left', va='top', fontsize=7,
            color='0.35', linespacing=1.3)

    fig.tight_layout()
    return fig


for kind, val in CUTOFFS:
    key = cutoff_key(kind, val)
    sub = frac_df[frac_df['cutoff'] == key]
    print(f"\n[{key}] {cutoff_desc(kind, val)}")
    fig = plot_denovo_fraction(sub, kind, val)
    attach_data(fig, sub, 'per_dataset')
    _save(fig, f'fig_denovo_fraction_nonlinghua_{key}')
    show_figures()

    # ---- per-platform mean de novo share (PLATFORM_ORDER) ----
    _plat_order = [PLATFORM_DISPLAY_NAMES[p] for p in PLATFORM_ORDER]
    print(sub.groupby('platform')['frac_denovo']
          .agg(['mean', 'std', 'count'])
          .reindex([p for p in _plat_order if p in set(sub['platform'])])
          .round(3).to_string())
