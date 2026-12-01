# %% [markdown]
# # De novo cell fraction per sample (lung cohort)
#
# A compact main-paper panel. For each lung-cohort cancer it shows the share of
# EBB&Flow cells that are **de novo** (not nucleus-anchored); the nucleus-anchored
# share is the complement.
#
# The panel is sized to sit beside the per-cell-type composition scatter, and its
# x-axis matches that panel's "De novo share of cells" axis so the two read on one
# scale.
#
# De novo cells are gated at the operating floor `DENOVO_MIN_NTX = 50` transcripts
# (anchored cells are kept regardless of load); the bars therefore report the de
# novo share *at the floor the other de novo panels use*.
#
# > Conventions (rcParams, font chain, stage ordering, save helper, brand purple)
# > match `plot_denovo_transcript_budget_linghua.py`.

# %% [markdown]
# ## Setup

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import (attach_data, page_pt, page_type, panel_canvas, save,
                                   show_figures, tables_dir)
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

from ebbf_analysis.io import load_adata
from ebbf_analysis.registry import LINGHUA_CANCERS

# Font fallback chain identical to `plot_denovo_transcript_budget_linghua.py` so
# the figures typeset with matching metrics.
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

# Operating floor: de novo cells must carry >= this many transcripts to count.
DENOVO_MIN_NTX = 50

# Sample ordering AAH -> AIS -> LUAD (progression axis explicit).
_STAGE_RANK = {'AAH': 0, 'AIS': 1, 'LUAD': 2}
def _stage_of(cancer):
    for s, r in _STAGE_RANK.items():
        if cancer.endswith(s):
            return r
    return len(_STAGE_RANK)
CANCERS = sorted(LINGHUA_CANCERS, key=_stage_of)

# Brand purple = de novo.
DENOVO_COLOR = '#534AB7'

FIGDIR = Path(tables_dir("plot_denovo_fraction_linghua"))
FIGDIR.mkdir(parents=True, exist_ok=True)

print(f"Cohort ({len(CANCERS)} samples, AAH->AIS->LUAD): " + ", ".join(CANCERS))

# %% [markdown]
# ## Count anchored vs de novo per cancer
#
# `load_adata` returns the full EBB&Flow AnnData per cancer. Anchored cells are
# `obs['cell_category'] == 'nucleus_anchored'` (kept regardless of `n_tx`); de novo cells
# are everything else, gated at `n_tx >= DENOVO_MIN_NTX`.

# %%
# =============================================================================
# Load + count
# =============================================================================
rows, missing = [], []
for cancer in CANCERS:
    try:
        adata = load_adata(cancer=cancer, method=EBB_METHOD,
                           version=HEADLINE_VERSION, restrict_to_anchored=False)
    except (FileNotFoundError, ValueError) as e:
        print(f"  [skip] {cancer}: {type(e).__name__}: {e}")
        missing.append(cancer); continue

    obs = adata.obs
    is_anchored = _is_anchored(obs['cell_category'])
    n_tx = obs['n_tx'].to_numpy()

    n_anchored = int(is_anchored.sum())
    n_denovo = int((~is_anchored & (n_tx >= DENOVO_MIN_NTX)).sum())
    n_tot = n_anchored + n_denovo

    rows.append({
        'cancer': cancer,
        'stage': next((s for s in _STAGE_RANK if cancer.endswith(s)), 'NA'),
        'n_anchored': n_anchored,
        'n_denovo': n_denovo,
        'n_total': n_tot,
        'frac_anchored': n_anchored / n_tot if n_tot else np.nan,
        'frac_denovo': n_denovo / n_tot if n_tot else np.nan,
    })
    print(f"  {cancer:>11}: {n_anchored:>8,} anchored | "
          f"{n_denovo:>8,} de novo (>= {DENOVO_MIN_NTX} tx) | "
          f"de novo share {n_denovo / n_tot:.3f}")

frac_df = pd.DataFrame(rows)
frac_df = frac_df.set_index('cancer').reindex(
    [c for c in CANCERS if c not in missing]).reset_index()
print(f"\nLoaded {len(frac_df)}/{len(CANCERS)} samples")

# %% [markdown]
# ## Figure: de novo share per cancer

# %%
# Panel geometry: final printed size (inches), so no rescaling when compositing.
# Height should match the composition scatter it sits beside.
# Exact size (w, h in pt) of the panel in figure_3, and the scale of the native
# canvas it is drawn on: inside page_type(scale) its tick labels, axis labels and
# legends print at TYPE_PT (ebbf_analysis.figures.output).
PANEL_BOX_PT, PANEL_SCALE = (129, 140), 1.12
# x-axis matches the composition scatter's 'De novo share of cells' axis.
XLIM = (0.0, 0.7)
XTICK_STEP = 0.2
BAR_HEIGHT = 0.72
STAGE_GAP = 0.6  # extra vertical space (in bar units) between AAH / AIS / LUAD


# =============================================================================
# Horizontal bars: de novo share per cancer, grouped by stage
# =============================================================================
labels = frac_df['cancer'].tolist()
stages = frac_df['stage'].tolist()
f_deno = frac_df['frac_denovo'].to_numpy()

# Bar positions top-to-bottom, with a gap wherever the stage changes.
y = np.arange(len(labels), dtype=float)
y += STAGE_GAP * np.cumsum([0] + [s != p for p, s in zip(stages, stages[1:])])

with page_type(PANEL_SCALE):
    fig, ax = plt.subplots(figsize=panel_canvas(PANEL_BOX_PT, PANEL_SCALE))
    ax.barh(y, f_deno, BAR_HEIGHT, color=DENOVO_COLOR, zorder=3)

    # De novo share annotated at the end of each bar.
    for yi, fd in zip(y, f_deno):
        ax.text(fd + 0.01, yi, f"{fd:.2f}", ha='left', va='center', fontsize=6,
                color=DENOVO_COLOR)

    ax.set_xlim(*XLIM)
    ax.set_xticks(np.arange(XLIM[0], XLIM[1] + 1e-9, XTICK_STEP))
    ax.set_xlabel('De novo share of cells')
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(y[-1] + 0.6, y[0] - 0.6)  # first sample at top
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='y', length=0)

    fig.tight_layout()
    attach_data(fig, frac_df, 'per_sample')
    save(fig, f'fig_denovo_fraction_floor{DENOVO_MIN_NTX}', size_pt=PANEL_BOX_PT, dpi=300)
show_figures()

# ---- compact table ----
print(f"\nAnchored / de novo partition per cancer (floor = {DENOVO_MIN_NTX} tx):")
_t = frac_df.copy()
for c in ['frac_anchored', 'frac_denovo']:
    _t[c] = _t[c].map(lambda v: f"{v:.3f}")
print(_t[['cancer', 'n_total', 'n_anchored', 'n_denovo',
          'frac_anchored', 'frac_denovo']].to_string(index=False))
