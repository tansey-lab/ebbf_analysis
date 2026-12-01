"""Row-per-dataset ("small multiples") versions of the single-dataset split-cell
figures of scripts/figures/figure_2/figure_2.py. Each single-dataset Fig. 3 panel
becomes one *row* in a stacked figure spanning the whole cohort, preserving the full
within-dataset structure --- every n_tx bin / cell type, all four variants, and every
per-comparison significance test.

Pure reader
-----------
Every loader is gated on the sibling ``is_cached_*`` probe; a dataset whose cache is
absent is dropped from the stack with a warning rather than triggering a recompute.
Run the analyses (``ebbf-analysis split-cells`` etc.) first.

Fidelity to figure_2.py
-----------------------
The per-dataset drawing logic is the single-dataset panels' with only the figure
scaffolding (``fig, ax = subplots``, saving, legend placement, per-panel titles) lifted
out so it draws into a caller-provided ``Axes``. The statistics, normalization, colours,
bar geometry and bracket placement are unchanged, so a single row of a stack is the
same analysis as the corresponding single-dataset panel.

    single-dataset panel        -> stack driver
    -------------------------------------------------------
    (4b) n_tx bars              -> stack_ntx_bars
    (6b) marker_frac            -> stack_marker_frac
    (12) geometry ratio         -> stack_geometry_ratio
    (4)  neighbour consistency  -> stack_neighbor_consistency

Wiring
------
The drivers take the cohort taxonomy (``datasets``, ``dataset_labels``,
``platform_of``, ``platform_colors``) as *arguments* rather than importing it, so the
figure scripts pass the taxonomy they already define (as in figure_1_all_cancers.py).
They also take a ``load_*`` callable so the caller controls caching / recompute policy;
thin cache-gated defaults are provided in the ``loaders`` section.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

from ebbf_analysis.figures.output import attach_data


# =============================================================================
# Style / config  (defaults identical to figure_2.py)
# =============================================================================
@dataclass
class Style:
    # Variant taxonomy + palette (split-cell metrics sections).
    variants: Sequence[str] = ("mm_parent", "sum_of_daughters",
                               "daughter_perm_mean", "daughter")
    reference_variant: str = "daughter"
    variant_colors: dict = field(default_factory=lambda: {
        "daughter":           "#9467bd",
        "daughter_perm_mean": "#7f7f7f",
        "sum_of_daughters":   "#ff7f0e",
        "mm_parent":          "#d62728",
    })
    variant_labels: dict = field(default_factory=lambda: {
        "daughter":           "EBB&Flow split",
        "daughter_perm_mean": "EBB&Flow split + permutation",
        "sum_of_daughters":   "EBB&Flow split + re-merged",
        "mm_parent":          "Platform segmentation original",
    })

    # n_tx bins.
    n_tx_bin_edges: Sequence[float] = (0, 250, 500, 1000, 1500, np.inf)
    n_tx_bin_labels: Sequence[str] = (
        "<250", "250\u2013499", "500\u2013999", "1000\u20131499", "\u22651500")

    # Cell-count floors.
    min_cells_per_box: int = 30
    min_cells_per_celltype: int = 50

    # Metric registry. entropy / enrichment / ratio are lower-is-better;
    # marker_enrichment (marker_tx / total_tx) is higher-is-better, so its
    # daughter-vs-null Mann-Whitney flips to the 'greater' tail. value_col
    # 'marker_frac' is derived on the fly from marker_tx / total_tx (the
    # metrics parquet stores the operands, not the ratio); pool_metrics
    # attaches the column.
    split_metrics: dict = field(default_factory=lambda: {
        "entropy":    {"value_col": "entropy",    "higher_is_better": False,
                       "title": "cell type uncertainty"},
        "enrichment": {"value_col": "enrichment", "higher_is_better": False,
                       "title": "contamination enrichment"},
        "ratio":      {"value_col": "ratio",      "higher_is_better": False,
                       "title": "contamination-to-marker ratio"},
        "marker_enrichment": {"value_col": "marker_frac", "higher_is_better": True,
                              "title": "marker enrichment"},
    })

    # Geometry split vs not-split.
    split_colors: dict = field(default_factory=lambda: {True: "#9467bd",
                                                        False: "#bdbdbd"})
    split_labels: dict = field(default_factory=lambda: {True: "Split",
                                                        False: "Not split"})

    # Neighbour-consistency bin labels are the module's own ('-' hyphens, not
    # en-dashes) because they come straight out of the cached parquet's
    # ``n_tx_bin`` column (split_embedding.NTX_BIN_LABELS).
    consistency_bin_labels: Sequence[str] = (
        "<250", "250-499", "500-999", "1000-1499", ">=1500")
    consistency_groups_two: Sequence[tuple] = (
        ("Platform segmentation original", "MM parent",        "#d62728"),
        ("EBB&Flow split",                 "EBB&Flow daughter", "#9467bd"),
    )

    bootstrap_n: int = 1000


DEFAULT = Style()


# =============================================================================
# Shared statistical helpers  (as in figure_2.py)
# =============================================================================
def _mannwhitney(values_a, values_b, alternative="less"):
    a = np.asarray(values_a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(values_b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return len(a), len(b), np.nan
    try:
        res = stats.mannwhitneyu(a, b, alternative=alternative)
        return len(a), len(b), float(res.pvalue)
    except ValueError:
        return len(a), len(b), np.nan


def _p_to_stars(p):
    if pd.isna(p):
        return "ns", "tab:gray"
    if p < 1e-4:      return "****", "black"
    if p < 1e-3:      return "***",  "black"
    if p < 1e-2:      return "**",   "black"
    if p < 5e-2:      return "*",    "black"
    if p > 1 - 1e-4:  return "****", "red"
    if p > 1 - 1e-3:  return "***",  "red"
    if p > 1 - 1e-2:  return "**",   "red"
    if p > 1 - 5e-2:  return "*",    "red"
    return "ns", "tab:gray"


def _bootstrap_median_ci(values, n_boot=1000, ci=0.95, rng=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    v = np.asarray(values, dtype=float); v = v[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    n = len(v)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        boots[i] = np.median(v[rng.integers(0, n, size=n)])
    lo = float(np.percentile(boots, 100 * (1 - ci) / 2))
    hi = float(np.percentile(boots, 100 * (1 + ci) / 2))
    return float(np.median(v)), lo, hi


def _bootstrap_mean_ci(values, n_boot=1000, ci=0.95, seed=0):
    """Bootstrap mean + percentile CI (matches split_embedding._bootstrap_mean_ci)."""
    v = np.asarray(values, dtype=float); v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    n = len(v)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = v[rng.integers(0, n, size=n)].mean()
    alpha = (1 - ci) / 2
    return (float(v.mean()), float(np.quantile(means, alpha)),
            float(np.quantile(means, 1 - alpha)))


def assign_n_tx_bin(s, style: Style = DEFAULT):
    return pd.cut(s, bins=list(style.n_tx_bin_edges),
                  labels=list(style.n_tx_bin_labels), right=False,
                  include_lowest=True, ordered=True)


def _pt_to_data(ax, fig, y_max, pt):
    """Convert a point offset to a data-unit offset on this Axes' y-axis.

    Same conversion figure_2 uses for bracket geometry; call *after* the
    figure layout is settled (``fig.canvas.draw()``), so ``ax.get_position``
    reflects the final height.
    """
    ax_height_pt = fig.get_size_inches()[1] * 72 * ax.get_position().height
    return (pt / ax_height_pt) * y_max


# =============================================================================
# Panel 1 --- n_tx-stratified bars, per-bin parent-normalized  (Fig. 3a-c)
# =============================================================================
def _ntx_panel_stats(df, metric_key, style: Style, rng):
    """Per-(bin, variant) bootstrap-median stats on per-bin parent-normalized
    values, plus the normalized raw arrays for the Mann-Whitney brackets.
    Faithful copy of ``_per_bin_variant_stats_normalized_bar``.
    """
    meta = style.split_metrics[metric_key]
    value_col = meta["value_col"]
    bins = list(style.n_tx_bin_labels)
    variants = list(style.variants)
    eps = 1e-12

    bin_denominators = {}
    for b in bins:
        v = df[(df["n_tx_bin"] == b)
               & (df["variant"] == "mm_parent")][value_col].dropna().values
        if len(v) < style.min_cells_per_box:
            bin_denominators[b] = np.nan
            continue
        med = float(np.median(v))
        bin_denominators[b] = med if med > eps else np.nan

    stats_dict, raw_values = {}, {}
    for b in bins:
        d = bin_denominators[b]
        if not np.isfinite(d):
            continue
        for variant in variants:
            vals = df[(df["n_tx_bin"] == b)
                      & (df["variant"] == variant)][value_col].dropna().values
            if len(vals) < style.min_cells_per_box:
                continue
            normed = vals / d
            center, lo, hi = _bootstrap_median_ci(
                normed, n_boot=style.bootstrap_n, rng=rng)
            stats_dict[b, variant] = {"center": center, "ci_lo": lo,
                                      "ci_hi": hi, "n": int(len(normed))}
            raw_values[b, variant] = normed
    return stats_dict, raw_values, bin_denominators


def draw_ntx_bars(ax, stats_dict, style: Style, *, y_max,
                  bar_width=0.16, bar_pad=0.03, group_gap=0.40):
    """Bars + CI + parent = 1.0 reference line for one dataset. Returns
    (pos_lookup, x_ticks). No brackets (see ``draw_ntx_brackets``)."""
    bins = list(style.n_tx_bin_labels)
    variants = list(style.variants)
    offset, x_ticks, pos_lookup = 0.0, [], {}
    for b in bins:
        pos_group = []
        for variant in variants:
            x_pos = offset + bar_width
            pos_group.append(x_pos)
            pos_lookup[b, variant] = x_pos
            offset += bar_width + bar_pad
            if (b, variant) not in stats_dict:
                continue
            s = stats_dict[b, variant]
            ax.bar(x_pos, s["center"], width=bar_width,
                   facecolor=style.variant_colors[variant],
                   edgecolor="black", linewidth=0.6, zorder=2)
            ax.errorbar(x_pos, s["center"],
                        yerr=[[s["center"] - s["ci_lo"]],
                              [s["ci_hi"] - s["center"]]],
                        fmt="none", ecolor="black", elinewidth=0.8,
                        capsize=2.0, capthick=0.8, zorder=3)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(bins, rotation=0, ha="center")
    ax.axhline(1.0, color=style.variant_colors["mm_parent"], lw=0.7,
               ls="--", alpha=0.7, zorder=1.5)
    ax.set_ylim(0.0, y_max)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return pos_lookup, x_ticks


def draw_ntx_brackets(ax, fig, stats_dict, raw_values, pos_lookup, style: Style,
                      metric_key, *, y_max, bracket_height_pt=5, step_pt=14,
                      text_pad_pt=3.5, asterisk_drop_pt=2.5, bracket_fontsize=8):
    """Daughter-vs-each-null Mann-Whitney brackets, stacked. Call after layout
    is settled. Same brackets as the Fig. 3a-c bars in figure_2.py."""
    meta = style.split_metrics[metric_key]
    alternative = "less" if not meta["higher_is_better"] else "greater"
    h = _pt_to_data(ax, fig, y_max, bracket_height_pt)
    step = _pt_to_data(ax, fig, y_max, step_pt)
    text_pad = _pt_to_data(ax, fig, y_max, text_pad_pt)
    adrop = _pt_to_data(ax, fig, y_max, asterisk_drop_pt)

    ref = style.reference_variant
    null_variants = [v for v in style.variants if v != ref]
    tests = []
    for b in style.n_tx_bin_labels:
        if (b, ref) not in stats_dict:
            continue
        x1 = pos_lookup[b, ref]
        y = stats_dict[b, ref]["ci_hi"]
        for variant in reversed(null_variants):
            if (b, variant) not in stats_dict:
                continue
            x2 = pos_lookup[b, variant]
            y = max(y, stats_dict[b, variant]["ci_hi"]) + step
            _, _, p = _mannwhitney(raw_values[b, ref], raw_values[b, variant],
                                   alternative=alternative)
            txt, color = _p_to_stars(p)
            tests.append({"n_tx_bin": b, "variant": ref, "vs": variant,
                          "test": f"one-sided Mann-Whitney U ({alternative})",
                          "p": p, "label": txt, "label_color": color})
            cur_pad = text_pad - (adrop if "*" in txt else 0)
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.9, color="k")
            ax.text((x1 + x2) / 2, y + h + cur_pad, txt, ha="center",
                    va="bottom", color=color, fontsize=bracket_fontsize)
    return tests


# =============================================================================
# Panel 2 --- per-cell-type marker_frac, parent-normalized  (Fig. 3d)
# =============================================================================






# =============================================================================
# Panel 3 --- per-cell-type cell:nucleus ratio, split vs not-split  (Fig. 3h)
# =============================================================================
def _qualifying_cell_types(geo, col, min_cells):
    valid = geo.dropna(subset=[col, "predicted_annotation"])
    counts = (valid.groupby(["predicted_annotation", "is_split"]).size()
              .unstack(fill_value=0))
    for s in (True, False):
        if s not in counts.columns:
            counts[s] = 0
    qualifying = counts[(counts[True] >= min_cells) & (counts[False] >= min_cells)]
    total = qualifying.sum(axis=1).sort_values(ascending=False)
    return total.index.tolist()


def _geometry_panel_stats(geo, style: Style, rng, col="cell_to_nucleus_ratio",
                          sort_by="split_median"):
    """Cell-type order (by split-group median, as in the Fig. 3h ratio panel) +
    per-(ct, is_split) bootstrap-median stats + raw arrays."""
    order = _qualifying_cell_types(geo, col, style.min_cells_per_celltype)
    if not order:
        return [], {}, {}
    if sort_by == "split_median":
        valid_sort = geo.dropna(subset=[col, "predicted_annotation"])
        split_medians = (valid_sort[valid_sort["is_split"] == True]
                         .groupby("predicted_annotation")[col].median())
        order = sorted(order, key=lambda ct: split_medians.get(ct, 0),
                       reverse=True)
    valid = geo.dropna(subset=[col, "predicted_annotation"])
    stats_dict, raw_values = {}, {}
    for ct in order:
        for is_split in (False, True):
            vals = valid[(valid["predicted_annotation"] == ct)
                         & (valid["is_split"] == is_split)][col].values
            center, lo, hi = _bootstrap_median_ci(
                vals, n_boot=style.bootstrap_n, rng=rng)
            stats_dict[ct, is_split] = {"center": center, "ci_lo": lo,
                                        "ci_hi": hi, "n": len(vals)}
            raw_values[ct, is_split] = vals
    return order, stats_dict, raw_values


def draw_geometry_bars(ax, order, stats_dict, style: Style, *, y_max,
                       bar_width=0.38, bar_pad=0.04, group_gap=0.30):
    offset, x_ticks, pos_lookup = 0.0, [], {}
    for ct in order:
        pos_group = []
        for is_split in (False, True):
            x_pos = offset + bar_width
            pos_group.append(x_pos)
            pos_lookup[ct, is_split] = x_pos
            offset += bar_width + bar_pad
            s = stats_dict[ct, is_split]
            ax.bar(x_pos, s["center"], width=bar_width,
                   facecolor=style.split_colors[is_split], edgecolor="black",
                   linewidth=0.6, zorder=2)
            yerr_lo = s["center"] - s["ci_lo"] if pd.notna(s["ci_lo"]) else 0
            yerr_hi = s["ci_hi"] - s["center"] if pd.notna(s["ci_hi"]) else 0
            ax.errorbar(x_pos, s["center"], yerr=[[yerr_lo], [yerr_hi]],
                        fmt="none", ecolor="black", elinewidth=0.8,
                        capsize=2.0, capthick=0.8, zorder=3)
        x_ticks.append(np.mean(pos_group))
        offset += group_gap
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(order, rotation=35, ha="right", rotation_mode="anchor",
                       fontsize=6.5)
    ax.set_ylim(0.0, y_max)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.2, lw=0.4, zorder=1)
    return pos_lookup


def draw_geometry_brackets(ax, fig, order, stats_dict, raw_values, pos_lookup,
                           style: Style, *, y_max, bracket_height_pt=5,
                           step_pt=14, text_pad_pt=3.5, asterisk_drop_pt=2.5,
                           bracket_fontsize=8):
    h = _pt_to_data(ax, fig, y_max, bracket_height_pt)
    step = _pt_to_data(ax, fig, y_max, step_pt)
    text_pad = _pt_to_data(ax, fig, y_max, text_pad_pt)
    adrop = _pt_to_data(ax, fig, y_max, asterisk_drop_pt)
    tests = []
    for ct in order:
        x1 = pos_lookup[ct, False]
        x2 = pos_lookup[ct, True]
        y_base = max(
            stats_dict[ct, False]["ci_hi"] if pd.notna(stats_dict[ct, False]["ci_hi"]) else 0,
            stats_dict[ct, True]["ci_hi"] if pd.notna(stats_dict[ct, True]["ci_hi"]) else 0,
        ) + step * 0.4
        _, _, p = _mannwhitney(raw_values[ct, True], raw_values[ct, False],
                               alternative="greater")
        txt, color = _p_to_stars(p)
        tests.append({"cell_type": ct, "group": "split", "vs": "not split",
                      "test": "one-sided Mann-Whitney U (greater)",
                      "p": p, "label": txt, "label_color": color})
        cur_pad = text_pad - (adrop if "*" in txt else 0)
        ax.plot([x1, x1, x2, x2], [y_base, y_base + h, y_base + h, y_base],
                lw=0.9, color="k")
        ax.text((x1 + x2) / 2, y_base + h + cur_pad, txt, ha="center",
                va="bottom", color=color, fontsize=bracket_fontsize)
    return tests


# =============================================================================
# Panel 4 --- neighbour-label consistency by n_tx bin  (Fig. 3o)
# =============================================================================
def _neighbor_consistency_groups(style: Style, split_daughter_by_kind: bool):
    """Group taxonomy for the panel as ``(name, mask_fn, color, is_baseline)``.

    ``is_baseline`` marks the common comparator (the platform-segmentation parent)
    that every EBB&Flow group is bracketed against; the daughter groups are the
    non-baseline entries. Mirrors ``draw_ntx_brackets``' reference-vs-others
    design, with the platform-segmentation parent as the shared reference."""
    if split_daughter_by_kind:
        return [
            ("Platform segmentation original",
             lambda r: r["population"] == "MM parent", "#d62728", True),
            ("EBB&Flow split (cross-type)",
             lambda r: (r["population"] == "EBB&Flow daughter")
                       & (r["split_kind"] == "cross_type"), "#44AA99", False),
            ("EBB&Flow split (same-type)",
             lambda r: (r["population"] == "EBB&Flow daughter")
                       & (r["split_kind"] == "same_type"), "#88CCEE", False),
        ]
    return [(n, (lambda pop: (lambda r: r["population"] == pop))(p), c,
             p == "MM parent")
            for n, p, c in style.consistency_groups_two]


def _neighbor_panel_stats(table, style: Style, *, space, granularity,
                          split_daughter_by_kind, n_boot):
    """Per-(bin, group) bootstrap-*mean* CI on the cached per-cell consistency,
    plus the raw per-cell arrays for the Mann-Whitney brackets. The consistency
    companion to ``_ntx_panel_stats`` (which bootstraps the *median* of
    parent-normalized metrics); here the values are already an absolute [0, 1] rate,
    so they are neither normalized nor re-centred.

    Returns ``(groups, stats_dict, raw_values, baseline_name)`` where
    ``groups`` is ``[(name, color, is_baseline), ...]``, ``stats_dict`` maps
    ``(bin, name) -> {center, ci_lo, ci_hi, n}`` and ``raw_values`` maps
    ``(bin, name) -> np.ndarray`` of per-cell consistencies."""
    col = f"cons_{space}_{granularity}"
    bins = list(style.consistency_bin_labels)
    group_defs = _neighbor_consistency_groups(style, split_daughter_by_kind)

    groups, stats_dict, raw_values = [], {}, {}
    baseline_name = None
    for name, mask_fn, color, is_baseline in group_defs:
        groups.append((name, color, is_baseline))
        if is_baseline:
            baseline_name = name
        sub = table[mask_fn(table)]
        for b in bins:
            vals = np.asarray(
                sub.loc[sub["n_tx_bin"] == b, col].values, dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                continue
            center, lo, hi = _bootstrap_mean_ci(vals, n_boot=n_boot)
            stats_dict[b, name] = {"center": center, "ci_lo": lo,
                                   "ci_hi": hi, "n": int(len(vals))}
            raw_values[b, name] = vals
    return groups, stats_dict, raw_values, baseline_name


def draw_neighbor_consistency_bars(ax, groups, stats_dict, style: Style, *,
                                   y_max=1.0, bar_span=0.8, bar_shrink=0.9,
                                   mark_ceiling=True):
    """Grouped bars + bootstrap-mean CI for one dataset. Returns
    ``(pos_lookup, legend_handles)`` where ``pos_lookup`` maps ``(bin, name) ->
    x``. No brackets (see ``draw_neighbor_consistency_brackets``). ``y_max`` sets
    the axis limit; a dotted ceiling at 1.0 is drawn once ``y_max`` exceeds it
    (the metric's attainable maximum), which happens when bracket headroom is
    reserved above the bars."""
    bins = list(style.consistency_bin_labels)
    n_groups = len(groups)
    bin_centers = np.arange(len(bins))
    bar_w = bar_span / n_groups
    pos_lookup = {}
    for i, (name, color, _is_baseline) in enumerate(groups):
        xs, means, los, his = [], [], [], []
        for j, b in enumerate(bins):
            x = bin_centers[j] + (i - (n_groups - 1) / 2) * bar_w
            pos_lookup[b, name] = x
            s = stats_dict.get((b, name))
            if s is None or not np.isfinite(s["center"]):
                continue
            xs.append(x); means.append(s["center"])
            los.append(s["ci_lo"]); his.append(s["ci_hi"])
        if not xs:
            continue
        xs = np.array(xs); means = np.array(means)
        los = np.array(los); his = np.array(his)
        ax.bar(xs, means, width=bar_w * bar_shrink, color=color,
               edgecolor="white", linewidth=0.5, label=name, zorder=2)
        with np.errstate(invalid="ignore"):
            ax.errorbar(xs, means, yerr=[means - los, his - means], fmt="none",
                        ecolor="black", elinewidth=0.6, capsize=1.5, zorder=3)
    ax.set_xticks(bin_centers)
    ax.set_xticklabels(bins)
    if mark_ceiling and y_max > 1.0:
        ax.axhline(1.0, color="0.6", lw=0.6, ls=":", zorder=1)
    ax.set_ylim(0, y_max)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return pos_lookup, [(n, c) for n, c, _ in groups]


def _neighbor_group_tops(bins, groups, stats_dict, baseline_name):
    """(m, k) per n_tx bin for ``_fit_bracket_ymax``: ``m`` is the tallest CI in
    the bin, ``k`` the number of EBB&Flow groups bracketed against the platform
    baseline there (0 when the baseline itself is missing from the bin)."""
    non_baseline = [n for n, _c, is_b in groups if not is_b]
    tops = []
    for b in bins:
        present = [n for n, _c, _b in groups
                   if (b, n) in stats_dict
                   and np.isfinite(stats_dict[b, n]["ci_hi"])]
        if not present:
            continue
        m = max(stats_dict[b, n]["ci_hi"] for n in present)
        k = (sum((b, n) in stats_dict for n in non_baseline)
             if (b, baseline_name) in stats_dict else 0)
        tops.append((m, k))
    return tops


def draw_neighbor_consistency_brackets(ax, fig, groups, stats_dict, raw_values,
                                       pos_lookup, baseline_name, style: Style,
                                       *, y_max, alternative="greater",
                                       bracket_height_pt=5, step_pt=14,
                                       text_pad_pt=3.5, asterisk_drop_pt=2.5,
                                       bracket_fontsize=8):
    """EBB&Flow-vs-platform-baseline Mann-Whitney brackets, stacked per n_tx bin.
    Call after layout is settled. Faithful to ``draw_ntx_brackets``' geometry,
    with the platform original as the common comparator: each daughter group is
    tested against it. ``alternative='greater'`` scores daughter > parent
    (higher consistency is better), so ``_p_to_stars`` prints black stars when
    splitting *raises* consistency and red when it lowers it. Per-cell test at
    these n underflows to '****' for almost every non-trivial gap --- the same
    convention (and the same caveat) as every other bracketed panel here."""
    if baseline_name is None:
        return []
    h = _pt_to_data(ax, fig, y_max, bracket_height_pt)
    step = _pt_to_data(ax, fig, y_max, step_pt)
    text_pad = _pt_to_data(ax, fig, y_max, text_pad_pt)
    adrop = _pt_to_data(ax, fig, y_max, asterisk_drop_pt)

    non_baseline = [n for n, _c, is_b in groups if not is_b]
    tests = []
    for b in style.consistency_bin_labels:
        if (b, baseline_name) not in stats_dict:
            continue
        x_base = pos_lookup[b, baseline_name]
        present_tops = [stats_dict[b, n]["ci_hi"] for n, _c, _b in groups
                        if (b, n) in stats_dict
                        and np.isfinite(stats_dict[b, n]["ci_hi"])]
        if not present_tops:
            continue
        y = max(present_tops)
        for name in reversed(non_baseline):
            if (b, name) not in stats_dict:
                continue
            x2 = pos_lookup[b, name]
            y = y + step
            _, _, p = _mannwhitney(raw_values[b, name],
                                   raw_values[b, baseline_name],
                                   alternative=alternative)
            txt, color = _p_to_stars(p)
            tests.append({"n_tx_bin": b, "group": name, "vs": baseline_name,
                          "test": f"one-sided Mann-Whitney U ({alternative})",
                          "p": p, "label": txt, "label_color": color})
            cur_pad = text_pad - (adrop if "*" in txt else 0)
            ax.plot([x_base, x_base, x2, x2], [y, y + h, y + h, y],
                    lw=0.9, color="k")
            ax.text((x_base + x2) / 2, y + h + cur_pad, txt, ha="center",
                    va="bottom", color=color, fontsize=bracket_fontsize)
    return tests




# =============================================================================
# Row labelling helper (dataset name in the left margin, coloured by platform)
# =============================================================================
def _row_label(ax, text, color, pad_pt=-46.0):
    # pad_pt is the horizontal offset (in points) of the rotated row label from
    # the axes' left edge. Default -46 is tuned for short dataset codes; the
    # pooled cell-type stack passes a larger clearance so longer labels sit
    # clear of a y-title that floats left when tick labels are wide (e.g. the
    # two-decimal normalized ticks "1.50"). The left-margin machinery measures
    # this annotation via get_tightbbox, so a larger pad just widens the margin.
    ax.annotate(text, xy=(0, 0.5), xycoords="axes fraction",
                xytext=(pad_pt, 0), textcoords="offset points",
                rotation=90, ha="center", va="center", fontsize=8,
                fontweight="bold", color=color, annotation_clip=False)




# Every stacked bar figure is rendered at exactly this total height (inches), so
# the n_tx-stratified and cell-type-stratified stacks match in full height. Rows
# share the height, so per-row (bar) height floats between figures; font sizes
# are in points and are unaffected. Save with bbox_inches=None (not "tight") to
# preserve the exact height -- see `_save` in the figure script.
FIG_TOTAL_H_IN = 26.0


def _measure_overhang(fig, axes):
    """Label/decoration overhang beyond the axes box, in inches. Returns
    ``(left, right, bottoms)`` where left/right are the max over rows and
    ``bottoms`` is the per-row list of bottom overhang (so inter-row gap can be
    sized from the rows that actually carry tick labels, separately from the
    bottom pad which must also fit the bottom row's axis title)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi = fig.dpi
    left = right = 0.0
    bottoms = []
    for ax in axes:
        ext = ax.get_window_extent()
        tb = ax.get_tightbbox(r)
        left = max(left, (ext.x0 - tb.x0) / dpi)
        right = max(right, (tb.x1 - ext.x1) / dpi)
        bottoms.append((ext.y0 - tb.y0) / dpi)
    return left, right, bottoms


def _plan_fixed_total(fig, axes, *, total_h_in, per_row_xlabels,
                      top_pad_in=0.5, pad_in=0.12, min_gap_in=0.14,
                      min_axes_h_in=0.6):
    """Given a fixed total figure height, work out the per-row axes height.

    Solves ``total = top + n*axes_h + (n-1)*gap + bottom`` for ``axes_h`` so the
    per-row height floats with the figure's label footprint and row count while
    total height stays fixed. When ``per_row_xlabels`` is True every row carries
    tick labels (per-cell-type stacks, and n_tx/neighbour stacks where each
    dataset has its own bin subset), so the inter-row gap is sized from the
    tallest non-bottom row's labels; the bottom pad is sized from the bottom
    row (which may also hold the axis title). When False rows are packed tight."""
    n = len(axes)
    _, _, bottoms = _measure_overhang(fig, axes)
    if per_row_xlabels and n > 1:
        gap_in = max(bottoms[:-1]) + pad_in
    elif per_row_xlabels:
        gap_in = bottoms[0] + pad_in
    else:
        gap_in = min_gap_in
    bottom_pad_in = bottoms[-1] + pad_in
    avail = total_h_in - top_pad_in - bottom_pad_in - (n - 1) * gap_in
    axes_h_in = avail / n
    if axes_h_in < min_axes_h_in:
        warnings.warn(
            f"FIG_TOTAL_H_IN={total_h_in}in is short for {n} rows: per-row axes "
            f"height {axes_h_in:.2f}in < {min_axes_h_in}in. Increase it.")
    return dict(axes_h_in=axes_h_in, gap_in=gap_in, top_pad_in=top_pad_in)


def _apply_fixed_total(fig, axes, plan, *, total_h_in, pad_in=0.12):
    """Position every axes so the figure is exactly ``total_h_in`` tall with the
    planned per-row height. Call after final ylim is set (so y-tick label widths
    are final for the left-margin measurement)."""
    n = len(axes)
    W = fig.get_size_inches()[0]
    left, right, _ = _measure_overhang(fig, axes)
    left_in = left + pad_in
    right_in = right + pad_in
    H = total_h_in
    fig.set_size_inches(W, H)
    ah = plan["axes_h_in"]
    gap = plan["gap_in"]
    top = plan["top_pad_in"]
    aw = (W - left_in - right_in) / W
    for i, ax in enumerate(axes):
        top_in = H - top - i * (ah + gap)
        ax.set_position([left_in / W, (top_in - ah) / H, aw, ah / H])
    fig.canvas.draw()
    return H


def _figure_legend(fig, handles_labels, *, ncol, y=1.0):
    handles = [mpatches.Patch(facecolor=c, edgecolor="black", label=n)
               for n, c in handles_labels]
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, y), borderpad=0.4,
               handlelength=1.5)




def _fit_bracket_ymax(group_tops, ax_h_pt, *, step_pt, h_pt, pad_pt,
                      text_h_pt=9.0, bracket_frac=1.0, min_headroom=1.05,
                      safety=1.04, fallback=None):
    """Smallest ``y_max`` such that no bracket stack (line + star text) clips.

    Bracket offsets are points-relative to axis height, so the data-unit space a
    stack consumes scales with ``y_max``: a group with top CI ``m`` and ``k``
    brackets needs
    ``m + (bracket_frac*k*step_pt + h_pt + pad_pt + text_h_pt)/ax_h_pt *
    y_max <= y_max``, where ``text_h_pt`` covers the star glyph's own ascent
    above its baseline (the piece a pad-only budget misses). Solve for every
    group and take the max. ``group_tops`` is an iterable of ``(m, k)``.
    """
    per_bracket_extra = h_pt + pad_pt + text_h_pt
    req = 0.0
    for m, k in group_tops:
        if not np.isfinite(m):
            continue
        req = max(req, m * min_headroom)
        if k > 0:
            consumed = (bracket_frac * k * step_pt + per_bracket_extra) / ax_h_pt
            denom = 1.0 - consumed
            if denom <= 0.05:          # pathologically short panel: give up gracefully
                req = max(req, m * 2.8)
            else:
                req = max(req, m / denom)
    if req <= 0:
        return fallback
    return req * safety


def _variant_group_tops(keys, stats_dict, style: Style):
    """(m, k) per group for variant-based panels (n_tx bins / cell types).
    ``keys`` are the group identifiers (bin labels or cell types)."""
    ref = style.reference_variant
    tops = []
    for g in keys:
        present = [v for v in style.variants if (g, v) in stats_dict]
        if not present:
            continue
        m = max(stats_dict[g, v]["ci_hi"] for v in present
                if np.isfinite(stats_dict[g, v]["ci_hi"])) if present else np.nan
        k = len([v for v in present if v != ref]) if (g, ref) in stats_dict else 0
        tops.append((m, k))
    return tops


# =============================================================================
# Stack drivers
# =============================================================================
def _attach_stack(fig, panels, keys, value_name):
    """Source data for a row-per-dataset stack. `panels` holds one
    (dataset, stats_dict, raw_values, tests) per drawn row; `keys` names the
    parts of the stats_dict / raw_values keys."""
    attach_data(fig, pd.DataFrame(
        [{"dataset": ds, **dict(zip(keys, k)), value_name: x}
         for ds, _s, raw, _t in panels for k, vals in raw.items() for x in vals]), "per_cell")
    attach_data(fig, pd.DataFrame(
        [{"dataset": ds, **dict(zip(keys, k)), **st}
         for ds, s_dict, _r, _t in panels for k, st in s_dict.items()]), "bars")
    attach_data(fig, pd.DataFrame(
        [{"dataset": ds, **t} for ds, _s, _r, tests in panels for t in tests]), "tests")


def _prepare_rows(datasets, load_fn):
    """Probe/load each dataset; keep only those with data, warn on the rest."""
    rows = []
    for ds in datasets:
        try:
            obj = load_fn(ds)
        except Exception as exc:                       # skip, don't abort
            warnings.warn(f"[{ds}] load failed: {type(exc).__name__}: {exc}")
            obj = None
        if obj is None:
            warnings.warn(f"[{ds}] no cached data; dropped from stack")
            continue
        rows.append((ds, obj))
    return rows


def stack_ntx_bars(datasets, metric_key, load_metrics, *, style=DEFAULT,
                   dataset_labels, platform_of, platform_colors,
                   panel_w=4.6, total_h_in=FIG_TOTAL_H_IN, headroom=1.55,
                   rng_seed=42):
    """Row-per-dataset stack of the (4b) n_tx bar panel for one metric.

    The figure is exactly ``total_h_in`` inches tall (shared across all stacks);
    per-row bar height floats. ``load_metrics(cancer) -> DataFrame | None`` must
    return the metrics frame with an ``n_tx_bin`` column."""
    rows = _prepare_rows(datasets, load_metrics)
    if not rows:
        print(f"[{metric_key}] nothing cached; no figure")
        return None
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(panel_w, total_h_in), squeeze=False)
    axes = axes[:, 0]
    meta = style.split_metrics[metric_key]

    cache = []
    for r, (ds, df) in enumerate(rows):
        ax = axes[r]
        rng = np.random.default_rng(rng_seed)
        s_dict, raw, denoms = _ntx_panel_stats(df, metric_key, style, rng)
        ax.set_ylabel(f"Normalized\n{meta['title']}", fontsize=7)
        _row_label(ax, dataset_labels[ds], platform_colors[platform_of(ds)])
        is_bottom = (r == n - 1)
        if is_bottom:
            ax.set_xlabel("Assigned transcript count")
        if not s_dict:
            ax.text(0.5, 0.5, "no bins survived normalization",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=7, color="tab:gray")
            ax.set_xticks([])
            cache.append(None); continue
        y_max = max(s["ci_hi"] for s in s_dict.values()) * headroom
        # draw_ntx_bars labels this row's own bins; datasets differ in which
        # bins survive, so every row must keep its own tick labels.
        pos, _ = draw_ntx_bars(ax, s_dict, style, y_max=y_max)
        cache.append([ax, s_dict, raw, pos, y_max, ds])

    plan = _plan_fixed_total(fig, axes, total_h_in=total_h_in,
                             per_row_xlabels=True)
    ax_h_pt = plan["axes_h_in"] * 72.0
    for item in cache:
        if item is None:
            continue
        ax, s_dict, raw, pos, y_max, _ds = item
        fitted = _fit_bracket_ymax(
            _variant_group_tops(style.n_tx_bin_labels, s_dict, style),
            ax_h_pt, step_pt=14, h_pt=5, pad_pt=3.5, fallback=y_max)
        y_max = max(y_max, fitted) if fitted else y_max
        ax.set_ylim(0.0, y_max)
        item[4] = y_max

    _apply_fixed_total(fig, axes, plan, total_h_in=total_h_in)
    panels = []
    for item in cache:
        if item is None:
            continue
        ax, s_dict, raw, pos, y_max, ds = item
        tests = draw_ntx_brackets(ax, fig, s_dict, raw, pos, style, metric_key,
                                  y_max=y_max)
        panels.append((ds, s_dict, raw, tests))
    _attach_stack(fig, panels, ("n_tx_bin", "variant"),
                  f'{meta["value_col"]}_normalized')

    _figure_legend(fig, [(style.variant_labels[v], style.variant_colors[v])
                         for v in style.variants], ncol=(len(style.variants) + 1) // 2)
    return fig




def stack_geometry_ratio(datasets, load_geometry, *, style=DEFAULT,
                         dataset_labels, platform_of, platform_colors,
                         panel_w=6.0, total_h_in=FIG_TOTAL_H_IN, headroom=1.35,
                         rng_seed=42):
    """Row-per-dataset stack of the (12) per-cell-type cell:nucleus ratio panel
    (split vs not-split). Datasets without cell boundaries (CosMx) are dropped.
    The figure is exactly ``total_h_in`` inches tall; per-row bar height floats."""
    rows = _prepare_rows(datasets, load_geometry)
    if not rows:
        print("[geometry_ratio] nothing cached / no cell boundaries; no figure")
        return None
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(panel_w, total_h_in), squeeze=False)
    axes = axes[:, 0]

    cache = []
    for r, (ds, geo) in enumerate(rows):
        ax = axes[r]
        rng = np.random.default_rng(rng_seed)
        order, s_dict, raw = _geometry_panel_stats(geo, style, rng)
        ax.set_ylabel("Cell-to-nucleus\narea ratio", fontsize=7)
        _row_label(ax, dataset_labels[ds], platform_colors[platform_of(ds)])
        if not order:
            ax.text(0.5, 0.5, "no qualifying cell types",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=7, color="tab:gray")
            cache.append(None); continue
        finite = [s["ci_hi"] for s in s_dict.values() if pd.notna(s["ci_hi"])]
        y_max = (max(finite) * headroom) if finite else 1.0
        pos = draw_geometry_bars(ax, order, s_dict, style, y_max=y_max)
        cache.append([ax, order, s_dict, raw, pos, y_max, ds])

    plan = _plan_fixed_total(fig, axes, total_h_in=total_h_in,
                             per_row_xlabels=True)
    ax_h_pt = plan["axes_h_in"] * 72.0
    for item in cache:
        if item is None:
            continue
        ax, order, s_dict, raw, pos, y_max, _ds = item
        tops = []
        for ct in order:
            vals = [s_dict[ct, s]["ci_hi"] for s in (False, True)
                    if pd.notna(s_dict[ct, s]["ci_hi"])]
            if vals:
                tops.append((max(vals), 1))
        fitted = _fit_bracket_ymax(
            tops, ax_h_pt, step_pt=14, h_pt=5, pad_pt=3.5,
            bracket_frac=0.4, min_headroom=1.1, fallback=y_max)
        y_max = max(y_max, fitted) if fitted else y_max
        ax.set_ylim(0.0, y_max)
        item[5] = y_max

    _apply_fixed_total(fig, axes, plan, total_h_in=total_h_in)
    panels = []
    for item in cache:
        if item is None:
            continue
        ax, order, s_dict, raw, pos, y_max, ds = item
        tests = draw_geometry_brackets(ax, fig, order, s_dict, raw, pos, style,
                                       y_max=y_max)
        panels.append((ds, s_dict, raw, tests))
    _attach_stack(fig, panels, ("cell_type", "is_split"), "cell_to_nucleus_ratio")

    _figure_legend(fig, [(style.split_labels[s], style.split_colors[s])
                         for s in (False, True)], ncol=2)
    return fig


def stack_neighbor_consistency(datasets, load_table, *, style=DEFAULT,
                               dataset_labels, platform_of, platform_colors,
                               space="umap", granularity="fine",
                               split_daughter_by_kind=False,
                               panel_w=4.6, total_h_in=FIG_TOTAL_H_IN,
                               n_boot=1000, headroom=1.10,
                               bracket_alternative="greater"):
    """Row-per-dataset stack of the neighbour-label consistency panel. The
    figure is exactly ``total_h_in`` inches tall; per-row bar height floats.

    Each row carries EBB&Flow-vs-platform-baseline Mann-Whitney brackets,
    stacked per n_tx bin --- the same two-pass layout the other three stacks
    use: draw bars, size each row's ``y_max`` so the bracket stack clears the
    [0, 1] bars (``_fit_bracket_ymax``), then draw brackets after the shared
    fixed-total-height layout is settled so point-based offsets are exact.
    ``bracket_alternative='greater'`` scores daughter > parent (higher
    consistency is better)."""
    rows = _prepare_rows(datasets, load_table)
    if not rows:
        print("[neighbor_consistency] nothing cached; no figure")
        return None
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(panel_w, total_h_in), squeeze=False)
    axes = axes[:, 0]
    bins = list(style.consistency_bin_labels)

    legend_hl = None
    cache = []
    for r, (ds, table) in enumerate(rows):
        ax = axes[r]
        groups, s_dict, raw, baseline = _neighbor_panel_stats(
            table, style, space=space, granularity=granularity,
            split_daughter_by_kind=split_daughter_by_kind, n_boot=n_boot)
        ax.set_ylabel("Neighbor-label\nconsistency", fontsize=7)
        _row_label(ax, dataset_labels[ds], platform_colors[platform_of(ds)])
        if r == n - 1:                        # axis title on bottom only;
            ax.set_xlabel("Assigned transcript count")
        # bin tick labels stay on every row (datasets differ in bins present)
        if not s_dict:
            ax.text(0.5, 0.5, "no cells cached", transform=ax.transAxes,
                    ha="center", va="center", fontsize=7, color="tab:gray")
            ax.set_xticks([])
            cache.append(None); continue
        finite = [s["ci_hi"] for s in s_dict.values()
                  if np.isfinite(s["ci_hi"])]
        y_max = (max(finite) if finite else 1.0) * headroom
        # mark_ceiling=False here: y_max isn't final until brackets are fitted.
        pos, legend_hl = draw_neighbor_consistency_bars(
            ax, groups, s_dict, style, y_max=y_max, mark_ceiling=False)
        cache.append([ax, groups, s_dict, raw, pos, baseline, y_max, ds])

    plan = _plan_fixed_total(fig, axes, total_h_in=total_h_in,
                             per_row_xlabels=True)
    ax_h_pt = plan["axes_h_in"] * 72.0
    for item in cache:
        if item is None:
            continue
        ax, groups, s_dict, raw, pos, baseline, y_max, _ds = item
        fitted = _fit_bracket_ymax(
            _neighbor_group_tops(bins, groups, s_dict, baseline),
            ax_h_pt, step_pt=14, h_pt=5, pad_pt=3.5, fallback=y_max)
        y_max = max(y_max, fitted) if fitted else y_max
        ax.set_ylim(0.0, y_max)
        item[6] = y_max

    _apply_fixed_total(fig, axes, plan, total_h_in=total_h_in)
    panels = []
    for item in cache:
        if item is None:
            continue
        ax, groups, s_dict, raw, pos, baseline, y_max, ds = item
        if y_max > 1.0:                       # metric ceiling, above the bars
            ax.axhline(1.0, color="0.6", lw=0.6, ls=":", zorder=1)
        tests = draw_neighbor_consistency_brackets(
            ax, fig, groups, s_dict, raw, pos, baseline, style,
            y_max=y_max, alternative=bracket_alternative)
        panels.append((ds, s_dict, raw, tests))
    _attach_stack(fig, panels, ("n_tx_bin", "group"), "neighbor_label_consistency")

    if legend_hl:
        _figure_legend(fig, legend_hl, ncol=(len(legend_hl) + 1) // 2)
    return fig


# =============================================================================
# Loaders (cache-gated defaults; pure readers)
# =============================================================================
class loaders:
    """Factory functions returning ``load_*`` callables wired to the ebbf_analysis
    analysis modules. Each returned callable is a pure reader: it returns
    ``None`` (rather than recomputing) when the dataset's cache is absent, so a
    stack driver drops that dataset instead of triggering a heavy job.

    Kept as a namespace class so the import at module top level stays optional
    --- the drivers themselves have no hard dependency on ``ebbf_analysis``.
    """

    @staticmethod
    def metrics_loader(version, family, style=DEFAULT):
        from ebbf_analysis.analyses import split_cell as sca

        def _load(cancer):
            if not sca.is_cached_metrics(cancer, version, **family):
                return None
            df = sca.split_cell_entropy(cancer, version, **family,
                                        recompute=False).copy()
            df["n_tx_bin"] = assign_n_tx_bin(df["n_tx"], style)
            return df
        return _load

    @staticmethod
    def geometry_loader(version, family, style=DEFAULT):
        """Loads geometry AND re-runs the scref classifier over all platform-segmentation cells to
        attach ``predicted_annotation`` (as in figure_2.py). Returns None
        for datasets with no cached geometry or no cell boundaries (CosMx)."""
        from ebbf_analysis.analyses import split_cell as sca
        from ebbf_analysis.io import (load_adata)
        from ebbf_analysis.references import (load_scrna_adata, common_genes)
        from ebbf_analysis.references import (get_reference)

        def _load(cancer):
            if not sca.is_cached_geometry(cancer, version, **family):
                return None
            geo = sca.split_cell_parent_geometry(
                cancer, version, **family, recompute=False).copy()
            if geo["cell_boundary_area"].isna().all():   # CosMx: no boundaries
                return None
            mm = load_adata(cancer=cancer, method="MM Segmentation",
                            version=None)
            sc_ad = load_scrna_adata(cancer=cancer)
            common = common_genes(sc_ad, mm)
            panel = mm[:, common].copy()
            del sc_ad
            reference, _ = get_reference(cancer)
            clf = reference.classifier
            probs = clf.predict_proba(panel)
            ann = pd.Series(clf.classes_[probs.argmax(axis=1)],
                            index=panel.obs.index.astype(str))
            geo["predicted_annotation"] = geo["cell_id"].map(ann)
            with np.errstate(invalid="ignore", divide="ignore"):
                geo["cell_to_nucleus_ratio"] = np.where(
                    geo["nucleus_area"] > 0,
                    geo["cell_boundary_area"] / geo["nucleus_area"], np.nan)
            return geo
        return _load

    @staticmethod
    def neighbor_table_loader(version):
        from ebbf_analysis.analyses import split_embedding as se

        def _load(cancer):
            if not se.is_cached_neighbor_consistency(cancer, version):
                return None
            return se.neighbor_consistency_table(cancer, version)
        return _load

# =============================================================================
# Pooled cell-type x n_tx stacks (all datasets, one row per cell type)
# =============================================================================
# A companion to the per-dataset `stack_ntx_bars`. Instead of one row per
# dataset with the full (n_tx bin x variant) panel, this POOLS every dataset's
# cells into a single population and lay out one row per CELL TYPE, keeping the
# n_tx bins on the x-axis. Only the three concrete variants participate
# (mm_parent, sum_of_daughters, daughter): the permutation variants store only
# a per-cell mean over draws plus a modal label, so there is no per-draw typing
# to bin apples-to-apples, and they are dropped.
#
# The comparison stays own-type / own-n_tx: a variant's cell lands in row
# `predicted_annotation` at the x-position of the bin its own `n_tx` falls in,
# so within a box it only ever compares, e.g., mm_parent fibroblasts with <250
# tx against daughter fibroblasts with <250 tx.
#
# Normalization matches the per-dataset n_tx panel: pool raw values first, then
# divide by the pooled mm_parent median *within each (cell type, n_tx bin)* so
# the parent sits at ~1.0 in every box. This is exactly `_ntx_panel_stats` run
# on the cell-type-filtered pooled frame, so the per-row math/colours/brackets
# are identical to a single row of `stack_ntx_bars`.
#
# Everything below reuses the fixed-total-height layout machinery
# (`_plan_fixed_total` / `_apply_fixed_total`, `FIG_TOTAL_H_IN`) and is saved
# with bbox_inches=None (see `_save` in the figure script), so these figures share
# the exact total height and point-based font sizes of every other stack ---
# no tight_layout, no per-figure re-cropping.

# Concrete variants only, in draw order (mm_parent first, daughter last). reference_variant stays "daughter" (from DEFAULT).
POOLED_VARIANTS = ("mm_parent", "sum_of_daughters", "daughter")


def pooled_style(style: Style = DEFAULT) -> Style:
    """A copy of `style` restricted to the three concrete variants, for the
    pooled cell-type stacks. Colours/labels/thresholds/metric registry are
    inherited unchanged (the variant_colors / variant_labels dicts already
    carry all three keys)."""
    return replace(style, variants=POOLED_VARIANTS)


def pool_metrics(datasets, load_metrics, *, style: Style = DEFAULT):
    """Load every dataset's split-cell metrics frame and concatenate into one
    pooled population.

    `load_metrics(cancer) -> DataFrame | None` is the same cache-gated reader
    the per-dataset stacks use (`loaders.metrics_loader`); datasets whose cache
    is absent are dropped with a warning (via `_prepare_rows`). Adds:
      - `marker_frac` = marker_tx / total_tx   (value_col for marker_enrichment)
      - `n_tx_bin`                             (if the loader didn't already)
      - `_dataset`                             (provenance for the >=3-datasets
                                                row gate; the parquet's own
                                                `cancer` column is left intact)

    Returns `(pooled_df, kept_datasets)`, or `(None, [])` if nothing is cached.
    """
    rows = _prepare_rows(datasets, load_metrics)
    if not rows:
        return None, []
    frames = []
    for ds, df in rows:
        df = df.copy()
        df["_dataset"] = ds
        if "marker_frac" not in df.columns:
            with np.errstate(invalid="ignore", divide="ignore"):
                df["marker_frac"] = np.where(
                    df["total_tx"] > 0, df["marker_tx"] / df["total_tx"], np.nan)
        if "n_tx_bin" not in df.columns:
            df["n_tx_bin"] = assign_n_tx_bin(df["n_tx"], style)
        frames.append(df)
    pooled = pd.concat(frames, ignore_index=True)
    return pooled, [ds for ds, _ in rows]


def qualifying_cell_types(pooled, *, style: Style = DEFAULT,
                          min_cells_per_celltype=None, min_datasets=3,
                          dataset_col="_dataset"):
    """Cell types to draw as rows, ordered by pooled daughter abundance (desc).

    A cell type qualifies iff at least `min_datasets` datasets each contribute
    >= `min_cells_per_celltype` cells of that predicted type in AT LEAST ONE of
    the three concrete variants (mm_parent / sum_of_daughters / daughter). The
    floor defaults to `style.min_cells_per_celltype` (50).

    Note this is a *row gate*, not a pooling filter: once a cell type qualifies,
    `stack_celltype_ntx_bars` pools its cells from every dataset, including any
    that fell below the per-dataset floor.

    Returns `(cell_types, n_datasets)` where `n_datasets` is a Series (indexed
    by the kept cell types) giving, per type, the number of datasets that clear
    the per-dataset floor -- i.e. the count behind the `>= min_datasets` gate.
    It is what the row-label `n=` annotation reports.
    """
    min_cells = (style.min_cells_per_celltype
                 if min_cells_per_celltype is None else min_cells_per_celltype)
    variants = list(style.variants)
    sub = pooled[pooled["variant"].isin(variants)]
    sub = sub.dropna(subset=["predicted_annotation"])
    if sub.empty:
        return [], pd.Series(dtype=int)

    # Per (dataset, cell type): max cell count over the three variants.
    counts = (sub.groupby([dataset_col, "predicted_annotation", "variant"],
                          observed=True)
                 .size().reset_index(name="n"))
    per_ds = (counts.groupby([dataset_col, "predicted_annotation"],
                             observed=True)["n"].max().reset_index())
    per_ds = per_ds[per_ds["n"] >= min_cells]
    n_datasets = (per_ds.groupby("predicted_annotation", observed=True)[dataset_col]
                        .nunique())
    kept = n_datasets[n_datasets >= min_datasets].index.tolist()

    # Order rows by pooled daughter abundance (most cells first), independent of
    # the dataset count reported in the label.
    dau_counts = (sub[sub["variant"] == style.reference_variant]
                  ["predicted_annotation"].value_counts())
    kept = sorted(kept, key=lambda ct: int(dau_counts.get(ct, 0)), reverse=True)
    n_datasets = n_datasets.reindex(kept).astype(int)
    return kept, n_datasets


def stack_celltype_ntx_bars(pooled, metric_key, cell_types, *,
                            style: Style = None, panel_w=4.6,
                            total_h_in=FIG_TOTAL_H_IN, headroom=1.55,
                            rng_seed=42, row_label_color="#333333",
                            row_label_pad_pt=-60.0, n_datasets=None):
    """Pooled stack: one row per cell type, the (4b) n_tx bar panel per row for
    one metric, over the three concrete variants.

    Same contract as `stack_ntx_bars` (fixed `total_h_in` height, per-row bar
    height floats, daughter-vs-null Mann-Whitney brackets) but rows are cell
    types and the population is pooled across datasets. `style` defaults to
    `pooled_style(DEFAULT)` (three-variant). `n_datasets`, if given (the Series
    returned by `qualifying_cell_types`), annotates each row label with the
    number of datasets that cell type appears in."""
    if style is None:
        style = pooled_style()
    if not cell_types:
        print(f"[{metric_key}] no qualifying cell types; no figure")
        return None
    meta = style.split_metrics[metric_key]
    n = len(cell_types)
    fig, axes = plt.subplots(n, 1, figsize=(panel_w, total_h_in), squeeze=False)
    axes = axes[:, 0]

    cache = []
    for r, ct in enumerate(cell_types):
        ax = axes[r]
        rng = np.random.default_rng(rng_seed)
        sub = pooled[pooled["predicted_annotation"] == ct]
        s_dict, raw, _denoms = _ntx_panel_stats(sub, metric_key, style, rng)
        ax.set_ylabel(f"Normalized\n{meta['title']}", fontsize=7)
        label = ct if n_datasets is None else \
            f"{ct}\n(n={int(n_datasets.get(ct, 0))} datasets)"
        _row_label(ax, label, row_label_color, pad_pt=row_label_pad_pt)
        if r == n - 1:
            ax.set_xlabel("Assigned transcript count")
        if not s_dict:
            ax.text(0.5, 0.5, "no bins survived normalization",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=7, color="tab:gray")
            ax.set_xticks([])
            cache.append(None); continue
        y_max = max(s["ci_hi"] for s in s_dict.values()) * headroom
        pos, _ = draw_ntx_bars(ax, s_dict, style, y_max=y_max)
        cache.append([ax, s_dict, raw, pos, y_max])

    plan = _plan_fixed_total(fig, axes, total_h_in=total_h_in,
                             per_row_xlabels=True)
    ax_h_pt = plan["axes_h_in"] * 72.0
    for item in cache:
        if item is None:
            continue
        ax, s_dict, raw, pos, y_max = item
        fitted = _fit_bracket_ymax(
            _variant_group_tops(style.n_tx_bin_labels, s_dict, style),
            ax_h_pt, step_pt=14, h_pt=5, pad_pt=3.5, fallback=y_max)
        y_max = max(y_max, fitted) if fitted else y_max
        ax.set_ylim(0.0, y_max)
        item[4] = y_max

    _apply_fixed_total(fig, axes, plan, total_h_in=total_h_in)
    for item in cache:
        if item is None:
            continue
        ax, s_dict, raw, pos, y_max = item
        draw_ntx_brackets(ax, fig, s_dict, raw, pos, style, metric_key,
                          y_max=y_max)

    _figure_legend(fig, [(style.variant_labels[v], style.variant_colors[v])
                         for v in style.variants], ncol=(len(style.variants) + 1) // 2)
    return fig

# =============================================================================
# Pooled cell-type x n_tx DELTA HEATMAP  (all datasets, one heatmap per metric)
# =============================================================================
# An alternative rendering of the pooled cell-type stacks (`stack_celltype_
# ntx_bars`): instead of a bar panel per cell type, collapse each
# (cell type, n_tx bin) box to a SINGLE parent-vs-daughter contrast and lay the
# whole family out as a heatmap --- rows = cell types, columns = n_tx bins, one
# heatmap per metric.
#
# Cell value ("Delta"), ORIENTED so POSITIVE = daughter is better:
#
#     lower-is-better  (entropy / enrichment / ratio):
#         Delta(ct, bin) = mean_D mean(parent   : ct, bin, D)
#                        - mean_D mean(daughter : ct, bin, D)
#     higher-is-better (marker_enrichment):
#         Delta(ct, bin) = mean_D mean(daughter : ct, bin, D)
#                        - mean_D mean(parent   : ct, bin, D)
#
# The sign flip is read straight off `style.split_metrics[metric_key]
# ["higher_is_better"]`, so the same code serves every metric and every cell of
# every heatmap carries the same meaning: > 0 <=> the EBB&Flow daughter wins.
#
# PER-DATASET MEANS, THEN AN UNPAIRED CONTRAST. Each side (parent, daughter) is
# first reduced to one mean per dataset, and the two sets of per-dataset means are
# then averaged (`across`) and differenced, so every dataset carries equal weight
# however many cells it has. A per-(ct, bin, dataset) group must clear
# `style.min_cells_per_box` to contribute to its side; the two sides may draw on
# different datasets (`n_parent`, `n_daughter`), and a cell is left blank unless
# both reach `min_datasets_per_cell`. `n_datasets` records the overlap.
#
# Colour is keyed to the variant palette (parent hue -> white -> daughter hue),
# so a cell tinted toward the daughter colour means the daughter is better there.
# Significance (optional) is a two-sided Mann-Whitney U test on the two sets of
# per-dataset means, with star colour by direction.

from matplotlib.colors import LinearSegmentedColormap, Normalize


def brand_delta_cmap(style: Style = DEFAULT, parent_variant="mm_parent",
                     daughter_variant="daughter"):
    """Diverging colormap keyed to the variant palette: most-negative (parent
    wins) -> parent colour, 0 -> white, most-positive (daughter wins) ->
    daughter colour. Tinting a cell toward the daughter hue therefore encodes
    'daughter better here' directly."""
    neg = style.variant_colors[parent_variant]
    pos = style.variant_colors[daughter_variant]
    return LinearSegmentedColormap.from_list(
        "parent_daughter_delta", [neg, "#ffffff", pos])


def _delta_p_to_stars(p):
    """Star string for a two-sided p-value (direction is carried separately by
    the sign of Delta, so no red/opposite branch here)."""
    if pd.isna(p):
        return ""
    if p < 1e-4:  return "****"
    if p < 1e-3:  return "***"
    if p < 1e-2:  return "**"
    if p < 5e-2:  return "*"
    return ""


_EMPTY = np.empty(0, dtype=float)
_EMPTYSET: frozenset = frozenset()


def _auto_fmt(vmax):
    """A `+`-signed fixed-point formatter with decimals scaled to `vmax`."""
    import math
    if not np.isfinite(vmax) or vmax <= 0:
        return lambda v: f"{v:+.2g}"
    d = int(np.clip(2 - math.floor(math.log10(vmax)), 1, 4))
    return lambda v: f"{v:+.{d}f}"


@dataclass
class DeltaMatrix:
    """Result of `celltype_ntx_delta_matrix`, cell-type (rows) x n_tx-bin (cols)
    frames sharing an index/columns:

      - `delta`        the oriented UNPAIRED contrast: the across-dataset average
                       of the parent side minus that of the daughter side, each
                       average over that variant's own qualifying datasets. NaN
                       unless both sides have >= `min_datasets_per_cell` datasets.
      - `n_parent`     datasets whose PARENT group clears the per-box floor (the
                       count behind the parent average).
      - `n_daughter`   same for the DAUGHTER side. These two drive `delta`; they
                       can differ, which is the point of the unpaired design.
      - `n_datasets`   paired overlap (datasets with BOTH sides above floor),
                       informational only -- `delta` does not use pairing.
      - `pval`         two-sided Mann-Whitney U on the two sets of per-dataset
                       means (a dataset-level unpaired test).
    """
    metric_key: str
    delta: pd.DataFrame
    n_datasets: pd.DataFrame
    pval: pd.DataFrame
    higher_is_better: bool
    relative: bool
    parent_variant: str
    daughter_variant: str
    agg: str
    across: str
    n_parent: pd.DataFrame = None
    n_daughter: pd.DataFrame = None
    per_dataset: pd.DataFrame = None   # the per-(box, dataset, variant) values averaged


def celltype_ntx_delta_matrix(pooled, metric_key, cell_types, *,
                              style: Style = None,
                              parent_variant="mm_parent",
                              daughter_variant="daughter",
                              min_cells_per_box=None,
                              min_datasets_per_cell=1,
                              min_datasets_for_test=6,
                              dataset_col="_dataset",
                              relative=False, agg="mean", across="mean"):
    """Compute the (cell type x n_tx bin) Delta matrix for one metric.

    For every (cell type, n_tx bin, dataset) the parent and daughter cells are
    each reduced to a single number by `agg` ("mean", the default, or
    "median"), keeping only datasets whose group clears
    `min_cells_per_box` (default `style.min_cells_per_box`). Δ is the UNPAIRED
    contrast

        Δ = across_D[ mean(parent) ]  -  across_D[ mean(daughter) ]

    (sign flipped for higher-is-better metrics so + = daughter better), where
    each across-dataset average (`across`: "mean" per the definition, or
    "median") is taken over that variant's OWN qualifying datasets -- the two
    sets need not match, so a dataset with support on only one side still counts
    toward that side. A box is left NaN unless BOTH sides have at least
    `min_datasets_per_cell` datasets.

    `relative=True` divides Δ by the parent-side average magnitude (a fractional
    improvement over the platform baseline); boxes where that baseline is ~0 are
    dropped. `relative=False` (default) is the raw metric-unit Δ.

    `pval` is a two-sided Mann-Whitney U on the two sets of per-dataset means
    (NaN unless each side has >= `min_datasets_for_test` datasets).
    """
    if style is None:
        style = pooled_style()
    if agg not in ("mean", "median") or across not in ("mean", "median"):
        raise ValueError("agg and across must be 'mean' or 'median'")
    meta = style.split_metrics[metric_key]
    value_col = meta["value_col"]
    hib = bool(meta["higher_is_better"])
    floor = (style.min_cells_per_box if min_cells_per_box is None
             else min_cells_per_box)
    bins = list(style.n_tx_bin_labels)
    eps = 1e-12

    df = pooled
    if value_col == "marker_frac" and "marker_frac" not in df.columns:
        with np.errstate(invalid="ignore", divide="ignore"):
            df = df.assign(marker_frac=np.where(
                df["total_tx"] > 0, df["marker_tx"] / df["total_tx"], np.nan))
    if "n_tx_bin" not in df.columns:
        df = df.assign(n_tx_bin=assign_n_tx_bin(df["n_tx"], style))

    empty = pd.DataFrame(np.nan, index=list(cell_types), columns=bins)
    zeros = lambda: empty.copy().fillna(0).astype(int)
    out = DeltaMatrix(metric_key, empty.copy(),
                      zeros(), empty.copy(),
                      hib, relative, parent_variant, daughter_variant,
                      agg, across, n_parent=zeros(), n_daughter=zeros())
    if not cell_types:
        return out

    sub = df[df["variant"].isin([parent_variant, daughter_variant])]
    sub = sub.dropna(subset=["predicted_annotation", value_col, "n_tx_bin"])
    sub = sub[sub["predicted_annotation"].isin(cell_types)]
    if sub.empty:
        return out

    keys = ["predicted_annotation", "n_tx_bin", dataset_col, "variant"]
    inner = (sub.groupby(keys, observed=True)[value_col]
                .agg(["mean", "median", "size"]).reset_index())
    inner["stat"] = inner[agg]
    out.per_dataset = (inner[inner["size"] >= floor]
                       .drop(columns="stat")
                       .rename(columns={"predicted_annotation": "cell_type", dataset_col: "dataset",
                                        "mean": f"mean_{value_col}",
                                        "median": f"median_{value_col}", "size": "n_cells"}))

    # UNPAIRED contrast. Each side is reduced to one number per (box, dataset)
    # (the per-dataset cell mean, `stat`), keeping only datasets that clear the
    # per-box floor. Δ then compares the ACROSS-DATASET average of the parent
    # side to that of the daughter side, each average taken over that variant's
    # OWN qualifying datasets (the two sets need not match). This is
    #   Δ = across_D[ mean(parent) ]  -  across_D[ mean(daughter) ]
    # oriented by higher_is_better, i.e. "average of averages" per side, then
    # differenced -- so a dataset with only parent (or only daughter) support
    # still contributes to its side.
    def _by_box(variant):
        v = inner[(inner["variant"] == variant) & (inner["size"] >= floor)]
        means, ids = {}, {}
        for k, g in v.groupby(["predicted_annotation", "n_tx_bin"],
                              observed=True):
            means[k] = g["stat"].to_numpy(dtype=float)
            ids[k] = set(g[dataset_col])
        return means, ids
    par_means, par_ids = _by_box(parent_variant)
    dau_means, dau_ids = _by_box(daughter_variant)

    across_fn = np.mean if across == "mean" else np.median
    for ct in cell_types:
        for b in bins:
            pm = par_means.get((ct, b), _EMPTY)
            dm_ = dau_means.get((ct, b), _EMPTY)
            npar, ndau = len(pm), len(dm_)
            # Support counts (datasets behind each side's average) + paired
            # overlap for reference. These are recorded for every box.
            out.n_parent.loc[ct, b] = npar
            out.n_daughter.loc[ct, b] = ndau
            out.n_datasets.loc[ct, b] = len(
                par_ids.get((ct, b), _EMPTYSET) & dau_ids.get((ct, b), _EMPTYSET))
            # Draw only where BOTH sides have enough datasets to average.
            if npar < min_datasets_per_cell or ndau < min_datasets_per_cell:
                continue
            P = float(across_fn(pm))
            D = float(across_fn(dm_))
            signed = (D - P) if hib else (P - D)
            if relative:
                if abs(P) <= eps:
                    continue
                signed = signed / abs(P)
            out.delta.loc[ct, b] = signed
            # Unpaired significance: two-sided Mann-Whitney U on the two sets of
            # per-dataset means (dataset-level test; direction read from sign).
            if npar >= min_datasets_for_test and ndau >= min_datasets_for_test:
                _, _, pval = _mannwhitney(pm, dm_, alternative="two-sided")
                out.pval.loc[ct, b] = pval

    out.delta = out.delta.reindex(index=list(cell_types), columns=bins)
    out.n_datasets = out.n_datasets.reindex(
        index=list(cell_types), columns=bins).fillna(0).astype(int)
    out.n_parent = out.n_parent.reindex(
        index=list(cell_types), columns=bins).fillna(0).astype(int)
    out.n_daughter = out.n_daughter.reindex(
        index=list(cell_types), columns=bins).fillna(0).astype(int)
    out.pval = out.pval.reindex(index=list(cell_types), columns=bins)
    return out


def draw_celltype_ntx_heatmap(ax, dm: DeltaMatrix, *, style: Style = None,
                              cmap=None, vmax=None, robust=True,
                              annot="value", value_fmt=None, show_stars=True,
                              show_support=False, na_color="#f0f0f0",
                              grid=True, fontsize=7, star_fontsize=7,
                              xtick_rotation=0,
                              star_color_pos="#111111", star_color_neg="#d62728"):
    """Draw one metric's Delta heatmap into `ax`. Returns the AxesImage (pass it
    to `fig.colorbar`). Colour scale is symmetric about 0 so the diverging
    palette's white sits exactly at "no difference"; `vmax` defaults to the 98th
    percentile of |Delta| (`robust=True`) or the max (`robust=False`).

    `annot`: "value" writes the Delta in each cell, None writes nothing.
    `show_stars` overlays signed-rank significance (colour by sign of Delta).
    `show_support` (toggle, default off) overlays "n_parent/n_daughter" in each
    box's top-left corner -- the number of datasets whose parent resp. daughter
    group clears the per-box floor -- so asymmetric support is visible at a
    glance. NaN cells (no qualifying box in enough datasets) are painted
    `na_color`."""
    if style is None:
        style = pooled_style()
    if cmap is None:
        cmap = brand_delta_cmap(style, dm.parent_variant, dm.daughter_variant)
    cmap = cmap.copy()
    cmap.set_bad(na_color)

    M = dm.delta.to_numpy(dtype=float)
    finite = M[np.isfinite(M)]
    if vmax is None:
        if finite.size == 0:
            vmax = 1.0
        elif robust:
            vmax = float(np.percentile(np.abs(finite), 98))
        else:
            vmax = float(np.max(np.abs(finite)))
        vmax = vmax if (np.isfinite(vmax) and vmax > 0) else 1.0
    norm = Normalize(vmin=-vmax, vmax=vmax)

    Mm = np.ma.masked_invalid(M)
    im = ax.imshow(Mm, aspect="auto", cmap=cmap, norm=norm, origin="upper",
                   interpolation="nearest")

    rows = list(dm.delta.index)
    cols = list(dm.delta.columns)
    ax.set_xticks(range(len(cols)))
    _ha = "center" if xtick_rotation == 0 else "right"
    ax.set_xticklabels(cols, rotation=xtick_rotation, ha=_ha,
                       rotation_mode="anchor")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel("Assigned transcript count")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    if grid:
        ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)

    if value_fmt is None:
        value_fmt = ((lambda v: f"{v:+.0%}") if dm.relative
                     else _auto_fmt(vmax))

    have_counts = dm.n_parent is not None and dm.n_daughter is not None
    for i, ct in enumerate(rows):
        for j, b in enumerate(cols):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            tcolor = "white" if abs(v) > 0.6 * vmax else "#222222"
            star = _delta_p_to_stars(dm.pval.iloc[i, j]) if show_stars else ""
            has_val = annot == "value"
            if has_val:
                ax.text(j, i - (0.16 if star else 0.0), value_fmt(v),
                        ha="center", va="center", color=tcolor,
                        fontsize=fontsize)
            if star:
                scolor = star_color_pos if v >= 0 else star_color_neg
                ax.text(j, i + (0.20 if has_val else 0.0), star,
                        ha="center", va="center", color=scolor,
                        fontsize=star_fontsize, fontweight="bold")
            if show_support and have_counts:
                ax.text(j - 0.46, i - 0.44,
                        f"{int(dm.n_parent.iloc[i, j])}/"
                        f"{int(dm.n_daughter.iloc[i, j])}",
                        ha="left", va="top", color=tcolor, fontsize=5,
                        alpha=0.85)
    return im


def _delta_cbar(fig, im, ax, dm: DeltaMatrix, style: Style, *, label=None,
                parent_label="Plat-seg original", daughter_label="EBB&Flow split"):
    meta = style.split_metrics[dm.metric_key]
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if label is None:
        unit = "relative \u0394" if dm.relative else "\u0394"
        label = (f"{unit} {meta['title']}\n"
                 f"\u2190 {parent_label}    {daughter_label} \u2192")
    cb.set_label(label, fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    return cb


def _drop_empty_rows(dm: DeltaMatrix) -> DeltaMatrix:
    """Return a copy of `dm` with cell-type rows that have no drawable Delta
    (all-NaN) removed, keeping every frame in sync."""
    keep = dm.delta.notna().any(axis=1)
    kept = dm.delta.index[keep]
    return replace(
        dm,
        delta=dm.delta.loc[kept], pval=dm.pval.loc[kept],
        n_datasets=dm.n_datasets.loc[kept],
        n_parent=None if dm.n_parent is None else dm.n_parent.loc[kept],
        n_daughter=None if dm.n_daughter is None else dm.n_daughter.loc[kept])


def celltype_ntx_delta_heatmap(pooled, metric_key, cell_types, *,
                               style: Style = None, panel_w=5.2, row_h=0.34,
                               header_in=0.9, cbar=True, drop_empty_rows=True,
                               parent_label="Plat-seg original",
                               daughter_label="EBB&Flow split",
                               matrix_kwargs=None, **draw_kwargs):
    """Standalone single-metric Delta heatmap figure (compute + draw + colorbar).

    Row/column semantics and the Delta definition are documented on
    `celltype_ntx_delta_matrix`. Cell-type rows with no drawable value (all-NaN
    Delta across every bin) are dropped unless `drop_empty_rows=False`.
    `parent_label` / `daughter_label` name the two poles on the colorbar.
    `matrix_kwargs` is forwarded to the matrix computation (e.g. `relative=True`,
    `min_datasets_per_cell=3`, `agg="median"`); remaining kwargs (e.g.
    `show_support=True`) go to `draw_celltype_ntx_heatmap`.

    Returns `(fig, dm)` where `dm` is the (possibly row-filtered) DeltaMatrix."""
    if style is None:
        style = pooled_style()
    if not cell_types:
        print(f"[{metric_key}] no qualifying cell types; no figure")
        return None
    dm = celltype_ntx_delta_matrix(pooled, metric_key, cell_types, style=style,
                                   **(matrix_kwargs or {}))
    if drop_empty_rows:
        dm = _drop_empty_rows(dm)
    n = len(dm.delta.index)
    if n == 0:
        print(f"[{metric_key}] no cell type has a drawable Delta; no figure")
        return None
    fig, ax = plt.subplots(figsize=(panel_w, header_in + row_h * n))
    im = draw_celltype_ntx_heatmap(ax, dm, style=style, **draw_kwargs)
    meta = style.split_metrics[metric_key]
    # Δ title whose subtraction order mirrors how the matrix orients Δ (see
    # celltype_ntx_delta_matrix): lower-is-better metrics difference
    # parent − daughter, higher-is-better difference daughter − parent, so the
    # sign convention (+ = EBB&Flow wins) is stated on the panel and matches the
    # colorbar poles. U+2212 (minus) not '-', to disambiguate from the hyphen in
    # "Plat-seg".
    unit = "relative \u0394" if dm.relative else "\u0394"
    if meta["higher_is_better"]:
        direction = f"{daughter_label} \u2212 {parent_label}"
    else:
        direction = f"{parent_label} \u2212 {daughter_label}"
    ax.set_title(f"{unit} {meta['title']}\n({direction})", fontsize=9, pad=6)
    if cbar:
        _delta_cbar(fig, im, ax, dm, style,
                    parent_label=parent_label, daughter_label=daughter_label)
    fig.tight_layout()
    if dm.per_dataset is not None:
        attach_data(fig, dm.per_dataset[dm.per_dataset["cell_type"].isin(dm.delta.index)],
                    "per_dataset")
    attach_data(fig, dm.delta.rename_axis("cell_type"), "delta")
    attach_data(fig, dm.n_parent.rename_axis("cell_type"), "n_datasets_parent")
    attach_data(fig, dm.n_daughter.rename_axis("cell_type"), "n_datasets_daughter")
    attach_data(fig, dm.pval.rename_axis("cell_type"), "p_two_sided_mann_whitney")
    return fig, dm
