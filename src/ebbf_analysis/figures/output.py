"""Where the paper's figure panels are written, and how.

Every figure script saves through `save(fig, name, ...)`. The panel `name` is looked
up in LAYOUT, and the PDF goes to <output>/outputs/figures/<folder>/<name>.pdf for
every folder that lists it. A panel not in LAYOUT is not part of the paper and is not
written. The assembled figure_N.pdf / .ai files are made by hand from
these panels.

Source data. A figure script records the tables a panel is drawn from with
`attach_data(fig, table, part)` before saving it; `save` then writes them to
<output>/outputs/source_data/<folder>/<name>/<part>.parquet next to the PDF, and
`build_source_data()` assembles one workbook per paper figure, one sheet per panel
(Nature's Source Data format), titled by PAPER_LABELS. Record the values a statistic or test is computed
from (per cell, per dataset, ...), not only what the axes show: a bar of bootstrap
medians gets the per-cell values plus the plotted median and CI.
"""
from __future__ import annotations

import io
import os
import sys
from typing import Optional

import pandas as pd

from ebbf_analysis.config import get_config

LAYOUT: dict[str, list[str]] = {
    "figure_1": [
        "fig_bar_enrichment_normalized", "fig_bar_ratio_normalized",
        "fig_gain_vs_difficulty_combined", "fig_heatmap_enrichment",
        "fig_heatmap_ratio", "fig_rankbar_de", "fig_rankbar_specificity",
        "fig_st_ratio_linghua", "fig1_per_dataset_cumulative", "fig2_heatmap_r20um",
    ],
    "figure_2": [
        "bracket",
        "fig_bars_enrichment_by_n_tx_cervical_atera",
        "fig_bars_entropy_by_n_tx_cervical_atera",
        "fig_bars_marker_frac_per_celltype_cervical_atera",
        "fig_bars_ratio_by_n_tx_cervical_atera",
        "fig_geometry_by_celltype_ratio_cervical_atera",
        "fig_sankey_reassignment_raw_count_weighted_cervical_atera",
        "fig3_observed_vs_expected_cervical_atera",
        "split_example_j", "split_example_l", "split_example_m", "split_example_n",
        "split_example_r", "split_example_t",
        "split_neighbor_consistency_cervical_atera_umap_fine",
        "split_separate_umaps_cervical_atera_fine", "umap_Macrophage_Tumor",
    ],
    "figure_3": [
        "B_aggregated_contamination_marker_enrichment",
        "candidate08_mmjfpcom-1", "denovo_axial_gallery",
        "denovo_vs_anchored_umap_linghua_extranuclear_vs_full",
        "denovo_vs_anchored_umap_linghua_nuclear_enrichment_scatter",
        "fig_denovo_fraction_floor50", "fig1_tx_budget_partition_floor50",
        "headline2_wall_structure_box", "headline2b_permnull_ef_violin",
        "headline3_asma_residual_coverage_compact", "headline3_asma_residual_coverage_violin",
        "headline3b_asma_vessel_scatter", "P17_AIS_vessel_bx118_by170_SMC_context",
        "panel1_null_violins", "panel3_recall_enrichment",
        "pooled_headline3b_recovery_raw_recovered_null",
    ],
    "supp_figure_bleed_attribution": [
        "fig_bleed_attribution_curves", "fig_bleed_attribution_percentiles",
    ],
    "supp_figure_cell_area": [
        "bars_rho_fold2_mk5_dn50_min100", "scatter_fold2_mk5_dn50_min100",
        "scatter_pooled_fold2_mk5_dn50_min100",
    ],
    "supp_figure_denovo_quality_by_celltype": [
        "A_supp_by_celltype_contam_to_marker_ratio",
        "A_supp_by_celltype_contamination_enrichment", "A_supp_by_celltype_marker_enrichment",
    ],
    "supp_figure_denovo_quality_by_dataset": [
        "C_by_sample_contam_to_marker_ratio", "C_by_sample_contamination_enrichment",
        "C_by_sample_marker_enrichment",
    ],
    "supp_figure_denovo_statistics": ["fig_denovo_fraction_nonlinghua_floor50"],
    "supp_figure_denovo_umap": [
        "denovo_vs_anchored_umap_linghua_extranuclear",
        "denovo_vs_anchored_umap_linghua_nuclear_enrichment_scatter_stack",
        "denovo_vs_anchored_umap_linghua",
    ],
    "supp_figure_more_ablation_examples": [
        "candidate03_kbbhgkbc-1", "candidate04_lbebnahd-1", "candidate06_ejoomhjd-1",
        "candidate09_ipffpnpf-1", "candidate13_lefgapbn-1", "candidate19_glldafec-1",
        "candidate20_icjpnjoo-1",
    ],
    "supp_figure_recovery_ari": [
        "heatmap_headline1_ari", "heatmap_headline1_gl1",
        "pooled_headline1_ari_density_absolute", "pooled_headline1_gl1_density_absolute",
    ],
    "supp_figure_recovery_transfer": [
        "heatmap_headline3b_recovery_recovered_null_vs_median",
        "heatmap_headline3b_recovery_recovered_null_vs_min",
        "heatmap_headline3b_recovery_target_null_vs_median",
        "heatmap_headline3b_recovery_target_null_vs_min",
        "pooled_headline3b_recovery_raw_target_null",
    ],
    "supp_figure_split_by_ctype": [
        "heatmap_pooled_celltype_delta_enrichment_all_cancers",
        "heatmap_pooled_celltype_delta_entropy_all_cancers",
        "heatmap_pooled_celltype_delta_marker_enrichment_all_cancers",
        "heatmap_pooled_celltype_delta_ratio_all_cancers",
        "stack_pooled_celltype_by_n_tx_enrichment_all_cancers",
        "stack_pooled_celltype_by_n_tx_entropy_all_cancers",
        "stack_pooled_celltype_by_n_tx_ratio_all_cancers",
    ],
    "supp_figure_split_by_dataset": [
        "stack_bars_enrichment_by_n_tx_all_cancers", "stack_bars_entropy_by_n_tx_all_cancers",
        "stack_bars_ratio_by_n_tx_all_cancers",
        "stack_geometry_by_celltype_ratio_all_cancers",
        "stack_neighbor_consistency_all_cancers_umap_fine",
    ],
    "supp_figure_transfer": [
        "fig_bar_enrichment_normalized_linghua", "fig_bar_ratio_normalized_linghua",
        "fig_driver_grid", "fig_rankbar_de_linghua", "fig_rankbar_specificity_linghua",
        "fig_st_ratio_spatch",
    ],
}

# The paper figure each folder is, and each panel's letter in it: these title the
# Source Data workbooks and sheets. Only panels listed here go into the Source Data.
PAPER_LABELS: dict[str, tuple[str, dict[str, str]]] = {
    "figure_1": ("Fig. 2", {
        "fig_bar_enrichment_normalized": "a",
        "fig_heatmap_enrichment": "b",
        "fig_bar_ratio_normalized": "c",
        "fig_heatmap_ratio": "d",
        "fig1_per_dataset_cumulative": "e",
        "fig2_heatmap_r20um": "f",
        "fig_rankbar_de": "g",
        "fig_rankbar_specificity": "h",
        "fig_gain_vs_difficulty_combined": "i",
        "fig_st_ratio_linghua": "j",
    }),
    "figure_2": ("Fig. 3", {
        "fig_bars_entropy_by_n_tx_cervical_atera": "a",
        "fig_bars_enrichment_by_n_tx_cervical_atera": "b",
        "fig_bars_ratio_by_n_tx_cervical_atera": "c",
        "fig_bars_marker_frac_per_celltype_cervical_atera": "d",
        "fig_sankey_reassignment_raw_count_weighted_cervical_atera": "e",
        "umap_Macrophage_Tumor": "f",
        "bracket": "g",
        "fig_geometry_by_celltype_ratio_cervical_atera": "h",
        "fig3_observed_vs_expected_cervical_atera": "i",
        "split_example_t": "j",
        "split_example_j": "k",
        "split_example_m": "l",
        "split_example_l": "m",
        "split_separate_umaps_cervical_atera_fine": "n",
        "split_neighbor_consistency_cervical_atera_umap_fine": "o",
    }),
    "figure_3": ("Fig. 4", {
        "candidate08_mmjfpcom-1": "a",
        "pooled_headline3b_recovery_raw_recovered_null": "b",
        "fig_denovo_fraction_floor50": "c",
        "fig1_tx_budget_partition_floor50": "d",
        "B_aggregated_contamination_marker_enrichment": "e",
        "panel1_null_violins": "f",
        "denovo_axial_gallery": "g",
        "denovo_vs_anchored_umap_linghua_nuclear_enrichment_scatter": "h",
        "denovo_vs_anchored_umap_linghua_extranuclear_vs_full": "i",
        "P17_AIS_vessel_bx118_by170_SMC_context": "j",
        "headline2_wall_structure_box": "k",
        "headline3_asma_residual_coverage_compact": "l",
        "headline3b_asma_vessel_scatter": "m",
    }),
    "supp_figure_bleed_attribution": ("Supp. Fig. 4", {
        "fig_bleed_attribution_percentiles": "a",
        "fig_bleed_attribution_curves": "b",
    }),
    "supp_figure_cell_area": ("Supp. Fig. 13", {
        "bars_rho_fold2_mk5_dn50_min100": "a",
        "scatter_fold2_mk5_dn50_min100": "b",
        "scatter_pooled_fold2_mk5_dn50_min100": "c",
    }),
    "supp_figure_denovo_quality_by_celltype": ("Supp. Fig. 12", {
        "A_supp_by_celltype_contamination_enrichment": "a",
        "A_supp_by_celltype_marker_enrichment": "b",
    }),
    "supp_figure_denovo_quality_by_dataset": ("Supp. Fig. 11", {
        "C_by_sample_contamination_enrichment": "a",
        "C_by_sample_marker_enrichment": "b",
    }),
    "supp_figure_denovo_statistics": ("Supp. Fig. 10", {
        "fig_denovo_fraction_nonlinghua_floor50": "",
    }),
    "supp_figure_denovo_umap": ("Supp. Fig. 14", {
        "denovo_vs_anchored_umap_linghua": "a",
        "denovo_vs_anchored_umap_linghua_nuclear_enrichment_scatter_stack": "b",
        "denovo_vs_anchored_umap_linghua_extranuclear": "c",
    }),
    "supp_figure_recovery_ari": ("Supp. Fig. 9", {
        "pooled_headline1_ari_density_absolute": "a",
        "pooled_headline1_gl1_density_absolute": "b",
        "heatmap_headline1_ari": "c",
        "heatmap_headline1_gl1": "d",
    }),
    "supp_figure_recovery_transfer": ("Supp. Fig. 8", {
        "pooled_headline3b_recovery_raw_target_null": "a",
        "heatmap_headline3b_recovery_recovered_null_vs_median": "b",
        "heatmap_headline3b_recovery_recovered_null_vs_min": "c",
        "heatmap_headline3b_recovery_target_null_vs_median": "d",
        "heatmap_headline3b_recovery_target_null_vs_min": "e",
    }),
    "supp_figure_split_by_ctype": ("Supp. Fig. 7", {
        "heatmap_pooled_celltype_delta_enrichment_all_cancers": "a",
        "heatmap_pooled_celltype_delta_ratio_all_cancers": "b",
        "heatmap_pooled_celltype_delta_marker_enrichment_all_cancers": "c",
        "heatmap_pooled_celltype_delta_entropy_all_cancers": "d",
    }),
    "supp_figure_split_by_dataset": ("Supp. Fig. 6", {
        "stack_bars_enrichment_by_n_tx_all_cancers": "a",
        "stack_bars_ratio_by_n_tx_all_cancers": "b",
        "stack_bars_entropy_by_n_tx_all_cancers": "c",
        "stack_geometry_by_celltype_ratio_all_cancers": "d",
        "stack_neighbor_consistency_all_cancers_umap_fine": "e",
    }),
    "supp_figure_transfer": ("Supp. Fig. 5", {
        "fig_bar_enrichment_normalized_linghua": "a",
        "fig_bar_ratio_normalized_linghua": "b",
        "fig_rankbar_de_linghua": "c",
        "fig_rankbar_specificity_linghua": "d",
        "fig_driver_grid": "e",
        "fig_st_ratio_spatch": "f",
    }),
}
# Image-only panels: in the paper, but with no numeric source data.
IMAGE_PANELS = {"denovo_axial_gallery"}

_FOLDERS_OF: dict[str, list[str]] = {}
for _folder, _panels in LAYOUT.items():
    for _p in _panels:
        _FOLDERS_OF.setdefault(_p, []).append(_folder)


def figures_root() -> str:
    return os.path.join(get_config().root("output_root"), "figures")


def source_data_root() -> str:
    return os.path.join(get_config().root("output_root"), "source_data")


def tables_dir(script: str) -> str:
    """Where a figure script writes non-figure outputs (summary tables)."""
    d = os.path.join(get_config().root("output_root"), "tables", script)
    os.makedirs(d, exist_ok=True)
    return d


def folders_for(name: str) -> list[str]:
    """Figure folders a panel belongs to ([] if it is not in the paper)."""
    return list(_FOLDERS_OF.get(name, []))


# Text sizes (pt) as printed on the page, for panels saved at an exact size. Such a
# panel is drawn on a native canvas `scale` times its box and scaled down by `save`,
# so a size set in the code prints at 1/scale of itself; `page_type` corrects for that.
TYPE_PT = {'tick': 5, 'label': 6, 'title': 6, 'legend': 6,
           'row': 4.5}      # dense row labels: heatmap cell types, Fig. 3g pairs


def page_type(scale: float):
    """rc context for drawing a panel on a canvas `scale` times larger than the box
    it is saved into (save(..., size_pt=box)): tick labels, axis labels, titles and
    legends print at TYPE_PT. Text drawn with an explicit fontsize is unaffected."""
    import matplotlib as mpl
    return mpl.rc_context({
        'xtick.labelsize': TYPE_PT['tick'] * scale,
        'ytick.labelsize': TYPE_PT['tick'] * scale,
        'axes.labelsize':  TYPE_PT['label'] * scale,
        'axes.titlesize':  TYPE_PT['title'] * scale,
        'legend.fontsize': TYPE_PT['legend'] * scale,
    })


def panel_canvas(box_pt: tuple, scale: float) -> tuple:
    """figsize (inches) of a native canvas `scale` times a (w, h) box in points:
    draw on it inside page_type(scale), then save(..., size_pt=box_pt)."""
    return (box_pt[0] * scale / 72, box_pt[1] * scale / 72)


def top_legend(fig, handles, **kwargs) -> float:
    """Legend in a strip across the top of the figure, in as few rows as fit (filled
    rows first: 6 entries go 6, 3 or 2 to a row), tightening the spacing before
    dropping a column. Entries read left to right, row by row. Returns the figure
    fraction it takes, to keep the axes below:
    fig.tight_layout(rect=(0, 0, 1, 1 - fraction)). kwargs go to fig.legend."""
    n = len(handles)

    def _rowwise(ncol):
        # matplotlib fills legend columns top to bottom; order the handles so the
        # rows read in the given order instead
        rows = [handles[i:i + ncol] for i in range(0, n, ncol)]
        return [r[c] for c in range(ncol) for r in rows if c < len(r)]

    ncols = [n] + [c for c in (3, 2) if c < n and n % c == 0]
    ncols += [c for c in range(n - 1, 0, -1) if c not in ncols]
    spacings = [dict(columnspacing=1.0, handlelength=1.2, handletextpad=0.4),
                dict(columnspacing=0.6, handlelength=0.8, handletextpad=0.3)]
    for ncol in ncols:
        for sp in spacings:
            leg = fig.legend(handles=_rowwise(ncol), loc='upper center', bbox_to_anchor=(0.5, 1.0),
                             ncol=ncol, frameon=False, borderaxespad=0.2, **sp, **kwargs)
            fig.canvas.draw()
            bb = leg.get_window_extent()
            if bb.width <= fig.bbox.width or (ncol, sp) == (ncols[-1], spacings[-1]):
                return bb.height / fig.bbox.height
            leg.remove()


def page_pt(role: str) -> float:
    """Font size that prints at TYPE_PT[role] inside a page_type context, for text
    with no rcParam of its own (scaled like the tick labels)."""
    import matplotlib as mpl
    return mpl.rcParams['ytick.labelsize'] * TYPE_PT[role] / TYPE_PT['tick']


def _render(fig, *, size_pt: Optional[tuple] = None, bbox_inches="tight",
            dpi: Optional[float] = None) -> bytes:
    """The panel as PDF bytes. With `size_pt` the page is exactly (w, h) points:
    the figure is reflowed to the target aspect at its native width and the page
    scaled uniformly, so fonts, lines and pads shrink together without
    distorting glyphs."""
    buf = io.BytesIO()
    if size_pt is None:
        kw = {"bbox_inches": bbox_inches}
        if dpi is not None:
            kw["dpi"] = dpi
        fig.savefig(buf, format="pdf", **kw)
        return buf.getvalue()

    from pypdf import PdfReader, PdfWriter, Transformation
    w_pt, h_pt = size_pt
    native_w_in, _ = fig.get_size_inches()
    fig.set_size_inches(native_w_in, native_w_in * h_pt / w_pt)
    fig.canvas.draw()
    fig.savefig(buf, format="pdf", **({"dpi": dpi} if dpi is not None else {}))
    buf.seek(0)
    writer = PdfWriter()
    # transform the writer's copy: pypdf >= 7 refuses to rewrite the contents of
    # a page that is not attached to a writer
    page = writer.add_page(PdfReader(buf).pages[0])
    s = w_pt / float(page.mediabox.width)
    page.add_transformation(Transformation().scale(s, s))
    page.mediabox.lower_left = (0, 0)
    page.mediabox.upper_right = (w_pt, h_pt)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def attach_data(fig, data, part: str = "data") -> None:
    """Record a table that `fig` is drawn from, written as source data by `save`.

    data  DataFrame (a non-default index, e.g. a heatmap's row labels, is kept as
          columns), Series, or dict of equal-length columns
    part  one table per part, e.g. "values", "summary", "tests"; attaching a part
          again replaces it
    """
    from matplotlib.figure import Figure
    if not isinstance(fig, Figure):             # e.g. the pyplot module: data would outlive the panel
        raise TypeError(f"attach_data needs a matplotlib Figure, not {type(fig).__name__}")
    df = data.to_frame() if isinstance(data, pd.Series) else pd.DataFrame(data)
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    df.columns = [str(c) for c in df.columns]
    fig.__dict__.setdefault("_ebbf_source_data", {})[part] = df.copy()


def _write_source_data(fig, name: str, folders: list[str]) -> None:
    parts = getattr(fig, "_ebbf_source_data", {})
    if not parts:
        print(f"  [no source data attached] {name}")
    for folder in folders:
        d = os.path.join(source_data_root(), folder, name)
        if os.path.isdir(d):                    # drop parts from an earlier run of this panel
            for f in os.listdir(d):
                if f.endswith(".parquet") and f[:-len(".parquet")] not in parts:
                    os.remove(os.path.join(d, f))
            if not os.listdir(d):
                os.rmdir(d)
        for part, df in parts.items():
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{part}.parquet")
            df.to_parquet(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)


def save(fig, name: str, *, size_pt: Optional[tuple] = None, bbox_inches="tight",
         dpi: Optional[float] = None, check_page_size: bool = False,
         layout_key: Optional[str] = None) -> list[str]:
    """Write panel `name` as PDF into every figure folder that lists it.

    size_pt          exact page size in points (see _render)
    dpi              resolution of rasterized artists
    bbox_inches      passed to savefig when there is no size_pt
    check_page_size  assert the page equals the figure size (bbox_inches=None)
    layout_key       the LAYOUT entry to place the panel by, when it differs from
                     `name`; the file is still `name`.pdf
    Returns the paths written (empty for a panel that is not in the paper).
    Tables recorded with `attach_data` are written as the panel's source data.
    """
    folders = folders_for(layout_key or name)
    if not folders:
        print(f"  [not in the paper layout, not saved] {name}")
        return []
    data = _render(fig, size_pt=size_pt, bbox_inches=bbox_inches, dpi=dpi)
    if check_page_size:
        from pypdf import PdfReader
        box = PdfReader(io.BytesIO(data)).pages[0].mediabox
        w_in, h_in = fig.get_size_inches()
        assert abs(float(box.width) - 72 * w_in) < 0.5 and abs(float(box.height) - 72 * h_in) < 0.5, \
            f"{name}: page {float(box.width):.1f}x{float(box.height):.1f} pt != figure size"
    paths = []
    for folder in folders:
        d = os.path.join(figures_root(), folder)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{name}.pdf")
        with open(path, "wb") as fh:
            fh.write(data)
        paths.append(path)
        print(f"  {path}")
    _write_source_data(fig, name, folders)
    return paths


def _sheet_title(title: str, used: set) -> str:
    """`title` made a valid, unique Excel sheet name."""
    title = "".join("_" if c in "[]:*?/\\" else c for c in title)[:31]
    stem, k = title, 2
    while title.lower() in used:                # Excel sheet names are case-insensitive
        suffix = f"~{k}"
        title, k = stem[:31 - len(suffix)] + suffix, k + 1
    used.add(title.lower())
    return title


def build_source_data(max_sheet_rows: int = 100_000) -> list[str]:
    """Assemble one Source Data workbook per paper figure from the panels' recorded
    tables, <source_data_root>/SourceData_<figure>.xlsx (e.g. SourceData_Fig2.xlsx).

    One sheet per panel in PAPER_LABELS, titled by its label ("Fig. 2a") and in
    letter order, its parts stacked under a title row, after a first "panels" sheet
    mapping sheets to panel names. A part longer than `max_sheet_rows` goes to
    SourceData_<figure>_large/<sheet>__<part>.csv.gz instead, named in its sheet, so a
    workbook stays within Excel's row limit and the journal's file size. Reports the
    labelled panels without source data (image panels aside) and the recorded panels
    that are not labelled. Returns the workbooks written.
    """
    root = source_data_root()
    written = []
    for folder, (fig_title, letters) in PAPER_LABELS.items():
        d = os.path.join(root, folder)
        recorded = set(os.listdir(d)) if os.path.isdir(d) else set()
        for name in sorted(recorded - set(letters)):
            print(f"  [not labelled, left out] {folder}/{name}")
        stem = "SourceData_" + "".join(c for c in fig_title if c.isalnum())
        panels = []
        for name, letter in letters.items():
            title = f"{fig_title}{letter}"
            if name in recorded:
                panels.append((name, title))
            elif name not in IMAGE_PANELS:
                print(f"  [no source data] {title} ({name})")
        if not panels:
            continue
        xlsx = os.path.join(root, f"{stem}.xlsx")
        index, used = [], {"panels"}
        tmp = xlsx[:-len(".xlsx")] + ".tmp.xlsx"
        with pd.ExcelWriter(tmp, engine="openpyxl") as xw:
            pd.DataFrame(columns=["sheet", "panel", "part", "rows", "file"]).to_excel(
                xw, sheet_name="panels", index=False)
            for name, title in panels:
                sheet = _sheet_title(title, used)
                pd.DataFrame().to_excel(xw, sheet_name=sheet, index=False)
                ws, row = xw.sheets[sheet], 0      # row: 0-based next free row
                for f in sorted(os.listdir(os.path.join(d, name))):
                    part = f[:-len(".parquet")]
                    df = pd.read_parquet(os.path.join(d, name, f))
                    ws.cell(row=row + 1, column=1, value=part)
                    big = None
                    if len(df) > max_sheet_rows:
                        slug = "".join(c if c.isalnum() else "_" for c in sheet)
                        big = os.path.join(f"{stem}_large", f"{slug}__{part}.csv.gz")
                        os.makedirs(os.path.join(root, f"{stem}_large"), exist_ok=True)
                        df.to_csv(os.path.join(root, big), index=False)
                        ws.cell(row=row + 2, column=1, value=f"{len(df)} rows, in {big}")
                        row += 4
                    else:
                        df.to_excel(xw, sheet_name=sheet, startrow=row + 1, index=False)
                        row += len(df) + 4
                    index.append((sheet, name, part, len(df), big or ""))
            pd.DataFrame(index, columns=["sheet", "panel", "part", "rows", "file"]).to_excel(
                xw, sheet_name="panels", index=False)
        os.replace(tmp, xlsx)
        written.append(xlsx)
        mb = os.path.getsize(xlsx) / 2**20
        print(f"  {xlsx}  ({len(panels)} panels, {mb:.1f} MB)")
    return written


def show_figures() -> None:
    """Display the open figures when running under a Jupyter kernel (including
    cell-by-cell in VS Code); otherwise close them, so a figure script never
    blocks on a window and figures do not pile up across panels."""
    import matplotlib.pyplot as plt
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close("all")
