import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from pypdf import PdfReader

from ebbf_analysis.config import configure
from ebbf_analysis.figures import output


@pytest.fixture
def out(tmp_path):
    configure(deposit=str(tmp_path))
    return str(tmp_path / "outputs" / "figures")


def _fig():
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1])
    return fig


def test_save_routes_to_layout_folder_pdf_only(out):
    paths = output.save(_fig(), "fig_bar_enrichment_normalized")
    assert paths == [os.path.join(out, "figure_1", "fig_bar_enrichment_normalized.pdf")]
    assert os.listdir(os.path.join(out, "figure_1")) == ["fig_bar_enrichment_normalized.pdf"]


def test_panel_not_in_layout_is_not_written(out):
    assert output.save(_fig(), "fig_something_exploratory") == []
    assert not os.path.exists(out)


def test_exact_page_size(out):
    path, = output.save(_fig(), "fig_heatmap_enrichment", size_pt=(264, 150))
    box = PdfReader(path).pages[0].mediabox
    assert (round(float(box.width)), round(float(box.height))) == (264, 150)


def test_check_page_size(out):
    path, = output.save(_fig(), "denovo_vs_anchored_umap_linghua", bbox_inches=None,
                        check_page_size=True)
    box = PdfReader(path).pages[0].mediabox
    assert (round(float(box.width)), round(float(box.height))) == (288, 216)


def test_layout_has_no_duplicates_and_pdf_names():
    seen = [p for ps in output.LAYOUT.values() for p in ps]
    assert len(seen) == len(set(seen))
    assert not any(p.endswith((".pdf", ".ai")) for p in seen)


def test_show_figures_closes_outside_a_kernel():
    _fig()
    output.show_figures()
    assert plt.get_fignums() == []


def test_layout_key_places_a_renamed_panel(out):
    path, = output.save(_fig(), "fig_heatmap_enrichment_alt", size_pt=(264, 150),
                        layout_key="fig_heatmap_enrichment")
    assert path == os.path.join(out, "figure_1", "fig_heatmap_enrichment_alt.pdf")
    assert output.save(_fig(), "fig_heatmap_enrichment_alt") == []


def test_attached_data_is_written_beside_the_panel(out):
    import pandas as pd
    fig = _fig()
    output.attach_data(fig, pd.DataFrame({"x": [0, 1], "y": [0, 1]}), "line")
    output.attach_data(fig, pd.Series([1.0, 2.0], index=pd.Index(["a", "b"], name="ct"), name="v"), "bars")
    output.save(fig, "fig_bar_enrichment_normalized")
    d = os.path.join(output.source_data_root(), "figure_1", "fig_bar_enrichment_normalized")
    assert sorted(os.listdir(d)) == ["bars.parquet", "line.parquet"]
    assert list(pd.read_parquet(os.path.join(d, "bars.parquet")).columns) == ["ct", "v"]
    fig = _fig()                                  # a rerun drops parts no longer attached
    output.attach_data(fig, {"x": [0, 1]}, "line")
    output.save(fig, "fig_bar_enrichment_normalized")
    assert os.listdir(d) == ["line.parquet"]


def test_panel_not_in_layout_writes_no_source_data(out):
    fig = _fig()
    output.attach_data(fig, {"x": [0]})
    output.save(fig, "fig_something_exploratory")
    assert not os.path.exists(output.source_data_root())


def test_build_source_data_one_workbook_per_figure(out, capsys):
    import pandas as pd
    fig = _fig()
    output.attach_data(fig, {"x": range(5)}, "small")
    output.attach_data(fig, {"x": range(50)}, "big")
    output.save(fig, "fig_bar_ratio_normalized")              # Fig. 2c
    fig = _fig()
    output.attach_data(fig, {"y": [1.0]})
    output.save(fig, "fig_bar_enrichment_normalized")         # Fig. 2a
    xlsx, = output.build_source_data(max_sheet_rows=10)
    assert xlsx == os.path.join(output.source_data_root(), "SourceData_Fig2.xlsx")
    assert "[no source data] Fig. 2b (fig_heatmap_enrichment)" in capsys.readouterr().out
    sheets = pd.read_excel(xlsx, sheet_name=None, header=None)
    assert list(sheets) == ["panels", "Fig. 2a", "Fig. 2c"]       # letter order
    index = pd.read_excel(xlsx, sheet_name="panels")
    c = index[index["sheet"] == "Fig. 2c"]
    assert list(c["part"]) == ["big", "small"] and list(c["rows"]) == [50, 5]
    big = os.path.join(output.source_data_root(), c["file"].iloc[0])
    assert big.endswith(os.path.join("SourceData_Fig2_large", "Fig__2c__big.csv.gz"))
    assert len(pd.read_csv(big)) == 50
    col = sheets["Fig. 2c"][0].tolist()
    assert col[0] == "big" and col[4] == "small" and col[5] == "x" and col[6:11] == [0, 1, 2, 3, 4]


def test_unlabelled_panel_is_left_out(out, capsys):
    fig = _fig()
    output.attach_data(fig, {"x": [0]})
    output.save(fig, "split_example_n")                     # in LAYOUT, not in the paper
    assert output.build_source_data() == []
    assert "[not labelled, left out] figure_2/split_example_n" in capsys.readouterr().out


def test_paper_labels_are_layout_panels():
    for folder, (_title, letters) in output.PAPER_LABELS.items():
        assert set(letters) <= set(output.LAYOUT[folder]), folder
    titles = [f"{t}{l}" for t, letters in output.PAPER_LABELS.values() for l in letters.values()]
    assert len(titles) == len(set(titles)) and max(map(len, titles)) <= 31


def test_sheet_titles_fit_excel():
    used = set()
    a = output._sheet_title("x" * 40, used)
    b = output._sheet_title("x" * 40, used)
    assert len(a) <= 31 and len(b) <= 31 and a != b


def test_attach_data_needs_a_figure():
    with pytest.raises(TypeError):
        output.attach_data(plt, {"x": [0]})
