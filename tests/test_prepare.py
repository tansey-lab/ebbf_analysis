"""Stage 0: bundles, references and baseline runs from synthetic provider downloads."""
import gzip
import os
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest
import shapely

from conftest import deposit
from ebbf_analysis import io
from ebbf_analysis.prepare import PrepareError, baselines, bundle, compare, platforms, references
from ebbf_analysis.references import files

RNG = np.random.default_rng(0)
GENES = ["GA", "GB", "GC", "GD"]


def squares(centres, half):
    """Vertex table (cell_id, vertex_x, vertex_y) of one square per cell."""
    rows = []
    for cid, (x, y) in centres.items():
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
            rows.append((cid, x + dx * half, y + dy * half))
    return pd.DataFrame(rows, columns=["cell_id", "vertex_x", "vertex_y"])


def write_xenium(folder, n_cells=6):
    os.makedirs(os.path.join(folder, "outs"), exist_ok=True)
    centres = {f"cell{i:03d}-1": (60.0 + 30 * i, 80.0) for i in range(n_cells)}
    rows = []
    for cid, (x, y) in centres.items():
        for k in range(8):
            rows.append((cid, int(k < 5), GENES[k % 4], x + RNG.normal(0, 3), y + RNG.normal(0, 3)))
    rows.append(("UNASSIGNED", 0, "NegControlProbe_1", 10.0, 10.0))
    tx = pd.DataFrame(rows, columns=["cell_id", "overlaps_nucleus", "feature_name", "x_location", "y_location"])
    tx.insert(0, "transcript_id", np.arange(len(tx), dtype=np.uint64) + 281474976710656)
    tx["z_location"], tx["qv"] = 1.0, 30.0
    tx["is_gene"] = ~tx["feature_name"].str.startswith("NegControl")
    tx.to_parquet(os.path.join(folder, "outs", "transcripts.parquet"))
    squares(centres, 4).to_parquet(os.path.join(folder, "outs", "nucleus_boundaries.parquet"))
    squares(centres, 9).to_parquet(os.path.join(folder, "outs", "cell_boundaries.parquet"))


def write_cosmx(folder):
    os.makedirs(folder, exist_ok=True)
    rows = []
    for fov in (1, 2):
        for c in range(1, 5):
            cx, cy = 1000.0 * fov + 120 * c, 3000.0 + 50 * c
            for k in range(12):
                comp = "Nuclear" if k < 6 else "Cytoplasm"
                px, py = cx + RNG.normal(0, 15), cy + RNG.normal(0, 15)
                rows.append((fov, c, f"c_1_{fov}_{c}", 0, 0, px, py, 3, GENES[k % 4], comp))
        rows.append((fov, 0, f"c_1_{fov}_0", 0, 0, 1000.0 * fov, 2900.0, 3, "Negative1", None))
        rows.append((fov, 0, f"c_1_{fov}_0", 0, 0, 1000.0 * fov + 4255, 7155.0, 3, "GA", None))
    df = pd.DataFrame(rows, columns=["fov", "cell_ID", "cell", "x_local_px", "y_local_px", "x_global_px",
                                     "y_global_px", "z", "target", "CellComp"])
    with gzip.open(os.path.join(folder, "S0_tx_file.csv.gz"), "wt") as fh:
        df.to_csv(fh, index=False)
    return df


def write_merfish(folder, regions=(1, 2)):
    for r in regions:
        d = os.path.join(folder, f"region_R{r}")
        os.makedirs(d, exist_ok=True)
        rows, polys = [], []
        for c in range(3):
            eid = 3717117300000000000 + 100 * r + c
            x, y = 500.0 * r + 40 * c, 200.0
            for k in range(5):
                rows.append((k, 1, x + RNG.normal(0, 2), y + RNG.normal(0, 2), 0, 0, 0, 7, 0.9, GENES[k % 4], "ENST", eid))
            for z in range(7):
                polys.append((c, eid, z, shapely.MultiPolygon([shapely.box(x - 8, y - 8, x + 8, y + 8)]).wkb))
        rows.append((9, 2, 500.0 * r, 260.0, 0, 0, 0, 7, 0.9, "Blank-0001", "ENST", -1))
        tx = pd.DataFrame(rows, columns=["", "barcode_id", "global_x", "global_y", "global_z", "x", "y", "fov",
                                         "transcript_score", "gene", "transcript_id", "cell_id"])
        tx.to_parquet(os.path.join(d, f"run_region_R{r}_detected_transcripts.parquet"))
        pd.DataFrame(polys, columns=["ID", "EntityID", "ZIndex", "Geometry"]).to_parquet(
            os.path.join(d, f"run_region_R{r}_cell_boundaries.parquet"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    dl = tmp_path / "downloads"
    write_xenium(str(dl / "10x" / "cervical_xenium"))
    write_cosmx(str(dl / "bruker" / "kidney"))
    write_merfish(str(dl / "vizgen" / "breast"))
    r = deposit(tmp_path / "dep")
    # tma.npz is ebbf's (build_stdataset); stand in for it here
    monkeypatch.setattr(bundle, "build_tma", lambda b, w: np.savez(os.path.join(b, "tma.npz"), box_width=w))
    return {**r, "downloads": str(dl), "tmp": tmp_path}


def test_xenium_bundle(world):
    b = bundle.prepare_sample("cervical_xenium", world["downloads"], log=lambda *a: None)
    pts = pl.read_parquet(io.transcripts_path("cervical_xenium"))
    assert pts.columns == ["transcript_id", "cell_id", "overlaps_nucleus", "feature_name", "x", "y", "is_gene"]
    assert pts.schema["transcript_id"] == pl.UInt64 and pts.schema["x"] == pl.Float32
    assert pts.schema["overlaps_nucleus"] == pl.UInt8 and pts["is_gene"].sum() == len(pts) - 1
    nuc = gpd.read_parquet(io.boundaries_path("cervical_xenium", True))
    assert list(nuc.index) == sorted(nuc.index) and nuc.index.name == "cell_id" and len(nuc) == 6
    regions = gpd.read_parquet(os.path.join(b, "tma_shapes.parquet"))
    x0, y0, x1, y1 = nuc.total_bounds
    assert np.allclose(regions.geometry.iloc[0].bounds, (x0 - 50, y0 - 50, x1 + 50, y1 + 50))
    assert int(np.load(os.path.join(b, "tma.npz"))["box_width"]) == 400
    with pytest.raises(PrepareError, match="already holds a bundle"):
        bundle.prepare_sample("cervical_xenium", world["downloads"], log=lambda *a: None)


def test_cosmx_wtx_bundle(world):
    bundle.prepare_sample("kidney_cosmx", world["downloads"], log=lambda *a: None)
    pts = pl.read_parquet(io.transcripts_path("kidney_cosmx"))
    assert pts.columns == ["transcript_id", "cell", "feature_name", "x", "y", "cell_id",
                           "overlaps_nucleus", "is_gene"]
    assert pts["transcript_id"].to_list() == list(range(len(pts)))
    assert np.isclose(pts["x"][0], 1120 * 0.12028, atol=3)
    assert (pts.filter(pl.col("cell_id") == "UNASSIGNED")["cell"].str.ends_with("_0")).all()
    assert pts.filter(pl.col("feature_name") == "Negative1")["is_gene"].to_list() == [False, False]
    nuc = gpd.read_parquet(io.boundaries_path("kidney_cosmx", True))
    cells = gpd.read_parquet(io.boundaries_path("kidney_cosmx", False))
    assert set(nuc.index) <= set(cells.index) and len(cells) == 8
    assert all(g.equals(g.convex_hull) for g in nuc.geometry)
    regions = gpd.read_parquet(os.path.join(io.sample_dir("kidney_cosmx"), "tma_shapes.parquet"))
    assert len(regions) == 2
    fov1 = pts.filter(pl.col("cell").str.starts_with("c_1_1_"))
    assert np.isclose(regions.geometry.iloc[0].bounds[0], fov1["x"].min() + 60)


def test_merfish_regions_are_merged_in_order(world):
    bundle.prepare_sample("breast_merfish", world["downloads"], log=lambda *a: None)
    pts = pl.read_parquet(io.transcripts_path("breast_merfish"))
    assert pts.columns == ["transcript_id", "x", "y", "feature_name", "cell_id", "is_gene", "overlaps_nucleus"]
    assert pts["x"][0] < 700 < pts["x"][-1]                  # R1 rows, then R2 rows
    assert pts.filter(~pl.col("is_gene"))["cell_id"].to_list() == ["UNASSIGNED"] * 2
    cells = gpd.read_parquet(io.boundaries_path("breast_merfish", False))
    nuc = gpd.read_parquet(io.boundaries_path("breast_merfish", True))
    assert len(cells) == 6 and (cells["ZIndex"] == 3).all()
    assert np.allclose(nuc.area.values, 0.25 * cells.area.values)


def test_compare_flags_differences(world, tmp_path):
    bundle.prepare_sample("cervical_xenium", world["downloads"], log=lambda *a: None)
    other = tmp_path / "other"
    shutil.copytree(world["data"], other / "data")
    out = []
    # identical apart from tma.npz, which the stand-in leaves without ebbf's arrays
    assert compare.compare("cervical_xenium", str(other), log=out.append) == len(compare.TMA_KEYS)
    path = os.path.join(other, "data", "public_10x", "cervical_xenium",
                        "spatialdata.zarr/points/transcripts/points.parquet")
    pl.read_parquet(path).with_columns(pl.col("feature_name").str.replace("GA", "GZ")).write_parquet(path)
    out = []
    assert compare.compare("cervical_xenium", str(other), log=out.append) > len(compare.TMA_KEYS)
    assert any("DIFF  transcripts.feature_name" in line for line in out)


def test_label_masks_to_polygons():
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[5:15, 5:15] = 3
    labels[20:30, 22:38] = 7
    g = platforms._labels_to_polygons(labels, x_mm=1.0, y_mm=2.0)
    assert sorted(g["cell_id_local"]) == [3, 7]
    s = platforms.COSMX_UM_PER_PIXEL
    a = g.set_index("cell_id_local").geometry
    assert np.isclose(a[3].area, 100 * s * s) and np.isclose(a[7].bounds[0], 1000 + 22 * s)
    assert np.isclose(a[3].bounds[3], 2000 - 5 * s)               # rows run down, y up


def test_baseline_runs(world):
    rows = {r["sample"]: r for r in baselines.runs(world["downloads"],
                                                   ["cervical_xenium", "kidney_cosmx", "breast_merfish"])}
    x = rows["cervical_xenium"]
    assert x["proseg_mode"] == "xenium" and x["proseg_input"].endswith("outs/transcripts.parquet")
    assert x["segger_input"].endswith("outs") and x["segger_args"] == "-"
    assert x["proseg_out"] == os.path.join(world["results"], "proseg", "cervical_xenium")
    c = rows["kidney_cosmx"]
    assert c["proseg_mode"] == "cosmx" and c["segger_input"] == os.path.dirname(c["proseg_input"])
    m = rows["breast_merfish"]
    assert m["proseg_mode"] == "merscope" and m["proseg_input"].endswith(".csv.gz")
    assert m["segger_args"] == "--prediction-mode cell"
    assert sorted(os.listdir(m["segger_input"])) == ["cell_boundaries.parquet", "detected_transcripts.parquet"]
    assert len(pd.read_csv(m["proseg_input"])) == 2 * 16
    shutil.copytree(os.path.join(world["downloads"], "bruker", "kidney"),
                    os.path.join(world["downloads"], "bruker", "breast"))
    assert baselines.runs(world["downloads"], ["breast_cosmx"])[0]["segger_input"] == "-"


def test_references_as_distributed(world, tmp_path):
    dl = world["downloads"]
    os.makedirs(os.path.join(dl, "spatch", "coad"))
    open(os.path.join(dl, "spatch", "coad", "scrna.h5ad"), "w").write("x")
    os.makedirs(os.path.join(dl, "cellxgene"))
    name = os.path.basename(files.REFERENCE_FILES["breast_raw"])
    open(os.path.join(dl, "cellxgene", name), "w").write("y")
    missing = references.prepare_references(dl, log=lambda *a: None)
    assert open(files.reference_file("spatch_scrna_coad")).read() == "x"
    assert open(files.reference_file("breast_raw")).read() == "y"
    import json
    assert json.load(open(files.reference_file("spatch_harmonized_types")))["Kupffer"] == "Macrophage"
    assert json.load(open(files.reference_file("public_10x_harmonized_types")))["pericyte"] == "SMC"
    assert any(m.startswith("public_10x_scrna") for m in missing)
    assert any(m.startswith("pancreas_raw") for m in missing)
