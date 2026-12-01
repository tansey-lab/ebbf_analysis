"""Platform readers: a provider's download -> transcripts, nuclei, cells and regions.

Each reader returns a `Sample`:

    points   transcripts (LazyFrame): transcript_id, cell_id, feature_name, x, y (um),
             is_gene, overlaps_nucleus, in the column order and types of the deposit
    nuclei   nucleus polygons (GeoDataFrame indexed by cell_id)
    cells    cell polygons (GeoDataFrame indexed by cell_id)
    regions  the regions the training boxes tile (tma_shapes.parquet)

cell_id is the platform's cell, or "UNASSIGNED".
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import shapely

from ebbf_analysis.prepare import PrepareError, find

UNASSIGNED = "UNASSIGNED"
COSMX_UM_PER_PIXEL = 0.12028
# Training patches are 100 um with 10 um padding; regions are shrunk by half a padded
# patch so that patches drawn inside a region stay inside the imaged area.
PATCH_SIZE, PATCH_PADDING = 100.0, 10.0
FOV_MARGIN = 0.5 * PATCH_SIZE + PATCH_PADDING
XENIUM_REGION_PAD = 50.0     # um around the nuclei
MERFISH_REGION_PAD = 10.0    # um around the transcripts
MERFISH_Z_PLANE = 3
MERFISH_NUCLEUS_SCALE = 0.5


@dataclass
class Sample:
    points: pl.LazyFrame
    nuclei: gpd.GeoDataFrame
    cells: gpd.GeoDataFrame
    regions: gpd.GeoDataFrame


def _regions(boxes) -> gpd.GeoDataFrame:
    boxes = list(boxes)
    return gpd.GeoDataFrame({"Donor Block ID": np.arange(1, len(boxes) + 1)}, geometry=boxes)


def vertices_to_polygons(df: pd.DataFrame, cell_id_col: str = "cell_id",
                         x_col: str = "vertex_x", y_col: str = "vertex_y") -> gpd.GeoDataFrame:
    """Polygons from a vertex table (one row per vertex), indexed by sorted cell id."""
    rows = []
    for cell_id, idx in df.groupby(cell_id_col).groups.items():
        sub = df.loc[idx]
        if len(sub) >= 3:
            rows.append({"cell_id": cell_id, "geometry": shapely.Polygon(sub[[x_col, y_col]].values)})
    return gpd.GeoDataFrame(rows, geometry="geometry").set_index("cell_id")


def csv_to_parquet(csv_path: str, parquet_path: str) -> str:
    """Stream a (gzipped) CSV into parquet once, so it can be scanned lazily."""
    if os.path.isfile(parquet_path):
        return parquet_path
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    tmp = parquet_path + ".partial"
    reader = pacsv.open_csv(csv_path, read_options=pacsv.ReadOptions(block_size=1 << 26))
    with pq.ParquetWriter(tmp, reader.schema) as writer:
        for batch in reader:
            writer.write_batch(batch)
    os.replace(tmp, parquet_path)
    return parquet_path


# =============================================================================
# Xenium and Atera (10x output bundles)
# =============================================================================
def xenium(folder: str) -> Sample:
    tx = pl.scan_parquet(find(folder, "transcripts.parquet"))
    names = tx.collect_schema().names()
    if "is_gene" in names:
        is_gene = pl.col("is_gene")
    else:
        is_gene = pl.col("codeword_category").cast(pl.String).is_in(
            ["predesigned_gene", "custom_gene"])
    points = tx.select(
        pl.col("transcript_id").cast(pl.UInt64),
        pl.col("cell_id").cast(pl.String),
        pl.col("overlaps_nucleus").cast(pl.UInt8),
        pl.col("feature_name").cast(pl.String),
        pl.col("x_location").cast(pl.Float32).alias("x"),
        pl.col("y_location").cast(pl.Float32).alias("y"),
        is_gene.alias("is_gene"),
    )
    nuclei = vertices_to_polygons(pd.read_parquet(find(folder, "nucleus_boundaries.parquet")))
    cells = vertices_to_polygons(pd.read_parquet(find(folder, "cell_boundaries.parquet")))
    x0, y0, x1, y1 = nuclei.total_bounds
    pad = XENIUM_REGION_PAD
    return Sample(points, nuclei, cells, _regions([shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)]))


# =============================================================================
# CosMx WTx (Bruker flat files): convex-hull nuclei and cells
# =============================================================================
def _convex_hull(row):
    from scipy.spatial import ConvexHull, QhullError
    points = np.column_stack((np.array(row["x"]), np.array(row["y"])))
    try:
        hull = ConvexHull(points)
    except (QhullError, ValueError):        # fewer than 3 points, or collinear
        return None
    ring = points[hull.vertices].tolist()
    ring.append(ring[0])
    return [{"x": float(p[0]), "y": float(p[1])} for p in ring]


def _hull_polygons(lf: pl.LazyFrame) -> gpd.GeoDataFrame:
    verts = (lf.group_by("cell_id").agg(pl.col("x"), pl.col("y"))
             .with_columns(pl.struct("x", "y").map_elements(
                 _convex_hull, return_dtype=pl.List(pl.Struct({"x": pl.Float64, "y": pl.Float64})))
                 .alias("hull"))
             .drop(["x", "y"]).explode("hull").unnest("hull")
             .collect().to_pandas())
    verts = verts[~verts["x"].isna()].reset_index(drop=True)
    return vertices_to_polygons(verts, x_col="x", y_col="y")


def _drop_overlapping_nuclei(cells: gpd.GeoDataFrame, nuclei: gpd.GeoDataFrame,
                             frac: float = 0.5, min_area: float = 2.0) -> gpd.GeoDataFrame:
    """Drop nuclei smaller than `min_area` um^2 or with at least `frac` of their area
    inside a neighbouring cell's polygon."""
    geoms, ids, sindex = cells.geometry.tolist(), cells.index.tolist(), cells.sindex
    neighbours = {cid: [] for cid in ids}
    for i, gi in enumerate(geoms):
        for j in sindex.intersection(gi.bounds):
            if j > i and gi.intersects(geoms[j]):
                neighbours[ids[i]].append(geoms[j])
                neighbours[ids[j]].append(gi)

    def inside_neighbour(row):
        area = row.geometry.area
        return any(row.geometry.intersection(n).area >= frac * area
                   for n in neighbours.get(row.name) or [])

    keep = ~nuclei.apply(inside_neighbour, axis=1) & (nuclei.area >= min_area)
    return nuclei[keep].copy()


def cosmx(folder: str, work: str) -> Sample:
    tx = find(folder, "*tx_file.csv*")
    lf = pl.scan_parquet(csv_to_parquet(tx, os.path.join(work, "tx_file.parquet")))
    lf = lf.with_columns(
        (COSMX_UM_PER_PIXEL * pl.col("x_global_px")).alias("x"),
        (COSMX_UM_PER_PIXEL * pl.col("y_global_px")).alias("y"),
        pl.when(pl.col("CellComp").is_not_null()).then(pl.col("cell"))
          .otherwise(pl.lit(UNASSIGNED)).alias("cell_id"),
        pl.when(pl.col("CellComp") == "Nuclear").then(pl.lit(1)).otherwise(pl.lit(0))
          .alias("overlaps_nucleus"),
    ).rename({"target": "feature_name"}).with_columns(
        (~(pl.col("feature_name").str.starts_with("SystemControl")
           | pl.col("feature_name").str.starts_with("Negative"))).alias("is_gene"))

    nuclei = _hull_polygons(lf.filter(pl.col("overlaps_nucleus") == 1))
    cells = _hull_polygons(lf.filter(pl.col("cell_id") != UNASSIGNED))
    nuclei = _drop_overlapping_nuclei(cells, nuclei[nuclei.index.isin(cells.index)])

    fovs = (lf.group_by("fov").agg(pl.col("x").min().alias("x0"), pl.col("x").max().alias("x1"),
                                   pl.col("y").min().alias("y0"), pl.col("y").max().alias("y1"))
            .collect().to_pandas())
    m = FOV_MARGIN
    regions = _regions(shapely.box(fovs["x0"] + m, fovs["y0"] + m, fovs["x1"] - m, fovs["y1"] - m))

    points = lf.with_row_index("transcript_id").select(
        pl.col("transcript_id").cast(pl.UInt64), "cell", "feature_name", "x", "y", "cell_id",
        "overlaps_nucleus", "is_gene")
    return Sample(points, nuclei, cells, regions)


# =============================================================================
# CosMx 6K (SPATCH): nuclei and cells from the platform's label masks
# =============================================================================
def _fov_label_files(directory: str) -> dict[int, str]:
    out = {}
    for name in os.listdir(directory):
        m = re.search(r"_F(\d+)\.tif$", name)
        if m:
            out[int(m.group(1))] = os.path.join(directory, name)
    return out


def _labels_to_polygons(labels: np.ndarray, x_mm: float, y_mm: float) -> gpd.GeoDataFrame:
    """Per-FOV label mask -> global polygons in um (largest part per label)."""
    from rasterio.features import shapes
    from rasterio.transform import Affine
    s = COSMX_UM_PER_PIXEL
    off_x, c = x_mm * 1000.0 / s, y_mm * 1000.0 / s
    transform = Affine(s, 0.0, off_x * s, 0.0, -s, c * s)   # image rows run down, y runs up
    labels = labels.astype(np.int32)
    parts = defaultdict(list)
    for geom, value in shapes(labels, mask=labels > 0, connectivity=8, transform=transform):
        parts[int(value)].append(shapely.geometry.shape(geom))
    ids, geoms = [], []
    for cid, ps in parts.items():
        ids.append(cid)
        geoms.append(max(ps, key=lambda g: g.area))
    return gpd.GeoDataFrame({"cell_id_local": ids}, geometry=geoms)


def cosmx_labels(folder: str, work: str) -> Sample:
    import pyvips
    fov_df = pd.read_csv(find(folder, "*fov_positions_file.csv*"))
    cell_files = _fov_label_files(find(folder, "CellLabels", kind="dir"))
    comp_files = _fov_label_files(find(folder, "CompartmentLabels", kind="dir"))

    cell_parts, nuc_parts, regions, region_fovs = [], [], [], []
    s = COSMX_UM_PER_PIXEL
    for _, row in fov_df.iterrows():
        fov, x_mm, y_mm = row["FOV"], row["X_mm"], row["Y_mm"]
        if fov not in cell_files or fov not in comp_files:
            continue
        cell_labels = pyvips.Image.new_from_file(cell_files[fov]).numpy()
        compartments = pyvips.Image.new_from_file(comp_files[fov]).numpy()
        for target, labels in ((cell_parts, cell_labels), (nuc_parts, cell_labels * (compartments == 1))):
            g = _labels_to_polygons(labels, x_mm, y_mm)
            g["fov"] = fov
            target.append(g)
        h, w = cell_labels.shape
        x0, y_top = x_mm * 1000.0, y_mm * 1000.0
        regions.append(shapely.box(x0, y_top - h * s, x0 + w * s, y_top).buffer(-FOV_MARGIN))
        region_fovs.append(fov)

    def index(parts):
        g = pd.concat(parts, ignore_index=True)
        g["cell_id"] = g["fov"].astype(str) + "_" + g["cell_id_local"].astype(str)
        return gpd.GeoDataFrame(g, geometry="geometry").set_index("cell_id")[
            ["cell_id_local", "geometry", "fov"]]

    tx = find(folder, "*tx_file.csv*")
    lf = pl.scan_parquet(csv_to_parquet(tx, os.path.join(work, "tx_file.parquet")))
    points = lf.select(
        pl.when(pl.col("cell_ID") == 0).then(pl.lit(UNASSIGNED))
          .otherwise(pl.col("fov").cast(pl.String) + "_" + pl.col("cell_ID").cast(pl.String))
          .alias("cell_id"),
        (pl.col("CellComp") == "Nuclear").fill_null(False).cast(pl.UInt8).alias("overlaps_nucleus"),
        pl.col("target").alias("feature_name"),
        (pl.col("x_global_px") * s).cast(pl.Float32).alias("x"),
        (pl.col("y_global_px") * s).cast(pl.Float32).alias("y"),
        (~pl.col("target").str.contains(r"^(SystemControl|Negative)\d+$")).alias("is_gene"),
    ).with_row_index("transcript_id").with_columns(pl.col("transcript_id").cast(pl.UInt64))
    regions = gpd.GeoDataFrame({"Donor Block ID": region_fovs}, geometry=regions)
    return Sample(points, index(nuc_parts), index(cell_parts), regions)


# =============================================================================
# MERFISH 2.0 (Vizgen region outputs)
# =============================================================================
def _merfish_boundaries(path: str) -> gpd.GeoDataFrame:
    try:
        return gpd.read_parquet(path)
    except ValueError:      # Vizgen writes WKB without geo metadata
        df = pd.read_parquet(path)
        return gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkb(df.pop("Geometry")))


def _merge_regions(folder: str, work: str) -> tuple[str, str]:
    """A TMA imaged as several regions, concatenated (in region order) into one
    transcript table and one boundary table, with a `region` column."""
    tx_out = os.path.join(work, "detected_transcripts.parquet")
    cb_out = os.path.join(work, "cell_boundaries.parquet")
    if os.path.isfile(tx_out) and os.path.isfile(cb_out):
        return tx_out, cb_out
    regions = sorted(d for d in os.listdir(folder) if re.fullmatch(r"region_R\d+", d))
    txs, cbs = [], []
    for d in regions:
        r = int(d.split("_R")[1])
        tx = find(os.path.join(folder, d), "*detected_transcripts.*")
        tx = pl.scan_parquet(tx) if tx.endswith(".parquet") else pl.scan_csv(tx)
        txs.append(tx.with_columns(pl.lit(r).alias("region")))
        cb = _merfish_boundaries(find(os.path.join(folder, d), "*cell_boundaries.parquet"))
        cbs.append(cb.assign(region=r))
    os.makedirs(work, exist_ok=True)
    pl.concat(txs, how="diagonal_relaxed").sink_parquet(tx_out + ".partial")
    gpd.GeoDataFrame(pd.concat(cbs, ignore_index=True), geometry="geometry").to_parquet(cb_out)
    os.replace(tx_out + ".partial", tx_out)
    return tx_out, cb_out


def merged_csv(parquet_path: str) -> str:
    """The merged transcripts as gzipped CSV next to the parquet (Proseg reads CSV)."""
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq
    out = parquet_path.replace(".parquet", ".csv.gz")
    if not os.path.isfile(out):
        import pyarrow as pa
        with pa.CompressedOutputStream(out + ".partial", "gzip") as sink:
            pf = pq.ParquetFile(parquet_path)
            with pacsv.CSVWriter(sink, pf.schema_arrow) as writer:
                for batch in pf.iter_batches(batch_size=1 << 20):
                    writer.write_batch(batch)
        os.replace(out + ".partial", out)
    return out


def merfish_inputs(folder: str, work: str) -> tuple[str, str]:
    """(transcripts, cell boundaries) of a MERFISH sample, merging regions if needed."""
    if any(re.fullmatch(r"region_R\d+", d) for d in os.listdir(folder)):
        return _merge_regions(folder, work)
    return find(folder, "*detected_transcripts.csv*"), find(folder, "*cell_boundaries.parquet")


def merfish(folder: str, work: str) -> Sample:
    tx_path, cb_path = merfish_inputs(folder, work)
    if tx_path.endswith(".parquet"):
        lf = pl.scan_parquet(tx_path)
    else:
        lf = pl.scan_parquet(csv_to_parquet(tx_path, os.path.join(work, "detected_transcripts.parquet")))
    # the providers' own row index, transcript ids and local coordinates are not kept
    drop = [c for c in ("", "transcript_id", "x", "y") if c in lf.collect_schema().names()]
    lf = (lf.with_columns(~pl.col("gene").str.starts_with("Blank-").alias("is_gene"))
          .drop(drop)
          .rename({"global_x": "x", "global_y": "y", "gene": "feature_name"}, strict=False)
          .with_row_index("transcript_id")
          .with_columns(pl.when(pl.col("cell_id") == -1).then(pl.lit(UNASSIGNED))
                        .otherwise(pl.col("cell_id").cast(pl.String)).alias("cell_id"))
          .with_columns(pl.when(pl.col("cell_id") != UNASSIGNED).then(pl.lit(1))
                        .otherwise(pl.lit(0)).alias("overlaps_nucleus")))
    points = lf.select(pl.col("transcript_id").cast(pl.UInt64), "x", "y", "feature_name",
                       "cell_id", "is_gene", "overlaps_nucleus")

    cells = _merfish_boundaries(cb_path)
    cells = cells[cells["ZIndex"] == MERFISH_Z_PLANE].reset_index(drop=True)
    cells["cell_id"] = cells["EntityID"].astype(str)
    cells = gpd.GeoDataFrame(cells[["cell_id", "geometry", "ZIndex"]], geometry="geometry").set_index("cell_id")
    nuclei = cells.copy()
    nuclei["geometry"] = cells.geometry.scale(MERFISH_NUCLEUS_SCALE, MERFISH_NUCLEUS_SCALE,
                                              origin="centroid")

    ext = lf.select(pl.col("x").min().alias("x0"), pl.col("x").max().alias("x1"),
                    pl.col("y").min().alias("y0"), pl.col("y").max().alias("y1")).collect().row(0, named=True)
    p = MERFISH_REGION_PAD
    regions = _regions([shapely.box(ext["x0"] - p, ext["y0"] - p, ext["x1"] + p, ext["y1"] + p)])
    return Sample(points, nuclei, cells, regions)


READERS = {"xenium": lambda folder, work: xenium(folder), "cosmx": cosmx,
           "cosmx_labels": cosmx_labels, "merfish": merfish}


def read(platform: str, folder: str, work: str) -> Sample:
    if platform not in READERS:
        raise PrepareError(f"unknown platform {platform!r}")
    return READERS[platform](folder, work)


def morphology_folder(folder: str) -> Optional[str]:
    return find(folder, "morphology_focus", kind="dir", required=False)
