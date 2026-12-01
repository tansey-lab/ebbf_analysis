"""Write a public sample's bundle into the deposit.

    data/<dataset>/<sample>/
        spatialdata.zarr/points/transcripts/points.parquet
        spatialdata.zarr/shapes/{nucleus,cell}_boundaries/shapes.parquet
        tma_shapes.parquet     the regions the training boxes tile
        tma.npz                ebbf's dataset: nuclei, their counts, the training boxes
        morphology_focus/      (cervical_atera) the morphology images

tma.npz is built by ebbf (ebbf.data.st_dataset.build_stdataset) with the regions tiled in
order by boxes of the sample's box width, as `ebbf-preprocess --shapefile` does.
"""
from __future__ import annotations

import os
import shutil

import geopandas as gpd
import shapely

from ebbf_analysis import io
from ebbf_analysis.config import get_config
from ebbf_analysis.prepare import MORPHOLOGY, SOURCES, PrepareError, sample_folder
from ebbf_analysis.prepare import platforms


def build_tma(bundle: str, box_width: float) -> str:
    from ebbf.data.st_dataset import build_stdataset
    regions = gpd.read_parquet(os.path.join(bundle, "tma_shapes.parquet"))
    stdata, _, _ = build_stdataset(
        zarr_dir=os.path.join(bundle, "spatialdata.zarr"), box_width=box_width,
        input_format="spatialdata", tissue_polygon=shapely.MultiPolygon(list(regions.geometry)))
    path = os.path.join(bundle, "tma.npz")
    stdata.save(path)
    return path


def prepare_sample(sample: str, downloads: str, overwrite: bool = False, log=print) -> str:
    if sample not in SOURCES:
        raise PrepareError(f"{sample} is not a public sample; choose from {sorted(SOURCES)}")
    src = SOURCES[sample]
    folder = sample_folder(sample, downloads)
    bundle = io.sample_dir(sample)
    if os.path.exists(os.path.join(bundle, "tma.npz")) and not overwrite:
        raise PrepareError(f"{bundle} already holds a bundle (pass --overwrite to rebuild it)")
    work = os.path.join(get_config().root("work_root"), "prepare", sample)

    log(f"[prepare] {sample}: reading {src.platform} data from {folder}")
    s = platforms.read(src.platform, folder, work)
    zarr = os.path.join(bundle, "spatialdata.zarr")
    for sub in ("points/transcripts", "shapes/nucleus_boundaries", "shapes/cell_boundaries"):
        os.makedirs(os.path.join(zarr, sub), exist_ok=True)
    log(f"[prepare] {sample}: writing transcripts")
    s.points.sink_parquet(os.path.join(zarr, "points/transcripts/points.parquet"))
    s.nuclei.to_parquet(os.path.join(zarr, "shapes/nucleus_boundaries/shapes.parquet"))
    s.cells.to_parquet(os.path.join(zarr, "shapes/cell_boundaries/shapes.parquet"))
    s.regions.to_parquet(os.path.join(bundle, "tma_shapes.parquet"))
    log(f"[prepare] {sample}: {len(s.nuclei):,} nuclei, {len(s.cells):,} cells, "
        f"{len(s.regions)} region(s); building tma.npz")
    build_tma(bundle, src.box_width)
    if sample in MORPHOLOGY:
        images = platforms.morphology_folder(folder)
        if images is None:
            raise PrepareError(f"{sample}: no morphology_focus folder under {folder}")
        shutil.copytree(images, os.path.join(bundle, "morphology_focus"), dirs_exist_ok=True)
    log(f"[prepare] {sample}: done -> {bundle}")
    return bundle
