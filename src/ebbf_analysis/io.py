"""Paths and loaders for per-sample inputs and per-method outputs.

Preprocessed sample bundle, under <deposit>/data:

    {dataset}/{cancer}/spatialdata.zarr/points/transcripts/points.parquet
    {dataset}/{cancer}/spatialdata.zarr/shapes/{nucleus,cell}_boundaries/shapes.parquet
    {dataset}/{cancer}/tma.npz
    {dataset}/{cancer}/tma_shapes.parquet

Method outputs, under <deposit>/results:

    proseg/{cancer}/proseg-output.zarr         Proseg
    new_segger/{cancer}/segger_anndata.h5ad    Segger
    {cancer}/{version}/ef.{h5ad,parquet}       EBB&Flow, next to its model
                                               (chkpoint.pt, config.yaml)
    cross/{base}/{model}__to__{target}/ef.{h5ad,parquet}   EBB&Flow (cross)

Canonical baseline adatas, built by ebbf_analysis.adapters under <output>/outputs:

    adapted/{nuclear,mm_segmentation,proseg,new_segger}/{cancer}/adata.h5ad
"""
from __future__ import annotations

import os
from typing import NamedTuple, Optional

import anndata as ad
import geopandas as gpd
import numpy as np
import polars as pl

from ebbf_analysis import cells
from ebbf_analysis import registry as reg
from ebbf_analysis.config import get_config

UNASSIGNED = "UNASSIGNED"

# =============================================================================
# Preprocessed sample bundle
# =============================================================================


def sample_dir(cancer: str) -> str:
    return os.path.join(get_config().root("data_root"), reg.cancer2dataset(cancer), cancer)


def transcripts_path(cancer: str) -> str:
    return os.path.join(sample_dir(cancer),
                        "spatialdata.zarr/points/transcripts/points.parquet")


def boundaries_path(cancer: str, nuclear: bool) -> str:
    kind = "nucleus_boundaries" if nuclear else "cell_boundaries"
    return os.path.join(sample_dir(cancer), f"spatialdata.zarr/shapes/{kind}/shapes.parquet")


class TMAInfo(NamedTuple):
    """The fields of tma.npz the analyses use."""
    genes: np.ndarray
    nuc_cell_id: np.ndarray
    nuc_xy: np.ndarray
    boxes: np.ndarray


def load_tma(cancer: str) -> TMAInfo:
    with np.load(os.path.join(sample_dir(cancer), "tma.npz"), allow_pickle=True) as z:
        return TMAInfo(genes=z["genes"], nuc_cell_id=z["nuc_cell_id"],
                       nuc_xy=z["nuc_xy"], boxes=z["boxes"])


def load_tma_shapes(cancer: str) -> gpd.GeoDataFrame:
    return gpd.read_parquet(os.path.join(sample_dir(cancer), "tma_shapes.parquet"))


def load_polygons(cancer: str, nuclear: bool) -> gpd.GeoDataFrame:
    """Nucleus or cell boundary polygons, indexed by cell id."""
    return gpd.read_parquet(boundaries_path(cancer, nuclear))


# =============================================================================
# Raw images (optional `images` extra)
# =============================================================================


def _linghua_raw_dir(cancer: str) -> str:
    return os.path.join(get_config().root("raw_root"), "linghua", "j.ccell.2025.10.004",
                        reg.LINGHUA_CANCER2RAW_FOLDER[cancer])


def morphology_path(cancer: str, channel: int = 0) -> str:
    if reg.cancer2dataset(cancer) != "linghua":
        raise ValueError(f"No morphology stains registered for {cancer}")
    return os.path.join(_linghua_raw_dir(cancer), "morphology_stains",
                        f"morphology_focus_000{channel}.ome.tif")


def morphology_focus_dir(cancer: str) -> str:
    """Xenium morphology_focus directory (chNNNN_<stain>.ome.tif files) shipped
    with a sample's bundle; used by the qualitative renderers."""
    return os.path.join(sample_dir(cancer), "morphology_focus")


def he_path(cancer: str) -> str:
    if reg.cancer2dataset(cancer) == "linghua":
        return os.path.join(_linghua_raw_dir(cancer), "HE", "aligned_HE_rgb.ome.tif")
    if cancer == "cervical_atera":
        return os.path.join(get_config().root("raw_root"), "public_xenium_datasets",
                            "wta-ffpe-cervical-cancer", "HE", "aligned_HE.ome.tif")
    raise ValueError(f"No H&E registered for {cancer}")


def load_morphology(cancer: str, channel: int = 0):
    import pyvips
    return pyvips.Image.new_from_file(morphology_path(cancer, channel), access="random")


def load_he(cancer: str):
    import pyvips
    return pyvips.Image.new_from_file(he_path(cancer), access="random")


# =============================================================================
# Method outputs
# =============================================================================
_RESULTS_SUBDIR = {
    reg.NUCLEAR: "nuclear",
    reg.MM_SEGMENTATION: "mm_segmentation",
    reg.PROSEG: "proseg",
    reg.SEGGER: "new_segger",
}


def get_results_folder(cancer: str, method: str, version: Optional[str] = None) -> str:
    root = get_config().root("results_root")
    if method in _RESULTS_SUBDIR:
        return os.path.join(root, _RESULTS_SUBDIR[method], cancer)
    if method not in reg.EBBF_METHODS:
        raise ValueError(f"Unknown method: {method}")
    if version is None:
        raise ValueError(f"version must be set for method = {method}")
    if method == reg.EBBF:
        return os.path.join(root, cancer, version)
    base, model_cancer = reg.split_cross_version(version)
    return os.path.join(root, "cross", base, f"{model_cancer}__to__{cancer}")


def ebbf_output_paths(cancer: str, method: str, version: str) -> tuple[str, str]:
    """(ef.h5ad, ef.parquet) for an EBB&Flow run."""
    folder = get_results_folder(cancer, method, version)
    return os.path.join(folder, "ef.h5ad"), os.path.join(folder, "ef.parquet")


def model_dir(cancer: str) -> str:
    """The released EBB&Flow model trained on `cancer` (chkpoint.pt, config.yaml)."""
    return get_results_folder(cancer, reg.EBBF, reg.RELEASE)


def adapted_path(cancer: str, method: str) -> str:
    """Where ebbf_analysis.adapters writes a baseline's canonical adata."""
    if method not in _RESULTS_SUBDIR:
        raise ValueError(f"No adapter output for method {method!r}")
    return os.path.join(get_config().root("output_root"), "adapted",
                        _RESULTS_SUBDIR[method], cancer, "adata.h5ad")


def adata_path(cancer: str, method: str, version: Optional[str] = None) -> str:
    """The adata the analyses read: ef.h5ad for EBB&Flow, the adapted adata otherwise."""
    if method in reg.EBBF_METHODS:
        return ebbf_output_paths(cancer, method, version)[0]
    return adapted_path(cancer, method)


def check_adata_exists(cancer: str, method: str, version: Optional[str] = None) -> bool:
    try:
        return os.path.isfile(adata_path(cancer, method, version))
    except ValueError:
        return False


def load_adata(cancer: str, method: str, version: Optional[str] = None,
               restrict_to_anchored: bool = True) -> ad.AnnData:
    """Cell x gene counts for one method on one sample.

    EBB&Flow adatas gain `obs['cell_class']` (anchored / denovo / fragment) and,
    by default, are restricted to nucleus-anchored cells.
    """
    adata = ad.read_h5ad(adata_path(cancer, method, version))
    if method in reg.EBBF_METHODS:
        obs = adata.obs
        obs[cells.CELL_CLASS_COL] = cells.cell_class(obs["cell_category"], obs["n_tx"])
        if restrict_to_anchored:
            adata = adata[obs[cells.CELL_CLASS_COL].to_numpy() == cells.ANCHORED].copy()
    return adata


def load_tx_lazyframe(cancer: str, method: str, version: Optional[str] = None) -> pl.LazyFrame:
    """Lazy per-transcript table. Never collect it whole: these are huge.

    Platform segmentation / Nuclear read the sample's transcripts (`cell_id` is the
    platform assignment). EBB&Flow reads ef.parquet, which always carries
    `ef_cell_id` ("UNASSIGNED" for noise).
    """
    if method in (reg.MM_SEGMENTATION, reg.NUCLEAR):
        return pl.scan_parquet(transcripts_path(cancer))
    if method in reg.EBBF_METHODS:
        return pl.scan_parquet(ebbf_output_paths(cancer, method, version)[1])
    raise ValueError(f"No transcript table for method {method!r}")
