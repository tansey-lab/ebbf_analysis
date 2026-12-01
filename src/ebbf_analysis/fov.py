"""CosMx FOV-boundary exclusion.

CosMx images tissue as a tiling of fields of view, and tile-stitching effects
inflate apparent contamination near FOV edges for every method alike. On the
CosMx cohorts, cells whose centroid lies within DEFAULT_FOV_MARGIN um of an FOV
edge are therefore excluded from the per-cell metrics. The margin is fixed in
advance (not tuned) and applied identically to every method.

Geometry: the bundle's tma_shapes.parquet stores FOV boxes already shrunk inward
by FOV_STORED_INWARD_MARGIN_UM, so the interior at margin m is the stored box
buffered outward by (60 - m).
"""
from __future__ import annotations

import sys
from typing import Optional

import geopandas as gpd
import numpy as np
from anndata import AnnData

from ebbf_analysis import io
from ebbf_analysis import registry as reg

DEFAULT_FOV_MARGIN = 50.0
FOV_STORED_INWARD_MARGIN_UM = 60.0

# Enumerated explicitly: a new CosMx cohort gets no margin until its stored FOV
# geometry is known to follow the same 60 um convention.
FOV_MARGIN_COHORTS = frozenset(reg.SPATCH_COSMX_CANCERS) | frozenset(reg.PUBLIC_COSMX_CANCERS)


def fov_margin_for_cancer(cancer: str, fov_margin: Optional[float] = None) -> Optional[float]:
    """The margin (um) to apply: the cohort default when `fov_margin` is None,
    else `fov_margin` (0 disables). None means no filtering."""
    if fov_margin is not None:
        return None if fov_margin == 0.0 else float(fov_margin)
    return DEFAULT_FOV_MARGIN if cancer in FOV_MARGIN_COHORTS else None


def _fov_interior_geometry(cancer: str, margin_um: float):
    shapes = io.load_tma_shapes(cancer)
    g = shapes.copy()
    g["geometry"] = g.geometry.buffer(FOV_STORED_INWARD_MARGIN_UM - float(margin_um))
    g = g[~g.geometry.is_empty & g.geometry.notna()]
    if len(g) == 0:
        return None
    return g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union


def fov_interior_mask(adata: AnnData, cancer: str, fov_margin: Optional[float]) -> np.ndarray:
    """True where the cell centroid lies in the FOV interior at the resolved
    margin; all True when no filtering applies. A NaN centroid is never inside."""
    margin = fov_margin_for_cancer(cancer, fov_margin)
    if margin is None:
        return np.ones(adata.n_obs, dtype=bool)
    for col in ("x_centroid", "y_centroid"):
        if col not in adata.obs.columns:
            raise KeyError(f"FOV-margin filtering for {cancer} needs obs['{col}']")
    interior = _fov_interior_geometry(cancer, margin)
    if interior is None:
        print(f"[fov] {cancer}: no FOV shapes after erosion at m={margin} um; "
              f"skipping FOV filter", file=sys.stderr)
        return np.ones(adata.n_obs, dtype=bool)
    pts = gpd.GeoSeries(gpd.points_from_xy(adata.obs["x_centroid"].to_numpy(),
                                           adata.obs["y_centroid"].to_numpy()))
    return pts.within(interior).to_numpy()


def apply_fov_margin(adata: AnnData, cancer: str, fov_margin: Optional[float]) -> AnnData:
    """`adata` restricted to the FOV interior (unchanged when no filtering applies)."""
    keep = fov_interior_mask(adata, cancer, fov_margin)
    if keep.all():
        return adata
    print(f"[fov] {cancer}: FOV-margin m={fov_margin_for_cancer(cancer, fov_margin)} um "
          f"keeps {int(keep.sum()):,}/{adata.n_obs:,} cells "
          f"({100.0 * keep.sum() / max(adata.n_obs, 1):.1f}%)", file=sys.stderr)
    return adata[keep].copy()
