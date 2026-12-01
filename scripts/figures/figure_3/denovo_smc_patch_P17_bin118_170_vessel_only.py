# %% [markdown]
# # De novo SMC recovery — whole-vessel context figure (P17_AIS bin 118,170)
#
# Renders one figure (Fig. 4j), `plot_vessel_context`, for a fixed patch bin.
#
# Panel (2×2): H&E crop, DAPI/αSMA, and anchored-vs-de-novo cells bucketed by
# cell type (SMC / Endothelial / Fibroblast / Other), with the endothelial-defined
# lumen boundary and wall-depth cutoff.

# %% [markdown]
# ## 0 · Configuration

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.figures import attach_data, save, show_figures, tables_dir
configure()
import json
import warnings
from ebbf_analysis import io as _io
from ebbf_analysis.cells import is_anchored as _is_anchored

# %%
import os
import numpy as np
import pandas as pd
import polars as pl
import geopandas as gpd
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon

import pyvips

from ebbf_analysis.io import (load_adata, load_polygons, load_morphology, load_he, load_tx_lazyframe)
from ebbf_analysis.registry import cancer2dataset
import ebbf_analysis.analyses.contamination as ca

# --- parameters --------------------------------------------------------
from ebbf_analysis.registry import RELEASE
EBBF_VERSION   = RELEASE
METHOD_EBBF    = "EBB&Flow"
ANNOTATION_COL = "harmonized_annotation"
SCRNA_REF      = None        # None -> LuCA default on the lung cohort

# De novo n_tx filter (NOT inherited from pipeline — applied here, visibly).
# Median de novo n_tx ~60; this trims the low-tx tail that fills empty space
# with artifacts. Set to None to disable.
DENOVO_NTX_MIN = 50

# Unassigned-transcript patch grid (platform-segmentation lazyframe).
# A transcript is unassigned (extracellular) when cell_id == UNASSIGNED.
MM_UNASSIGNED      = "UNASSIGNED"
ORPHAN_PATCH_UM    = 50.0   # grid bin size (defines the patch geometry)

CROP_PAD_UM      = 25.0      # padding around the patch when cropping images

# Output
OUTDIR = tables_dir("denovo_smc_patch_P17_bin118_170_vessel_only")
os.makedirs(OUTDIR, exist_ok=True)

# Xenium morphology pixel size fallback (µm per pixel) if the zarr transform
# can't be read. DO NOT trust crops silently if this fallback fires.
XENIUM_UM_PER_PX_FALLBACK = 0.2125

# --- Xenium morphology channels --------------------------------------
# Per-channel files load via load_morphology(cancer, channel=i) ->
#   morphology_focus_000{i}.ome.tif  (10x XOA v4.0 file-order naming)
# VERIFY on the first crop: the aSMA channel (3) should light up the SMC
# vessel wall; if 18S lights it instead, swap 2<->3 here.
MORPHOLOGY_CHANNELS = {
    0: "DAPI (nuclear)",
    1: "ATP1A1/E-Cad/CD45 (boundary)",
    2: "18S rRNA (interior)",
    3: "αSMA/Vimentin (interior-protein)",
}
DAPI_CHANNEL = 0        # base DAPI panel
SMC_MORPH_CHANNEL = 3   # αSMA interior-protein channel (key for the SMC dive)

# --- Whole-vessel context figure (anchored vs de novo, by cell type) ---
# Context window half-extent = VESSEL_CONTEXT_MULT x the patch half-extent.
VESSEL_CONTEXT_MULT = 6.0
# Wall-depth cutoff: cells beyond this distance from the lumen are excluded
# -- defines the vessel wall thickness. The vessel is ~40-50 um thick.
VESSEL_MAX_DEPTH_UM = 50.0
# Shift the context window center (microns): +x = right, +y = DOWN (image coords).
VESSEL_CENTER_NUDGE_UM = (60.0, 60.0)
# Vessel figure collapses cell types to these buckets; everything else -> "Other".
VESSEL_BUCKET_TYPES = ["SMC", "Endothelial", "Fibroblast"]
VESSEL_BUCKET_COLORS = {
    "SMC":         "#E69F00",   # amber (palette SMC)
    "Endothelial": "#56B4E9",   # blue  (palette Endothelial)
    "Fibroblast":  "#CC6677",   # rose  (distinct from the Other gray)
    "Other":       "#9a9a9a",   # muted gray, recedes
}
# Lumen-hole segmentation (reference surface = the central void enclosed by wall).
LUMEN_SIGNAL_PCTL   = 55     # backdrop intensity percentile; below = "dark/void"
LUMEN_CLOSE_UM      = 8.0    # morphological closing radius (microns) to bridge
                             # stray cells floating in the lumen before labeling
LUMEN_MIN_AREA_UM2  = 2000.0 # ignore dark blobs smaller than this when picking
# Stage 2: endothelial-defined boundary WITHOUT a hull. Keep endothelial cell
# POLYGONS within LUMEN_ENDO_DIST_UM of the void seed boundary, UNION them,
# morphologically CLOSE, then INTERSECT with the void seed to pin the lumen.
LUMEN_ENDO_DIST_UM    = 15.0
LUMEN_SMOOTH_UM       = 10.0   # round-smoothing radius for the interior-facing hole
LUMEN_SHRINK_UM       = 4.0    # pull boundary inward toward true luminal surface
# Anchored cells are drawn as translucent FILLS; de novo as bold OUTLINES.
DENOVO_OUTLINE_LW    = 1.6

# --- EBB&Flow de novo boundary layer (built from the EBB&Flow tx lazyframe) ---
# Boundaries enclose each de novo cell's INITIAL transcript positions
# (x_initial/y_initial, microns). de novo tx frame: None => already microns.
EBBF_TX_UM_PER_PX    = None
# Degenerate-boundary safety net (few/collinear tx -> small disk).
MIN_DENOVO_RADIUS_UM = 3.5
MIN_DENOVO_AREA_UM2  = 1.0

# Harmonized 17-class vocabulary -> Paul Tol "muted" palette (project convention).
HARMONIZED_TYPES = ["B","Plasma","CD4T","CD8T","Tprolif","NK","Monocyte","Macrophage",
                    "Neutrophil","Mast","DC","Fibroblast","SMC","Endothelial",
                    "Epithelial","Tumor","Unknown"]
_TOL_MUTED = ["#CC6677","#332288","#DDCC77","#117733","#88CCEE","#882255","#44AA99",
              "#999933","#AA4499","#661100","#6699CC","#888888","#E69F00","#56B4E9",
              "#009E73","#F0E442","#BBBBBB"]
TYPE_COLORS = {t: _TOL_MUTED[i % len(_TOL_MUTED)] for i, t in enumerate(HARMONIZED_TYPES)}
def type_color(t):
    return TYPE_COLORS.get(str(t), "#BBBBBB")

# %% [markdown]
# ## 0b · The patch
#
# Hardcoded target bin for this dive.

# %%
CANCER   = "P17_AIS"
BX, BY   = 118, 170     # the SMC vessel-cross-section patch

# %% [markdown]
# ## 2 · Load EBB&Flow cells (with categories) and type them
#
# EBB&Flow is loaded with `restrict_to_anchored=False` so the `cell_category` column
# (`nucleus_anchored` / `denovo` / `fragment`) is preserved, and type every cell with the cached
# scref reference's classifier — the *same* classifier `analyses.contamination` uses,
# so `predicted_annotation` here is identical to the rest of the pipeline.
#
# "Anchored" = `nucleus_anchored` (cells tied to a nucleus); "de novo" = everything else.

# %%
def load_typed_ebbf(cancer, version=EBBF_VERSION,
                    scrna_reference=SCRNA_REF, annotation_col=ANNOTATION_COL,
                    denovo_ntx_min=DENOVO_NTX_MIN):
    """EBB&Flow adata with cell_category preserved, scref predicted_annotation,
    per-cell n_tx, and (optionally) a VISIBLE de novo n_tx floor applied here.

    NOTE: load_adata returns de novo cells UNFILTERED (n_tx down to 1). Any floor
    is applied in this script, not inherited from the pipeline."""
    adata = load_adata(cancer=cancer, method=METHOD_EBBF, version=version,
                       restrict_to_anchored=False)
    ref, _ = ca.get_reference(cancer, scrna_reference=scrna_reference,
                              annotation_col=annotation_col)
    adata.obs["predicted_annotation"] = ref.predict(adata)

    n_tx = np.asarray(adata.X.sum(axis=1)).ravel()
    adata.obs["n_tx"] = n_tx
    cat = adata.obs["cell_category"].astype(str)
    adata.obs["is_anchored"] = _is_anchored(cat)
    adata.obs["is_denovo"]   = ~adata.obs["is_anchored"]

    if denovo_ntx_min is not None:
        drop = adata.obs["is_denovo"].to_numpy() & (n_tx < denovo_ntx_min)
        n_drop = int(drop.sum())
        n_den0 = int(adata.obs["is_denovo"].sum())
        print(f"[ntx-filter] dropping {n_drop}/{n_den0} de novo cells with "
              f"n_tx < {denovo_ntx_min} "
              f"({100*n_drop/max(n_den0,1):.1f}% of de novo)")
        adata = adata[~drop].copy()
    return adata, ref

def cell_xy(adata):
    return adata.obs[["x_centroid", "y_centroid"]].to_numpy(dtype=float)

# %% [markdown]
# ## 3 · Bin stats (this patch only)
#
# `_mm_schema` reads the platform-segmentation lazyframe; `build_bin_row` computes the
# unassigned-transcript counts and de novo/anchored coverage for **this one bin** and packs them
# into the row `plot_vessel_context` reads — no tissue-wide grid, no ranking.

# %%
def _mm_schema(cancer):
    lf = load_tx_lazyframe(cancer, "MM Segmentation")
    return lf, lf.collect_schema().names()

from collections import Counter

def build_bin_row(adata, cancer, bx, by, patch_um=ORPHAN_PATCH_UM):
    """Assemble the single candidate row plot_vessel_context() needs for ONE bin,
    computing exactly the fields it reads (no grid, no ranking)."""
    x_min = bx * patch_um; x_max = x_min + patch_um
    y_min = by * patch_um; y_max = y_min + patch_um

    # unassigned (UNASSIGNED) vs total gene-tx in this bin, straight from platform-segmentation lazyframe
    lf, cols = _mm_schema(cancer)
    need = ["x", "y", "is_gene", "cell_id"]
    missing = [c for c in need if c not in cols]
    if missing:
        raise KeyError(f"MM lazyframe missing {missing}; columns: {cols}")
    inbin = (lf.filter(pl.col("is_gene") &
                       (pl.col("x") >= x_min) & (pl.col("x") < x_max) &
                       (pl.col("y") >= y_min) & (pl.col("y") < y_max))
               .select([(pl.col("cell_id") == MM_UNASSIGNED).alias("orphan")])
               .collect())
    n_tx_bin = inbin.height
    n_orphan = int(inbin["orphan"].sum()) if n_tx_bin else 0
    orphan_frac = n_orphan / max(n_tx_bin, 1)

    # de novo / anchored cells whose centroid falls in this bin
    xy = cell_xy(adata)
    inb = ((xy[:, 0] >= x_min) & (xy[:, 0] < x_max) &
           (xy[:, 1] >= y_min) & (xy[:, 1] < y_max))
    den = inb & adata.obs["is_denovo"].to_numpy()
    anch = inb & adata.obs["is_anchored"].to_numpy()
    types = adata.obs["predicted_annotation"].to_numpy()[den]
    ntx = adata.obs["n_tx"].to_numpy()[den]

    t = [str(x) for x in types if str(x) != "Unknown"]
    if t:
        c = Counter(t); dom, top = c.most_common(1)[0]
        purity = top / len(t)
    else:
        dom, purity = "Unknown", 0.0

    row = pd.Series(dict(
        bx=int(bx), by=int(by),
        x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
        n_orphan=n_orphan, orphan_frac=orphan_frac,
        n_denovo=int(den.sum()), n_anchored=int(anch.sum()),
        dominant_type=dom, type_purity=purity,
        mean_denovo_ntx=float(ntx.mean()) if den.sum() else float("nan"),
        score=float("nan"),   # not ranked here
    ))
    print(f"[bin {bx},{by}] dom={dom} purity={purity:.2f} "
          f"orphan_frac={orphan_frac:.2f} n_orphan={n_orphan} "
          f"de novo={int(den.sum())} anchored={int(anch.sum())}")
    return row

# %% [markdown]
# ## 6 · Micron → pixel transform (the alignment-critical step)
#
# `x_centroid/y_centroid` and the polygons are in **microns**; the morphology/H&E
# images are in **pixels**. We try to recover the affine from the spatialdata.zarr image
# metadata; if that fails we fall back to the Xenium default and **warn loudly**.
#
# `micron_to_pixel(x_um, y_um)` returns image pixel coords. If your zarr stores a full
# affine (rotation/translation), replace `_read_zarr_scale` with a reader for the
# `transformations` block — the structure is left obvious so it's a small edit.

# %%
import glob as _glob

def _scan_zattrs_for_scale(base):
    """Walk every .zattrs under the morphology image and return the first NGFF
    scale transform found, as (sx, sy) µm/px. Robust to multiscale nesting."""
    for path in sorted(_glob.glob(f"{base}/images/**/.zattrs", recursive=True)):
        try:
            with open(path) as io:
                attrs = json.load(io)
        except Exception:
            continue
        for ms in attrs.get("multiscales", []):
            axes = ms.get("axes", [])
            ds = ms.get("datasets", [{}])[0]
            for tf in ds.get("coordinateTransformations", []):
                if tf.get("type") == "scale":
                    scl = tf["scale"]
                    # align scale entries to axis names if present
                    if axes and len(axes) == len(scl):
                        amap = {a.get("name"): s for a, s in zip(axes, scl)}
                        if "x" in amap and "y" in amap:
                            print(f"[transform] scale from {path}: "
                                  f"x={amap['x']}, y={amap['y']}")
                            return float(amap["x"]), float(amap["y"])
                    sy, sx = float(scl[-2]), float(scl[-1])
                    print(f"[transform] scale from {path} (last-two y,x): "
                          f"x={sx}, y={sy}")
                    return sx, sy
    return None

def _scale_from_ome_tiff(cancer):
    """Read µm/px from the morphology OME-TIFF itself via pyvips image-description
    (PhysicalSizeX/Y) or the TIFF XResolution. Returns (sx, sy) or None."""
    try:
        img = load_morphology(cancer, channel=0)
    except Exception as e:
        print(f"[transform] could not open morphology image: {e}")
        return None
    fields = set(img.get_fields())
    # OME-XML description
    if "image-description" in fields:
        desc = img.get("image-description")
        import re
        mx = re.search(r'PhysicalSizeX="([0-9.]+)"', desc)
        my = re.search(r'PhysicalSizeY="([0-9.]+)"', desc)
        if mx and my:
            print(f"[transform] PhysicalSize from OME-XML: "
                  f"x={mx.group(1)}, y={my.group(1)}")
            return float(mx.group(1)), float(my.group(1))
    # TIFF resolution (pixels per unit); xres in px/cm -> µm/px = 1e4 / xres
    if "xres" in fields and "yres" in fields:
        xr, yr = img.get("xres"), img.get("yres")
        if xr and yr:
            sx, sy = 1e4 / float(xr), 1e4 / float(yr)
            print(f"[transform] from TIFF resolution: x={sx:.4f}, y={sy:.4f} µm/px")
            return sx, sy
    return None

def _read_zarr_scale(cancer):
    dataset = cancer2dataset(cancer)
    base = os.path.join(_io.sample_dir(cancer), "spatialdata.zarr")
    return _scan_zattrs_for_scale(base)

def get_um_per_px(cancer):
    # 1) spatialdata zarr NGFF scale  2) OME-TIFF metadata  3) Xenium fallback
    for reader in (_read_zarr_scale, _scale_from_ome_tiff):
        try:
            s = reader(cancer)
        except Exception as e:
            print(f"[transform] {reader.__name__} failed: {e}")
            s = None
        if s is not None:
            sx, sy = s
            print(f"[transform] {cancer}: using µm/px = ({sx:.4f}, {sy:.4f})")
            return sx, sy
    warnings.warn(
        f"[transform] {cancer}: could NOT read µm/px from zarr OR OME-TIFF; "
        f"falling back to Xenium default {XENIUM_UM_PER_PX_FALLBACK} µm/px. "
        f"VERIFY ALIGNMENT on the first crop before trusting any figure.")
    return XENIUM_UM_PER_PX_FALLBACK, XENIUM_UM_PER_PX_FALLBACK

def make_micron_to_pixel(cancer):
    sx, sy = get_um_per_px(cancer)
    def micron_to_pixel(x_um, y_um):
        return np.asarray(x_um) / sx, np.asarray(y_um) / sy
    return micron_to_pixel, (sx, sy)

# %% [markdown]
# ## 7 · Image crop helpers (pyvips → numpy)
#
# Crops a micron-space bounding box out of a pyvips image (DAPI / stain / H&E) by
# converting to pixels first. Uses `pyvips` region fetch so we never materialize the
# whole slide. H&E is RGB; morphology channels are single-band.

# %%
# Map pyvips band formats to numpy dtypes (morphology TIFFs are usually 16-bit).
_VIPS_FMT2NP = {
    "uchar": np.uint8,  "char": np.int8,
    "ushort": np.uint16, "short": np.int16,
    "uint": np.uint32,  "int": np.int32,
    "float": np.float32, "double": np.float64,
}

def vips_to_numpy(region):
    dtype = _VIPS_FMT2NP.get(region.format)
    if dtype is None:
        raise ValueError(f"Unhandled pyvips format: {region.format}")
    arr = np.ndarray(buffer=region.write_to_memory(), dtype=dtype,
                     shape=[region.height, region.width, region.bands])
    if arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return arr

def _to_display(arr):
    """Normalize a single-band high-bit image to 0..1 for imshow (percentile
    clip so DAPI isn't washed out). RGB uint8 is returned unchanged."""
    if arr.ndim == 3:
        return arr  # H&E RGB, already uint8
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    if hi <= lo:
        hi = a.max() if a.max() > lo else lo + 1
    return np.clip((a - lo) / (hi - lo), 0, 1)

def crop_pyvips(img, x0_um, y0_um, x1_um, y1_um, micron_to_pixel):
    px0, py0 = micron_to_pixel(x0_um, y0_um)
    px1, py1 = micron_to_pixel(x1_um, y1_um)
    left, top = int(min(px0, px1)), int(min(py0, py1))
    width, height = int(abs(px1 - px0)), int(abs(py1 - py0))
    left = max(0, left); top = max(0, top)
    width = max(1, min(width, img.width - left))
    height = max(1, min(height, img.height - top))
    region = img.crop(left, top, width, height)
    arr = vips_to_numpy(region)
    return arr, (left, top, width, height)

def load_he_rgb(cancer):
    """Open the aligned H&E and guarantee a 3-band sRGB image.
    Xenium aligned H&E OME-TIFFs are sometimes opened by pyvips as a single
    interpretation that imshow then paints with a colormap. Force RGB."""
    img = load_he(cancer)
    if img.bands >= 3:
        return img.extract_band(0, n=3)        # drop alpha if present
    if img.bands == 1:
        # genuinely single-band; replicate so imshow shows grayscale, not viridis
        return img.bandjoin([img, img])
    return img


def open_images(cancer, morph_channels=MORPHOLOGY_CHANNELS):
    """Open the H&E (RGB) and ALL morphology channels ONCE. pyvips is lazy, so
    reuse these handles across crops instead of re-opening the slide each time.

    Returns dict with "he", "dapi" (= channel DAPI_CHANNEL, kept for the original
    4-panel figure), and "morph": {channel_idx: pyvips.Image} for every channel
    in `morph_channels` that opens successfully."""
    morph = {}
    for ci in morph_channels:
        try:
            morph[ci] = load_morphology(cancer, channel=ci)
        except Exception as e:
            print(f"[images] channel {ci} ({morph_channels.get(ci)}) "
                  f"could not be opened: {e}")
    return {"he": load_he_rgb(cancer),
            "dapi": morph.get(DAPI_CHANNEL, load_morphology(cancer, channel=DAPI_CHANNEL)),
            "morph": morph}

# %% [markdown]
# ## 8b2 · EBB&Flow de novo boundaries (from the EBB&Flow tx lazyframe)
#
# Builds **EBB&Flow de novo** cell boundaries by pulling the EBB&Flow tx
# lazyframe (`load_tx_lazyframe(cancer, method="EBB&Flow", version=...)`),
# keeping tx whose `ef_cell_id` is a de novo cell, grouping per cell, and
# enclosing each cell's **initial** transcript positions (`x_initial`/`y_initial`,
# microns) with the production KDE→contour→spline builder (convex-hull / min-disk
# fallbacks for small cells).

# %%
from scipy.ndimage import gaussian_filter
from skimage.measure import find_contours
from scipy.interpolate import splprep, splev
from shapely.geometry import Polygon, MultiPoint, Point

# ---- Boundary-from-points builder (the same one the nuclear-ablation panels use).
def smooth_density_region(points, grid_size=256, bandwidth=None,
                          threshold_rel=0.2, spline_smooth=5.0,
                          spline_points=300, padding=0.08):
    """Smooth enclosing boundary for 2D points via KDE + contour + spline.
    Returns a shapely Polygon or None."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    dx = max(xmax - xmin, 1e-6); dy = max(ymax - ymin, 1e-6)
    xmin -= padding * dx; xmax += padding * dx
    ymin -= padding * dy; ymax += padding * dy
    xx = np.linspace(xmin, xmax, grid_size)
    yy = np.linspace(ymin, ymax, grid_size)
    if bandwidth is None:
        scale = 0.5 * (np.std(x) + np.std(y))
        bandwidth = max(scale * 0.2, 1e-6)
    Z, _, _ = np.histogram2d(y, x, bins=[yy, xx])
    sigma_x = bandwidth / ((xmax - xmin) / grid_size)
    sigma_y = bandwidth / ((ymax - ymin) / grid_size)
    Z = gaussian_filter(Z.astype(float), sigma=[sigma_y, sigma_x])
    level = threshold_rel * Z.max()
    contours = find_contours(Z, level=level)
    if not contours:
        return None
    contour = max(contours, key=len)
    rows, cols = contour[:, 0], contour[:, 1]
    bcx = 0.5 * (xx[:-1] + xx[1:]); bcy = 0.5 * (yy[:-1] + yy[1:])
    cx_ = np.interp(cols, np.arange(grid_size - 1), bcx)
    cy_ = np.interp(rows, np.arange(grid_size - 1), bcy)
    boundary = np.column_stack([cx_, cy_])
    if np.linalg.norm(boundary[0] - boundary[-1]) > 1e-9:
        boundary = np.vstack([boundary, boundary[0]])
    try:
        tck, _ = splprep([boundary[:, 0], boundary[:, 1]], s=spline_smooth, per=True)
        u_new = np.linspace(0, 1, spline_points, endpoint=False)
        xs, ys = splev(u_new, tck)
        smooth_boundary = np.column_stack([xs, ys])
    except Exception:
        smooth_boundary = boundary
    try:
        poly = Polygon(smooth_boundary)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly
    except Exception:
        return None

# Minimum footprint (microns) for a de novo cell whose transcripts are too few
# or too collinear to form a real polygon. A handful of tx has no meaningful
# shape, so a small disk is drawn around their centroid. ~3.5 um radius
# ~ a small cell. Tune via MIN_DENOVO_RADIUS_UM in config.
def _min_footprint(member_xy, radius_um):
    c = np.asarray(member_xy, dtype=float).mean(axis=0)
    return Point(c[0], c[1]).buffer(radius_um)

def build_boundary_from_members(member_xy, n_pts,
                                min_radius_um=MIN_DENOVO_RADIUS_UM,
                                min_area_um2=MIN_DENOVO_AREA_UM2):
    """Enclose a de novo cell's transcripts.

    n<3            -> min-radius disk around the centroid (still a real cell).
    n<10           -> convex hull, falling back to the disk if the hull is a
                      point/line or has ~zero area (collinear/coincident tx).
    else           -> smooth density; hull then disk as fallbacks.
    Guarantees a non-degenerate Polygon with area >= min_area_um2 or returns
    (None, 'failed'). This is what fixes the invisible (area~0) boundaries.
    """
    pts = np.asarray(member_xy, dtype=float)
    if len(pts) == 0:
        return None, "failed"

    def _ok(poly):
        return (poly is not None and not poly.is_empty
                and poly.geom_type == "Polygon" and poly.area >= min_area_um2)

    # very few tx: no meaningful shape -> min-radius disk
    if n_pts < 3:
        disk = _min_footprint(pts, min_radius_um)
        return (disk, "min_disk") if _ok(disk) else (None, "failed")

    if n_pts < 10:
        hull = MultiPoint([tuple(p) for p in pts]).convex_hull
        if _ok(hull):
            return hull, "convex_hull"
        disk = _min_footprint(pts, min_radius_um)
        return (disk, "min_disk") if _ok(disk) else (None, "failed")

    gs = 64 if n_pts < 50 else (128 if n_pts < 200 else 256)
    poly = smooth_density_region(pts, grid_size=gs, threshold_rel=0.15,
                                 spline_smooth=3.0, spline_points=200)
    if _ok(poly):
        return poly, "smooth_density"
    hull = MultiPoint([tuple(p) for p in pts]).convex_hull
    if _ok(hull):
        return hull, "convex_hull"
    disk = _min_footprint(pts, min_radius_um)
    return (disk, "min_disk") if _ok(disk) else (None, "failed")


def build_ebbf_denovo_boundaries(adata, cancer, version=EBBF_VERSION,
                                 bbox=None, x_col="x_initial", y_col="y_initial",
                                 id_col="ef_cell_id", tx_um_per_px=None):
    """Build EBB&Flow de novo cell boundaries from the EBB&Flow tx lazyframe.

    `ef_cell_id` indexes into `adata`; we keep tx for cells that are de novo
    (is_denovo), optionally restrict to a micron bbox (x0,y0,x1,y1) for speed,
    group by ef_cell_id, and enclose each cell's transcripts. Returns a
    GeoDataFrame with columns [ef_cell_id, predicted_annotation, n_tx, method,
    geometry].

    Coordinate columns: we enclose the INITIAL transcript positions
    (x_initial / y_initial, microns) -- these are the original tx locations and
    give the cell its real spatial footprint. The post-flow x / y are the
    converged coordinates the flow pulls transcripts to (≈ cell center), so they
    collapse on top of each other and yield degenerate (area≈0) polygons.
    """
    lf = load_tx_lazyframe(cancer, version=version, method="EBB&Flow")
    cols = lf.collect_schema().names()
    for c in (x_col, y_col, id_col):
        if c not in cols:
            raise KeyError(f"EBB&Flow tx lazyframe missing '{c}'; available: {cols}")

    # de novo cell ids = adata index where is_denovo. ef_cell_id matches that index.
    den_mask = adata.obs["is_denovo"].to_numpy()
    den_ids = adata.obs_names[den_mask].astype(str).to_numpy()
    den_id_set = set(den_ids.tolist())
    ann_by_id = dict(zip(adata.obs_names.astype(str),
                         adata.obs["predicted_annotation"].astype(str)))

    # Coordinate frame: boundaries must be built in MICRONS (same frame as
    # x_centroid / platform-segmentation tx), because the figure transforms polygon coords via
    # micron_to_pixel. If the EBB&Flow tx x/y are in pixels, pass tx_um_per_px
    # to convert. None => assume already microns.
    sx = sy = 1.0 if tx_um_per_px is None else float(tx_um_per_px)
    xexpr = (pl.col(x_col) * sx).alias("x")
    yexpr = (pl.col(y_col) * sy).alias("y")

    flt = pl.col(id_col).cast(pl.Utf8).is_in(list(den_id_set))
    base = lf.filter(flt).select([
        pl.col(id_col).cast(pl.Utf8).alias("ef_cell_id"), xexpr, yexpr])
    if bbox is not None:
        x0, y0, x1, y1 = bbox   # microns
        base = base.filter((pl.col("x") >= x0) & (pl.col("x") < x1) &
                           (pl.col("y") >= y0) & (pl.col("y") < y1))
    sub = base.collect()
    print(f"[ebbf-denovo] {sub.height} de novo tx across "
          f"{sub['ef_cell_id'].n_unique()} cells"
          + ("" if bbox is None else " in window"))

    rows = []
    for cid, g in sub.group_by("ef_cell_id"):
        cid = cid[0] if isinstance(cid, tuple) else cid
        xy = g.select(["x", "y"]).to_numpy()
        poly, method = build_boundary_from_members(xy, len(xy))
        if poly is None or poly.is_empty:
            continue
        rows.append(dict(ef_cell_id=str(cid),
                         predicted_annotation=ann_by_id.get(str(cid), "Unknown"),
                         n_tx=len(xy), method=method, geometry=poly))
    gdf = gpd.GeoDataFrame(rows, geometry="geometry") if rows else \
          gpd.GeoDataFrame(columns=["ef_cell_id", "predicted_annotation",
                                    "n_tx", "method", "geometry"],
                           geometry="geometry")
    if len(gdf):
        meths = gdf["method"].value_counts().to_dict()
        print(f"[ebbf-denovo] built {len(gdf)} boundaries (methods: {meths})")
    else:
        print("[ebbf-denovo] no boundaries built")
    return gdf

# %% [markdown]
# ## 8d · Whole-vessel context (2×2)
#
# (1) H&E with the endothelial-derived **lumen boundary** drawn + annotated;
# (2) DAPI×αSMA + **nucleus-anchored** boundaries by type; (3) same backdrop +
# **de novo + nucleus-anchored** boundaries; (4) **wall-depth** (distance to the
# lumen boundary) KDE per stromal type (SMC/Endothelial/Fibroblast), **anchored**
# (dashed) vs **anchored + de novo** (solid). Panels 2–3 share the backdrop so the
# delta is the de novo cells; panel 4 quantifies the E→SMC→Fib layering and what de
# novo adds at each depth. Distance is 0 at the luminal surface, increasing into the
# wall.

# %%
_CANDIDATE_ID_COLS = ["cell_id", "EntityID", "label", "cell", "id"]

def _gdf_ids(gdf):
    """String id array for a polygon GeoDataFrame: a known id column, else the
    index. For platform-segmentation cell_boundaries in this store the index IS the platform-segmentation cell_id,
    which (for original cells) equals the EBB&Flow obs index."""
    for col in _CANDIDATE_ID_COLS:
        if col in getattr(gdf, "columns", []):
            return gdf[col].astype(str).to_numpy(), col
    return np.asarray(gdf.index).astype(str), "<index>"

def anchored_type_by_polygon(adata, polys_cell):
    """Map each platform-segmentation cell polygon -> EBB&Flow type, using ONLY anchored (`nucleus_anchored`)
    cells. For anchored cells, adata.obs.index == platform-segmentation cell_id == polygon id, so
    the anchored layer and the de novo layer share one classifier/vocabulary.
    Returns (sub_gdf, types_array) of polygons that matched an anchored cell."""
    is_anch = adata.obs["is_anchored"].to_numpy()
    anch_ids = adata.obs_names[is_anch].astype(str)
    anch_type = dict(zip(anch_ids,
                         adata.obs["predicted_annotation"].astype(str)[is_anch]))
    ids, src = _gdf_ids(polys_cell)
    keep = np.array([i in anch_type for i in ids])
    sub = polys_cell.iloc[np.where(keep)[0]]
    types = np.array([anch_type[i] for i in ids[keep]])
    print(f"[anchored] matched {int(keep.sum())}/{len(ids)} MM polygons to "
          f"anchored EBB&Flow cells (id source: {src})")
    return sub, types

def _bucket_type(t, keep=None):
    """Collapse a fine cell type to the vessel buckets: SMC/Endothelial/Fibroblast
    keep their name, everything else -> 'Other'."""
    keep = set(VESSEL_BUCKET_TYPES if keep is None else keep)
    return t if str(t) in keep else "Other"

def _draw_polys_bucketed(ax, polys_um, types, micron_to_pixel, origin_px,
                         lw=1.6, zorder=5, keep=None,
                         colors=None):
    """Like _draw_polys_by_type but colors by the 4-bucket vessel scheme
    (SMC / Endothelial / Fibroblast / Other). Returns the set of buckets drawn."""
    colors = VESSEL_BUCKET_COLORS if colors is None else colors
    left, top = origin_px
    by_bucket = {}
    for geom, t in zip(polys_um, types):
        if geom is None or geom.is_empty:
            continue
        b = _bucket_type(t, keep)
        gg = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        for g in gg:
            xs, ys = g.exterior.xy
            px, py = micron_to_pixel(np.asarray(xs), np.asarray(ys))
            by_bucket.setdefault(b, []).append(
                MplPolygon(np.column_stack([px - left, py - top]), closed=True))
    seen = set()
    # draw Other first so the stromal buckets sit on top
    order = ["Other"] + [b for b in VESSEL_BUCKET_TYPES]
    for b in order:
        if b not in by_bucket:
            continue
        ax.add_collection(PatchCollection(
            by_bucket[b], facecolor="none", edgecolor=colors.get(b, "#9a9a9a"),
            linewidth=lw, zorder=(zorder if b != "Other" else zorder - 0.5)))
        seen.add(b)
    return seen

# %%
def _depth_to_lumen(geoms_xy, lumen_poly):
    """Distance (um) from each (x,y) to the lumen boundary; 0 inside the lumen.
    Wall-depth coordinate: 0 at the luminal surface, increasing into the wall."""
    from shapely.geometry import Point
    ring = lumen_poly.exterior
    out = np.empty(len(geoms_xy))
    for i, (x, y) in enumerate(geoms_xy):
        pt = Point(float(x), float(y))
        out[i] = 0.0 if lumen_poly.contains(pt) else ring.distance(pt)
    return out


def plot_vessel_context(adata, ref, cancer, cand_row,
                        polys_cell=None, ebbf_polys_ctx=None,
                        micron_to_pixel=None, images=None,
                        context_mult=VESSEL_CONTEXT_MULT,
                        center_nudge_um=VESSEL_CENTER_NUDGE_UM,
                        dapi_channel=DAPI_CHANNEL, asma_channel=SMC_MORPH_CHANNEL,
                        dapi_color="cyan", asma_color="red",
                        max_depth_um=VESSEL_MAX_DEPTH_UM, save=True):
    """Whole-vessel 2x2 figure:
      (1) H&E with the lumen boundary drawn + annotated,
      (2) DAPI x aSMA + nucleus-anchored boundaries (by type),
      (3) same backdrop + de novo + nucleus-anchored boundaries (by type),
      (4) wall-depth (distance-to-lumen) KDE by type (SMC/Endo/Fib), anchored
          (dashed) vs anchored+de novo (solid). Shows the E->SMC->Fib layering
          and what de novo adds at each depth."""
    p = cand_row
    cx = (p.x_min + p.x_max) / 2.0 + center_nudge_um[0]
    cy = (p.y_min + p.y_max) / 2.0 + center_nudge_um[1]
    half = (p.x_max - p.x_min) / 2.0 + CROP_PAD_UM
    ch = half * context_mult
    x0, y0, x1, y1 = cx - ch, cy - ch, cx + ch, cy + ch
    bbox = (x0, y0, x1, y1)

    if micron_to_pixel is None:
        micron_to_pixel, _ = make_micron_to_pixel(cancer)
    if images is None:
        images = open_images(cancer)
    if polys_cell is None:
        polys_cell = load_polygons(cancer, nuclear=False)
    morph = images.get("morph", {}); he = images.get("he")

    if ebbf_polys_ctx is None:
        ebbf_polys_ctx = build_ebbf_denovo_boundaries(
            adata, cancer, version=EBBF_VERSION, bbox=bbox,
            tx_um_per_px=EBBF_TX_UM_PER_PX)

    # shared DAPI x aSMA backdrop
    dapi_crop, org = crop_pyvips(morph[dapi_channel], x0, y0, x1, y1, micron_to_pixel)
    asma_crop, _   = crop_pyvips(morph[asma_channel], x0, y0, x1, y1, micron_to_pixel)
    left, top, w, h = org
    hh = min(dapi_crop.shape[0], asma_crop.shape[0])
    ww = min(dapi_crop.shape[1], asma_crop.shape[1])
    d = _to_display(dapi_crop[:hh,:ww]).astype(np.float32)
    a = _to_display(asma_crop[:hh,:ww]).astype(np.float32)
    _NAMED = {"red":(1,0,0),"green":(0,1,0),"blue":(0,0,1),
              "cyan":(0,1,1),"magenta":(1,0,1),"yellow":(1,1,0)}
    cd = np.array(_NAMED.get(dapi_color,(0,1,1)), dtype=np.float32)
    ca = np.array(_NAMED.get(asma_color,(1,0,0)), dtype=np.float32)
    backdrop = np.clip(d[...,None]*cd + a[...,None]*ca, 0, 1)

    # the lumen polygon (built once, used in panels 1 & 4)
    lumen, _, _, _ = compute_lumen_polygon(
        adata, ref, cancer, cand_row, ebbf_polys_ctx=ebbf_polys_ctx,
        polys_cell=polys_cell, micron_to_pixel=micron_to_pixel, images=images,
        context_mult=context_mult, center_nudge_um=center_nudge_um,
        dapi_channel=dapi_channel, asma_channel=asma_channel,
        dapi_color=dapi_color, asma_color=asma_color)

    # anchored polygons typed by EBB&Flow (original cells only)
    anch_sub, anch_types = anchored_type_by_polygon(adata, polys_cell)
    ai = _bbox_index(anch_sub, x0, y0, x1, y1)
    anch_geoms = [anch_sub["geometry"].values[i] for i in ai]
    anch_t     = anch_types[ai]
    if ebbf_polys_ctx is not None and len(ebbf_polys_ctx):
        di = _bbox_index(ebbf_polys_ctx, x0, y0, x1, y1)
        den_geoms = [ebbf_polys_ctx["geometry"].values[i] for i in di]
        den_t     = ebbf_polys_ctx["predicted_annotation"].to_numpy()[di]
    else:
        den_geoms, den_t = [], np.array([])

    from matplotlib.patches import Patch
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(15.5, 15.5))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.12, wspace=0.08)
    ax1 = fig.add_subplot(outer[0, 0])
    ax2 = fig.add_subplot(outer[0, 1])
    ax3 = fig.add_subplot(outer[1, 0])
    # bottom-right cell -> 3 stacked subpanels (one per stromal type)
    inner = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[1, 1], hspace=0.18)
    ax4s = [fig.add_subplot(inner[k, 0]) for k in range(3)]

    # --- panel 1: H&E + lumen boundary, annotated ---
    he_ctx, _ = crop_pyvips(he, x0, y0, x1, y1, micron_to_pixel)
    ax1.imshow(_to_display(he_ctx))
    if lumen is not None and lumen.geom_type == "Polygon":
        lx, ly = lumen.exterior.xy
        lpx, lpy = micron_to_pixel(np.asarray(lx), np.asarray(ly))
        ax1.plot(lpx-left, lpy-top, color="#00ff88", lw=2.6, zorder=5)
        # annotate at the lumen centroid
        ccx, ccy = micron_to_pixel(np.array([lumen.centroid.x]),
                                   np.array([lumen.centroid.y]))
        ax1.annotate("lumen", (ccx[0]-left, ccy[0]-top), color="#00ff88",
                     fontsize=11, ha="center", va="center", fontweight="bold")
    # scale bar (50 um), bottom-right of the H&E
    from matplotlib.patches import Rectangle as _Rect
    ppu = _approx_px_per_um(micron_to_pixel)
    bar_um = 50.0
    bar_px = bar_um * ppu
    Hc, Wc = he_ctx.shape[0], he_ctx.shape[1]
    pad = 0.04 * Wc
    bx0 = Wc - pad - bar_px; by0 = Hc - pad - 0.012 * Hc
    ax1.add_patch(_Rect((bx0, by0), bar_px, 0.012 * Hc, facecolor="black",
                        edgecolor="white", linewidth=0.8, zorder=6))
    ax1.text(bx0 + bar_px / 2, by0 - 0.012 * Hc,
             f"{int(bar_um)} \u00b5m", color="black", fontsize=9,
             ha="center", va="bottom", zorder=6)
    ax1.set_xlim(0, he_ctx.shape[1]); ax1.set_ylim(he_ctx.shape[0], 0)
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title("H&E + lumen boundary", fontsize=11)

    # --- panel 2: stain + nucleus-anchored boundaries ---
    ax2.imshow(backdrop)
    seen = set()
    seen |= _draw_polys_bucketed(ax2, anch_geoms, anch_t, micron_to_pixel,
                                 (left, top), lw=DENOVO_OUTLINE_LW, zorder=5)
    ax2.set_xlim(0, ww); ax2.set_ylim(hh, 0)
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("Nucleus-anchored boundaries", fontsize=11)
    from matplotlib.lines import Line2D
    chan_handles = [
        Line2D([0],[0], marker="s", color="none", markerfacecolor=dapi_color,
               markeredgecolor="none", markersize=9, label="DAPI"),
        Line2D([0],[0], marker="s", color="none", markerfacecolor=asma_color,
               markeredgecolor="none", markersize=9,
               label=MORPHOLOGY_CHANNELS.get(asma_channel,"aSMA").split(" (")[0]),
    ]
    lg_ch = ax2.legend(handles=chan_handles, loc="lower left", fontsize=8,
                       framealpha=0.6, facecolor="black", edgecolor="none",
                       labelcolor="white")
    ax2.add_artist(lg_ch)

    # --- panel 3: stain + de novo + nucleus-anchored boundaries ---
    ax3.imshow(backdrop)
    seen |= _draw_polys_bucketed(ax3, anch_geoms, anch_t, micron_to_pixel,
                                 (left, top), lw=DENOVO_OUTLINE_LW, zorder=5)
    seen |= _draw_polys_bucketed(ax3, den_geoms, den_t, micron_to_pixel,
                                 (left, top), lw=DENOVO_OUTLINE_LW, zorder=6)
    ax3.set_xlim(0, ww); ax3.set_ylim(hh, 0)
    ax3.set_xticks([]); ax3.set_yticks([])
    ax3.set_title("De novo + nucleus-anchored boundaries", fontsize=11)
    bucket_order = [b for b in VESSEL_BUCKET_TYPES if b in seen] + \
                   (["Other"] if "Other" in seen else [])
    type_handles = [Patch(facecolor="none", edgecolor=VESSEL_BUCKET_COLORS[b],
                          linewidth=1.6, label=b) for b in bucket_order]
    lg = ax3.legend(handles=type_handles, loc="lower left", fontsize=8,
                    framealpha=0.6, facecolor="black", edgecolor="none",
                    labelcolor="white")
    ax3.add_artist(lg)

    # --- panel 4: stacked filled wall-depth subpanels, one per stromal type ---
    if lumen is not None and lumen.geom_type == "Polygon":
        from scipy.stats import gaussian_kde
        obs = adata.obs
        types_all = obs["predicted_annotation"].astype(str).to_numpy()
        xy = cell_xy(adata)
        inwin = ((xy[:,0] >= x0) & (xy[:,0] < x1) &
                 (xy[:,1] >= y0) & (xy[:,1] < y1))
        is_anch = obs["is_anchored"].to_numpy()
        den_xy = (np.array([[g.centroid.x, g.centroid.y] for g in den_geoms])
                  if len(den_geoms) else np.empty((0,2)))
        den_types = den_t.astype(str)

        if max_depth_um is None:
            max_depth_um = 1.2 * np.sqrt(lumen.area / np.pi)
        grid = np.linspace(0, max_depth_um, 200)   # cutoff = vessel wall thickness

        def _count_density(vals):
            """KDE scaled by sample count -> cells per um (area = n)."""
            vals = vals[(vals >= 0) & (vals <= max_depth_um)]
            if len(vals) < 5:
                return np.zeros_like(grid), len(vals)
            try:
                return gaussian_kde(vals)(grid) * len(vals), len(vals)
            except Exception:
                return np.zeros_like(grid), len(vals)

        depth_rows, curve_rows = [], []
        for ax, ct in zip(ax4s, VESSEL_BUCKET_TYPES):
            col = VESSEL_BUCKET_COLORS[ct]
            am = inwin & is_anch & (types_all == ct)
            a_depth = _depth_to_lumen(xy[am], lumen) if am.sum() else np.array([])
            dm = den_types == ct
            d_depth = (_depth_to_lumen(den_xy[dm], lumen)
                       if len(den_xy) and dm.sum() else np.array([]))

            a_dens, n_a = _count_density(a_depth)
            comb = np.concatenate([a_depth, d_depth])
            c_dens, n_c = _count_density(comb)
            c_dens = np.maximum(c_dens, a_dens)   # combined >= anchored everywhere
            n_d = n_c - n_a
            depth_rows += [{'cell_type': ct, 'population': pop, 'depth_to_lumen_um': v}
                           for pop, vals in (('anchored', a_depth), ('de novo', d_depth))
                           for v in vals]
            curve_rows.append(pd.DataFrame({'cell_type': ct, 'depth_um': grid,
                                            'density_anchored': a_dens,
                                            'density_anchored_plus_de_novo': c_dens}))

            # base: anchored fill; increment: de novo stacked on top
            ax.fill_between(grid, 0, a_dens, color=col, alpha=0.35, linewidth=0,
                            label=f"anchored (n={n_a})")
            ax.fill_between(grid, a_dens, c_dens, color=col, alpha=0.85, linewidth=0,
                            label=f"de novo (n={n_d})")
            ax.plot(grid, c_dens, color=col, lw=1.0, alpha=0.9)
            ax.set_ylabel("Empirical density (cells/µm)", fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_xlim(0, max_depth_um)
            # place label + legend on opposite top corners, each on the side
            # where THIS curve has less mass (so neither overlaps the fill).
            half = len(grid) // 2
            left_heavy = c_dens[:half].sum() >= c_dens[half:].sum()
            lbl_x, lbl_ha = (0.98, "right") if left_heavy else (0.02, "left")
            leg_loc = "upper left" if left_heavy else "upper right"
            ax.text(lbl_x, 0.90, f"{ct}  (total n={n_c})", transform=ax.transAxes,
                    ha=lbl_ha, va="top", fontsize=9, color=col, fontweight="bold")
            ax.legend(loc=leg_loc, fontsize=7, framealpha=0.6)
        attach_data(fig, pd.DataFrame(depth_rows), "per_cell_depth")
        attach_data(fig, pd.concat(curve_rows, ignore_index=True), "density_curves")
        ax4s[-1].set_xlabel("Distance to lumen (µm)", fontsize=9)
        for ax in ax4s[:-1]:
            ax.set_xticklabels([])
        ax4s[0].set_title("Cell type density as a function of lumenal depth",
                          fontsize=10)
    else:
        for ax in ax4s:
            ax.set_xticks([]); ax.set_yticks([])
        ax4s[1].text(0.5, 0.5, "lumen polygon unavailable",
                     ha="center", va="center")

    fig.tight_layout()
    if save:
        fn = os.path.join(
            OUTDIR,
            f"{cancer}_vessel_bx{int(p.bx)}_by{int(p.by)}_{p.dominant_type}_context.pdf")
        save(fig, os.path.splitext(os.path.basename(fn))[0], dpi=200, bbox_inches="tight")
        print("saved", fn)
    return fig


def _bbox_index(gdf, x0, y0, x1, y1):
    """Integer positions of polygons intersecting the bbox."""
    if gdf is None or len(gdf) == 0:
        return np.array([], dtype=int)
    qbox = shapely_box(min(x0,x1), min(y0,y1), max(x0,x1), max(y0,y1))
    try:
        return np.asarray(sorted(gdf.sindex.query(qbox, predicate="intersects")),
                          dtype=int)
    except Exception:
        b = gdf.bounds
        keep = ~((b.maxx < min(x0,x1)) | (b.minx > max(x0,x1)) |
                 (b.maxy < min(y0,y1)) | (b.miny > max(y0,y1)))
        return np.where(keep.values)[0]

# %% [markdown]
# ## 8e · Lumen boundary from endothelial cells
#
# Build the luminal surface: segment the central **void** (seed), keep endothelial
# cell polygons within `LUMEN_ENDO_DIST_UM` of it, union them, and take the
# **interior-facing** smoothed+shrunk hole (`interior_facing_lumen`). The resulting
# polygon is used by the vessel figure: drawn on the H&E (panel 1) and used as the
# reference surface for wall-depth (panel 4). Parameters: `LUMEN_SIGNAL_PCTL`,
# `LUMEN_CLOSE_UM`, `LUMEN_ENDO_DIST_UM`, `LUMEN_SMOOTH_UM`, `LUMEN_SHRINK_UM`.

# %%
def segment_lumen_hole(backdrop, micron_to_pixel, origin_px, bbox,
                       signal_pctl=LUMEN_SIGNAL_PCTL, close_um=LUMEN_CLOSE_UM,
                       min_area_um2=LUMEN_MIN_AREA_UM2, seed_um=None):
    """Reference surface = the central lumen VOID enclosed by the vessel wall.
    Build a tissue-signal mask from the backdrop (DAPI|aSMA), invert to dark
    regions, close to bridge stray cells in the lumen, label, and pick the dark
    component containing the seed point (default = window center). Returns a
    shapely Polygon (lumen boundary, in microns) or None.
    Approach (a): segment the hole directly; endothelial cells then validate it."""
    from scipy import ndimage as ndi
    from skimage.measure import find_contours
    left, top = origin_px
    H, W = backdrop.shape[:2]
    inten = backdrop.max(axis=2) if backdrop.ndim == 3 else backdrop
    thr = np.percentile(inten, signal_pctl)
    dark = inten <= thr                                   # candidate void pixels
    # close over stray cells floating in the lumen (convert close_um -> px)
    px_per_um = _approx_px_per_um(micron_to_pixel)
    r = max(int(round(close_um * px_per_um)), 1)
    dark = ndi.binary_closing(dark, structure=np.ones((r, r)), iterations=1)
    dark = ndi.binary_fill_holes(dark)
    lab, n = ndi.label(dark)
    if n == 0:
        print("[lumen] no dark regions found"); return None
    # seed = window center (or supplied), in crop pixels
    if seed_um is None:
        x0, y0, x1, y1 = bbox
        seed_um = (0.5*(x0+x1), 0.5*(y0+y1))
    sx, sy = micron_to_pixel(np.array([seed_um[0]]), np.array([seed_um[1]]))
    si, sj = int(round(sy[0]-top)), int(round(sx[0]-left))
    si = min(max(si, 0), H-1); sj = min(max(sj, 0), W-1)
    comp = lab[si, sj]
    if comp == 0:                       # seed landed on signal; take nearest dark
        ys, xs = np.where(dark)
        if len(ys) == 0: return None
        k = np.argmin((ys-si)**2 + (xs-sj)**2)
        comp = lab[ys[k], xs[k]]
    mask = lab == comp
    area_um2 = mask.sum() / (px_per_um**2)
    if area_um2 < min_area_um2:
        print(f"[lumen] central void {area_um2:.0f} um^2 < min {min_area_um2}; "
              f"check seed / threshold")
    # boundary contour -> polygon (largest), back to microns
    cs = find_contours(mask.astype(float), 0.5)
    if not cs:
        print("[lumen] no contour for central void"); return None
    c = max(cs, key=len)                              # (row, col) = (y, x) in crop px
    bx = c[:,1] + left; by = c[:,0] + top             # absolute px
    # invert micron_to_pixel numerically is non-trivial; instead map the contour
    # via the known affine: micron_to_pixel is affine, so fit it from 3 points.
    poly_um = _pixels_to_microns(bx, by, micron_to_pixel)
    from shapely.geometry import Polygon
    if len(poly_um) < 4: return None
    P = Polygon(poly_um)
    if not P.is_valid:
        P = P.buffer(0)
    print(f"[lumen] central void area {area_um2:.0f} um^2; boundary "
          f"{len(poly_um)} pts")
    return P

def _approx_px_per_um(micron_to_pixel):
    """Pixels per micron from the affine micron_to_pixel (uses two probe points)."""
    p0 = micron_to_pixel(np.array([0.0]), np.array([0.0]))
    p1 = micron_to_pixel(np.array([1.0]), np.array([0.0]))
    return float(abs(p1[0][0] - p0[0][0]))

def _pixels_to_microns(px, py, micron_to_pixel):
    """Invert the AFFINE micron_to_pixel by fitting it from 3 probe points."""
    u = np.array([0.0, 1.0, 0.0]); v = np.array([0.0, 0.0, 1.0])
    X, Y = micron_to_pixel(u, v)                      # pixel coords of 3 um points
    # solve [a b; c d](um) + (e,f) = px ; build affine from probes
    A = np.array([[u[0], v[0], 1],[u[1], v[1], 1],[u[2], v[2], 1]], float)
    ax = np.linalg.solve(A, X); ay = np.linalg.solve(A, Y)  # px = ax.[um_x,um_y,1]
    # invert 2x2
    M = np.array([[ax[0], ax[1]],[ay[0], ay[1]]]); b = np.array([ax[2], ay[2]])
    Minv = np.linalg.inv(M)
    out = (np.column_stack([px, py]) - b) @ Minv.T
    return out

def _endothelial_polygons(adata, ebbf_polys_ctx, polys_cell, bbox):
    """Endothelial cell POLYGONS (anchored + de novo) in bbox, as a list of
    shapely geometries. Anchored polys are the platform-segmentation cell_boundaries matched to
    EBB&Flow nucleus-anchored cells typed Endothelial; de novo from ebbf_polys_ctx."""
    geoms = []
    # de novo
    if ebbf_polys_ctx is not None and len(ebbf_polys_ctx):
        e = ebbf_polys_ctx[ebbf_polys_ctx["predicted_annotation"].astype(str)
                           == "Endothelial"]
        di = _bbox_index(e, *bbox)
        geoms += [e["geometry"].values[i] for i in di]
    # anchored
    anch_sub, anch_types = anchored_type_by_polygon(adata, polys_cell)
    is_e = anch_types.astype(str) == "Endothelial"
    sub = anch_sub.iloc[np.where(is_e)[0]]
    ai = _bbox_index(sub, *bbox)
    geoms += [sub["geometry"].values[i] for i in ai]
    return [g for g in geoms if g is not None and not g.is_empty]

def endothelial_lumen_boundary(adata, ebbf_polys_ctx, cancer, cand_row, backdrop,
                               micron_to_pixel, origin_px, bbox,
                               polys_cell=None,
                               endo_dist_um=LUMEN_ENDO_DIST_UM):
    """Minimal version for tuning: segment the void seed, keep endothelial cell
    POLYGONS whose centroid is within endo_dist_um of the seed boundary, and
    return their RAW unary_union (a MultiPolygon) -- no closing, no hole
    extraction. Returns (union_geom, seed_poly, endo_near, endo_far)."""
    from shapely.ops import unary_union
    from shapely.geometry import Point
    if polys_cell is None:
        polys_cell = load_polygons(cancer, nuclear=False)
    seed = segment_lumen_hole(backdrop, micron_to_pixel, origin_px, bbox)
    if seed is None:
        return None, None, np.empty((0,2)), np.empty((0,2))
    ring = seed.exterior

    endo_geoms = _endothelial_polygons(adata, ebbf_polys_ctx, polys_cell, bbox)
    cents = np.array([[g.centroid.x, g.centroid.y] for g in endo_geoms]) \
            if endo_geoms else np.empty((0,2))
    if len(cents) == 0:
        print("[lumen] no endothelial polygons in window")
        return None, seed, cents, cents
    dists = np.array([ring.distance(Point(float(x), float(y))) for x, y in cents])
    near = dists <= endo_dist_um
    near_geoms = [g for g, k in zip(endo_geoms, near) if k]
    endo_near, endo_far = cents[near], cents[~near]
    union = unary_union(near_geoms) if near_geoms else None
    n_parts = (len(union.geoms) if union is not None and
               union.geom_type == "MultiPolygon" else (1 if union is not None else 0))
    print(f"[lumen] {len(near_geoms)} lining endothelial polygons within "
          f"{endo_dist_um} um of void seed; union -> {n_parts} part(s)")
    return union, seed, endo_near, endo_far

def _shrink_poly(poly, shrink_um):
    """Pull a polygon inward by shrink_um (negative buffer), keeping the largest
    piece if it splits and repairing validity. shrink_um <= 0 is a no-op."""
    if poly is None or poly.is_empty or shrink_um <= 0:
        return poly
    s = poly.buffer(-shrink_um, join_style="round")
    if s.is_empty:                 # over-shrunk; return original
        return poly
    if s.geom_type == "MultiPolygon":
        s = max(s.geoms, key=lambda g: g.area)
    if not s.is_valid:
        s = s.buffer(0)
    return s

def interior_facing_points(poly, anchor):
    """Vertices of `poly` on its lumen-facing side: those whose outward edge
    normal opposes the direction from the fragment centroid to `anchor` (the
    lumen center). These are the inner edges of each endothelial cell."""
    coords = np.array(poly.exterior.coords)[:-1]            # drop closing dup
    c = np.array([poly.centroid.x, poly.centroid.y])
    a = np.array([anchor.x, anchor.y])
    to_anchor = a - c
    to_anchor = to_anchor / (np.linalg.norm(to_anchor) + 1e-12)
    pts, n = [], len(coords)
    for i in range(n):
        v = coords[i]
        nxt = coords[(i + 1) % n]; prv = coords[(i - 1) % n]
        tangent = nxt - prv
        normal = np.array([tangent[1], -tangent[0]])        # rotate -90
        normal = normal / (np.linalg.norm(normal) + 1e-12)
        if np.dot(normal, v - c) < 0:                       # force OUTWARD
            normal = -normal
        if np.dot(normal, to_anchor) > 0:                   # outward normal points
            pts.append(v)                                   # toward lumen -> interior
    return pts

def interior_facing_lumen(endo_union, smooth_um=LUMEN_SMOOTH_UM,
                          shrink_um=LUMEN_SHRINK_UM):
    """Lumen boundary from the interior-facing edges of the endothelial union:
    collect lumen-facing vertices of every fragment, order them angularly about
    the union centroid, form a polygon, and round-smooth it. Robust to small
    self-intersections via buffer(0). Returns (smoothed_poly, raw_hole, anchor)."""
    from shapely.geometry import Polygon as ShPoly, Point
    if endo_union is None or endo_union.is_empty:
        return None, None, None
    anchor = endo_union.centroid
    # If the lining cells fused into one annulus, the lumen is literally an
    # interior ring (hole) of that polygon -- use it directly, the per-cell
    # interior-facing trick doesn't apply (exterior is the annulus outer edge).
    fused = ([endo_union] if endo_union.geom_type == "Polygon"
             else list(endo_union.geoms))
    ring_holes = [ShPoly(list(g.interiors[0].coords))
                  for g in fused if g.geom_type == "Polygon" and len(g.interiors)]
    if ring_holes:
        lumen = max(ring_holes, key=lambda g: g.area)
        d = smooth_um
        lumen = lumen.buffer(d, join_style="round").buffer(-d, join_style="round")
        if lumen.geom_type == "MultiPolygon":
            lumen = max(lumen.geoms, key=lambda g: g.area)
        if not lumen.is_valid:
            lumen = lumen.buffer(0)
        lumen = _shrink_poly(lumen, shrink_um)
        print(f"[lumen] fused annulus: using interior ring, area {lumen.area:.0f} um^2")
        return lumen, lumen, anchor
    geoms = (endo_union.geoms if endo_union.geom_type == "MultiPolygon"
             else [endo_union])
    inner = [p for g in geoms if g.geom_type == "Polygon"
             for p in interior_facing_points(g, anchor)]
    if len(inner) < 4:
        print(f"[lumen] only {len(inner)} interior-facing points; too few")
        return None, None, anchor
    inner = np.array(inner)
    ang = np.arctan2(inner[:, 1] - anchor.y, inner[:, 0] - anchor.x)
    ordered = inner[np.argsort(ang)]
    hole = ShPoly(ordered)
    if not hole.is_valid:
        hole = hole.buffer(0)                               # repair self-intersection
    d = smooth_um
    smooth = hole.buffer(d, join_style="round").buffer(-d, join_style="round")
    if not smooth.is_valid:
        smooth = smooth.buffer(0)
    if smooth.geom_type == "MultiPolygon":
        smooth = max(smooth.geoms, key=lambda g: g.area)
    smooth = _shrink_poly(smooth, shrink_um)
    print(f"[lumen] interior-facing hole: {len(inner)} inner points -> "
          f"smoothed area {smooth.area:.0f} um^2")
    return smooth, hole, anchor

def compute_lumen_polygon(adata, ref, cancer, cand_row, ebbf_polys_ctx=None,
                          polys_cell=None, micron_to_pixel=None, images=None,
                          context_mult=VESSEL_CONTEXT_MULT,
                          center_nudge_um=VESSEL_CENTER_NUDGE_UM,
                          dapi_channel=DAPI_CHANNEL, asma_channel=SMC_MORPH_CHANNEL,
                          dapi_color="cyan", asma_color="red"):
    """Build the final lumen polygon (interior-facing endothelial boundary) for
    the vessel window. Wraps: void seed -> near endothelial polygons -> union ->
    interior-facing smoothed+shrunk hole. Returns (lumen_poly, bbox, origin_px,
    (hh, ww)). Used by panel 1 (draw it) and panel 4 (measure depth from it)."""
    p = cand_row
    cx = (p.x_min + p.x_max) / 2.0 + center_nudge_um[0]
    cy = (p.y_min + p.y_max) / 2.0 + center_nudge_um[1]
    half = (p.x_max - p.x_min) / 2.0 + CROP_PAD_UM
    ch = half * context_mult
    x0, y0, x1, y1 = cx - ch, cy - ch, cx + ch, cy + ch
    bbox = (x0, y0, x1, y1)
    if micron_to_pixel is None:
        micron_to_pixel, _ = make_micron_to_pixel(cancer)
    if images is None:
        images = open_images(cancer)
    if polys_cell is None:
        polys_cell = load_polygons(cancer, nuclear=False)
    if ebbf_polys_ctx is None:
        ebbf_polys_ctx = build_ebbf_denovo_boundaries(
            adata, cancer, version=EBBF_VERSION, bbox=bbox,
            tx_um_per_px=EBBF_TX_UM_PER_PX)
    morph = images.get("morph", {})
    dapi_crop, org = crop_pyvips(morph[dapi_channel], x0, y0, x1, y1, micron_to_pixel)
    asma_crop, _   = crop_pyvips(morph[asma_channel], x0, y0, x1, y1, micron_to_pixel)
    left, top, w, h = org
    hh = min(dapi_crop.shape[0], asma_crop.shape[0])
    ww = min(dapi_crop.shape[1], asma_crop.shape[1])
    d = _to_display(dapi_crop[:hh,:ww]).astype(np.float32)
    a = _to_display(asma_crop[:hh,:ww]).astype(np.float32)
    _N = {"cyan":(0,1,1),"red":(1,0,0)}
    backdrop = np.clip(d[...,None]*np.array(_N[dapi_color]) +
                       a[...,None]*np.array(_N[asma_color]), 0, 1)
    union, seed, _, _ = endothelial_lumen_boundary(
        adata, ebbf_polys_ctx, cancer, cand_row, backdrop, micron_to_pixel,
        (left, top), bbox, polys_cell=polys_cell)
    lumen, _, _ = interior_facing_lumen(union)
    if lumen is None:
        print("[lumen] interior-facing failed; falling back to void seed")
        lumen = seed
    return lumen, bbox, (left, top), (hh, ww)

# %% [markdown]
# ## Run it

# %%
adata, ref = load_typed_ebbf(CANCER)
print(adata.obs["cell_category"].value_counts())

row = build_bin_row(adata, CANCER, BX, BY)

# %%
# Open transform, polygons, and image handles once for the vessel figure.
micron_to_pixel, scale = make_micron_to_pixel(CANCER)
polys_cell = load_polygons(CANCER, nuclear=False)
images = open_images(CANCER)

# %%
# Whole-vessel context: anchored vs de novo by cell type + H&E + DAPI/aSMA.
# Cell types are collapsed to SMC / Endothelial / Fibroblast / Other
# (VESSEL_BUCKET_TYPES / VESSEL_BUCKET_COLORS in config).
fig4 = plot_vessel_context(adata, ref, CANCER, row,
                           polys_cell=polys_cell,
                           micron_to_pixel=micron_to_pixel,
                           images=images, save=True)
show_figures()
