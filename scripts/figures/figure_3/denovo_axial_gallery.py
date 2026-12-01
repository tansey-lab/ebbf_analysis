# %% [markdown]
# # De novo cells & axially-stacked nuclei — qualitative figure
#
# Platform nuclear segmentation works on the *focus-stacked* 2D DAPI and therefore cannot
# separate nuclei that are stacked in **depth** (same x,y, different z). EBB&Flow,
# driven by transcripts, can place a de novo cell on the second, axially-displaced
# nucleus that 2D segmentation merges or misses — *axial undersegmentation*.
#
# This script does **not** attempt to quantify axial stacking (a true 3D nuclear
# instance-segmentation problem). Instead it:
# 1. uses a cheap focus-based heuristic purely to **surface candidate** de novo cells
#    sitting on depth-segregated nuclei, then
# 2. renders a **curated, publication-styled gallery** (focused DAPI + the in-focus
#    z-planes, platform-segmentation nucleus polygons overlaid) so the gallery cells can be hand-picked.
#
# The heuristic only finds candidates; it is not a measurement.

# %% [markdown]
# ## 0. Front matter — loaders, z-stack, de novo cells

# %%
# Reads the deposit named by $EBBF_DEPOSIT (or pass it to configure() here).
# Figure panels are written to <output>/outputs/figures/<figure folder>/.
from ebbf_analysis.config import configure
from ebbf_analysis.cells import is_anchored
from ebbf_analysis.registry import RELEASE
from ebbf_analysis.figures import save, show_figures, tables_dir
configure()
from ebbf_analysis.config import get_config as _cfg

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
import geopandas as gpd
import warnings
warnings.filterwarnings("ignore", "GeoSeries.notna", UserWarning)
from affine import Affine
import rasterio.features as rfeatures
from ebbf_analysis import registry as misc
CANCER = "P17_LUAD"
N_TX_THRESHOLD = 200          # de novo n_tx filter
UM_PER_PX = 0.2125            # Xenium morphology pixel size (x,y)
BOX_HALF_UM = 15.0            # crop half-side, microns
ZSTEP_UM = 3.0               # PhysicalSizeZ from the OME metadata

import json
with open(os.path.join(_cfg().root("raw_root"), "linghua", "raw", "mapping.json"), 'r') as io:
    raw_mapping = json.load(io)
dataset = misc.cancer2dataset(CANCER)
assert dataset == "linghua", f"path logic here assumes linghua; got {dataset}"
cancer_for_path = misc.LINGHUA_CANCER2RAW_FOLDER[CANCER]
raw_folder = raw_mapping[cancer_for_path]
ZSTACK_PATH = os.path.join(_cfg().root("raw_root"), "linghua", "raw", raw_folder,
                           "morphology.ome.tif")
print("z-stack:", ZSTACK_PATH, "exists:", os.path.exists(ZSTACK_PATH))
# Inspect structure (no pixels loaded).
with tifffile.TiffFile(ZSTACK_PATH) as tf:
    s0 = tf.series[0]
    print("axes:", s0.axes, "shape:", s0.shape, "dtype:", s0.dtype)
    print("pyramid levels:", len(s0.levels))

import tifffile, zarr
_tf = tifffile.TiffFile(ZSTACK_PATH)
_zgroup = zarr.open(_tf.series[0].aszarr(), mode="r")
zstack = _zgroup["0"]
N_Z = zstack.shape[0]          # 22, read from the data
print("zstack:", zstack.shape, "N_Z =", N_Z)
print("levels:", {k: _zgroup[k].shape for k in _zgroup.array_keys()})

import pyvips
# Focus-stacked 2D DAPI — the image Platform segmentation is built on.
dapi = misc.load_morphology(cancer=CANCER, channel=0)
print("focused DAPI:", dapi.width, "x", dapi.height, "px")
assert dapi.height == zstack.shape[1] and dapi.width == zstack.shape[2], \
    "focused 2D and z-stack must share the same x,y grid"
nuc_gdf = misc.load_polygons(cancer=CANCER, nuclear=True)
nuc_gdf = nuc_gdf.set_geometry(nuc_gdf.geometry.make_valid())
nuc_sindex = nuc_gdf.sindex
print("nucleus polygons:", nuc_gdf.shape[0])

adata = misc.load_adata(cancer=CANCER, method="EBB&Flow", version=RELEASE,
                        restrict_to_anchored=False)
m = ~is_anchored(adata.obs["cell_category"]) & (adata.obs["n_tx"] >= N_TX_THRESHOLD)
denovo = adata.obs.loc[m, ["x_centroid", "y_centroid", "n_tx"]].copy()
denovo_pts = denovo[["x_centroid", "y_centroid"]].to_numpy()
print(f"{len(denovo):,} de novo cells (n_tx >= {N_TX_THRESHOLD})")

# %% [markdown]
# ## 1. Crop helpers
#
# Shared pixel box for the focused 2D crop, the z-column, and the box-local nucleus
# polygons, so all three are pixel-aligned. Display convention: raw arrays with
# `origin="upper"`; polygons mapped to **pixel** coords (`col = x/UM_PER_PX`,
# `row = y/UM_PER_PX`) with `set_ylim(h, 0)`. The focused panel is the built-in
# check — cyan outlines must hug the nuclei there (that's the plane Platform segmented).

# %%
from shapely.geometry import box as shapely_box
from shapely.affinity import translate as shapely_translate
from scipy.ndimage import gaussian_filter

def _iter_polys(geom):
    if geom is None or geom.is_empty:
        return
    gt = geom.geom_type
    if gt == "Polygon":
        yield geom
    elif gt in ("MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            yield from _iter_polys(g)

def _pixel_box(cx_um, cy_um, half_um):
    px0 = int(np.floor((cx_um - half_um) / UM_PER_PX))
    py0 = int(np.floor((cy_um - half_um) / UM_PER_PX))
    px1 = int(np.ceil((cx_um + half_um) / UM_PER_PX))
    py1 = int(np.ceil((cy_um + half_um) / UM_PER_PX))
    return max(px0, 0), max(py0, 0), min(px1, dapi.width), min(py1, dapi.height)

def crop_focused(cx_um, cy_um, half_um=BOX_HALF_UM):
    """Focused 2D DAPI crop + box-local nucleus polygons (the Platform view)."""
    px0, py0, px1, py1 = _pixel_box(cx_um, cy_um, half_um)
    w, h = px1 - px0, py1 - py0
    if w <= 0 or h <= 0:
        return None
    region = dapi.crop(px0, py0, w, h)
    patch = np.ndarray(buffer=region.write_to_memory(),
                       dtype=np.uint16 if region.format == "ushort" else np.float32,
                       shape=(h, w, region.bands))[:, :, 0]
    ext = (px0 * UM_PER_PX, px1 * UM_PER_PX, py0 * UM_PER_PX, py1 * UM_PER_PX)
    qbox = shapely_box(ext[0], ext[2], ext[1], ext[3])
    idx = list(nuc_sindex.intersection(qbox.bounds))
    if idx:
        cand = nuc_gdf.iloc[idx].geometry.make_valid()
        clip = cand.intersection(qbox)
        keep = ~clip.is_empty & clip.notna()
        local = clip[keep].apply(lambda g: shapely_translate(g, xoff=-ext[0], yoff=-ext[2]))
        nuc_local = gpd.GeoDataFrame(geometry=list(local))
    else:
        nuc_local = gpd.GeoDataFrame(geometry=[])
    return {"patch": patch, "px_box": (px0, py0, px1, py1),
            "box_origin_um": (ext[0], ext[2]), "nuc_local": nuc_local,
            "cx_um": cx_um, "cy_um": cy_um}

def crop_zcolumn(cx_um, cy_um, half_um=BOX_HALF_UM):
    """(N_Z, h, w) z-column, same pixel box as crop_focused."""
    px0, py0, px1, py1 = _pixel_box(cx_um, cy_um, half_um)
    if px1 - px0 <= 0 or py1 - py0 <= 0:
        return None
    return np.asarray(zstack[:, py0:py1, px0:px1])

def draw_polys(ax, cf, color="cyan", lw=1.0):
    """Overlay box-local nucleus polygons in PIXEL coords (origin='upper')."""
    for geom in cf["nuc_local"].geometry:
        for p in _iter_polys(geom):
            xs, ys = p.exterior.xy
            ax.plot(np.array(xs) / UM_PER_PX, np.array(ys) / UM_PER_PX,
                    color=color, lw=lw)


def plane_focus_scores(zc, pre_sigma=1.0):
    s = np.zeros(zc.shape[0])
    for z in range(zc.shape[0]):
        if zc[z].std() < 1e-6:
            continue
        im = gaussian_filter(zc[z].astype(np.float32), pre_sigma)
        gy, gx = np.gradient(im)
        s[z] = (gx * gx + gy * gy).mean()
    return s

def top_focus_planes(zc, k=3):
    s = plane_focus_scores(zc)
    if s.max() <= 0:
        return [], s
    cand = np.argsort(s)[::-1]
    cand = cand[s[cand] > 0]
    return sorted(cand[:k].tolist()), s

# %% [markdown]
# ## 2. Curated gallery (Fig. 4g)
#
# Put the hand-picked centroids in `HERO` (copy from the ranking above, or paste your
# own coordinates). Renders full-res, clean styling, scale bar, polygons, and saves a
# PDF + PNG. Each row: focused DAPI (Platform's view) then the in-focus planes showing
# nuclei Platform missed coming into focus at different depths.

# %%
HERO = [
    {"cxy": (734, 5743),  "planes": [4, 6],     "half_um": 12},
    {"cxy": (1465, 5742), "planes": [10, 11], "half_um": 12},
    {"cxy": (1297, 1405), "planes": [4, 6],     "half_um": 12},
    {"cxy": (10119, 10292),  "planes": [15, 17],     "half_um": 12},
]

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7, "axes.linewidth": 0.6, "font.family": "sans-serif",
})

SCALEBAR_UM = 5.0
MAX_PLANES = max(len(s["planes"]) if s.get("planes") else 3 for s in HERO)
NCOL = 1 + MAX_PLANES

from matplotlib.lines import Line2D

def _panel(ax, img, cf, ccol, crow, polys=False, bar=False, mark=True,
           zlabel=None, legend=False):
    lo, hi = np.percentile(img, [1, 99])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    if polys:
        draw_polys(ax, cf, color="#00e5ff", lw=0.8)
    if mark:
        ax.plot(ccol, crow, "+", color="#ff3b30", ms=9, mew=1.6)
    h, w = img.shape
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if zlabel is not None:
        ax.text(0.5, 0.97, zlabel, transform=ax.transAxes, ha="center", va="top",
                color="white", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
    if bar:
        L = SCALEBAR_UM / UM_PER_PX
        ax.plot([6, 6 + L], [h - 6, h - 6], color="white", lw=2.4, solid_capstyle="butt")
        ax.text(6 + L / 2, h - 10, f"{SCALEBAR_UM:g} µm", color="white",
                ha="center", va="bottom", fontsize=6)
    if legend:
        handles = [
            Line2D([0], [0], color="#00e5ff", lw=1.2, label="Platform nucleus boundary"),
            Line2D([0], [0], marker="+", color="#ff3b30", lw=0, markersize=8,
                   markeredgewidth=1.6, label="de novo cell centroid"),
        ]
        leg = ax.legend(handles=handles, loc="upper left", fontsize=5.5,
                        frameon=True, handlelength=1.2, borderpad=0.4,
                        labelspacing=0.3)
        leg.get_frame().set_facecolor("black")
        leg.get_frame().set_alpha(0.6)
        leg.get_frame().set_edgecolor("none")
        for t in leg.get_texts(): t.set_color("white")

def render_hero(spec, axes_row, first_row=False, k=3):
    cx, cy = spec["cxy"]; half_um = spec.get("half_um", BOX_HALF_UM)
    planes = spec.get("planes") or top_focus_planes(
        crop_zcolumn(cx, cy, half_um).astype(np.float32), k)[0]
    cf = crop_focused(cx, cy, half_um)
    zc = crop_zcolumn(cx, cy, half_um).astype(np.float32)
    c2d = cf["patch"].astype(np.float32)
    x0, y0 = cf["box_origin_um"]
    ccol = (cx - x0) / UM_PER_PX; crow = (cy - y0) / UM_PER_PX

    _panel(axes_row[0], c2d, cf, ccol, crow, polys=True, bar=True, legend=first_row)
    for r, z in enumerate(planes):
        _panel(axes_row[1 + r], zc[z], cf, ccol, crow, zlabel=f"z = {z}")
    for ax in axes_row[1 + len(planes):]:
        ax.axis("off")

nrow = len(HERO)
fig, axes = plt.subplots(nrow, NCOL, figsize=(2.2 * NCOL, 2.35 * nrow), squeeze=False)
for r, spec in enumerate(HERO):
    render_hero(spec, axes[r], first_row=(r == 0))

plt.tight_layout()
fig.canvas.draw()  # finalize positions before placing outside labels

# column-group labels ABOVE the image blocks (figure coords)
top_y = max(axes[0, c].get_position().y1 for c in range(NCOL))
x_left = axes[0, 0].get_position().x0 + axes[0, 0].get_position().width / 2
fig.text(x_left, top_y + 0.015, "Composite DAPI image",
         ha="center", va="bottom", fontsize=8, fontweight="bold")
xr0 = axes[0, 1].get_position().x0
xr1 = axes[0, NCOL - 1].get_position().x1
fig.text((xr0 + xr1) / 2, top_y + 0.015, "Individual z-stack DAPI images",
         ha="center", va="bottom", fontsize=8, fontweight="bold")

os.makedirs("figures", exist_ok=True)
save(fig, 'denovo_axial_gallery', bbox_inches='tight')
print("saved figures/denovo_axial_gallery.{pdf,png}")
show_figures()
