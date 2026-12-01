"""Cohort-wide vessel-wall metrics with a per-quantity cache.

The three blood-vessel quantities behind Fig. 4k-m. Each quantity is computed per
lung-cohort sample and cached INDEPENDENTLY, keyed by a params-hash of only that
quantity's own parameters, so re-tuning one metric never invalidates the others.

THREE CACHED QUANTITIES (one parquet per (sample, quantity)):

  ordering  — per-vessel Vessel wall coverage + Vessel wall structure score,
              EBB&Flow vs platform segmentation. Cheap (no null). Parameters: the ordering
              geometry/scoring params (L_UM, PRESENCE_TAU, MIN_*_WEDGE, ...).

  permnull  — per-vessel within-vessel label-permutation null for the structure
              score, both methods. Expensive (N_PERM shuffles x vessels x
              methods). Parameters: the ordering params + N_PERM.

  asma      — per-vessel αSMA/Vimentin stain residual enrichment (shape-
              preserving placement null over band ∩ ¬platform segmentation). Expensive
              (N_PLACEMENT_NULL placements x vessels). Parameters: the αSMA params
              (ASMA_PCTL_MAIN, N_PLACEMENT_NULL, MM_BUFFER_UM, ...) plus the
              wall-construction geometry (shared with the ordering metric).

CONVENTIONS:
  - is_denovo = not nucleus-anchored (ebbf_analysis.cells.is_anchored).
  - de novo polygons built from x_initial/y_initial (post-flow x/y are degenerate).
  - µm/px from the morphology NGFF zarr scale; fallback 0.2125 (flagged).

USAGE
-----
Cluster precompute (all quantities, sharded across an array over (quantity,
sample) work units, then a single merge):

    ebbf-analysis vessel-wall --build \
        --n-workers $SLURM_ARRAY_TASK_COUNT --worker-id $SLURM_ARRAY_TASK_ID
    ebbf-analysis vessel-wall --merge      # once, after the array

Recompute just one quantity (e.g. after re-tuning the αSMA null):

    ebbf-analysis vessel-wall --build --quantities asma --recompute
    ebbf-analysis vessel-wall --merge --quantities asma

Read side (figure scripts):

    from ebbf_analysis.analyses.vessel_wall import (
        load_ordering, load_permnull, load_asma, cache_status,
    )
    ORD_ALL  = load_ordering()
    PERM_ALL = load_permnull()
    ASMA_ALL = load_asma()
"""

from __future__ import annotations
import os
import sys
import glob
import json
import hashlib
from typing import Optional, Iterable, Callable


# =============================================================================
# [B] COMPUTE LOGIC
# =============================================================================

# ---- config: imports, paths, cohort discovery, constants ----

import os, re, glob, json, logging, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


# ---- paths ----
def _vessel_dir():
    """Curated vessel / lumen annotations (config: vessel_curation_dir)."""
    return _get_config().root("vessel_curation_dir")

from ebbf_analysis.registry import RELEASE as _RELEASE
EBBF_VERSION   = _RELEASE
ANNOTATION_COL = "harmonized_annotation"
DENOVO_MIN_NTX = 50           # visible de novo floor (both analyses)

# ---- palette ----
LAYER_INDEX = {"Endothelial": 0, "SMC": 1, "Fibroblast": 2}
LAYER_ORDER = ["Endothelial", "SMC", "Fibroblast"]

# ---- cohort auto-discovery ----
def discover_cohort(vessel_dir=None):
    vessel_dir = vessel_dir or _vessel_dir()
    files = sorted(glob.glob(os.path.join(vessel_dir, "*_vessels.parquet")))
    samples = []
    for f in files:
        cancer = os.path.basename(f)[:-len("_vessels.parquet")]
        lum = os.path.join(vessel_dir, f"{cancer}_lumens.parquet")
        if os.path.exists(lum):
            samples.append(cancer)
    return samples

# Restrict to lung-cohort patients (Pxx_STAGE) so a shared curator dir with other cohorts
# doesn't pull in tissues outside the lung cohort.
_LINGHUA_RE = re.compile(r"^P\d+_[A-Za-z]+$")


def cohort():
    """Lung-cohort samples with both curated vessels and lumens."""
    found = [c for c in discover_cohort() if _LINGHUA_RE.match(c)]
    if not found:
        print("WARNING: no vessel-curated samples found in vessel_curation_dir",
              file=sys.stderr)
    return found

# ---- metric parameters ----

# ---- ordering-metric geometry / scoring ----
L_UM              = 20.0   # arc-length sector width (µm)
BOUNDARY_STEP     = 1.0    # lumen boundary resample step (µm)
MAX_MARCH_UM      = 120.0  # ceiling on outward depth / box-extent march
EXTENT_QUANTILE   = 0.75   # per-vessel scalar cutoff fallback quantile
SMOOTH_SECTORS    = 3      # circular-median window for per-sector box extent
NORMAL_STEP_UM    = 0.5    # outward probe to orient boundary normals
MIN_SECTORS_FOR_PERSECTOR = 5

MIN_CELLS_WEDGE   = 5      # cells needed in a sector to compute Spearman
MIN_LAYERS_WEDGE  = 2      # distinct layers needed in a sector
MIN_WEDGES_VESSEL = 3      # marker-present sectors needed to score a vessel
MIN_MARKER_WEDGE  = 6      # marker tx needed for the presence oracle in a sector
PRESENCE_TAU      = 0.30   # marker Spearman threshold for an "ordered wall" sector
N_PERM            = 1000   # within-vessel label-permutation null repetitions
                           # (empirical p floor = 1/(N+1) ≈ 1e-3, so p<0.001 reachable)

# curated, specificity-filtered marker sets (SMC = ACTA2+MYH11; TAGLN dropped)
LAYER_MARKERS = {
    "Endothelial": ["PECAM1", "VWF", "CDH5", "CLDN5"],
    "SMC":         ["ACTA2", "MYH11"],
    "Fibroblast":  ["PDGFRA", "DPT", "FBLN5"],
}
GENE2LAYER = {g: ct for ct, gs in LAYER_MARKERS.items() for g in gs}
ALL_MARKERS = sorted(GENE2LAYER)

# ---- αSMA/Vimentin coverage ----
# morphology channel (FILE-order convention): ch3 = αSMA/Vimentin interior-protein
ASMA_CHANNEL       = 3
COVERAGE_UM_PER_PX = 0.5    # raster resolution for coverage masks
ASMA_PCTL_MAIN     = 90     # "stain-positive" = above this percentile of in-band αSMA
N_PLACEMENT_NULL   = 1000   # random shape-preserving placements per vessel
                            # (empirical p floor = 1/(N+1) ≈ 1e-3, so p<0.001 reachable)
ASMA_NULL_BASE_SEED = 12345 # base for per-(vessel,draw) SeedSequence streams
MM_BUFFER_UM       = 1.0    # ε: platform-segmentation area is buffered by this before subtracting from
                            # the wall band to form the eligible centroid-sampling region
MIN_ELIGIBLE_AREA_UM2 = 4.0 # skip a vessel's null if the eligible region is smaller than this
MIN_DENOVO_AREA_UM2  = 4.0
MIN_DENOVO_RADIUS_UM = 1.5

# ---- shared loaders ----

from shapely.geometry import Polygon as ShPolygon, box as shapely_box, Point, MultiPoint
from shapely.prepared import prep as _prep

import ebbf_analysis.references as ca
import ebbf_analysis.analyses.split_cell as sca
from ebbf_analysis.io import (load_adata, load_polygons, load_morphology, load_tx_lazyframe)
import polars as pl

# ---- µm/px from the morphology NGFF zarr scale (fallback 0.2125, flagged) ----
def _scan_zattrs_for_scale(base):
    for path in sorted(glob.glob(f"{base}/images/**/.zattrs", recursive=True)):
        try:
            with open(path) as fh: attrs = json.load(fh)
        except Exception:
            continue
        for ms in attrs.get("multiscales", []):
            axes = ms.get("axes", []); ds = ms.get("datasets", [{}])[0]
            for tf in ds.get("coordinateTransformations", []):
                if tf.get("type") == "scale":
                    scl = tf["scale"]
                    if axes and len(axes) == len(scl):
                        amap = {a.get("name"): s for a, s in zip(axes, scl)}
                        if "x" in amap and "y" in amap:
                            return float(amap["x"]), float(amap["y"])
                    return float(scl[-1]), float(scl[-2])
    return None

def get_um_per_px(cancer):
    base = os.path.join(_io.sample_dir(cancer), "spatialdata.zarr")
    s = _scan_zattrs_for_scale(base)
    if s is None:
        print(f"  WARNING [{cancer}]: using fallback µm/px=0.2125 (zarr transform not read)")
        return 0.2125, 0.2125
    return s

# ---- vessels: curated lumen + bbox corners (for the ordering per-sector cutoff) ----
def load_vessels(cancer):
    reg = pd.read_parquet(os.path.join(_vessel_dir(), f"{cancer}_vessels.parquet")).reset_index(drop=True)
    reg["row_in_file"] = np.arange(len(reg))
    reg["vessel_id"] = reg["cancer"].astype(str) + "__" + reg["row_in_file"].astype(str)
    lum = pd.read_parquet(os.path.join(_vessel_dir(), f"{cancer}_lumens.parquet"))
    def _corners_of(row):
        try:
            return np.array([[row["corner0_x_um"], row["corner0_y_um"]],
                             [row["corner1_x_um"], row["corner1_y_um"]],
                             [row["corner2_x_um"], row["corner2_y_um"]],
                             [row["corner3_x_um"], row["corner3_y_um"]]], float)
        except Exception:
            return None
    _reg_by_vid = reg.set_index("vessel_id")
    df = lum.merge(reg[["vessel_id", "note"]], on="vessel_id", how="left")
    out = []
    for _, r in df.iterrows():
        pw = r.get("poly_world_json")
        if pw in (None, "null", "") or (isinstance(pw, float) and pd.isna(pw)):
            continue
        try:
            world = np.asarray(json.loads(pw), float)
        except Exception:
            continue
        if world.ndim != 2 or len(world) < 3:
            continue
        poly = ShPolygon(world)
        if not poly.is_valid: poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 0: continue
        c = np.asarray(poly.centroid.coords)[0]
        try:    corners = _corners_of(_reg_by_vid.loc[r["vessel_id"]])
        except Exception: corners = None
        out.append(dict(vessel_id=r["vessel_id"], poly=poly, lumen=poly,
                        cx=float(c[0]), cy=float(c[1]), corners=corners,
                        r_equiv_um=float(np.sqrt((r.get("lumen_area_um2") or poly.area) / np.pi)),
                        note=str(r.get("note", "") or "")))
    return out

# ---- typed wall cells (both methods), with provenance ----
def typed_wall_cells(cancer, method, version, restrict, floor, ref, split_cell_ids=None):
    ad = load_adata(cancer=cancer, method=method, version=version, restrict_to_anchored=restrict)
    if floor:
        cat = ad.obs["cell_category"].astype(str).to_numpy()
        is_denovo = ~_is_anchored(cat)                      # de novo = not anchored
        n_tx = np.asarray(ad.X.sum(axis=1)).ravel()
        keep = (~is_denovo) | (n_tx >= DENOVO_MIN_NTX)
        ad = ad[keep].copy()
    pred = np.asarray(ref.predict(ad)).astype(str)
    cat = ad.obs["cell_category"].astype(str).to_numpy() if "cell_category" in ad.obs \
          else np.array(["nucleus_anchored"] * ad.n_obs)
    ids = ad.obs_names.astype(str).to_numpy()
    in_split = np.isin(ids, np.asarray(list(split_cell_ids), dtype=str)) if split_cell_ids \
               else np.zeros(len(ids), bool)
    prov = np.where(_is_anchored(cat), "anchored",
             np.where(in_split, "split_denovo", "nonsplit_denovo"))
    df = pd.DataFrame({"x": ad.obs["x_centroid"].to_numpy(float),
                       "y": ad.obs["y_centroid"].to_numpy(float),
                       "ctype": pred, "provenance": prov},
                      index=pd.Index(ids, name=None))
    df = df[df.ctype.isin(LAYER_ORDER)].copy()
    df["layer_index"] = df.ctype.map(LAYER_INDEX).astype(int)
    return df

# ---- sparse marker tx (method-independent presence oracle) ----
def load_marker_tx(cancer):
    lf = load_tx_lazyframe(method="EBB&Flow", version=EBBF_VERSION, cancer=cancer)
    mt = (lf.filter(pl.col("feature_name").is_in(ALL_MARKERS))
            .select(["feature_name", "x_initial", "y_initial"])
            .collect().to_pandas()
            .rename(columns={"x_initial": "x", "y_initial": "y"}))
    mt["ctype"] = mt["feature_name"].map(GENE2LAYER)
    mt["layer_index"] = mt["ctype"].map(LAYER_INDEX).astype(int)
    return mt

# ---- morphology (αSMA/Vimentin) lazy handle ----
def _vips_to_numpy(region):
    import numpy as _np
    return _np.ndarray(buffer=region.write_to_memory(),
                       dtype={"uchar": _np.uint8, "ushort": _np.uint16, "float": _np.float32}
                             .get(region.format, _np.uint16),
                       shape=[region.height, region.width, region.bands]).squeeze()

def load_asma_handle(cancer):
    try:
        img = load_morphology(cancer, channel=ASMA_CHANNEL)
        return img
    except Exception as e:
        print(f"  WARNING [{cancer}]: αSMA morphology unavailable ({e}); αSMA analysis skipped for this sample")
        return None

# ---- per-sample context ----

from scipy.spatial import cKDTree
from shapely.geometry import LineString as _ShLine

class SampleCtx:
    def __init__(self, cancer):
        self.cancer = cancer
        self.SX, self.SY = get_um_per_px(cancer)
        self.vessels = load_vessels(cancer)
        self.ref, self.refh = ca.get_reference(cancer, annotation_col=ANNOTATION_COL)
        try:
            fam = sca.split_cell_families(cancer=cancer, version=EBBF_VERSION, method="EBB&Flow")
            split_ids = set(fam["cell_id"].astype(str))
        except Exception:
            split_ids = set()
        self.split_ids = split_ids
        self.ef_cells = typed_wall_cells(cancer, "EBB&Flow", EBBF_VERSION, False, True,
                                         self.ref, split_cell_ids=split_ids)
        self.mm_cells = typed_wall_cells(cancer, "MM Segmentation", None, True, False, self.ref)
        self.marker_tx = load_marker_tx(cancer)
        self.polys_mm = load_polygons(cancer, nuclear=False)
        self.asma_img = load_asma_handle(cancer)
        self._geom_cache = {}          # sample-local — never shared across samples
        self._denovo_cache = None      # lazily-built de novo polygon GeoDataFrame

    def micron_to_pixel(self, x_um, y_um):
        return np.asarray(x_um) / self.SX, np.asarray(y_um) / self.SY

    def crop_asma(self, x0_um, y0_um, x1_um, y1_um):
        img = self.asma_img
        px0, py0 = self.micron_to_pixel(x0_um, y0_um)
        px1, py1 = self.micron_to_pixel(x1_um, y1_um)
        left, top = int(min(px0, px1)), int(min(py0, py1))
        left = max(0, left); top = max(0, top)
        w = max(1, min(int(abs(px1 - px0)), img.width - left))
        h = max(1, min(int(abs(py1 - py0)), img.height - top))
        return _vips_to_numpy(img.crop(left, top, w, h)).astype(np.float32), (left, top, w, h)

    def release(self):
        self.asma_img = None
        self._geom_cache.clear()
        self._denovo_cache = None

    def summary(self):
        n_dn = int((self.ef_cells.provenance != "anchored").sum())
        return (f"[{self.cancer}] vessels={len(self.vessels)} µm/px={self.SX:.4f} "
                f"EF_wall={len(self.ef_cells)} (de novo {n_dn}) MM_wall={len(self.mm_cells)} "
                f"markers={len(self.marker_tx)} αSMA={'yes' if self.asma_img is not None else 'NO'}")

# ---- ordering-metric core ----

from scipy.stats import spearmanr

def _boundary_polyline(poly, step=BOUNDARY_STEP):
    ring = _ShLine(np.asarray(poly.exterior.coords)); total = ring.length
    n = max(8, int(np.ceil(total / step)))
    s = np.linspace(0, total, n, endpoint=False)
    pts = np.array([ring.interpolate(si).coords[0] for si in s])
    return pts, s, total

def _outward_normals(P, poly):
    tang = np.gradient(P, axis=0)
    nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    nl = np.hypot(nrm[:, 0], nrm[:, 1]); nl[nl == 0] = 1.0
    nrm = nrm / nl[:, None]
    pp = _prep(poly)
    probe = P + nrm * NORMAL_STEP_UM
    inside = np.fromiter((pp.contains(Point(x, y)) for x, y in probe), bool, len(P))
    nrm[inside] *= -1.0
    return nrm

def _box_polygon(corners):
    if corners is None: return None
    p = ShPolygon(corners)
    if not p.is_valid: p = p.buffer(0)
    return p if (not p.is_empty and p.area > 0) else None

def _largest_polygon(geom):
    if geom is None or geom.is_empty: return None
    gt = geom.geom_type
    if gt == "Polygon": return geom
    if gt in ("MultiPolygon", "GeometryCollection"):
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and not g.is_empty and g.area > 0]
        return max(polys, key=lambda g: g.area) if polys else None
    return None

def _edge_clearance(base, ndir, box_ring, hi):
    bp = Point(base[0], base[1])
    d = bp.distance(box_ring)
    if not np.isfinite(d) or d <= 0 or d > hi: return np.nan
    npt = box_ring.interpolate(box_ring.project(bp))
    if (np.array([npt.x - base[0], npt.y - base[1]]).dot(ndir)) <= 0: return np.nan
    return float(d)

def _circular_median_smooth(v, win=SMOOTH_SECTORS):
    n = len(v)
    if n == 0 or win <= 1: return v
    half = win // 2
    ext = np.concatenate([v[-half:], v, v[:half]])
    return np.array([np.nanmedian(ext[i:i+win]) for i in range(n)])

def vessel_geom(ctx, vessel):
    """Arc-length sectorization + per-sector box-extent cutoff (cached per sample)."""
    key = vessel["vessel_id"]
    if key in ctx._geom_cache:
        return ctx._geom_cache[key]
    poly = _largest_polygon(vessel["poly"])
    if poly is None or poly.is_empty or not poly.is_valid or poly.area <= 0:
        g = dict(poly=poly, ok=False); ctx._geom_cache[key] = g; return g
    pts, s, total = _boundary_polyline(poly)
    n_sectors = max(1, int(round(total / L_UM)))
    sec_of = (s / total * n_sectors).astype(int) % n_sectors
    box = _box_polygon(vessel.get("corners"))
    cutoff = np.full(n_sectors, np.nan)
    if box is not None:
        nrm = _outward_normals(pts, poly); box_ring = box.exterior
        for sec in range(n_sectors):
            idx = np.where(sec_of == sec)[0]
            if len(idx) == 0: continue
            step = max(1, len(idx) // 8)
            ds = [_edge_clearance(pts[i], nrm[i], box_ring, MAX_MARCH_UM) for i in idx[::step]]
            ds = [d for d in ds if np.isfinite(d)]
            if ds: cutoff[sec] = float(np.median(ds))
        finite = np.isfinite(cutoff)
        if finite.any():
            cs = cutoff.copy(); cs[finite] = _circular_median_smooth(cutoff[finite]); cutoff = cs
    finite_cut = cutoff[np.isfinite(cutoff)]
    scalar_cutoff = float(np.nanquantile(finite_cut, EXTENT_QUANTILE)) if finite_cut.size else MAX_MARCH_UM
    use_scalar = int(np.isfinite(cutoff).sum()) < MIN_SECTORS_FOR_PERSECTOR
    g = dict(poly=poly, ok=True, pts=pts, s=s, total=total, n_sectors=n_sectors,
             sec_of=sec_of, cutoff=cutoff, scalar_cutoff=scalar_cutoff, use_scalar=use_scalar)
    ctx._geom_cache[key] = g
    return g

def _sector_cutoff(geom, sec):
    if geom.get("use_scalar", True): return geom["scalar_cutoff"]
    c = geom["cutoff"][sec]
    return float(c) if np.isfinite(c) else geom["scalar_cutoff"]

def _assign_depth_wedge(poly, geom, df):
    if not geom.get("ok", False): return df.iloc[0:0].copy()
    pts = geom["pts"]
    minx, miny, maxx, maxy = poly.bounds
    pad = MAX_MARCH_UM + 5
    sub = df[(df.x >= minx-pad) & (df.x <= maxx+pad) &
             (df.y >= miny-pad) & (df.y <= maxy+pad)].copy()
    if len(sub) == 0: return sub
    xy = sub[["x", "y"]].to_numpy()
    tree = cKDTree(pts)
    dist, idx = tree.query(xy, k=1)
    pp = _prep(poly)
    inside = np.fromiter((pp.contains(Point(x, y)) for x, y in xy), bool, len(xy))
    depth = dist * np.where(inside, -1.0, 1.0)
    sec = geom["sec_of"][idx]
    sub["depth"] = depth; sub["wedge"] = sec
    cut = np.array([_sector_cutoff(geom, int(w)) for w in sec])
    keep = (depth > 0) & (depth <= cut)
    return sub[keep].copy()

def _wedge_rho(g):
    if len(g) < MIN_CELLS_WEDGE or g.layer_index.nunique() < MIN_LAYERS_WEDGE:
        return None
    rho, _ = spearmanr(g.depth.to_numpy(), g.layer_index.to_numpy())
    return float(rho) if np.isfinite(rho) else None

def present_wedges(ctx, vessel, tau=PRESENCE_TAU):
    """Wedges with a detectable marker-transcript radial gradient.

    Cached per (vessel, tau): this depends only on ctx.marker_tx and the vessel
    geometry — never on the label permutation — so it is computed once rather
    than on every permutation draw (a cKDTree build + a per-point shapely
    contains loop over the whole marker table). The returned value is the same."""
    key = (vessel["vessel_id"], float(tau))
    cache = getattr(ctx, "_pw_cache", None)
    if cache is None:
        cache = {}; ctx._pw_cache = cache
    if key in cache:
        return cache[key]
    geom = vessel_geom(ctx, vessel)
    if not geom.get("ok", False):
        cache[key] = set(); return cache[key]
    m = _assign_depth_wedge(geom["poly"], geom, ctx.marker_tx)
    out = set()
    for w, g in m.groupby("wedge"):
        if len(g) >= MIN_MARKER_WEDGE and g.layer_index.nunique() >= 2:
            rho, _ = spearmanr(g.depth.to_numpy(), g.layer_index.to_numpy())
            if np.isfinite(rho) and rho >= tau:
                out.add(int(w))
    cache[key] = out
    return out

def _rect(rho):  # [-1,1] -> [0,1]
    return (rho + 1.0) / 2.0

def _avg_rank(a):
    """Average ranks with ties (same convention as scipy's spearmanr)."""
    n = len(a)
    order = np.argsort(a, kind="stable")
    r = np.empty(n, float)
    sa = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def vessel_score_prep(ctx, vessel, cells, tau=PRESENCE_TAU):
    """Permutation-INVARIANT part of vessel_score. Neither the present-wedge set
    P nor the depth/wedge-assigned cell table c depends on the label permutation
    (which only shuffles c['layer_index']), so this is computed ONCE per
    (vessel, method) and reused across all N_PERM draws.

    Additionally pre-computes, per present wedge, the CENTERED AVERAGE RANKS of
    `depth` and their norm. Spearman is Pearson-on-ranks, and depth is fixed
    across draws, so its ranks never need recomputing — only the permuted
    layer_index does. This turns the per-draw cost from a scipy spearmanr call
    per wedge into a dot product.

    Returns (P, c, groups) where groups = [(row_idx, depth_ranks_centered,
    depth_rank_norm), ...] for wedges with enough cells, or (None, None, None).
    """
    P = present_wedges(ctx, vessel, tau=tau)
    if len(P) < MIN_WEDGES_VESSEL:
        return None, None, None
    geom = vessel_geom(ctx, vessel)
    c = _assign_depth_wedge(geom["poly"], geom, cells)
    groups = []
    if len(c):
        wedge = c["wedge"].to_numpy()
        depth = c["depth"].to_numpy(float)
        for w in sorted(P):
            idx = np.flatnonzero(wedge == w)
            if len(idx) < MIN_CELLS_WEDGE:
                continue
            rd = _avg_rank(depth[idx])
            rd_c = rd - rd.mean()
            den_d = float(np.sqrt((rd_c ** 2).sum()))
            if den_d == 0:      # all depths tied -> rho undefined for this wedge
                continue
            groups.append((idx, rd_c, den_d))
    return P, c, groups


def vessel_score_from_prep(P, c, groups, permute_rng=None):
    """Permutation-DEPENDENT tail, given prep from vessel_score_prep.

    Arithmetically identical to a Spearman correlation per wedge (verified to
    ~1e-16 against scipy.stats.spearmanr); the only per-draw work is one shuffle of the flat
    layer_index array plus, per wedge, an average-rank + dot product.
    """
    if P is None:
        return np.nan
    layer = c["layer_index"].to_numpy() if len(c) else np.empty(0)
    if permute_rng is not None and len(layer):
        layer = permute_rng.permutation(layer)
    resolved = []
    for idx, rd_c, den_d in groups:
        l = layer[idx]
        if len(np.unique(l)) < MIN_LAYERS_WEDGE:
            continue
        rl = _avg_rank(l)
        rl_c = rl - rl.mean()
        den = den_d * float(np.sqrt((rl_c ** 2).sum()))
        if den == 0:
            continue
        rho = float((rd_c * rl_c).sum() / den)
        if np.isfinite(rho):
            resolved.append(rho)
    n_res = len(resolved)
    coverage = n_res / len(P)
    ordering_rect = float(np.mean([_rect(r) for r in resolved])) if n_res else 0.0
    return coverage * ordering_rect


def vessel_score(ctx, vessel, cells, tau=PRESENCE_TAU, permute_rng=None, return_detail=False):
    """Returns coverage and coverage×rectified-ordering for one vessel/method.

    Kept as the reference implementation for all non-permutation callers (and
    for return_detail); compute_permnull calls vessel_score_prep /
    vessel_score_from_prep directly so the invariant prep and the depth ranks
    are not rebuilt on every permutation draw."""
    P = present_wedges(ctx, vessel, tau=tau)
    if len(P) < MIN_WEDGES_VESSEL:
        return (np.nan, {}) if return_detail else np.nan
    geom = vessel_geom(ctx, vessel)
    c = _assign_depth_wedge(geom["poly"], geom, cells)
    if permute_rng is not None and len(c):
        c = c.copy()
        c["layer_index"] = permute_rng.permutation(c["layer_index"].to_numpy())
    resolved = {}
    for w in P:
        g = c[c.wedge == w] if len(c) else c
        r = _wedge_rho(g) if len(g) else None
        if r is not None: resolved[w] = r
    n_res = len(resolved)
    coverage = n_res / len(P)
    if n_res:
        ordering_rect = float(np.mean([_rect(r) for r in resolved.values()]))
        ordering_signed = float(np.mean(list(resolved.values())))
    else:
        ordering_rect = 0.0; ordering_signed = np.nan
    score = coverage * ordering_rect
    det = dict(n_present=len(P), n_resolved=n_res, coverage=coverage,
               ordering_signed=ordering_signed, ordering_rect=ordering_rect, score=score)
    return (score, det) if return_detail else score

# ---- αSMA/Vimentin core ----

from matplotlib.path import Path as _MplPath
from ebbf_analysis.cells import ANCHORED_LABELS as _ANCHORED_LABEL_SET
from ebbf_analysis.cells import is_anchored as _is_anchored
_ANCHORED_LABELS = sorted(_ANCHORED_LABEL_SET)
from ebbf_analysis import cache as _cache
from ebbf_analysis import io as _io
from ebbf_analysis.config import get_config as _get_config

def _enclose(member_xy):
    pts = np.asarray(member_xy, float)
    if len(pts) == 0: return None
    if len(pts) >= 3:
        hull = MultiPoint(pts).convex_hull
        if hull.geom_type == "Polygon" and hull.area >= MIN_DENOVO_AREA_UM2:
            return hull
    c = pts.mean(0)
    ang = np.linspace(0, 2*np.pi, 16)
    return ShPolygon(c + MIN_DENOVO_RADIUS_UM * np.c_[np.cos(ang), np.sin(ang)])

def build_denovo_polys(ctx):
    """Mural de novo cell polygons for the sample (cached). Only Endothelial +
    SMC + Fibroblast de novo cells (the whole-vessel-wall mural set) are kept —
    they are the cells we expect to fall on the αSMA/Vimentin wall stain. Columns:
    ef_cell_id, predicted_annotation, provenance, n_tx, geometry."""
    if ctx._denovo_cache is not None:
        return ctx._denovo_cache
    import geopandas as gpd
    # non-anchored == de novo; AND mural type (Endothelial/SMC/Fibroblast)
    is_denovo = ctx.ef_cells.provenance != "anchored"
    is_mural = ctx.ef_cells["ctype"].isin(LAYER_ORDER)
    den = ctx.ef_cells[is_denovo & is_mural]
    den_ids = den.index.astype(str).to_numpy()
    ann = dict(zip(ctx.ef_cells.index.astype(str), ctx.ef_cells["ctype"].astype(str)))
    prov = dict(zip(ctx.ef_cells.index.astype(str), ctx.ef_cells["provenance"].astype(str)))
    lf = load_tx_lazyframe(ctx.cancer, version=EBBF_VERSION, method="EBB&Flow")
    q = (lf.filter(pl.col("ef_cell_id").cast(pl.Utf8).is_in(list(map(str, den_ids))))
           .select([pl.col("ef_cell_id").cast(pl.Utf8).alias("id"),
                    pl.col("x_initial").alias("x"), pl.col("y_initial").alias("y")]))
    df = q.collect().to_pandas()
    rows = []
    for cid, g in df.groupby("id"):
        poly = _enclose(g[["x", "y"]].to_numpy())
        if poly is None or poly.is_empty or poly.area <= 0: continue
        rows.append(dict(ef_cell_id=cid, predicted_annotation=ann.get(cid, "?"),
                         provenance=prov.get(cid, "nonsplit_denovo"), n_tx=len(g), geometry=poly))
    if not rows:
        gdf = gpd.GeoDataFrame(columns=["ef_cell_id", "predicted_annotation", "provenance",
                                        "n_tx", "geometry"], geometry="geometry")
    else:
        gdf = gpd.GeoDataFrame(rows, geometry="geometry")
    ctx._denovo_cache = gdf
    return gdf

def vessel_wall_polygon(ctx, vessel):
    """Construct the vessel wall region as ONE polygon, using the SAME per-sector
    outer extent the ordering metric uses.

    For each lumen-boundary point, march outward along its normal to that sector's
    curated cutoff (vessel_geom's per-sector box-edge clearance, or the scalar
    quantile fallback). The outer ring is those endpoints; the wall is
    outer_ring − lumen. This is the identical construction (same pts, sec_of,
    cutoff, normals) as vessel_geom, so the αSMA analysis and the ordering metric
    are measured over the SAME region — no separate WALL_DEPTH_UM parameter.

    Returns None if the vessel has no curated box (geom falls back to a march
    ceiling rather than a curated extent — we skip those rather than build a wall
    out to an arbitrary distance)."""
    geom = vessel_geom(ctx, vessel)
    if not geom.get("ok", False):
        return None
    # require a curated box: without corners, vessel_geom's cutoff is the march
    # ceiling (MAX_MARCH_UM), not a curated extent — skip rather than fabricate.
    if vessel.get("corners") is None:
        return None
    poly = geom["poly"]                    # the lumen polygon (largest part)
    pts = geom["pts"]
    sec_of = geom["sec_of"]
    nrm = _outward_normals(pts, poly)
    depth = np.array([_sector_cutoff(geom, int(s)) for s in sec_of])
    depth = np.clip(depth, 0.0, MAX_MARCH_UM)
    outer_pts = pts + nrm * depth[:, None]
    outer = ShPolygon(outer_pts)
    if not outer.is_valid:
        outer = outer.buffer(0)
    outer = _largest_polygon(outer)
    if outer is None or outer.is_empty:
        return None
    # ensure the outer ring encloses the lumen, then subtract it to get the wall
    wall = outer.difference(poly)
    wall = _largest_polygon(wall) if wall.geom_type != "Polygon" else wall
    if wall is None or wall.is_empty or wall.area <= 0:
        return None
    return wall


def _band_grid(band, upp=COVERAGE_UM_PER_PX):
    x0, y0, x1, y1 = band.bounds
    nx = max(1, int(np.ceil((x1 - x0) / upp)))
    ny = max(1, int(np.ceil((y1 - y0) / upp)))
    return x0, y0, nx, ny


def _polys_in_bbox(gdf, x0, y0, x1, y1):
    if gdf is None or len(gdf) == 0: return []
    qb = shapely_box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    try:
        idx = list(gdf.sindex.query(qb, predicate="intersects")); sub = gdf.iloc[idx]
    except Exception:
        sub = gdf[gdf.geometry.apply(lambda g: g is not None and not (
            g.bounds[2] < min(x0, x1) or g.bounds[0] > max(x0, x1) or
            g.bounds[3] < min(y0, y1) or g.bounds[1] > max(y0, y1)))]
    return [g for g in sub.geometry.values if g is not None and not g.is_empty]

def _asma_in_grid(ctx, x0, y0, nx, ny, upp):
    x1 = x0 + nx * upp; y1 = y0 + ny * upp
    arr, (left, top, w, h) = ctx.crop_asma(x0, y0, x1, y1)
    gx = x0 + (np.arange(nx) + 0.5) * upp
    gy = y0 + (np.arange(ny) + 0.5) * upp
    px = np.clip(((gx / ctx.SX) - left).astype(int), 0, max(0, arr.shape[1] - 1))
    py = np.clip(((gy / ctx.SY) - top).astype(int), 0, max(0, arr.shape[0] - 1))
    return arr[np.ix_(py, px)]

def eligible_region(band, mm_geoms, eps=MM_BUFFER_UM):
    """The wall-band area where a de novo centroid may be dropped: the band minus
    the platform-segmentation-occupied area buffered outward by eps (µm). Irregular / multi-part
    polygon — this is the wall region not covered by platform segmentation on a real (non-circular)
    vessel wall. Returns a shapely (Multi)Polygon or None if negligible."""
    if band is None or band.is_empty:
        return None
    if mm_geoms:
        from shapely.ops import unary_union
        from shapely.validation import make_valid
        # Platform cell polygons can self-intersect; repair before overlay
        # (no-op on valid geometry, so other samples are unchanged).
        mm_union = unary_union([make_valid(g) for g in mm_geoms
                                if g is not None and not g.is_empty])
        if not mm_union.is_empty:
            mm_union = mm_union.buffer(eps)
            elig = band.difference(mm_union)
        else:
            elig = band
    else:
        elig = band
    if elig.is_empty or elig.area <= 0:
        return None
    return elig


def _triangulate_weighted(region):
    """Triangulate an arbitrary (concave, multi-part) polygon and return
    (triangles, cumulative-area-CDF). Triangles from shapely.ops.triangulate are
    of the convex hull, so we keep only those whose centroid lies inside the
    region — exact for the interior, and the tiny boundary sliver error is
    negligible at cell scale. Setup is O(triangles); sampling is then O(log T)
    per draw via the area CDF, with NO rejection against a bbox."""
    from shapely.ops import triangulate as _triangulate
    tris = []
    areas = []
    prep = _prep(region)
    for t in _triangulate(region):
        if t.is_empty or t.area <= 0:
            continue
        # keep triangles that fall inside the (possibly concave) region
        if prep.contains(t.centroid) or region.intersects(t):
            # clip to the region so triangles straddling a concavity contribute
            # only their in-region part; for the common fully-inside case this is
            # a no-op. Clipping can yield non-triangles, so re-triangulate those.
            if prep.contains(t.centroid):
                tris.append(np.asarray(t.exterior.coords)[:3])
                areas.append(t.area)
    if not tris:
        return None, None
    areas = np.asarray(areas, float)
    cdf = np.cumsum(areas)
    cdf /= cdf[-1]
    return np.asarray(tris), cdf


def _sample_centroids(tris, cdf, n, rng):
    """n uniform points over the triangulated region: pick triangle by area (CDF),
    then a uniform barycentric point in it. Vectorized."""
    ti = np.searchsorted(cdf, rng.random(n))
    ti = np.clip(ti, 0, len(tris) - 1)
    T = tris[ti]                         # (n, 3, 2)
    r1 = np.sqrt(rng.random(n)); r2 = rng.random(n)
    a = 1.0 - r1
    b = r1 * (1.0 - r2)
    c = r1 * r2
    pts = (a[:, None] * T[:, 0, :]
           + b[:, None] * T[:, 1, :]
           + c[:, None] * T[:, 2, :])
    return pts                            # (n, 2)


def _rasterize_local(geoms, x0, y0, nx, ny, upp):
    """Rasterize a set of polygons onto the (ny, nx) grid, testing each polygon
    only against the pixels in ITS OWN bounding box rather than the whole grid.
    For small polygons scattered in a large band bbox this is the dominant
    speedup over _rasterize_polys (which tests every polygon against every
    pixel). Returns the boolean union mask."""
    mask = np.zeros((ny, nx), bool)
    for g in geoms:
        if g is None or g.is_empty:
            continue
        gg = g.geoms if g.geom_type == "MultiPolygon" else [g]
        for part in gg:
            gx, gy = part.exterior.xy
            verts = np.column_stack([np.asarray(gx), np.asarray(gy)])
            if len(verts) < 3:
                continue
            # local pixel window covering this polygon's bbox
            minx, miny = verts[:, 0].min(), verts[:, 1].min()
            maxx, maxy = verts[:, 0].max(), verts[:, 1].max()
            ix0 = max(0, int(np.floor((minx - x0) / upp)))
            iy0 = max(0, int(np.floor((miny - y0) / upp)))
            ix1 = min(nx, int(np.ceil((maxx - x0) / upp)) + 1)
            iy1 = min(ny, int(np.ceil((maxy - y0) / upp)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            lys, lxs = np.mgrid[iy0:iy1, ix0:ix1]
            ptsx = x0 + (lxs.ravel() + 0.5) * upp
            ptsy = y0 + (lys.ravel() + 0.5) * upp
            hit = _MplPath(verts).contains_points(np.column_stack([ptsx, ptsy]))
            if hit.any():
                sub = mask[iy0:iy1, ix0:ix1]
                sub |= hit.reshape(iy1 - iy0, ix1 - ix0)
                mask[iy0:iy1, ix0:ix1] = sub
    return mask


def _place_polys_triangulated(geoms, tris, cdf, rng):
    """Rotate each polygon randomly about its centroid, then translate so its
    centroid lands on a uniform random point sampled from the triangulated
    eligible region. Shape/area preserved. Returns the placed geometries (to be
    rasterized by the caller with _rasterize_local)."""
    from shapely.affinity import rotate as _rot, translate as _tr
    n = len(geoms)
    if n == 0:
        return []
    targets = _sample_centroids(tris, cdf, n, rng)
    placed = []
    for g, (tx, ty) in zip(geoms, targets):
        if g is None or g.is_empty:
            continue
        gg = _rot(g, float(rng.uniform(0, 360)), origin="centroid", use_radians=False)
        c = gg.centroid
        placed.append(_tr(gg, xoff=tx - c.x, yoff=ty - c.y))
    return placed

def vessel_residual_enrichment(ctx, vessel, dn_gdf, asma_pctl=ASMA_PCTL_MAIN,
                               upp=COVERAGE_UM_PER_PX, n_null=N_PLACEMENT_NULL,
                               vessel_idx=0, base_seed=ASMA_NULL_BASE_SEED,
                               mm_buffer=MM_BUFFER_UM,
                               min_eligible_area=MIN_ELIGIBLE_AREA_UM2,
                               return_masks=False):
    """Per-vessel αSMA/Vimentin residual enrichment.

    Wall region = vessel_wall_polygon(ctx, vessel) — the SAME lumen→outer-wall
    construction the ordering metric uses (per-sector curated box extent),
    assembled into one polygon. There is no WALL_DEPTH_UM parameter. Vessels
    without a curated box are skipped (wall is None).

    De novo cells = mural only (Endothelial/SMC/Fibroblast; from build_denovo_polys).
    Each mural de novo polygon is CLIPPED to the wall region; the clipped shape is
    what we compare (observed) and what the null re-places. A cell straddling the
    outer boundary contributes exactly its in-wall part, on both sides.

    Observed = fraction of the platform-segmentation-missed αSMA-positive wall protein
    (residual = αSMA_pos ∩ ¬platform segmentation, within the wall) that the clipped de novo polygons
    cover.

    Null = the SAME clipped de novo polygons, each randomly rotated and translated
    so its centroid lands at a uniform random point in the ELIGIBLE REGION —
    wall − (platform segmentation ⊕ mm_buffer µm) — triangulated once and sampled in O(1) per draw.

    Cached PRIMITIVES (additive across vessels, so sample-level and vessel-level
    reductions both fall out of the same cache with no recompute):
      res_area      : A(residual)                    — the coverage denominator
      obs_cov_area  : A(residual ∩ dn_cov)           — observed covered area
      null_cov_area : [A(residual ∩ placed_k)]_k     — length-n_null vector

    From these:
      • per-vessel obs  = obs_cov_area / res_area
      • per-vessel null = null_cov_area / res_area
      • sample-level (area-weighted) obs  = Σ_v obs_cov_area / Σ_v res_area
      • sample-level (area-weighted) null_k = Σ_v null_cov_area[k] / Σ_v res_area
    We keep the FULL null vector (not just its mean) because collapsing to
    null_mean discards the variance needed to draw the full null distribution.

    Seeding: each (vessel, draw) is an INDEPENDENT reproducible RNG derived from a
    SeedSequence(base_seed, vessel_int, k). The null already treats vessels
    independently (each samples placements within its own eligible region, with no
    cross-vessel constraint), so summing null_cov_area[k] across a sample's vessels
    at a fixed draw index k is a valid Monte-Carlo draw from the sample-level null:
    the sum of independent per-vessel draws is a draw from the distribution of the
    sample-level sum. No shared/synchronized RNG stream is required.

    Convenience scalars still returned (derived, not the cached primitive):
    null_mean, enrichment = obs / null_mean, and per-vessel empirical
    p = (#{null ≥ obs} + 1) / (n_null + 1).

    Skipped (NaN, reported) if: no curated box, empty residual, no in-wall mural
    de novo cell, or a negligible/untriangulable eligible region."""
    if ctx.asma_img is None:
        return None
    wall = vessel_wall_polygon(ctx, vessel)      # constructed wall (per-sector extent)
    if wall is None:
        return None                              # no curated box -> skip
    x0, y0, nx, ny = _band_grid(wall, upp)
    wall_mask = _rasterize_local([wall], x0, y0, nx, ny, upp)
    if wall_mask.sum() == 0:
        return None
    asma = _asma_in_grid(ctx, x0, y0, nx, ny, upp)
    inwall = asma[wall_mask]
    if inwall.size == 0:
        return None
    thr = np.percentile(inwall, asma_pctl)
    asma_pos = wall_mask & (asma >= thr)
    bb = (x0, y0, x0 + nx * upp, y0 + ny * upp)

    # mural de novo polygons, CLIPPED to the wall region
    mm_geoms = _polys_in_bbox(ctx.polys_mm, *bb)
    dn_raw = _polys_in_bbox(dn_gdf, *bb)
    dn_geoms = []
    for g in dn_raw:
        clipped = g.intersection(wall)
        if clipped.is_empty or clipped.area <= 0:
            continue
        # keep polygonal part(s); a clip can yield a GeometryCollection
        cg = _largest_polygon(clipped) if clipped.geom_type != "Polygon" else clipped
        if cg is not None and not cg.is_empty and cg.area > 0:
            dn_geoms.append(cg)

    mm_cov = wall_mask & _rasterize_local(mm_geoms, x0, y0, nx, ny, upp)
    dn_cov = wall_mask & _rasterize_local(dn_geoms, x0, y0, nx, ny, upp)
    residual = asma_pos & (~mm_cov)
    A = lambda m: int(m.sum())
    res_area = A(residual)

    # eligible centroid-sampling region: wall − (platform segmentation ⊕ eps)
    elig = eligible_region(wall, mm_geoms, eps=mm_buffer)
    elig_area = float(elig.area) if elig is not None else 0.0

    base = dict(vessel_id=vessel["vessel_id"], r_equiv_um=vessel["r_equiv_um"],
                wall_area_um2=float(wall.area),
                asma_frac=A(asma_pos) / max(1, A(wall_mask)),
                mm_stain_cov=A(asma_pos & mm_cov) / max(1, A(asma_pos)),
                residual_frac=res_area / max(1, A(asma_pos)),
                n_denovo=len(dn_geoms), eligible_area_um2=elig_area,
                # additive primitives (see docstring). res_area is the coverage
                # denominator; obs_cov_area / null_cov_area are numerators. These
                # are what the figure script sums for the sample-level violin.
                res_area=res_area, obs_cov_area=0,
                null_cov_area=np.zeros(0, dtype=np.int64))

    # skip conditions -> NaN enrichment, still reported (primitives stay 0/empty)
    if (res_area == 0 or len(dn_geoms) == 0
            or elig is None or elig_area < min_eligible_area):
        base.update(obs=np.nan, null_mean=np.nan, enrichment=np.nan, p=np.nan,
                    n_eligible_tris=0)
        return base

    tris, cdf = _triangulate_weighted(elig)
    if tris is None:
        base.update(obs=np.nan, null_mean=np.nan, enrichment=np.nan, p=np.nan,
                    n_eligible_tris=0)
        return base

    obs_cov_area = A(residual & dn_cov)
    obs = obs_cov_area / res_area
    # independent, reproducible RNG per (vessel, draw): SeedSequence spawns
    # non-overlapping streams keyed by (base_seed, vessel_idx, k). No shared
    # stream needed — vessels are independent under this null (see docstring).
    ss = np.random.SeedSequence([int(base_seed), int(vessel_idx)])
    child_rngs = [np.random.default_rng(s) for s in ss.spawn(n_null)]
    null_cov_area = np.empty(n_null, dtype=np.int64)
    for k in range(n_null):
        placed = _place_polys_triangulated(dn_geoms, tris, cdf, child_rngs[k])
        pm = wall_mask & _rasterize_local(placed, x0, y0, nx, ny, upp)
        null_cov_area[k] = A(residual & pm)
    null = null_cov_area / res_area
    null_mean = float(np.mean(null))
    enrichment = obs / null_mean if null_mean > 0 else np.nan
    p = (np.sum(null >= obs) + 1) / (n_null + 1)
    base.update(obs=obs, obs_cov_area=int(obs_cov_area),
                null_cov_area=null_cov_area,
                null_mean=null_mean, enrichment=enrichment, p=p,
                n_eligible_tris=int(len(tris)))
    if return_masks:
        base["_masks"] = dict(wall=wall_mask, asma_pos=asma_pos, mm_cov=mm_cov,
                              dn_cov=dn_cov, residual=residual,
                              extent=(x0, y0, nx, ny, upp), asma=asma,
                              eligible=elig, wall_poly=wall)
    return base

# =============================================================================
# Cache location + per-quantity identity (mirrors analyses.contamination)
# =============================================================================
# Cache root for all vessel-wall artifacts: <cache>/vessel_wall.
def _vessel_cache_dir():
    return os.path.join(_cache.cache_root(), "vessel_wall")


def _shard_dir():
    return os.path.join(_vessel_cache_dir(), "_shards")

QUANTITIES = ["ordering", "permnull", "asma"]


# ---- the parameter subset each quantity's cache identity depends on ---------
# Only the params a quantity actually consumes go into its hash, so re-tuning
# one quantity's parameters never re-routes the others' caches: ordering does not
# include the αSMA parameters, asma does not include
# N_PERM, etc.
def _ordering_knobs() -> dict:
    return dict(
        L_UM=L_UM, BOUNDARY_STEP=BOUNDARY_STEP, MAX_MARCH_UM=MAX_MARCH_UM,
        EXTENT_QUANTILE=EXTENT_QUANTILE, SMOOTH_SECTORS=SMOOTH_SECTORS,
        NORMAL_STEP_UM=NORMAL_STEP_UM,
        MIN_SECTORS_FOR_PERSECTOR=MIN_SECTORS_FOR_PERSECTOR,
        MIN_CELLS_WEDGE=MIN_CELLS_WEDGE, MIN_LAYERS_WEDGE=MIN_LAYERS_WEDGE,
        MIN_WEDGES_VESSEL=MIN_WEDGES_VESSEL, MIN_MARKER_WEDGE=MIN_MARKER_WEDGE,
        PRESENCE_TAU=PRESENCE_TAU, LAYER_MARKERS=LAYER_MARKERS,
        DENOVO_MIN_NTX=DENOVO_MIN_NTX, EBBF_VERSION=EBBF_VERSION,
        ANNOTATION_COL=ANNOTATION_COL,
    )

def _permnull_knobs() -> dict:
    # permutation null reuses the ordering geometry + adds N_PERM.
    # PERMNULL_SCHEMA bumps when the persisted columns change (not just parameter
    # values) so the cache invalidates — e.g. adding the full `null_draws`
    # vector for the observed-vs-null violin.
    return {**_ordering_knobs(), "N_PERM": N_PERM, "PERMNULL_SCHEMA": 2}

def _asma_knobs() -> dict:
    # The αSMA wall region is built by vessel_wall_polygon, which reuses the
    # ordering-metric geometry (L_UM, MAX_MARCH_UM, EXTENT_QUANTILE, SMOOTH_SECTORS,
    # NORMAL_STEP_UM, MIN_SECTORS_FOR_PERSECTOR, BOUNDARY_STEP). Those therefore
    # belong in the αSMA cache identity: change the wall construction and αSMA
    # re-caches. WALL_DEPTH_UM is gone (no fixed buffer any more).
    wall_geom = dict(
        L_UM=L_UM, BOUNDARY_STEP=BOUNDARY_STEP, MAX_MARCH_UM=MAX_MARCH_UM,
        EXTENT_QUANTILE=EXTENT_QUANTILE, SMOOTH_SECTORS=SMOOTH_SECTORS,
        NORMAL_STEP_UM=NORMAL_STEP_UM,
        MIN_SECTORS_FOR_PERSECTOR=MIN_SECTORS_FOR_PERSECTOR,
    )
    return dict(
        ASMA_CHANNEL=ASMA_CHANNEL,
        COVERAGE_UM_PER_PX=COVERAGE_UM_PER_PX, ASMA_PCTL_MAIN=ASMA_PCTL_MAIN,
        N_PLACEMENT_NULL=N_PLACEMENT_NULL, ASMA_NULL_BASE_SEED=ASMA_NULL_BASE_SEED,
        MM_BUFFER_UM=MM_BUFFER_UM, MIN_ELIGIBLE_AREA_UM2=MIN_ELIGIBLE_AREA_UM2,
        MURAL_TYPES=sorted(LAYER_ORDER),
        MIN_DENOVO_AREA_UM2=MIN_DENOVO_AREA_UM2,
        MIN_DENOVO_RADIUS_UM=MIN_DENOVO_RADIUS_UM,
        DENOVO_MIN_NTX=DENOVO_MIN_NTX, EBBF_VERSION=EBBF_VERSION,
        ANNOTATION_COL=ANNOTATION_COL,
        wall_geom=wall_geom,
    )

_KNOBS: dict[str, Callable[[], dict]] = {
    "ordering": _ordering_knobs,
    "permnull": _permnull_knobs,
    "asma":     _asma_knobs,
}


def _hash(obj) -> str:
    """Stable short hash of a JSON-serializable spec (sorted keys)."""
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def _quantity_hash(quantity: str) -> str:
    return _hash(_KNOBS[quantity]())


def _merged_path(quantity: str) -> str:
    """The merged parquet the figure scripts read for a quantity (all samples)."""
    return os.path.join(
        _vessel_cache_dir(), f"{quantity}_{_quantity_hash(quantity)}.parquet")


def _merged_meta_path(quantity: str) -> str:
    return _merged_path(quantity)[:-len(".parquet")] + ".meta.json"


def _shard_path(quantity: str, sample: str) -> str:
    """Per-(quantity, sample) shard — the atomic cache unit, params-hashed."""
    safe = sample.replace("/", "_")
    return os.path.join(
        _shard_dir(), f"{quantity}_{_quantity_hash(quantity)}__{safe}.parquet")


def _atomic_write_parquet(df, path: str) -> None:
    """tmp-then-replace atomic write (mirrors the pipeline's cache discipline)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.parquet"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# =============================================================================
# Per-(quantity, sample) compute — each returns a tidy per-vessel DataFrame
# =============================================================================
# These wrap the scoring functions above. A SampleCtx is built once per
# sample and reused across whichever quantities are requested in the same
# process (memoized), then released.

_CTX_MEMO: dict[str, "SampleCtx"] = {}

def _get_ctx(sample: str) -> "SampleCtx":
    ctx = _CTX_MEMO.get(sample)
    if ctx is None:
        ctx = SampleCtx(sample)
        _CTX_MEMO[sample] = ctx
    return ctx

def _release_ctx(sample: str) -> None:
    ctx = _CTX_MEMO.pop(sample, None)
    if ctx is not None:
        ctx.release()


def compute_ordering(sample: str, ctx: Optional["SampleCtx"] = None):
    """Per-vessel coverage + structure score, EBB&Flow vs platform segmentation (cheap; no null)."""
    ctx = ctx or _get_ctx(sample)
    rows = []
    for v in ctx.vessels:
        _, ef_d = vessel_score(ctx, v, ctx.ef_cells, return_detail=True)
        _, mm_d = vessel_score(ctx, v, ctx.mm_cells, return_detail=True)
        rows.append(dict(
            sample=sample, vessel_id=v["vessel_id"], r_equiv_um=v["r_equiv_um"],
            wall_coverage_ef=ef_d.get("coverage", np.nan) if ef_d else np.nan,
            wall_coverage_mm=mm_d.get("coverage", np.nan) if mm_d else np.nan,
            wall_structure_ef=ef_d.get("score", np.nan) if ef_d else np.nan,
            wall_structure_mm=mm_d.get("score", np.nan) if mm_d else np.nan,
            ordering_rect_ef=ef_d.get("ordering_rect", np.nan) if ef_d else np.nan,
            ordering_rect_mm=mm_d.get("ordering_rect", np.nan) if mm_d else np.nan,
            n_present=ef_d.get("n_present", np.nan) if ef_d else np.nan))
    return pd.DataFrame(rows)


def compute_permnull(sample: str, ctx: Optional["SampleCtx"] = None):
    """Per-vessel within-vessel permutation null for the structure score.

    Persists the FULL per-vessel null vector (`null_draws`, length N_PERM),
    not just its mean, so downstream figures can draw a true permutation-null
    distribution (e.g. the EBB&Flow real-vs-null violin) rather than a violin of
    per-vessel null means (which understates the null variance by ~sqrt(N_PERM)).
    `null_mean` / `excess` / `emp_p` are kept as derived convenience columns.

    PERF: the permutation only shuffles `layer_index`, so the present-wedge set P
    and the depth/wedge-assigned cell table c are permutation-INVARIANT. They are
    computed ONCE per (vessel, method) via vessel_score_prep and reused across
    all N_PERM draws (each build is a cKDTree + a per-point shapely contains loop
    over the marker table AND the cell table).

    RNG: rng(1000+j) is constructed once per draw j and consumed across vessels
    in vessel order.
    """
    ctx = ctx or _get_ctx(sample)
    rows = []
    for name, cells in [("EF", ctx.ef_cells), ("MM", ctx.mm_cells)]:
        # ---- permutation-invariant prep, ONCE per vessel (incl. depth ranks) ----
        preps = [vessel_score_prep(ctx, v, cells) for v in ctx.vessels]
        real = np.array([vessel_score_from_prep(P, c, g) for P, c, g in preps])

        null = np.full((len(ctx.vessels), N_PERM), np.nan)
        for j in range(N_PERM):
            r = np.random.default_rng(1000 + j)
            for i, (P, c, g) in enumerate(preps):
                # rng consumed in vessel order, exactly as before
                null[i, j] = vessel_score_from_prep(P, c, g, permute_rng=r)

        null_mean = np.nanmean(null, axis=1)
        emp_p = (np.nansum(null >= real[:, None], axis=1) + 1) / \
                (np.sum(np.isfinite(null), axis=1) + 1)
        for i, v in enumerate(ctx.vessels):
            rows.append(dict(sample=sample, vessel_id=v["vessel_id"], method=name,
                             real=real[i], null_mean=null_mean[i],
                             null_draws=null[i].astype(np.float32),
                             excess=real[i] - null_mean[i], emp_p=emp_p[i]))
    return pd.DataFrame(rows)


def compute_asma(sample: str, ctx: Optional["SampleCtx"] = None):
    """Per-vessel αSMA/Vimentin residual enrichment (all de novo)."""
    ctx = ctx or _get_ctx(sample)
    if ctx.asma_img is None:
        return pd.DataFrame()
    dn_gdf = build_denovo_polys(ctx)
    rows = []
    for si, v in enumerate(ctx.vessels):
        r = vessel_residual_enrichment(ctx, v, dn_gdf, vessel_idx=si)
        if r is not None:
            r = {k: val for k, val in r.items() if k != "_masks"}
            r["sample"] = sample
            rows.append(r)
    return pd.DataFrame(rows)


_COMPUTE: dict[str, Callable[[str, Optional["SampleCtx"]], "pd.DataFrame"]] = {
    "ordering": compute_ordering,
    "permnull": compute_permnull,
    "asma":     compute_asma,
}


# =============================================================================
# Sharded build + merge (mirrors analyses.contamination phase-2 sharding)
# =============================================================================
def _work_units(quantities: Iterable[str]) -> list[tuple[str, str]]:
    """(quantity, sample) pairs — the atomic unit of build work."""
    return [(q, s) for q in quantities for s in cohort()]


def build(quantities: Optional[Iterable[str]] = None, *,
          n_workers: int = 1, worker_id: int = 0,
          recompute: bool = False) -> None:
    """Build per-(quantity, sample) shards for the given quantities (default all).

    Splits the (quantity, sample) unit list across [worker_id/n_workers] exactly
    as the contamination phase-2 array does. A SampleCtx is built once per sample
    and reused across that sample's units within a worker, then released. Writes
    one shard parquet per unit (even if empty, so merge knows the unit ran).
    """
    quantities = list(quantities) if quantities is not None else list(QUANTITIES)
    units = _work_units(quantities)
    n = len(units)
    k, r = divmod(n, max(n_workers, 1))
    start = worker_id * k + min(worker_id, r)
    end = start + k + (1 if worker_id < r else 0)
    mine = units[start:end]
    print(f"[vessel_wall] build: worker {worker_id}/{n_workers} "
          f"handling {len(mine)}/{n} (quantity,sample) units", file=sys.stderr)
    os.makedirs(_shard_dir(), exist_ok=True)

    # Group my units by sample so I build each SampleCtx once.
    by_sample: dict[str, list[str]] = {}
    for q, s in mine:
        by_sample.setdefault(s, []).append(q)

    for sample, qs in by_sample.items():
        # Which of this sample's quantities still need building?
        todo = [q for q in qs
                if recompute or not os.path.exists(_shard_path(q, sample))]
        for q in qs:
            if q not in todo:
                print(f"  [hit]  {q} / {sample}", file=sys.stderr)
        if not todo:
            continue
        try:
            ctx = _get_ctx(sample)
            print(f"  [ctx]  {ctx.summary()}", file=sys.stderr)
        except Exception as e:
            print(f"  !! CTX BUILD FAILED {sample}: {e}", file=sys.stderr)
            continue
        for q in todo:
            print(f"  [build] {q} / {sample}", file=sys.stderr)
            try:
                df = _COMPUTE[q](sample, ctx)
            except Exception as e:
                print(f"  !! BUILD FAILED {q} / {sample}: {e}", file=sys.stderr)
                continue
            _atomic_write_parquet(df, _shard_path(q, sample))
        _release_ctx(sample)
    print("[vessel_wall] build worker done.", file=sys.stderr)


def merge(quantities: Optional[Iterable[str]] = None) -> None:
    """Concatenate per-sample shards into one merged parquet per quantity.

    Idempotent: re-run after any partial array. Writes a <quantity>.meta.json
    sidecar with the parameter spec + contributing samples.
    """
    quantities = list(quantities) if quantities is not None else list(QUANTITIES)
    for q in quantities:
        h = _quantity_hash(q)
        pattern = os.path.join(_shard_dir(), f"{q}_{h}__*.parquet")
        shard_files = sorted(glob.glob(pattern))
        if not shard_files:
            print(f"[merge] {q}: no shards found ({pattern}); skipping",
                  file=sys.stderr)
            continue
        parts, contributing = [], []
        for f in shard_files:
            try:
                d = pd.read_parquet(f)
            except Exception as e:
                print(f"  !! unreadable shard {f}: {e}", file=sys.stderr)
                continue
            sample = os.path.basename(f).split("__", 1)[1][:-len(".parquet")]
            contributing.append(sample)
            if not d.empty:
                parts.append(d)
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        _atomic_write_parquet(out, _merged_path(q))
        with open(_merged_meta_path(q), "w") as fh:
            json.dump(dict(quantity=q, hash=h, knobs=_KNOBS[q](),
                           n_rows=int(len(out)), n_shards=len(shard_files),
                           contributing_samples=sorted(contributing)),
                      fh, indent=2, default=str)
        print(f"[merge] {q}: {len(out):,} rows from {len(shard_files)} shards "
              f"-> {_merged_path(q)}", file=sys.stderr)


# =============================================================================
# Read side (figure scripts)
# =============================================================================
def _read(quantity: str):
    path = _merged_path(quantity)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[vessel_wall] cached '{quantity}' not found at {path}. "
            f"Run the precompute on the cluster first:\n"
            f"    ebbf-analysis vessel-wall --build\n"
            f"    ebbf-analysis vessel-wall --merge")
    return pd.read_parquet(path)


def load_ordering():
    """Per-vessel coverage + structure score (ORD_ALL in the figure script)."""
    return _read("ordering")

def load_permnull():
    """Per-vessel permutation null (PERM_ALL in the figure script).

    Carries `null_draws` (a per-vessel length-N_PERM vector of permuted
    structure scores) alongside the derived `real` / `null_mean` / `excess` /
    `emp_p` columns. Use permnull_ef_violin() for the EBB&Flow real-vs-null violin.
    """
    return _read("permnull")


def permnull_sample_null(df=None, method="EF"):
    """Sample-level observed-vs-permutation-null for the structure score.

    Returns one row per sample:
      obs   : MEDIAN of the sample's per-vessel observed structure scores
      null  : np.ndarray[N_PERM], where null[k] = median of the sample's
              per-vessel null_draws[:, k] — i.e. the SAME statistic (median
              across vessels) recomputed on each permutation draw
      null_mean, null_lo/null_hi (2.5/97.5 pctl), p, n_vessels, n_perm

    p = (#{null >= obs} + 1) / (n_perm + 1), so the floor is 1/(N_PERM+1).

    Why the diagonal is valid: the permutation is drawn independently per vessel,
    so taking draw index k across a sample's vessels is a valid joint draw from
    the sample-level null (the median of independent per-vessel draws is a draw
    from the distribution of that median). Pooling all vessels' draws into one
    cloud instead would conflate within-vessel permutation variance with
    between-vessel heterogeneity and would not be the null of the plotted stat.

    Unlike the αSMA residual coverage (a ratio of areas, additive across
    vessels), the structure score has no denominator to pool over — hence the
    median aggregator rather than an area weighting.
    """
    P = load_permnull() if df is None else df
    g = P[P["method"] == method].dropna(subset=["real"])
    rows = []
    for s, gs in g.groupby("sample"):
        draws = [np.asarray(v, float) for v in gs["null_draws"] if v is not None]
        draws = [d for d in draws if d.size]
        if not draws:
            continue
        n_perm = min(d.size for d in draws)
        M = np.stack([d[:n_perm] for d in draws])       # (n_vessels, n_perm)
        obs = float(np.nanmedian(gs["real"].to_numpy(float)))
        null = np.nanmedian(M, axis=0)                   # median across vessels, per draw
        null = null[np.isfinite(null)]
        if null.size == 0 or not np.isfinite(obs):
            continue
        p = (np.sum(null >= obs) + 1) / (null.size + 1)
        rows.append(dict(
            sample=s, obs=obs, null=null, null_mean=float(null.mean()),
            null_lo=float(np.percentile(null, 2.5)),
            null_hi=float(np.percentile(null, 97.5)),
            p=p, n_vessels=int(len(gs)), n_perm=int(null.size)))
    return pd.DataFrame(rows)



def load_asma():
    """Per-vessel αSMA residual enrichment (ASMA_ALL in the figure script).

    Carries the additive primitives res_area / obs_cov_area / null_cov_area
    (the last a per-vessel length-n_null vector). Use asma_sample_null() /
    asma_vessel_null() for the two violin reductions, or just read enrichment/p
    per vessel as before.
    """
    return _read("asma")


def _asma_scored(df=None):
    """Vessels with a real (non-skipped) residual-coverage test."""
    A = load_asma() if df is None else df
    if len(A) == 0:
        return A
    A = A[A["res_area"].fillna(0) > 0].copy()
    # null_cov_area may deserialize as list/np.ndarray depending on parquet engine
    A["null_cov_area"] = A["null_cov_area"].apply(
        lambda v: np.asarray(v, dtype=np.float64))
    return A[A["null_cov_area"].apply(len) > 0]


def asma_sample_null(df=None):
    """Sample-level, area-weighted residual coverage + null (Fig. 4l).

    Returns one row per sample:
      obs        : Σ_v obs_cov_area / Σ_v res_area              (the EBB&Flow point)
      null       : np.ndarray[n_null], Σ_v null_cov_area[k] / Σ_v res_area
      null_mean, null_lo/null_hi (2.5/97.5 pctl), p, enrichment, n_vessels
    p = (#{null ≥ obs} + 1) / (n_null + 1). Draw index k is aligned across a
    sample's vessels; because the null treats vessels independently, this diagonal
    is a valid Monte-Carlo draw from the sample-level null (see the compute
    docstring). Requires every vessel share the same n_null (they do).
    """
    A = _asma_scored(df)
    rows = []
    for s, g in A.groupby("sample"):
        n_null = int(g["null_cov_area"].apply(len).min())
        denom = float(g["res_area"].sum())
        if denom <= 0:
            continue
        obs = float(g["obs_cov_area"].sum()) / denom
        null = np.sum(
            np.stack([v[:n_null] for v in g["null_cov_area"]]), axis=0) / denom
        p = (np.sum(null >= obs) + 1) / (n_null + 1)
        rows.append(dict(
            sample=s, obs=obs, null=null, null_mean=float(null.mean()),
            null_lo=float(np.percentile(null, 2.5)),
            null_hi=float(np.percentile(null, 97.5)),
            enrichment=obs / null.mean() if null.mean() > 0 else np.nan,
            p=p, n_vessels=int(len(g)), n_null=n_null))
    return pd.DataFrame(rows)


def asma_vessel_null(df=None):
    """Vessel-level residual coverage + null (Fig. 4m; per-vessel obs vs its
    own placement null). Returns one row per scored vessel with obs (the
    per-vessel obs) and null (np.ndarray[n_null]) = null_cov_area / res_area.
    For a per-sample violin, pool these vessels' obs as the points and their
    null draws as the null cloud (an explicitly vessel-unit view; a few
    large-residual vessels do NOT dominate here, unlike the area-weighted A)."""
    A = _asma_scored(df)
    if len(A) == 0:
        return A
    A = A.copy()
    A["null"] = [v / r for v, r in zip(A["null_cov_area"], A["res_area"])]
    A["obs"] = A["obs_cov_area"] / A["res_area"]
    return A[["sample", "vessel_id", "obs", "null", "res_area",
              "enrichment", "p"]]


def cache_status():
    """One row per quantity: whether its merged parquet exists, rows, hash."""
    rows = []
    for q in QUANTITIES:
        path = _merged_path(q)
        exists = os.path.exists(path)
        n = int(len(pd.read_parquet(path))) if exists else 0
        rows.append(dict(quantity=q, exists=exists, n_rows=n,
                         hash=_quantity_hash(q), path=path))
    return pd.DataFrame(rows)
