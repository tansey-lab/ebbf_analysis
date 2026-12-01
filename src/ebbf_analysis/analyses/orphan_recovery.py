"""
Nucleus-free-cell recovery analysis: do EBB&Flow de novo cells recover 10x anuclear cells?

10x's segmentation emits some cells with a *cell* boundary polygon but no
*nucleus* boundary polygon (the anti-join of the two boundary sets on cell_id).
These **nucleus-free cells** (shown in Fig. 4f; "orphans" in the code) number ~1-5k per slide out of 200k+ cells. EBB&Flow never
sees these as input -- it anchors only on detected nuclei -- so any EBB&Flow de
novo cell whose predicted-nucleus centroid lands inside a nucleus-free cell
polygon is two independent pipelines agreeing there is a nucleus-less cell at
that location.

The test is whether de novo centroids hit nucleus-free cells more often than a
density-matched null.

Single expensive entry point:
    orphan_recovery(cancer, method, version, ...)  -> per-sample summary row(s)

The expense is the null: a 2D Gaussian KDE fit on the de novo centroids, drawn
N points x M times (M=1000), each draw scored by point-in-(unioned nucleus-free-cell)
containment. That is ~25 min/sample uncached. The full result -- including the M-length null
vector -- is cached to a keyed parquet (`ebbf-analysis orphan-recovery`), and the
figure script only reads the cache.

Result schema (one row per sample; the null vector lives in a sidecar .npy so
the parquet stays a tidy summary):
    cancer, method, version, n_denovo, n_orphans, n_tx_thresh,
    obs_covered, obs_rate, null_mean, null_std, enrichment, p_emp,
    med_area_recovered, med_area_unrecovered, area_ratio_rec_unrec,
    bandwidth, m_null, random_state, null_path

The statistic is recall: obs_rate = (# nucleus-free cells containing >=1
de novo centroid) / (# nucleus-free cells). It is multiplicity-invariant -- several de
novo centroids landing in one nucleus-free cell (the out-of-plane case) count that nucleus-free cell
once -- so de novo stacking cannot inflate it. area_ratio_rec_unrec flags
whether recovered nucleus-free cells are systematically larger than unrecovered ones (a
size confound to watch, since bigger polygons are easier to cover).

-------------------------------------------------------------------------------
Design notes (read before trusting a number)
-------------------------------------------------------------------------------
  1. Registration. De novo centroids, 10x cell polygons, and 10x nucleus
     polygons must share a coordinate frame. The cheap proof is that anchored
     EBB&Flow centroids fall inside their OWN nucleus polygons (they must, by
     construction). `registration_check()` reports that fraction; the pipeline
     refuses to score a sample whose anchored containment is below
     REGISTRATION_MIN_FRAC unless require_registration=False.

  2. KDE null, no rejection boundary. We fit the KDE on the de novo centroids
     ONLY (not all cells: anchored centroids sit on detected nuclei,
     systematically AWAY from nucleus-free cells, and would bias the null hit rate down).
     We do NOT reject off-tissue samples. Consequence: the KDE places a little
     mass in tissue gaps where no nucleus-free cell can be, so the null hit rate is biased
     slightly DOWN and enrichment slightly UP -- i.e. toward EBB&Flow. With a
     Scott-rule bandwidth the leakage is small (the centroids are where tissue
     is). Fine when enrichment is large; the first thing to revisit if it is
     marginal. This is a deliberate simplicity choice, not an oversight.

  3. Bandwidth is the parameter that matters most. Scott's rule is the default and
     is reported in the result row. `bandwidth` accepts a float multiplier
     (passed to gaussian_kde's bw_method as a scalar) for a sensitivity sweep
     without touching anything else.

  4. Nucleus-free-cell definition. cell-boundary index minus nucleus-boundary index on
     cell_id. A nucleus polygon that exists but is degenerate (zero area) would
     be miscounted by a pure index anti-join; we drop empty/invalid nucleus
     geometries before the difference so a degenerate nucleus does not turn its
     cell into a false nucleus-free cell.
"""

from __future__ import annotations

import os
import sys
import hashlib
from typing import Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely import STRtree, points as shp_points
from scipy.stats import gaussian_kde

try:
    from tqdm.auto import tqdm
except Exception:  # tqdm optional; degrade to identity
    def tqdm(it, **kw):
        return it

from ebbf_analysis.io import (load_polygons, load_adata)
from ebbf_analysis.cells import ANCHORED_LABELS as _ANCHORED_LABEL_SET
from ebbf_analysis.cells import is_anchored as _is_anchored
_ANCHORED_LABELS = sorted(_ANCHORED_LABEL_SET)
from ebbf_analysis import cache as _cache
from ebbf_analysis.registry import RELEASE


# =============================================================================
# Defaults
# =============================================================================
DEFAULT_NTX_THRESH = 50      # de novo cells kept if n_tx >= this
DEFAULT_M_NULL = 1000        # null draws
DEFAULT_RANDOM_STATE = 0
DEFAULT_BANDWIDTH = None      # None -> Scott's rule; float -> scalar bw_method

# Registration gate: anchored centroids must fall inside their own nuclei at
# least this often or we refuse to score (coordinate-frame mismatch).
REGISTRATION_MIN_FRAC = 0.90
REGISTRATION_N_CHECK = 200

# Centroid columns in EBB&Flow obs.
CENTROID_COLS = ("x_centroid", "y_centroid")

# The method whose de novo cells we recover with. Only EBB&Flow produces de
# novo cells in this sense; kept as a parameter for signature parity.
DEFAULT_METHOD = "EBB&Flow"
DEFAULT_VERSION = RELEASE


# =============================================================================
# Cache paths
# =============================================================================
# Results live next to the rest of the cached analysis under a dedicated
# subfolder. Keyed parquet for the summary, sidecar .npy for the null vector.
# Atomic writes (temp + os.replace), corrupt-cache fallback to rebuild --
# mirrors the analyses.contamination cache discipline.

def _cache_root() -> str:
    out = os.path.join(_cache.cache_root(), "orphan_recovery")
    os.makedirs(out, exist_ok=True)
    return out


def _params_hash(*, ntx_thresh: int, m_null: int, random_state: int,
                 bandwidth: Optional[float]) -> str:
    """Short stable hash of everything the null depends on, folded into the
    cache filename so changing any parameter re-routes the cache with no staleness."""
    bw = "scott" if bandwidth is None else f"{float(bandwidth):.4f}"
    s = (f"ntx{ntx_thresh}_m{m_null}_seed{random_state}_bw{bw}")
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def _safe(s: str) -> str:
    return str(s).replace("&", "and").replace("/", "_").replace(" ", "")


def _cache_path(cancer: str, method: str, version: Optional[str],
                params_hash: str) -> str:
    v = version if version is not None else "none"
    fn = (f"orphan_recovery_{_safe(cancer)}_{_safe(method)}_{_safe(v)}"
          f"_{params_hash}.parquet")
    return os.path.join(_cache_root(), fn)


def _null_path(cache_parquet_path: str) -> str:
    return cache_parquet_path[: -len(".parquet")] + "_null.npy"


def _atomic_write_parquet(df: pd.DataFrame, path: str) -> None:
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_npy(arr: np.ndarray, path: str) -> None:
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


# =============================================================================
# Primitives
# =============================================================================

def _load_orphans(cancer: str) -> gpd.GeoDataFrame:
    """Nucleus-free cell polygons: cell-boundary index minus nucleus-boundary
    index on cell_id, after dropping degenerate (empty/invalid/zero-area)
    nucleus geometries so a bad nucleus polygon cannot manufacture a false
    nucleus-free cell."""
    cell_gdf = load_polygons(cancer, nuclear=False)
    nuc_gdf = load_polygons(cancer, nuclear=True)

    # Keep only nuclei with real geometry for the "has a nucleus" set.
    geom = nuc_gdf.geometry
    valid = geom.notna() & (~geom.is_empty) & geom.is_valid & (geom.area > 0)
    has_nucleus = nuc_gdf.index[valid.to_numpy()]

    orphan_ids = cell_gdf.index.difference(has_nucleus)
    orphans = cell_gdf.loc[orphan_ids].copy()

    # Drop any nucleus-free cell polygons that are themselves degenerate.
    g = orphans.geometry
    keep = g.notna() & (~g.is_empty) & g.is_valid & (g.area > 0)
    return orphans.loc[keep.to_numpy()].copy()


def _denovo_centroids(cancer: str, method: str, version: Optional[str],
                      ntx_thresh: int) -> tuple[np.ndarray, np.ndarray]:
    """De novo EBB&Flow cells (not nucleus-anchored, n_tx >= ntx_thresh),
    centroids only. Returns (xy[N,2] float, cell_id index array)."""
    adata = load_adata(cancer, method=method, version=version,
                       restrict_to_anchored=False)
    obs = adata.obs
    is_denovo = ~_is_anchored(obs["cell_category"]) & (obs["n_tx"] >= ntx_thresh)
    sub = obs.loc[is_denovo]
    xy = sub[list(CENTROID_COLS)].to_numpy(float)
    return xy, sub.index.to_numpy()


def _anchored_sample(cancer: str, method: str, version: Optional[str],
                     n: int = REGISTRATION_N_CHECK
                     ) -> tuple[np.ndarray, gpd.GeoDataFrame]:
    """A few anchored centroids row-aligned with their own nucleus polygons,
    for the registration check."""
    adata = load_adata(cancer, method=method, version=version,
                       restrict_to_anchored=False)
    obs = adata.obs
    anchored = obs.loc[_is_anchored(obs["cell_category"])]
    nuc_gdf = load_polygons(cancer, nuclear=True)
    shared = anchored.index.intersection(nuc_gdf.index)[:n]
    a = anchored.loc[shared]
    xy = a[list(CENTROID_COLS)].to_numpy(float)
    return xy, nuc_gdf.loc[shared]




def _covered_orphans(xy: np.ndarray, tree: STRtree, n_orphans: int) -> np.ndarray:
    """Indices of nucleus-free cells covering >=1 of the points xy[N,2].

    Multiplicity-invariant by construction: a nucleus-free cell that contains five de
    novo centroids counts once, exactly. This is what makes recall the
    statistic that does not inflate when de novo cells stack on one nucleus-free cell (the
    out-of-plane case). Returns a sorted unique index array into the nucleus-free cell
    set; len(...) / n_orphans is the recall.
    """
    if len(xy) == 0:
        return np.empty(0, dtype=np.int64)
    pts = shp_points(xy[:, 0], xy[:, 1])
    # query: pairs where input point is `covered_by` a nucleus-free cell in the tree.
    pair = tree.query(pts, predicate="covered_by")  # shape (2, K): [pt_idx, orphan_idx]
    if pair.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(pair[1])


# =============================================================================
# Registration check
# =============================================================================

def registration_check(cancer: str, method: str = DEFAULT_METHOD,
                       version: Optional[str] = DEFAULT_VERSION,
                       n: int = REGISTRATION_N_CHECK) -> float:
    """Fraction of anchored centroids that fall inside their OWN nucleus polygon.
    Must be high (>= REGISTRATION_MIN_FRAC); near-zero means a coordinate-frame
    mismatch and every downstream hit rate is meaningless."""
    xy, nuc = _anchored_sample(cancer, method, version, n=n)
    polys = nuc.geometry.values
    contained = np.fromiter(
        (poly.contains(Point(x, y)) for (x, y), poly in zip(xy, polys)),
        dtype=bool, count=len(xy))
    frac = float(contained.mean()) if len(contained) else float("nan")
    print(f"[orphan_recovery] {cancer}: anchored-in-own-nucleus "
          f"{frac:.1%} ({int(contained.sum())}/{len(contained)})",
          file=sys.stderr)
    return frac


# =============================================================================
# Main entry point
# =============================================================================

def orphan_recovery(
    cancer: str,
    method: str = DEFAULT_METHOD,
    version: Optional[str] = DEFAULT_VERSION,
    ntx_thresh: int = DEFAULT_NTX_THRESH,
    m_null: int = DEFAULT_M_NULL,
    random_state: int = DEFAULT_RANDOM_STATE,
    bandwidth: Optional[float] = DEFAULT_BANDWIDTH,
    require_registration: bool = True,
    recompute: bool = False,
) -> pd.DataFrame:
    """Observed recall vs a density-matched KDE null for one sample.

    Statistic (multiplicity-invariant): fraction of nucleus-free cells that contain at
    least one de novo centroid. A nucleus-free cell with five de novo centroids in it
    counts once, so the out-of-plane case (several de novo cells mapping to one
    nucleus-free cell) cannot inflate the number. Null: draw N points from a KDE fit
    on the de novo centroids only, score the same cell-coverage fraction,
    M times.

    Cached: summary as keyed parquet, the M-length null vector as a sidecar
    .npy (reattached to the row's `null_rates` column on load). Also reports the
    distinct nucleus-free-cell count and a recovered-vs-unrecovered cell-AREA diagnostic
    so you can see whether recall is tracking nucleus-free cell size.
    """
    ph = _params_hash(ntx_thresh=ntx_thresh, m_null=m_null,
                      random_state=random_state, bandwidth=bandwidth)
    cache = _cache_path(cancer, method, version, ph)
    npath = _null_path(cache)

    if os.path.isfile(cache) and not recompute:
        try:
            df = pd.read_parquet(cache)
            if os.path.isfile(npath):
                df["null_rates"] = [np.load(npath)]
            return df
        except Exception as e:
            print(f"[orphan_recovery] {cancer}: corrupt cache ({e}); rebuilding",
                  file=sys.stderr)

    # --- registration gate ---
    if require_registration:
        frac = registration_check(cancer, method, version)
        if not (frac >= REGISTRATION_MIN_FRAC):
            raise RuntimeError(
                f"[orphan_recovery] {cancer}: registration check failed "
                f"({frac:.1%} < {REGISTRATION_MIN_FRAC:.0%}). Centroids and "
                f"polygons are likely in different coordinate frames. Fix before "
                f"scoring, or pass require_registration=False to override.")

    # --- load ---
    orphans = _load_orphans(cancer)
    dn_xy, _ = _denovo_centroids(cancer, method, version, ntx_thresh)
    n = len(dn_xy)
    k_orphans = int(len(orphans))
    if n == 0:
        raise RuntimeError(f"[orphan_recovery] {cancer}: no de novo cells at "
                           f"n_tx >= {ntx_thresh}")
    if k_orphans == 0:
        raise RuntimeError(f"[orphan_recovery] {cancer}: no orphans found")

    # STRtree over nucleus-free cell polygons; the statistic is per-cell coverage.
    orphan_geoms = orphans.geometry.values
    tree = STRtree(orphan_geoms)
    orphan_area = orphans.geometry.area.to_numpy()

    # --- observed (recall) ---
    covered_idx = _covered_orphans(dn_xy, tree, k_orphans)
    obs_covered = int(covered_idx.size)
    obs_rate = obs_covered / k_orphans          # fraction of nucleus-free cells recovered

    # Area diagnostic: are recovered nucleus-free cells systematically larger?
    rec_mask = np.zeros(k_orphans, dtype=bool)
    rec_mask[covered_idx] = True
    med_area_recovered = (float(np.median(orphan_area[rec_mask]))
                          if rec_mask.any() else float("nan"))
    med_area_unrecovered = (float(np.median(orphan_area[~rec_mask]))
                            if (~rec_mask).any() else float("nan"))
    area_ratio = (med_area_recovered / med_area_unrecovered
                  if med_area_unrecovered and med_area_unrecovered > 0
                  else float("nan"))

    # --- density-matched null (KDE on de novo centroids only) ---
    kde = gaussian_kde(dn_xy.T, bw_method=bandwidth)
    rng = np.random.default_rng(random_state)
    null_rates = np.empty(m_null, dtype=float)
    for m in tqdm(range(m_null), desc=f"{cancer} null", file=sys.stderr,
                  leave=False):
        samp = kde.resample(n, seed=rng.integers(1 << 31)).T
        cov = _covered_orphans(samp, tree, k_orphans)
        null_rates[m] = cov.size / k_orphans

    null_mean = float(null_rates.mean())
    null_std = float(null_rates.std(ddof=1))
    enrichment = (obs_rate / null_mean) if null_mean > 0 else float("inf")
    p_emp = (1 + int((null_rates >= obs_rate).sum())) / (m_null + 1)

    row = {
        "cancer": cancer,
        "method": method,
        "version": version,
        "n_denovo": n,
        "n_orphans": k_orphans,
        "n_tx_thresh": int(ntx_thresh),
        "obs_covered": obs_covered,       # distinct nucleus-free cells recovered (count)
        "obs_rate": obs_rate,             # Recall fraction
        "null_mean": null_mean,
        "null_std": null_std,
        "enrichment": enrichment,
        "p_emp": p_emp,
        "med_area_recovered": med_area_recovered,
        "med_area_unrecovered": med_area_unrecovered,
        "area_ratio_rec_unrec": area_ratio,
        "bandwidth": ("scott" if bandwidth is None else float(bandwidth)),
        "m_null": int(m_null),
        "random_state": int(random_state),
        "null_path": npath,
    }
    df = pd.DataFrame([row])

    _atomic_write_npy(null_rates, npath)
    _atomic_write_parquet(df, cache)
    print(f"[orphan_recovery] {cancer}: orphans={k_orphans} N={n} "
          f"recovered={obs_covered} recall={obs_rate:.4f} "
          f"null={null_mean:.4f} enrich={enrichment:.2f}x p={p_emp:.4f} "
          f"area_ratio={area_ratio:.2f}  -> {cache}",
          file=sys.stderr)

    df["null_rates"] = [null_rates]
    return df


# =============================================================================
# Pooling helper (cheap)
# =============================================================================

def pool_results(rows: list[pd.DataFrame]) -> dict:
    """Pool per-sample summary rows into the cohort recall numbers.

    - Pooled recall pools COUNTS (sum recovered nucleus-free cells / sum nucleus-free cells), not the
      mean of per-sample recall fractions (ratios average badly and over-weight
      small slides).
    - Pooled null rate is the cell-count-weighted mean of per-sample null means.
    - Significance via a paired across-slide sign count: how many of K samples
      have observed recall > null mean. (A Wilcoxon test gives the
      magnitude-aware version; the sign count is the robust default.)
    """
    df = pd.concat(rows, ignore_index=True)
    tot_cov = int(df["obs_covered"].sum())
    tot_orph = int(df["n_orphans"].sum())
    pooled_obs = tot_cov / tot_orph
    pooled_null = float((df["n_orphans"] * df["null_mean"]).sum() / tot_orph)
    pooled_enrich = pooled_obs / pooled_null if pooled_null > 0 else float("inf")
    n_better = int((df["obs_rate"] > df["null_mean"]).sum())
    return {
        "pooled_recall": pooled_obs,
        "pooled_null_rate": pooled_null,
        "pooled_enrichment": pooled_enrich,
        "n_samples": int(len(df)),
        "n_samples_better": n_better,
        "tot_orphans_recovered": tot_cov,
        "tot_orphans": tot_orph,
    }
