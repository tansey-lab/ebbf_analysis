"""
Split-cell neighborhood-enrichment analysis for EBB&Flow.

Companion to `analyses.split_cell`. Where that module evaluates whether
EBB&Flow's daughter cells are individually cleaner / more cell-type
coherent than the alternatives, this module asks a different question
about the *pair* of daughters a split produces:

    When EBB&Flow splits one undersegmented platform-segmentation object into two
    differently-typed daughters, is that cell-type pair one that is
    biologically plausible as a tight contact -- and, more sharply, is
    it enriched for exactly the type-pairs most vulnerable to transcript
    contamination?

Motivation
----------
An undersegmentation error is not random. Two cells get merged because
they were physically touching; and the merges that *matter* are enriched
for pairs where one cell's transcripts would otherwise be misattributed
to the other (small immune cell tucked against a large tumour cell, etc.)
-- precisely the pairs the contamination metric is about. So if the
different-typed daughter pairs EBB&Flow produces are real cell contacts,
their type-pair composition should (i) resemble the composition of
genuinely-touching cell pairs in well-segmented tissue, and (ii) be
*enriched*, relative to that touching-pair baseline, for the
contamination-vulnerable pairs.

The "global neighborhood graph" (every cell vs. all its neighbours) is
NOT a valid baseline here: any two cells close enough to be merged are by
construction co-localized, so a global null would be trivially satisfied
even by a model that splits cells at random. The correct reference class
is *pairs of cells that are themselves touching*. Then the only thing
that varies between the split daughters and the null is whether the split
recovered a biologically structured pair.

Touching definition
--------------------
"Touching" is exact polygon adjacency, not a centroid-distance proxy.
For a candidate pair we compute boundary-to-boundary distance via
shapely (`poly_a.distance(poly_b)`, which is 0 for touching/overlapping
polygons) and call the pair touching when that distance is below
`touch_slack` micrometres. A small non-zero slack absorbs the fact that
Xenium cell-boundary polygons are segmentation output, not ground truth,
so genuinely-abutting cells can have a thin gap.

Exhaustive O(n^2) polygon distances over ~700k cells is infeasible, so we
prune with a cKDTree on polygon centroids first: only centroid pairs
within `centroid_prune_radius` are candidates for the exact polygon test.
The prune radius must be a safe upper bound on the centroid separation of
any touching pair (default chosen from the largest cells in the panel);
it only affects runtime, never correctness, as long as it is not so small
that it discards real touching pairs. The candidate set is therefore a
superset of the touching set, and the exact `.distance()` filter is what
actually defines touching.

The null pairs come from the platform-segmentation cell-boundary polygons --
platform segmentation is the DAPI-based standard, so the touching-pair baseline is not
itself EBB&Flow-derived. Cell types for the ~700k platform-segmentation cells are predicted
with the same scref classifier used everywhere else in the pipeline, so the
null and the daughter pairs are typed identically.

What this module produces
-------------------------
Two cache parquets per (cancer, EBB&Flow, version):

  'split_nbhd_pairs'   -- long table, one row per ordered-unique pair,
                          for BOTH the daughter pairs and the touching
                          null. Columns: pair_source ('daughter' |
                          'touching_null'), cell_id_a, cell_id_b,
                          type_a, type_b, type_pair (sorted, 'A__B'),
                          boundary_distance, same_type, plus parent_cell_id
                          for daughter rows. This is the source-of-truth
                          record; the enrichment table is derived from it.

  'split_nbhd_enrichment' -- one row per type_pair: observed daughter-pair
                          count, expected count under the touching-null
                          marginal model, log2 observed/expected
                          enrichment, and the raw touching-null count /
                          fraction. This is the figure-ready table.

Enrichment model
----------------
For each unordered type-pair (A, B) we compute observed/expected the same
way neighbourhood-enrichment scores are normally built, so the result is
not just a rescaling of type abundance:

  - n_daughter_pairs        : # of split daughter pairs with that type_pair
  - touching_null_fraction  : that type_pair's share of all touching null
                              pairs
  - expected                : n_daughter_pairs_total * touching_null_fraction
  - log2_enrichment         : log2(n_daughter_pairs / expected)

A type-pair with log2_enrichment >> 0 is over-represented among splits
relative to how often such a contact occurs in well-segmented tissue.
The expectation is that the enrichment concentrates on
the a-priori contamination-vulnerable pairs (annotate those in the
figure); the converse -- low-risk, easy-to-segment pairs sitting at or
below 0 -- is a built-in negative control.

Scope / placement
------------------
This is a split-cell analysis (Fig. 3i): it asks whether the two daughters
are distinct cells of plausible neighbouring types, not whether a cell exists
(that is the de novo analyses' question). It sits alongside the within-family
permutation null, which tests whether the daughters are transcriptionally
distinct; this one tests whether the splits fall on the type pairs that
contamination would predict.

This module is EBB&Flow-only, mirroring `analyses.split_cell`.

Entry points
------------
    split_neighborhood_pairs(cancer, version, ...)
    split_neighborhood_enrichment(cancer, version, ...)
    compute_all_split_neighborhood(cancer, version, ...)
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Iterable

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from anndata import AnnData

from ebbf_analysis.io import load_adata
from ebbf_analysis.registry import normalize_version as _shared_normalize_version
from ebbf_analysis.cache import (cache_path as _shared_cache_path_fn, annotation_col_param)
from ebbf_analysis.references import (resolve_scrna_reference)
from ebbf_analysis.references import (get_reference)
from ebbf_analysis.references.build import (DEFAULT_LFC_FLOOR, DEFAULT_SCORE_Q, DEFAULT_MAX_MARKERS, DEFAULT_WRONG_LFC)
# Reuse the split-family definition and the shared infrastructure from the
# sibling module rather than re-deriving it: the daughter pairs MUST come
# from exactly the same families the rest of the split figure uses, or the
# panels in the figure would be keyed on inconsistent split sets.
from ebbf_analysis.analyses.split_cell import (DEFAULT_MIN_SPLIT_FRACTION, DEFAULT_MIN_DAUGHTER_N_TX, DEFAULT_MIN_PARENT_N_TX, DEFAULT_MIN_DAUGHTERS, _check_method, split_cell_families, _cell_boundary_shapes_path, _per_cell_predicted_annotation)
from ebbf_analysis.cells import ANCHORED_LABELS as _ANCHORED_LABEL_SET
from ebbf_analysis.cells import is_anchored as _is_anchored
_ANCHORED_LABELS = sorted(_ANCHORED_LABEL_SET)


# =============================================================================
# Method / version handling (mirrors analyses.split_cell)
# =============================================================================

def _normalize_version(method: str, version: Optional[str]) -> Optional[str]:
    return _shared_normalize_version(method, version)


# =============================================================================
# Defaults
# =============================================================================
# touch_slack: boundary-to-boundary distance (microns) below which a polygon
#   pair is called "touching". Non-zero because Xenium cell-boundary polygons
#   are segmentation output, not ground truth -- genuinely abutting cells can
#   carry a thin gap. The enrichment result should be shown stable across a
#   small sweep of this value (e.g. {0.0, 0.5, 1.0, 2.0}); it is slack for a
#   geometric approximation, NOT a parameter to tune for separation.
DEFAULT_TOUCH_SLACK = 1.0

# centroid_prune_radius: cKDTree pre-filter radius (microns). Candidate pairs
#   are centroid pairs within this radius; the exact polygon `.distance()`
#   test on candidates is what actually defines touching. This only affects
#   runtime and must be a SAFE UPPER BOUND on the centroid separation of any
#   touching pair -- set it generously (two large-cell radii plus margin).
#   Too small silently drops real touching pairs; too large just costs time.
DEFAULT_CENTROID_PRUNE_RADIUS = 60.0

# Minimum count for a type_pair to get a reported enrichment value. Pairs
# rarer than this in the daughter set give log2_enrichment dominated by
# sampling noise; they are kept in the table but flagged low_count.
DEFAULT_MIN_PAIR_COUNT = 10


# =============================================================================
# Internal utilities
# =============================================================================

def _cache_path(cancer: str, method: str, version: Optional[str],
                 analysis: str, params: dict) -> str:
    return _shared_cache_path_fn(cancer, method, version, analysis, params)


def _type_pair_key(type_a, type_b) -> np.ndarray:
    """Order-independent 'A__B' key for a pair of cell-type label arrays.

    Sorting the two labels makes (Tumor, CD8T) and (CD8T, Tumor) collapse to
    the same key, which is what we want for an *unordered* pair analysis.

    NaN-safe: either label being missing (an untyped cell -- e.g. a de novo
    daughter absent from the typed adata subset) yields np.nan for that pair,
    so callers can `dropna(subset=['type_pair'])` uniformly instead of having
    to dropna the type columns before this call. A plain elementwise `<=` on
    an object array mixing str and float NaN raises TypeError, so the sort is
    done per-element with the NaN rows skipped.
    """
    a = np.asarray(type_a, dtype=object)
    b = np.asarray(type_b, dtype=object)
    out = np.empty(len(a), dtype=object)
    for i in range(len(a)):
        x, y = a[i], b[i]
        # pd.isna handles None and float NaN; guard non-str just in case.
        if not isinstance(x, str) or not isinstance(y, str):
            out[i] = np.nan
            continue
        lo, hi = (x, y) if x <= y else (y, x)
        out[i] = f"{lo}__{hi}"
    return out


# =============================================================================
# Polygon loading
# =============================================================================

def _load_cell_polygons(cancer: str) -> gpd.GeoDataFrame:
    """Load the platform-segmentation cell-boundary polygons for `cancer`.

    The touching-pair null is defined on platform-segmentation cells (the DAPI-based standard),
    so the baseline is not itself EBB&Flow-derived. Index is the platform-segmentation cell_id
    as a string.

    Raises FileNotFoundError when the cancer has no cell_boundaries shapes
    file -- unlike the geometry analysis in `analyses.split_cell`, this
    analysis is *not* meaningful without real cell polygons (a centroid-only
    fallback would reintroduce exactly the size-asymmetry bias the polygon
    distance was chosen to avoid), so we fail loudly rather than emit NaNs.
    """
    cell_path = _cell_boundary_shapes_path(cancer)
    if not os.path.isfile(cell_path):
        raise FileNotFoundError(
            f"[split_neighborhood] {cancer}: no cell_boundaries "
            f"shapes at {cell_path}. The touching-pair null requires real "
            f"cell-boundary polygons; this cancer (e.g. the cosmx panel) "
            f"cannot be analysed by this module.")
    gdf = gpd.read_parquet(cell_path)
    gdf = gdf[~gdf.geometry.isna() & gdf.geometry.is_valid].copy()
    gdf.index = gdf.index.astype(str)
    return gdf


# =============================================================================
# Touching-pair enumeration
# =============================================================================

def _touching_pairs(
        gdf: gpd.GeoDataFrame,
        touch_slack: float,
        centroid_prune_radius: float) -> pd.DataFrame:
    """Enumerate all unordered pairs of polygons in `gdf` that touch.

    Two-stage, as documented in the module header:
      1. cKDTree on polygon centroids -> candidate centroid pairs within
         `centroid_prune_radius`. This is a cheap superset of the answer.
      2. exact shapely `poly_a.distance(poly_b)` on each candidate; keep
         pairs with boundary distance < `touch_slack`.

    Returns a DataFrame with columns:
        cell_id_a, cell_id_b   -- string ids, ordered so cell_id_a < cell_id_b
        boundary_distance      -- exact polygon gap (microns), 0 if abutting

    The (a < b) ordering plus dedup means every undirected touching pair
    appears exactly once.
    """
    n = len(gdf)
    if n < 2:
        return pd.DataFrame({
            'cell_id_a': pd.Series(dtype=str),
            'cell_id_b': pd.Series(dtype=str),
            'boundary_distance': pd.Series(dtype=float),
        })

    cell_ids = gdf.index.to_numpy()
    geoms = gdf.geometry.to_numpy()

    # ---- Stage 1: centroid cKDTree prune ----
    cents = gdf.geometry.centroid
    xy = np.column_stack([cents.x.to_numpy(), cents.y.to_numpy()])
    tree = cKDTree(xy)
    # query_pairs returns unordered index pairs (i < j) within the radius.
    cand = tree.query_pairs(r=centroid_prune_radius, output_type='ndarray')
    if cand.shape[0] == 0:
        return pd.DataFrame({
            'cell_id_a': pd.Series(dtype=str),
            'cell_id_b': pd.Series(dtype=str),
            'boundary_distance': pd.Series(dtype=float),
        })

    # ---- Stage 2: exact polygon boundary distance on candidates ----
    # shapely's elementwise distance over two equal-length geometry arrays.
    # poly.distance(poly) == 0 for touching or overlapping polygons.
    gi = geoms[cand[:, 0]]
    gj = geoms[cand[:, 1]]
    dists = np.array([a.distance(b) for a, b in zip(gi, gj)], dtype=float)

    keep = dists < touch_slack
    ci = cand[keep, 0]
    cj = cand[keep, 1]
    dk = dists[keep]

    id_i = cell_ids[ci].astype(str)
    id_j = cell_ids[cj].astype(str)
    # Re-order each pair so cell_id_a < cell_id_b (lexicographic). cKDTree
    # already gives i < j on *index*, but we want a stable ordering on the
    # *string id* so daughter pairs and null pairs use the same convention.
    lo = np.where(id_i <= id_j, id_i, id_j)
    hi = np.where(id_i <= id_j, id_j, id_i)

    out = pd.DataFrame({
        'cell_id_a': lo,
        'cell_id_b': hi,
        'boundary_distance': dk,
    })
    # A given unordered pair can in principle appear twice if the polygon
    # set has duplicate ids; drop_duplicates keeps the analysis robust.
    out = out.drop_duplicates(['cell_id_a', 'cell_id_b']).reset_index(drop=True)
    return out


# =============================================================================
# Cell typing for the null
# =============================================================================

# Valid values for the `typing_source` parameter.
#   'mm'               -- type the platform-segmentation cells with the classifier directly. The null
#                         is then fully independent of EBB&Flow: platform-segmentation geometry,
#                         platform-segmentation transcripts, platform-segmentation-derived types. Used as the
#                         robustness comparison in figure_2.py.
#   'ebbflow_anchored' -- type the platform-segmentation cells using EBB&Flow's predicted type for
#                         the *anchored* (cell_category == 'nucleus_anchored') cell
#                         occupying the same nucleus. The null geometry is
#                         still platform segmentation and the cells are still platform-segmentation cells; only the
#                         type *labels* come from EBB&Flow's transcript
#                         reassignment, which is cleaner on small-cell-against-
#                         large-cell boundaries (the fibroblast/T-cell case).
#                         This introduces partial circularity -- the labels are
#                         method-derived -- but NOT via the split mechanism the
#                         figure evaluates (only via transcript reassignment).
#                         This is the null drawn in Fig. 3i.
_TYPING_SOURCES = ('mm', 'ebbflow_anchored')


def _type_null_cells(
        cancer: str,
        method: str,
        version: Optional[str],
        classifier,
        cell_ids_needed: np.ndarray,
        typing_source: str = 'mm') -> pd.Series:
    """Harmonized cell types for the platform-segmentation touching-null cells.

    Returns a Series mapping str(platform-segmentation cell_id) -> predicted label, restricted
    to `cell_ids_needed` (the platform-segmentation ids that appear in at least one touching
    pair). The `typing_source` selects how those platform-segmentation cells are typed; see
    `_TYPING_SOURCES` above. Both sources use the same scref classifier, so
    the only thing that differs between them is *which* transcript pool the
    classifier sees for a given physical nucleus.

    `classifier` is the reference's `scref.CellTypeClassifier` (built once by
    the caller via `get_reference`), so the types here match every other
    scref-typed panel in the pipeline.

    For 'ebbflow_anchored', platform-segmentation cells with no surviving EBB&Flow anchored cell
    (no anchored cell on that nucleus -- e.g. an all-de-novo split) cannot be typed and are
    absent from the returned Series; the caller drops the corresponding null
    pairs. The robustness comparison in figure_2.py restricts
    *both* nulls to this shared typed-cell set so the comparison is
    apples-to-apples.
    """
    if typing_source not in _TYPING_SOURCES:
        raise ValueError(f"typing_source must be one of {_TYPING_SOURCES}, "
                         f"got {typing_source!r}")

    needed = pd.Index(np.asarray(cell_ids_needed, dtype=str)).unique()
    if len(needed) == 0:
        # No touching pairs -> nothing to type. Empty Series rather than a
        # 0-row adata into the classifier (scanpy's log1p rejects empty input).
        return pd.Series(dtype=object, name='cell_type')

    if typing_source == 'mm':
        # Type the platform-segmentation cells directly. Fully EBB&Flow-independent null.
        mm_adata: AnnData = load_adata(cancer=cancer,
                                       method='MM Segmentation',
                                       version=None)
        mm_index = mm_adata.obs.index.astype(str)
        mask = mm_index.isin(needed)
        sub = mm_adata[mask, :].copy()
        del mm_adata
        predicted = _per_cell_predicted_annotation(sub, classifier)
        return pd.Series(np.asarray(predicted, dtype=object),
                         index=sub.obs.index.astype(str), name='cell_type')

    # ---- typing_source == 'ebbflow_anchored' ----
    # Type the EBB&Flow *anchored* cells, then label each platform-segmentation null cell with
    # the type of the anchored EBB&Flow cell occupying the same nucleus.
    # restrict_to_anchored=False so the adata is the full split output; we
    # then keep only cell_category == 'nucleus_anchored' -- the nucleus-anchored
    # cells, whose obs.index is the platform-segmentation-style nucleus id. De novo cells
    # (cell_category != 'nucleus_anchored') have no platform-segmentation cell to label and are dropped.
    flow_adata: AnnData = load_adata(cancer=cancer, method=method,
                                     version=version,
                                     restrict_to_anchored=False)
    if 'cell_category' not in flow_adata.obs.columns:
        raise KeyError(
            "[split_neighborhood] EBB&Flow adata.obs has no "
            "'cell_category' column; cannot identify anchored cells for the "
            "ebbflow_anchored null. Use typing_source='mm'.")
    anchored_mask = _is_anchored(flow_adata.obs['cell_category'])
    flow_index = flow_adata.obs.index.astype(str)
    # Only type anchored cells that are actually platform-segmentation null cells.
    keep = anchored_mask & flow_index.isin(needed)
    sub = flow_adata[keep, :].copy()
    del flow_adata

    n_typed = int(keep.sum())
    n_needed = len(needed)
    coverage = n_typed / max(n_needed, 1)
    print(f"[split_neighborhood] {cancer}: ebbflow_anchored null "
          f"types {n_typed:,}/{n_needed:,} MM null cells "
          f"({coverage:.1%}); the rest have no anchored EBB&Flow cell "
          f"(orphaned nucleus) and their null pairs are dropped.",
          file=sys.stderr)
    if coverage < 0.50:
        # A genuine untyped rate this high is implausible -- far more likely
        # the anchored-cell id does NOT match the platform-segmentation cell id, in which case
        # the join is broken rather than the nuclei lacking anchored cells.
        raise RuntimeError(
            f"[split_neighborhood] {cancer}: ebbflow_anchored null "
            f"covers only {coverage:.1%} of MM null cells. Expected most MM "
            f"nuclei to retain an anchored EBB&Flow cell -- this low a "
            f"coverage points to an id-join mismatch between EBB&Flow "
            f"anchored obs.index and MM cell_id, not genuine orphaning. "
            f"Inspect the id conventions before trusting this null.")

    predicted = _per_cell_predicted_annotation(sub, classifier)
    return pd.Series(np.asarray(predicted, dtype=object),
                     index=sub.obs.index.astype(str), name='cell_type')


# =============================================================================
# Daughter-pair construction
# =============================================================================

def _daughter_pairs(
        cancer: str,
        method: str,
        version: Optional[str],
        families: pd.DataFrame,
        gdf: gpd.GeoDataFrame,
        classifier,
        touch_slack: float,
        centroid_prune_radius: float) -> pd.DataFrame:
    """Enumerate the EBB&Flow split daughter pairs.

    For every split family with >= 2 daughters we form all unordered pairs
    of its daughters. (`min_daughters` is 2 by default, so most families
    contribute exactly one pair; a 3-daughter family contributes 3 pairs.)

    Daughter cell types come from the scref classifier's prediction on the
    EBB&Flow daughter cells. Daughter cell *geometry* -- needed for
    boundary_distance -- comes from the EBB&Flow cell-boundary polygons when
    available; the `gdf` passed in is the platform-segmentation polygon set, so for daughters we
    look up the EBB&Flow polygons separately. Daughters of one split are each
    other's immediate neighbours by construction, so their boundary_distance
    is recorded for completeness / QC but is NOT used to filter them (a split
    pair is a pair by definition, regardless of the post-split polygon gap).

    `classifier` is the reference's `scref.CellTypeClassifier`, shared with
    the null-cell typing so daughters and nulls are typed identically.

    Returns columns:
        parent_cell_id, cell_id_a, cell_id_b, type_a, type_b,
        type_pair, same_type, boundary_distance
    """
    if len(families) == 0:
        return pd.DataFrame(columns=[
            'parent_cell_id', 'cell_id_a', 'cell_id_b', 'type_a', 'type_b',
            'type_pair', 'same_type', 'boundary_distance'])

    # ---- Type the daughter cells via the scref classifier on EBB&Flow ----
    # restrict_to_anchored=False is REQUIRED: split families include de novo
    # daughters (cell_id like 'denovo_<n>'), and load_adata defaults to
    # dropping every non-original cell. With the default, only the anchored
    # daughter of each split is present, every de-novo-containing pair fails
    # the type join, and the downstream dropna deletes essentially all pairs
    # (most splits are one anchored + one de novo). The platform-segmentation parent load
    # elsewhere does NOT need this flag -- platform segmentation has no de novo cells.
    flow_adata: AnnData = load_adata(cancer=cancer, method=method,
                                     version=version,
                                     restrict_to_anchored=False)
    flow_index = flow_adata.obs.index.astype(str)
    daughter_ids = pd.Index(families['cell_id'].astype(str)).unique()
    mask = flow_index.isin(daughter_ids)
    sub = flow_adata[mask, :].copy()
    # Guard: the split families come from split_cell_families, whose daughter
    # cell_ids must all resolve in the EBB&Flow adata. A large miss here means
    # the adata is missing cells the families reference (the classic cause is
    # a load_adata call that drops de novo daughters) -- catch it loudly
    # rather than letting the downstream dropna silently empty the table.
    n_found = int(mask.sum())
    n_want = len(daughter_ids)
    if n_found < n_want:
        frac_missing = 1.0 - n_found / max(n_want, 1)
        msg = (f"[split_neighborhood] {cancer}: {n_want - n_found}/"
               f"{n_want} split daughters ({frac_missing:.1%}) not found in "
               f"the EBB&Flow adata.")
        if frac_missing > 0.05:
            raise RuntimeError(
                msg + " This empties the daughter-pair table. Check that "
                "load_adata is called with restrict_to_anchored=False so de "
                "novo daughters are included.")
        print(msg, file=sys.stderr)

    pred = _per_cell_predicted_annotation(sub, classifier)
    daughter_type = pd.Series(np.asarray(pred, dtype=object),
                              index=sub.obs.index.astype(str))
    del flow_adata, sub

    fam = families[['parent_cell_id', 'cell_id', 'daughter_id']].copy()
    fam['parent_cell_id'] = fam['parent_cell_id'].astype(str)
    fam['cell_id'] = fam['cell_id'].astype(str)
    fam['cell_type'] = fam['cell_id'].map(daughter_type)

    # ---- All unordered daughter-daughter pairs within each family ----
    rows = []
    for parent, grp in fam.groupby('parent_cell_id', sort=True):
        recs = grp[['cell_id', 'cell_type']].to_records(index=False)
        m = len(recs)
        for i in range(m):
            for j in range(i + 1, m):
                a_id, a_ty = str(recs[i][0]), recs[i][1]
                b_id, b_ty = str(recs[j][0]), recs[j][1]
                if a_id <= b_id:
                    rows.append((parent, a_id, b_id, a_ty, b_ty))
                else:
                    rows.append((parent, b_id, a_id, b_ty, a_ty))
    if not rows:
        return pd.DataFrame(columns=[
            'parent_cell_id', 'cell_id_a', 'cell_id_b', 'type_a', 'type_b',
            'type_pair', 'same_type', 'boundary_distance'])

    pairs = pd.DataFrame(rows, columns=[
        'parent_cell_id', 'cell_id_a', 'cell_id_b', 'type_a', 'type_b'])

    # ---- boundary_distance from EBB&Flow polygons (QC only) ----
    # Best-effort: the EBB&Flow daughters include de novo cells, which may or
    # may not have boundary polygons depending on the cancer. Missing -> NaN.
    pairs['boundary_distance'] = _daughter_pair_boundary_distance(
        cancer, pairs)

    pairs['type_pair'] = _type_pair_key(pairs['type_a'].values,
                                        pairs['type_b'].values)
    pairs['same_type'] = pairs['type_a'].values == pairs['type_b'].values
    return pairs


def _daughter_pair_boundary_distance(
        cancer: str, pairs: pd.DataFrame) -> np.ndarray:
    """Boundary-to-boundary distance for daughter pairs, from EBB&Flow
    cell polygons. Returns NaN where either daughter has no polygon.

    This is recorded for QC (e.g. checking that split daughters do sit
    adjacent post-split) and is intentionally NOT a filter on the pairs.
    """
    n = len(pairs)
    out = np.full(n, np.nan, dtype=float)
    # EBB&Flow may not expose a separate cell_boundaries shapes file; if it
    # does not, leave the column NaN rather than guessing.
    try:
        ef_gdf = _load_cell_polygons(cancer)
    except FileNotFoundError:
        return out
    geom = ef_gdf.geometry
    idx = ef_gdf.index.astype(str)
    lookup = pd.Series(np.arange(len(idx)), index=idx)
    pa = lookup.reindex(pairs['cell_id_a'].astype(str)).values
    pb = lookup.reindex(pairs['cell_id_b'].astype(str)).values
    geoms = geom.to_numpy()
    for k in range(n):
        ia, ib = pa[k], pb[k]
        if np.isnan(ia) or np.isnan(ib):
            continue
        out[k] = geoms[int(ia)].distance(geoms[int(ib)])
    return out


# =============================================================================
# Enrichment
# =============================================================================

def _enrichment_table(
        daughter_pairs: pd.DataFrame,
        null_pairs: pd.DataFrame,
        min_pair_count: int,
        cancer: str,
        method: str,
        version: Optional[str]) -> pd.DataFrame:
    """Observed/expected enrichment of daughter type-pairs against the
    touching-pair null.

    For each unordered type_pair:
        n_daughter_pairs       observed daughter-pair count
        n_touching_null        touching-null count
        touching_null_fraction n_touching_null / total touching-null pairs
        expected               total_daughter_pairs * touching_null_fraction
        log2_enrichment        log2(n_daughter_pairs / expected)
        low_count              n_daughter_pairs < min_pair_count

    The expected count uses the touching-null *fraction* for that exact
    type-pair, so a type-pair that is merely abundant because its component
    types are abundant gets a correspondingly large `expected` and a
    log2_enrichment near 0. Enrichment therefore measures structure beyond
    type abundance -- which is the whole point of the panel.
    """
    d_counts = (daughter_pairs.groupby('type_pair').size()
                .rename('n_daughter_pairs'))
    n_counts = (null_pairs.groupby('type_pair').size()
                .rename('n_touching_null'))

    total_d = int(d_counts.sum())
    total_n = int(n_counts.sum())

    all_pairs = d_counts.index.union(n_counts.index)
    tbl = pd.DataFrame(index=all_pairs)
    tbl['n_daughter_pairs'] = d_counts.reindex(all_pairs).fillna(0).astype(int)
    tbl['n_touching_null'] = n_counts.reindex(all_pairs).fillna(0).astype(int)

    if total_n > 0:
        tbl['touching_null_fraction'] = tbl['n_touching_null'] / total_n
    else:
        tbl['touching_null_fraction'] = np.nan

    tbl['expected'] = total_d * tbl['touching_null_fraction']

    # log2(observed / expected). expected == 0 (type-pair never touching in
    # the null) -> +inf if observed > 0: a daughter pair of a type-pair that
    # never co-occurs as a real contact, which is a notable result, so keep
    # it as inf rather than NaN. observed == 0 -> -inf, also kept.
    with np.errstate(divide='ignore', invalid='ignore'):
        tbl['log2_enrichment'] = np.log2(
            tbl['n_daughter_pairs'] / tbl['expected'])

    tbl['low_count'] = tbl['n_daughter_pairs'] < min_pair_count

    # Split type_pair back into its two components for convenient plotting.
    comp = tbl.index.to_series().str.split('__', n=1, expand=True)
    tbl['type_a'] = comp[0].values
    tbl['type_b'] = comp[1].values
    tbl['same_type'] = tbl['type_a'].values == tbl['type_b'].values

    tbl = tbl.reset_index().rename(columns={'index': 'type_pair'})
    tbl['cancer'] = cancer
    tbl['method'] = method
    tbl['version'] = version

    tbl = tbl.sort_values('log2_enrichment', ascending=False,
                          na_position='last').reset_index(drop=True)
    return tbl[[
        'cancer', 'method', 'version', 'type_pair', 'type_a', 'type_b',
        'same_type', 'n_daughter_pairs', 'n_touching_null',
        'touching_null_fraction', 'expected', 'log2_enrichment', 'low_count',
    ]]


# =============================================================================
# Per-type cell statistics (diagnostic)
# =============================================================================
# These per-type quantities are candidate explanatory axes for the type-pair
# enrichment ranking -- in particular for the same-type (X__X) enrichments,
# which size class alone does not order. They are NOT used in any enrichment
# computation; they exist purely so a figure script can correlate enrichment
# against them and identify which axis (if any) the ranking tracks.
#
#   mean_area          mean cell-boundary polygon area (micron^2) for cells of
#                      this type. The size axis.
#   mean_n_tx          mean transcript count per cell of this type. The
#                      transcript-density axis.
#   n_cells            number of typed null cells of this type. The abundance
#                      axis (and a noise control -- rare types have noisy
#                      enrichment estimates).
#   homotypic_fraction of the touching-null edges incident on a cell of this
#                      type, the fraction whose partner is the SAME type. A
#                      clustering / regional-density measure: a type that sits
#                      in homotypic clumps scores high. This is the axis that
#                      doubles as a test of the spatial-heterogeneity worry --
#                      if it orders the same-type ranking, the tissue-wide
#                      null is mixing dense and sparse regions and a
#                      region-local null is warranted.



# =============================================================================
# Params / cache keying
# =============================================================================

_ALL_ANALYSES = (
    'split_nbhd_pairs',
    'split_nbhd_enrichment',
)


def _nbhd_params(*,
                 min_split_fraction: float,
                 min_daughter_n_tx: int,
                 min_parent_n_tx: int,
                 min_daughters: int,
                 touch_slack: float,
                 centroid_prune_radius: float,
                 min_pair_count: int,
                 scrna_reference: str,
                 annotation_col: str,
                 reference_hash: str,
                 typing_source: str) -> dict:
    """Cache key for both neighbourhood analyses.

    Carries the four split-family thresholds (so the daughter pairs are
    keyed to the same families as the rest of the split figure), the
    touching-definition parameters, the enrichment min-count, the
    cell-typing reference / annotation column, and `typing_source` -- the
    'mm' and 'ebbflow_anchored' nulls are distinct results and must cache
    separately so the robustness panel can hold both at once.
    `centroid_prune_radius` is included only for provenance -- it cannot
    change the result, just the runtime -- but keying on it is harmless and
    makes the cache self-describing.

    `refh` is the scref reference's params-hash (from `get_reference`), so a
    change to any reference-construction parameter re-routes the cache rather
    than silently reusing a result typed by a different classifier -- the
    same convention analyses.contamination and analyses.split_cell use. `ref`
    and `annot` are kept as readable keys even though they also feed refh.
    """
    return {
        'min_sf': min_split_fraction,
        'min_d_n_tx': min_daughter_n_tx,
        'min_p_n_tx': min_parent_n_tx,
        'min_d': min_daughters,
        'touch_slack': touch_slack,
        'prune_r': centroid_prune_radius,
        'min_pair_n': min_pair_count,
        **annotation_col_param(annotation_col),
        'ref': scrna_reference,
        'refh': reference_hash,
        'typing': typing_source,
    }


# =============================================================================
# Public entry points
# =============================================================================

# All four public entry points share the same scref reference-construction
# params. They are forwarded verbatim to `get_reference`; only the resulting
# classifier (typing) is consumed here -- this module never reads markers or
# wrong-genes (its "enrichment" is the observed/expected type-pair model
# below, entirely separate). The params are threaded through purely so the
# reference identity is recorded in the cache key (refh) and so this panel can
# never silently resolve a different classifier than the contamination /
# split_cell metric panels it sits beside in the figure. Of the seven, only
# `min_scrna_cells` actually changes the typing (it sets which classes the
# classifier keeps); the rest matter only for cache-key parity.

def _resolve_reference(cancer, scrna_reference, annotation_col,
                       lfc_floor, score_quantile, max_markers, pval_cutoff,
                       min_markers_before_fallback, min_scrna_cells,
                       wrong_lfc_threshold, recompute):
    """Resolve the scref reference (cheap on a cache hit) and return
    (reference, reference_hash). Centralizes the long get_reference call so
    the four entry points stay consistent."""
    return get_reference(
        cancer, scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold, recompute=recompute)

def is_cached_neighborhood(
    cancer: str, version: str, method: str = "EBB&Flow",
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    touch_slack: float = DEFAULT_TOUCH_SLACK,
    centroid_prune_radius: float = DEFAULT_CENTROID_PRUNE_RADIUS,
    min_pair_count: int = DEFAULT_MIN_PAIR_COUNT,
    typing_source: str = 'ebbflow_anchored',
    which: str = 'enrichment',
) -> bool:
    """True iff the requested neighbourhood cache (`which` in
    {'pairs','enrichment'}) is present for this (cancer, version,
    typing_source). Pure path probe -- no compute is triggered."""
    _check_method(method)
    version = _normalize_version(method, version)
    if scrna_reference is None:
        scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = _resolve_reference(
        cancer, scrna_reference, annotation_col,
        lfc_floor, score_quantile, max_markers, pval_cutoff,
        min_markers_before_fallback, min_scrna_cells,
        wrong_lfc_threshold, False)
    params = _nbhd_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        touch_slack=touch_slack, centroid_prune_radius=centroid_prune_radius,
        min_pair_count=min_pair_count, scrna_reference=scrna_reference,
        annotation_col=annotation_col, reference_hash=reference_hash,
        typing_source=typing_source)
    analysis = ('split_nbhd_enrichment' if which == 'enrichment'
                else 'split_nbhd_pairs')
    return os.path.isfile(_cache_path(cancer, method, version, analysis, params))


def split_neighborhood_pairs(
    cancer: str,
    version: str,
    method: str = "EBB&Flow",
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    # scref reference-construction params -- forwarded to get_reference.
    # MUST match the contamination / split_cell_metrics runs so this
    # panel resolves the SAME cached reference (same classifier).
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    touch_slack: float = DEFAULT_TOUCH_SLACK,
    centroid_prune_radius: float = DEFAULT_CENTROID_PRUNE_RADIUS,
    min_pair_count: int = DEFAULT_MIN_PAIR_COUNT,
    typing_source: str = 'mm',
    recompute: bool = False,
) -> pd.DataFrame:
    """The long pair table -- daughter pairs + touching-null pairs.

    One row per unordered pair. Columns:
        cancer, method, version, pair_source, parent_cell_id,
        cell_id_a, cell_id_b, type_a, type_b, type_pair, same_type,
        boundary_distance

    `pair_source` is 'daughter' for EBB&Flow split daughter pairs and
    'touching_null' for platform-segmentation cell touching pairs. `parent_cell_id` is set
    only on daughter rows (NaN for null rows). This is the source-of-truth
    record; `split_neighborhood_enrichment` is derived from it.

    `typing_source` ('mm' | 'ebbflow_anchored') selects how the touching-null
    cells are typed -- see `_TYPING_SOURCES`. It is part of the cache key, so
    the two nulls coexist.
    """
    _check_method(method)
    version = _normalize_version(method, version)
    if scrna_reference is None:
        scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = _resolve_reference(
        cancer, scrna_reference, annotation_col,
        lfc_floor, score_quantile, max_markers, pval_cutoff,
        min_markers_before_fallback, min_scrna_cells,
        wrong_lfc_threshold, recompute)
    params = _nbhd_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        touch_slack=touch_slack,
        centroid_prune_radius=centroid_prune_radius,
        min_pair_count=min_pair_count,
        scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        reference_hash=reference_hash,
        typing_source=typing_source,
    )
    cache = _cache_path(cancer, method, version, 'split_nbhd_pairs', params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    compute_all_split_neighborhood(
        cancer=cancer, method=method, version=version,
        annotation_col=annotation_col, scrna_reference=scrna_reference,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        touch_slack=touch_slack,
        centroid_prune_radius=centroid_prune_radius,
        min_pair_count=min_pair_count,
        typing_source=typing_source,
        analyses=('split_nbhd_pairs',),
        recompute=recompute,
    )
    return pd.read_parquet(cache)


def split_neighborhood_enrichment(
    cancer: str,
    version: str,
    method: str = "EBB&Flow",
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    # scref reference-construction params -- forwarded to get_reference.
    # MUST match the contamination / split_cell_metrics runs so this
    # panel resolves the SAME cached reference (same classifier).
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    touch_slack: float = DEFAULT_TOUCH_SLACK,
    centroid_prune_radius: float = DEFAULT_CENTROID_PRUNE_RADIUS,
    min_pair_count: int = DEFAULT_MIN_PAIR_COUNT,
    typing_source: str = 'mm',
    recompute: bool = False,
) -> pd.DataFrame:
    """Figure-ready enrichment table -- one row per cell-type pair.

    Columns: cancer, method, version, type_pair, type_a, type_b,
    same_type, n_daughter_pairs, n_touching_null, touching_null_fraction,
    expected, log2_enrichment, low_count.

    log2_enrichment >> 0 means that type-pair is over-represented among
    EBB&Flow splits relative to how often such a contact occurs among
    genuinely-touching platform-segmentation cells.

    `typing_source` ('mm' | 'ebbflow_anchored') selects how the touching-null
    cells are typed -- see `_TYPING_SOURCES`. It is part of the cache key, so
    both nulls coexist; the robustness panel in figure_2.py compares the two.
    """
    _check_method(method)
    version = _normalize_version(method, version)
    if scrna_reference is None:
        scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = _resolve_reference(
        cancer, scrna_reference, annotation_col,
        lfc_floor, score_quantile, max_markers, pval_cutoff,
        min_markers_before_fallback, min_scrna_cells,
        wrong_lfc_threshold, recompute)
    params = _nbhd_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        touch_slack=touch_slack,
        centroid_prune_radius=centroid_prune_radius,
        min_pair_count=min_pair_count,
        scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        reference_hash=reference_hash,
        typing_source=typing_source,
    )
    cache = _cache_path(cancer, method, version,
                        'split_nbhd_enrichment', params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    compute_all_split_neighborhood(
        cancer=cancer, method=method, version=version,
        annotation_col=annotation_col, scrna_reference=scrna_reference,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        touch_slack=touch_slack,
        centroid_prune_radius=centroid_prune_radius,
        min_pair_count=min_pair_count,
        typing_source=typing_source,
        analyses=('split_nbhd_enrichment',),
        recompute=recompute,
    )
    return pd.read_parquet(cache)


# =============================================================================
# Combined precompute
# =============================================================================

def compute_all_split_neighborhood(
    cancer: str,
    version: str,
    method: str = "EBB&Flow",
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    # scref reference-construction params -- forwarded to get_reference.
    # MUST match the contamination / split_cell_metrics runs so this
    # panel resolves the SAME cached reference (same classifier).
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    touch_slack: float = DEFAULT_TOUCH_SLACK,
    centroid_prune_radius: float = DEFAULT_CENTROID_PRUNE_RADIUS,
    min_pair_count: int = DEFAULT_MIN_PAIR_COUNT,
    typing_source: str = 'mm',
    analyses: Iterable[str] = _ALL_ANALYSES,
    recompute: bool = False,
) -> dict:
    """Compute (and cache) the neighbourhood pair table and/or the
    enrichment table in one pass.

    The enrichment table is derived from the pair table, so when either is
    requested the pairs are built; the pair parquet is written whenever
    'split_nbhd_pairs' is in `analyses`. Heavy shared work -- polygon load,
    touching-pair enumeration, null cell typing -- happens exactly once.

    `typing_source` ('mm' | 'ebbflow_anchored') selects how the touching-null
    cells are typed; see `_TYPING_SOURCES`. The two are distinct cached
    results.
    """
    _check_method(method)
    version = _normalize_version(method, version)
    if scrna_reference is None:
        scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    analyses = tuple(analyses)
    for a in analyses:
        if a not in _ALL_ANALYSES:
            raise ValueError(f"Unknown analysis {a!r}; "
                             f"valid: {_ALL_ANALYSES}")
    if typing_source not in _TYPING_SOURCES:
        raise ValueError(f"typing_source must be one of {_TYPING_SOURCES}, "
                         f"got {typing_source!r}")

    reference, reference_hash = _resolve_reference(
        cancer, scrna_reference, annotation_col,
        lfc_floor, score_quantile, max_markers, pval_cutoff,
        min_markers_before_fallback, min_scrna_cells,
        wrong_lfc_threshold, recompute)
    params = _nbhd_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        touch_slack=touch_slack,
        centroid_prune_radius=centroid_prune_radius,
        min_pair_count=min_pair_count,
        scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        reference_hash=reference_hash,
        typing_source=typing_source,
    )
    pairs_cache = _cache_path(cancer, method, version,
                              'split_nbhd_pairs', params)
    enrich_cache = _cache_path(cancer, method, version,
                               'split_nbhd_enrichment', params)

    need_pairs = ('split_nbhd_pairs' in analyses) and (
        recompute or not os.path.isfile(pairs_cache))
    need_enrich = ('split_nbhd_enrichment' in analyses) and (
        recompute or not os.path.isfile(enrich_cache))

    out: dict = {}
    if not (need_pairs or need_enrich):
        if 'split_nbhd_pairs' in analyses:
            out['split_nbhd_pairs'] = pd.read_parquet(pairs_cache)
        if 'split_nbhd_enrichment' in analyses:
            out['split_nbhd_enrichment'] = pd.read_parquet(enrich_cache)
        return out

    # The enrichment table is derived from the pair table; if we need
    # either, we must build the pairs.
    _todo = [a for a, n in (('split_nbhd_pairs', need_pairs),
                            ('split_nbhd_enrichment', need_enrich)) if n]
    print(f"[split_neighborhood] computing {cancer}/{method}/"
          f"{version}: {_todo}", file=sys.stderr)

    # ---- Split families (cached by the sibling module) ----
    families = split_cell_families(
        cancer=cancer, version=version, method=method,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        recompute=False,
    )

    # ---- platform-segmentation cell polygons + touching-pair null ----
    gdf = _load_cell_polygons(cancer)
    null_pairs = _touching_pairs(
        gdf, touch_slack=touch_slack,
        centroid_prune_radius=centroid_prune_radius)

    # ---- Type the platform-segmentation null cells (typing_source selects how) ----
    if len(null_pairs) == 0:
        raise RuntimeError(
            f"[split_neighborhood] {cancer}: the touching-pair null "
            f"is empty at touch_slack={touch_slack}. 'Touching' is tested as "
            f"boundary distance < touch_slack, so touch_slack must be > 0 "
            f"(a pair of abutting polygons has distance exactly 0). Use a "
            f"small positive slack, e.g. 0.25-1.0 microns.")
    null_ids = np.unique(np.concatenate([
        null_pairs['cell_id_a'].to_numpy(dtype=str),
        null_pairs['cell_id_b'].to_numpy(dtype=str),
    ]))
    mm_types = _type_null_cells(
        cancer=cancer, method=method, version=version,
        classifier=reference.classifier,
        cell_ids_needed=null_ids, typing_source=typing_source)

    null_pairs = null_pairs.copy()
    null_pairs['type_a'] = null_pairs['cell_id_a'].map(mm_types)
    null_pairs['type_b'] = null_pairs['cell_id_b'].map(mm_types)
    # Drop pairs where either cell could not be typed (cell absent from the
    # platform-segmentation adata, or excluded class) -- an untyped cell can't enter the
    # type-pair marginal model.
    n_before = len(null_pairs)
    null_pairs = null_pairs.dropna(subset=['type_a', 'type_b'])
    if len(null_pairs) < n_before:
        print(f"[split_neighborhood] {cancer}: dropped "
              f"{n_before - len(null_pairs)}/{n_before} touching-null pairs "
              f"with an untyped cell.", file=sys.stderr)
    null_pairs['type_pair'] = _type_pair_key(null_pairs['type_a'].values,
                                             null_pairs['type_b'].values)
    null_pairs['same_type'] = (
        null_pairs['type_a'].values == null_pairs['type_b'].values)
    null_pairs['pair_source'] = 'touching_null'
    null_pairs['parent_cell_id'] = np.nan

    # ---- EBB&Flow split daughter pairs ----
    d_pairs = _daughter_pairs(
        cancer=cancer, method=method, version=version,
        families=families, gdf=gdf,
        classifier=reference.classifier,
        touch_slack=touch_slack,
        centroid_prune_radius=centroid_prune_radius)
    n_d_before = len(d_pairs)
    d_pairs = d_pairs.dropna(subset=['type_a', 'type_b'])
    if len(d_pairs) < n_d_before:
        print(f"[split_neighborhood] {cancer}: dropped "
              f"{n_d_before - len(d_pairs)}/{n_d_before} daughter pairs with "
              f"an untyped daughter.", file=sys.stderr)
    d_pairs = d_pairs.copy()
    d_pairs['pair_source'] = 'daughter'

    # ---- Assemble the long pair table ----
    cols = ['cancer', 'method', 'version', 'pair_source', 'parent_cell_id',
            'cell_id_a', 'cell_id_b', 'type_a', 'type_b', 'type_pair',
            'same_type', 'boundary_distance']
    for df in (d_pairs, null_pairs):
        df['cancer'] = cancer
        df['method'] = method
        df['version'] = version
    pair_table = pd.concat(
        [d_pairs.reindex(columns=cols), null_pairs.reindex(columns=cols)],
        ignore_index=True)

    if need_pairs or 'split_nbhd_pairs' in analyses:
        pair_table.to_parquet(pairs_cache, index=False)
    out['split_nbhd_pairs'] = pair_table

    # ---- Enrichment table ----
    enrich = _enrichment_table(
        daughter_pairs=d_pairs, null_pairs=null_pairs,
        min_pair_count=min_pair_count,
        cancer=cancer, method=method, version=version)
    if need_enrich or 'split_nbhd_enrichment' in analyses:
        enrich.to_parquet(enrich_cache, index=False)
    out['split_nbhd_enrichment'] = enrich

    return out


# =============================================================================
# CLI (mirrors analyses.split_cell worker-sharding pattern)
# =============================================================================
