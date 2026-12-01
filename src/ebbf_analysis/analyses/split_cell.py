"""
Split-cell analyses for EBB&Flow daughter-cell evaluation.

EBB&Flow splits platform-segmentation cells (the "parents") into multiple
daughter cells when the flow-matching model identifies multiple latent cells
inside a single platform-segmentation cell (Fig. 3). This
module evaluates whether the daughter cells are genuinely cleaner /
more cell-type-coherent than the alternatives.

A split family is defined transcript-level (not by `cell_category`):
a platform-segmentation parent cell is "split" when EBB&Flow partitions it into >=
`min_daughters` daughters where each daughter:
  - captures >= `min_split_fraction` of the platform-segmentation parent's tx, and
  - has >= `min_daughter_n_tx` total tx in its own assignment,
and the platform-segmentation parent itself has >= `min_parent_n_tx` total tx. A daughter
counts only if it is part of an actual split of THIS parent: either a
de novo cell, or the EBB&Flow cell anchored on the parent's own
nucleus. Cells anchored on a different nucleus are transcript
reassignment, not splitting, and are excluded. Families where the platform-segmentation
parent has no self-anchored EBB&Flow daughter are still admitted as
long as >= `min_daughters` de novo daughters carry the split; the
`has_anchored_sibling` annotation flags whether the parent's own
anchored cell survived. See `_split_families` for the precise schema.

For every parent cell that EBB&Flow split, we evaluate three per-cell
metrics on five variants of the cell's transcripts:

    variant            What it is
    -----------------  ----------------------------------------------------
    daughter           The daughter cell as EBB&Flow assigned its tx
    daughter_perm_*    Daughters with tx permuted WITHIN the split family
                        (preserves per-daughter n_tx; null for "splitting
                        outright"). Stored as per-cell mean/std over
                        `n_permutations` draws.
    sum_of_daughters   One pseudo-cell per family: sum of all daughters'
                        expression vectors. Approximates "what the parent
                        would look like if EBB&Flow hadn't split".
    mm_parent          The actual platform-segmentation cell with the same
                        parent_cell_id. The measured "before-splitting" cell,
                        not a reconstruction.

Three metrics per (cell, variant):

    1. entropy          Shannon entropy of the scref classifier's
                         predict_proba over harmonized cell types. Low
                         entropy ⇒ confident assignment ⇒ "looks like one
                         cell type" (Fig. 3a). Expected ordering:
                         daughter < sum_of_daughters ≈ mm_parent <
                         daughter_perm.
    2. enrichment       Per-cell wrong_tx / total_tx, with wrong_tx defined
                         against the cell's own predicted_annotation.
                         Definitionally identical to the per-cell quantity
                         that `analyses.contamination._enrichment_rows`
                         aggregates.
    3. ratio            Per-cell wrong_tx / marker_tx, same definition as
                         `analyses.contamination._ratio_rows`. Returned as
                         NaN for cells with marker_tx == 0.

And, separately, area / aspect-ratio statistics for the *parent* cells —
stratified by whether EBB&Flow split them. These come from the platform-segmentation
nucleus and (where available) cell-boundary polygons, and
are returned at per-cell granularity:

    parent_area(cancer, version, ...)

Returns a DataFrame with one row per platform-segmentation cell, columns: cell_id,
is_split, has_anchored_sibling, n_daughters_for_parent, nucleus_area,
nucleus_aspect_ratio, cell_boundary_area, cell_boundary_aspect_ratio.
The boundary columns are NaN for cancers without a cell_boundaries
shapes file (currently the cosmx panel).

Entry points
------------
    split_cell_families(cancer, version, ...)
    split_cell_entropy(cancer, version, ...)
    split_cell_enrichment(cancer, version, ...)
    split_cell_marker_ratio(cancer, version, ...)
    split_cell_parent_geometry(cancer, version, ...)
    compute_all_split_metrics(cancer, version, ...)

`split_cell_families` exposes the raw split-family table itself — one
row per qualifying daughter, the canonical `_split_families` schema
(including the daughter's native EBB&Flow `cell_id`, which the metrics
parquet drops in favour of the synthetic `{parent}__daughter__{id}`
index). It is the source-of-truth membership record; the metrics and
geometry analyses are derived products keyed on the same split-family
definition.

Cache layout mirrors analyses.contamination: per-(cancer, EBB&Flow,
version) cache folder, one parquet per analysis, parameters encoded in
the filename via `_params_to_suffix`. Split-definition thresholds
(`min_split_fraction`, `min_daughter_n_tx`, `min_parent_n_tx`,
`min_daughters`) participate in cache keys, so changing them produces
a separate cache. The metric parquets are in long format with columns
(parent_cell_id, daughter_id, variant, ...) plus per-daughter split
annotations (split_fraction, is_anchored, has_anchored_sibling, ...)
on the `daughter` variant.

This module is EBB&Flow-only: the "split" concept is method-specific
and the comparisons against platform segmentation are baked into the schema. Method/version
handling is preserved for symmetry with analyses.contamination but
`method` defaults to 'EBB&Flow' and is rejected otherwise.
"""

from __future__ import annotations

import os
from typing import Optional, Iterable
import sys

import numpy as np
import pandas as pd
import polars as pl
import shapely
import geopandas as gpd
from scipy import sparse
from scipy.sparse import issparse, csr_matrix
from scipy.stats import entropy as scipy_entropy
from anndata import AnnData

from ebbf_analysis.io import (load_adata, load_tx_lazyframe)
from ebbf_analysis.references import (load_scrna_adata, common_genes as _shared_common_genes, resolve_scrna_reference)
from ebbf_analysis.registry import normalize_version as _shared_normalize_version
from ebbf_analysis.cache import (cache_path as _shared_cache_path_fn, annotation_col_param)
from ebbf_analysis.references.build import (DEFAULT_LFC_FLOOR, DEFAULT_SCORE_Q, DEFAULT_MAX_MARKERS, DEFAULT_WRONG_LFC)
from ebbf_analysis.references import (get_reference)
from ebbf_analysis.cells import ANCHORED_LABELS as _ANCHORED_LABEL_SET
from ebbf_analysis.cells import is_anchored as _is_anchored
_ANCHORED_LABELS = sorted(_ANCHORED_LABEL_SET)
from ebbf_analysis import io as _io


# =============================================================================
# Method / version handling
# =============================================================================
# This module is EBB&Flow-only; everything is keyed on (cancer, version).
# We keep `method` in the public signatures for symmetry with
# analyses.contamination (and to share the same cache_path helper), but
# reject anything other than 'EBB&Flow' / 'EBB&Flow (cross)'.

_SUPPORTED_METHODS = {"EBB&Flow", "EBB&Flow (cross)"}


def _check_method(method: str) -> None:
    if method not in _SUPPORTED_METHODS:
        raise ValueError(
            f"analyses.split_cell is EBB&Flow-only; got method={method!r}. "
            f"Supported: {sorted(_SUPPORTED_METHODS)}.")


def _normalize_version(method: str, version: Optional[str]) -> Optional[str]:
    return _shared_normalize_version(method, version)


# =============================================================================
# Defaults
# =============================================================================
DEFAULT_N_PERMUTATIONS = 100
DEFAULT_PERM_SEED      = 100

# Split-definition thresholds. A split family is a platform-segmentation cell partitioned by
# EBB&Flow into >= MIN_DAUGHTERS daughters, where each daughter captures
# >= MIN_SPLIT_FRACTION of the parent's tx AND has >= MIN_DAUGHTER_N_TX tx
# in its own assignment. The parent must have >= MIN_PARENT_N_TX total tx.
# Daughters are treated symmetrically — `nucleus_anchored` and
# non-original ('split'/'denovo') daughters use the same filters. The
# original may be missing entirely if >=2 non-original daughters carry the
# split (tracked via `has_anchored_sibling`).
DEFAULT_MIN_SPLIT_FRACTION   = 0.30
DEFAULT_MIN_DAUGHTER_N_TX    = 50
DEFAULT_MIN_PARENT_N_TX      = 50
DEFAULT_MIN_DAUGHTERS        = 2


# =============================================================================
# Internal utilities
# =============================================================================

def _cache_path(cancer: str, method: str, version: Optional[str],
                 analysis: str, params: dict) -> str:
    return _shared_cache_path_fn(cancer, method, version, analysis, params)


def _common_genes(scrna_adata: AnnData, spatial_adata: AnnData) -> np.ndarray:
    return _shared_common_genes(scrna_adata, spatial_adata)


# =============================================================================
# Variant construction
# =============================================================================
# Build the five per-family variants on a single set of common genes so
# every metric sees identical gene columns regardless of variant.
#
# All variants are returned as AnnData objects whose obs index is
# `{parent_cell_id}__{variant}__{daughter_id}` (daughter_id == "0" for
# the family-level variants sum_of_daughters / mm_parent). This keeps the
# per-cell results addressable across variants by a single key.


def _split_families(cancer: str,
                     flow_adata: AnnData,
                     lf: pl.LazyFrame,
                     min_split_fraction: float,
                     min_daughter_n_tx: int,
                     min_parent_n_tx: int,
                     min_daughters: int,
                     exclude_noise: bool = True) -> pd.DataFrame:
    """Return a DataFrame with one row per daughter cell in a split family.

    Columns: cell_id (the daughter's row index in flow_adata), parent_cell_id
    (platform-segmentation cell id), daughter_id (0..n-1 within a family, deterministic by sort),
    n_tx (daughter's total tx in flow_adata.obs), n_tx_edge (tx going from
    THIS parent to THIS daughter), n_tx_parent (parent's total tx in the
    lazyframe, post-noise-filter), split_fraction (n_tx_edge / n_tx_parent),
    is_anchored (cell_category == 'nucleus_anchored'), has_anchored_sibling (any
    daughter of this parent is anchored).

    A split family is a platform-segmentation parent that EBB&Flow partitions into
    >= `min_daughters` daughters where each daughter:
      - captures >= min_split_fraction of the parent's tx (split_fraction),
      - has >= min_daughter_n_tx total tx in flow_adata.obs.n_tx,
    AND the parent itself has >= min_parent_n_tx total tx (lazyframe).

    Splitting parent A is defined narrowly as partitioning A's transcripts
    among (1) the EBB&Flow cell anchored on A's OWN nucleus and (2) one or
    more de novo cells. A daughter is therefore admissible iff it is not
    nucleus-anchored, OR it is A's self-anchored cell (nucleus_anchored AND
    cell_id == parent_cell_id, since an anchored EBB&Flow cell carries its
    source platform-segmentation nucleus id as ef_cell_id). Daughters anchored on a DIFFERENT
    nucleus are reassignment, not splitting, and are excluded before the
    min_daughters count and the has_anchored_sibling annotation. Consequently
    every anchored daughter that survives is self-anchored, so is_anchored and
    has_anchored_sibling refer specifically to A's own anchored cell.
    """
    obs = flow_adata.obs
    if 'cell_category' not in obs.columns:
        raise ValueError(
            "EBB&Flow adata.obs missing 'cell_category' column; cannot "
            "build split families.")
    if 'n_tx' not in obs.columns:
        raise ValueError(
            "EBB&Flow adata.obs missing 'n_tx' column; cannot apply "
            "min_daughter_n_tx.")

    # ---- Edge counts (platform-segmentation parent -> EBB&Flow daughter) from lazyframe ----
    # EBB&Flow's lazyframe carries its own `cell_id` column, but that is
    # NOT the platform-segmentation cell assignment — it is an EBB&Flow-internal
    # identifier. To recover the true platform-segmentation parent for each transcript, we
    # drop EBB&Flow's `cell_id` and join platform segmentation's transcript
    # lazyframe in on `transcript_id` (the canonical per-transcript join
    # key in our Xenium/CosMx data). The platform-segmentation lazyframe's `cell_id` is the
    # platform-segmentation cell assignment we actually want.
    tx = lf.drop("cell_id")
    if exclude_noise:
        tx = tx.filter(~pl.col("is_noise"))
    mm_lf = load_tx_lazyframe(
        cancer=cancer, method="MM Segmentation", version=None
    ).select(["transcript_id", "cell_id"])
    tx = tx.join(mm_lf, on="transcript_id", how="left")

    tx_assigned = tx.filter(
        pl.col("cell_id").is_not_null()
        & (pl.col("cell_id") != "")
        & pl.col("ef_cell_id").is_not_null()
        & (pl.col("ef_cell_id") != "")
    )
    edges = (
        tx_assigned.group_by(["cell_id", "ef_cell_id"])
        .agg(pl.len().alias("n_tx_edge"))
        .rename({"cell_id": "parent_cell_id", "ef_cell_id": "cell_id"})
        .collect()
    )

    # ---- Parent totals (denominator for split_fraction) ----
    # Computed on the same noise-filtered, platform-segmentation-joined stream as the edge
    # counts so the numerator (n_tx_edge) and denominator (n_tx_parent)
    # are drawn from the same transcript population. Filtering edges and
    # totals from different streams could yield split_fraction > 1.
    parent_totals = (
        tx.filter(pl.col("cell_id").is_not_null() & (pl.col("cell_id") != ""))
        .group_by("cell_id")
        .agg(pl.len().alias("n_tx_parent"))
        .rename({"cell_id": "parent_cell_id"})
        .collect()
    )

    edges = edges.join(parent_totals, on="parent_cell_id", how="left")
    edges = edges.with_columns(
        (pl.col("n_tx_edge") / pl.col("n_tx_parent")).alias("split_fraction"),
    )

    # ---- Attach daughter cell_category and n_tx from flow_adata.obs ----
    # Stringify the index defensively; some EBB&Flow adatas store the index
    # named 'cell_id' and as a Categorical.
    obs_for_join = obs[["cell_category", "n_tx"]].copy()
    obs_for_join.index = obs_for_join.index.astype(str).rename(None)
    obs_for_join = obs_for_join.reset_index().rename(columns={
        "index": "cell_id",
        "n_tx": "daughter_n_tx",
    })
    obs_lookup = pl.from_pandas(obs_for_join)
    # Coerce edge cell_id to str just in case (lazyframe schema says String,
    # but cheap to be defensive).
    edges = edges.with_columns(pl.col("cell_id").cast(pl.Utf8)).join(
        obs_lookup, on="cell_id", how="left"
    )

    # ---- Per-daughter + per-parent filters ----
    edges = edges.filter(
        (pl.col("split_fraction") >= min_split_fraction)
        & (pl.col("daughter_n_tx") >= min_daughter_n_tx)
        & (pl.col("n_tx_parent") >= min_parent_n_tx)
        & pl.col("cell_category").is_not_null()
    )

    # ---- Split-admissibility filter: keep only cases (1) and (4) ----
    # A "split of parent A" means A's transcripts are partitioned among
    # (1) the cell anchored on A's OWN nucleus, and (4) one or more de novo
    # cells. EBB&Flow can also (2) reassign A's tx to a cell anchored on a
    # DIFFERENT nucleus; such a daughter has cell_category == 'nucleus_anchored'
    # but cell_id != parent_cell_id, because an anchored EBB&Flow cell
    # carries its source platform-segmentation nucleus id as its own ef_cell_id. Reassignment
    # to a foreign nucleus is not a split and must be excluded BEFORE the
    # min_daughters count and the has_anchored_sibling annotation, so a
    # case-(2) cell can neither pad the daughter count nor falsely flag an
    # anchored sibling.
    #
    # is_denovo covers every category but nucleus_anchored (denovo and fragment).
    is_denovo = ~pl.col("cell_category").cast(pl.Utf8).is_in(_ANCHORED_LABELS)
    is_self_anchor = (
        (pl.col("cell_category").cast(pl.Utf8).is_in(_ANCHORED_LABELS))
        & (pl.col("cell_id") == pl.col("parent_cell_id"))
    )
    edges = edges.filter(is_denovo | is_self_anchor)

    # ---- Per-parent count filter: require >= min_daughters qualifying ----
    n_per_parent = edges.group_by("parent_cell_id").agg(
        pl.len().alias("n_daughters_for_parent")
    )
    edges = edges.join(n_per_parent, on="parent_cell_id", how="left").filter(
        pl.col("n_daughters_for_parent") >= min_daughters
    )

    # ---- has_anchored_sibling per parent ----
    has_anchored = edges.group_by("parent_cell_id").agg(
        (pl.col("cell_category").cast(pl.Utf8).is_in(_ANCHORED_LABELS)).any().alias(
            "has_anchored_sibling"
        )
    )
    edges = edges.join(has_anchored, on="parent_cell_id", how="left")

    if edges.height == 0:
        # Empty families with the canonical schema so callers don't crash.
        return pd.DataFrame({
            "cell_id":              pd.Series(dtype=str),
            "parent_cell_id":       pd.Series(dtype=str),
            "daughter_id":          pd.Series(dtype=int),
            "n_tx":                 pd.Series(dtype=float),
            "n_tx_edge":            pd.Series(dtype=float),
            "n_tx_parent":          pd.Series(dtype=float),
            "split_fraction":       pd.Series(dtype=float),
            "cell_category":        pd.Series(dtype=str),
            "is_anchored":          pd.Series(dtype=bool),
            "has_anchored_sibling": pd.Series(dtype=bool),
        })

    # ---- Convert to pandas and assign deterministic daughter_id within parent ----
    families = edges.to_pandas()
    families["parent_cell_id"] = families["parent_cell_id"].astype(str)
    families["cell_id"] = families["cell_id"].astype(str)
    families["is_anchored"] = _is_anchored(families["cell_category"])
    families["n_tx"] = families["daughter_n_tx"].astype(float)
    families["n_tx_edge"] = families["n_tx_edge"].astype(float)
    families["n_tx_parent"] = families["n_tx_parent"].astype(float)
    families["split_fraction"] = families["split_fraction"].astype(float)

    families = families.sort_values(["parent_cell_id", "cell_id"]).reset_index(drop=True)
    families["daughter_id"] = (
        families.groupby("parent_cell_id").cumcount().astype(int)
    )

    return families[[
        "cell_id", "parent_cell_id", "daughter_id", "n_tx",
        "n_tx_edge", "n_tx_parent", "split_fraction",
        "cell_category", "is_anchored", "has_anchored_sibling",
    ]]


def _make_daughter_adata(flow_adata: AnnData,
                          families: pd.DataFrame) -> AnnData:
    """Daughter variant: each daughter cell as EBB&Flow assigned its tx."""
    sub = flow_adata[families['cell_id'].values, :].copy()
    sub.obs = sub.obs.reset_index(drop=True)
    sub.obs['parent_cell_id'] = families['parent_cell_id'].values
    sub.obs['daughter_id'] = families['daughter_id'].values
    sub.obs['variant'] = 'daughter'
    sub.obs['n_tx'] = families['n_tx'].values
    # Per-daughter split annotations from the new family builder.
    for col in ('n_tx_edge', 'n_tx_parent', 'split_fraction',
                'cell_category', 'is_anchored', 'has_anchored_sibling'):
        if col in families.columns:
            sub.obs[col] = families[col].values
    sub.obs.index = [
        f"{p}__daughter__{d}"
        for p, d in zip(families['parent_cell_id'].values,
                          families['daughter_id'].values)
    ]
    return sub


def _make_sum_of_daughters_adata(flow_adata: AnnData,
                                   families: pd.DataFrame) -> AnnData:
    """sum_of_daughters variant: one pseudo-cell per family, expression
    summed across all daughters. Approximates the platform-segmentation parent via daughter
    reconstruction (as opposed to actually loading platform segmentation, which is
    `_make_mm_parent_adata`).
    """
    # Index into flow_adata by daughter cell_id, group rows by parent.
    X = flow_adata[families['cell_id'].values, :].X
    if not issparse(X):
        X = csr_matrix(X)
    parent_codes, parent_uniques = pd.factorize(
        families['parent_cell_id'].values, sort=True)
    n_parents = len(parent_uniques)
    # Build (n_parents x n_daughters_total) indicator matrix and multiply.
    n_daughters = X.shape[0]
    rows = parent_codes
    cols = np.arange(n_daughters)
    data = np.ones(n_daughters, dtype=np.float32)
    aggregator = csr_matrix(
        (data, (rows, cols)),
        shape=(n_parents, n_daughters),
    )
    X_sum = aggregator @ X  # (n_parents x n_genes)

    # Per-family n_tx and daughter count
    n_tx_per_family = (
        families.groupby('parent_cell_id', sort=True)['n_tx'].sum().values
    )
    n_daughters_per_family = (
        families.groupby('parent_cell_id', sort=True)
                .size().values.astype(int)
    )

    obs = pd.DataFrame({
        'parent_cell_id': parent_uniques,
        'daughter_id': 0,  # family-level pseudo-cell
        'variant': 'sum_of_daughters',
        'n_tx': n_tx_per_family,
        'n_daughters_in_family': n_daughters_per_family,
    })
    obs.index = [f"{p}__sum_of_daughters__0" for p in parent_uniques]
    return AnnData(X=X_sum, obs=obs, var=flow_adata.var.copy())


def _make_mm_parent_adata(cancer: str,
                           method: str,
                           version: Optional[str],
                           families: pd.DataFrame,
                           common: np.ndarray) -> AnnData:
    """mm_parent variant: load platform-segmentation adata and select the cells
    whose row index appears as a parent_cell_id in `families`.

    Restricts to genes in `common` so the matrix aligns with the other
    variants. Parents that aren't in the platform-segmentation adata (shouldn't happen, but
    can if platform segmentation dropped low-quality cells) are excluded with a warning.

    Returns an adata whose obs index is in the canonical
    `{parent_id}__mm_parent__0` form, with rows in sorted-parent order
    so downstream concatenation across variants is deterministic.
    """
    _ = version  # Platform segmentation is single-version; version is ignored.
    mm_adata = load_adata(cancer=cancer, method='MM Segmentation',
                            version=None)
    # Common-gene alignment: subset to `common` so columns match the
    # EBB&Flow adata exactly (a precondition for the metric row-builders
    # that index by adata.var_names.get_loc).
    mm_adata = mm_adata[:, common].copy()

    parent_ids = (
        families['parent_cell_id'].drop_duplicates().sort_values()
                .astype(str).values
    )
    # Map parent_id -> positional index in mm_adata via the index. Stringify
    # both sides to be defensive about dtype mismatches between EBB&Flow's
    # parent_cell_id (typically object/str) and mm_adata.obs.index.
    mm_index = mm_adata.obs.index.astype(str)
    pos_lookup = pd.Series(np.arange(len(mm_index)), index=mm_index)
    pos = pos_lookup.reindex(parent_ids).values  # NaN where missing
    in_mm = ~pd.isna(pos)
    missing = int((~in_mm).sum())
    if missing > 0:
        print(f"[split_cell] {cancer}/{method}/{version}: "
              f"{missing}/{len(parent_ids)} split parent_cell_ids not "
              f"found in MM Segmentation adata; dropped.",
              file=sys.stderr)
    parent_ids_keep = parent_ids[in_mm]
    pos_keep = pos[in_mm].astype(int)

    # Positional subset preserves row order from `parent_ids_keep` (which
    # is sorted), giving deterministic concatenation order.
    sub = mm_adata[pos_keep, :].copy()

    n_tx_recomputed = (
        np.asarray(sub.X.sum(axis=1)).flatten()
        if issparse(sub.X) else sub.X.sum(axis=1)
    )

    obs = pd.DataFrame({
        'parent_cell_id': parent_ids_keep,
        'daughter_id': 0,  # family-level
        'variant': 'mm_parent',
        'n_tx': n_tx_recomputed.astype(float),
    })
    obs.index = [f"{p}__mm_parent__0" for p in parent_ids_keep]
    sub.obs = obs
    return sub


# =============================================================================
# Within-family permutation sampler
# =============================================================================
# A stratified sampler restricted to the within-family case. Permutes transcript assignments among
# the daughters of a single parent while preserving per-daughter n_tx —
# the null distribution for "if splits were random within the family".

class _WithinFamilyPermSampler:
    """Permute transcript→daughter assignments within each split family.

    Each call to `.sample()` returns a sparse CSR matrix of the same shape
    as the input daughter matrix, with row sums preserved per family (so
    every daughter still has the same n_tx) but the actual gene tokens
    rerouted to different daughters of the same parent.

    Construction is O(total_tx) — done once. Each sample is O(total_tx).
    """

    def __init__(self,
                  daughter_X: sparse.spmatrix,
                  parent_codes: np.ndarray,
                  seed: int):
        self.rng = np.random.default_rng(seed)
        self.shape = daughter_X.shape

        X_coo = daughter_X.tocoo()
        counts = X_coo.data.astype(int)
        rows_expanded = np.repeat(X_coo.row, counts)
        cols_expanded = np.repeat(X_coo.col, counts)
        token_groups = parent_codes[rows_expanded]

        # Sort by group so each family's tokens are contiguous.
        sort_order = np.argsort(token_groups, kind='stable')
        self._rows = rows_expanded[sort_order]
        self._cols = cols_expanded[sort_order]
        sorted_groups = token_groups[sort_order]

        diffs = np.where(np.diff(sorted_groups) != 0)[0] + 1
        boundaries = [0] + diffs.tolist() + [len(sorted_groups)]
        # Skip singleton families: shuffling a single daughter's tx does
        # nothing (every token already belongs to the only daughter), but
        # iterating over the slices is harmless. Keep them.
        self._slices = [slice(boundaries[i], boundaries[i+1])
                          for i in range(len(boundaries)-1)]
        self._ones = np.ones(len(self._rows), dtype=np.uint32)

    def sample(self) -> sparse.csr_matrix:
        # Shuffle the (token -> daughter row) assignments within each
        # family. Note: we shuffle `self._rows` (which encodes the
        # daughter-of-origin for each token), not `_cols` (the gene
        # identity) — preserving per-daughter n_tx requires keeping the
        # rows within their family but permuting which token within the
        # family lands on which daughter.
        rows_shuffled = self._rows.copy()
        for sl in self._slices:
            self.rng.shuffle(rows_shuffled[sl])
        return sparse.coo_matrix(
            (self._ones, (rows_shuffled, self._cols)),
            shape=self.shape,
        ).tocsr()


# =============================================================================
# Per-cell metric kernels
# =============================================================================
# These are deliberately tiny and operate on (X, predicted_types) inputs
# rather than full AnnData objects, so they're trivially reusable across
# variants and permutation draws. They return per-cell vectors.



def _per_cell_predicted_annotation(adata: AnnData, classifier) -> np.ndarray:
    """Predicted cell-type labels (argmax over classifier classes), per cell.

    Returns a string array aligned to adata.obs_names.
    """
    pred, _ = _per_cell_predict_and_entropy(adata, classifier)
    return pred


def _per_cell_predict_and_entropy(adata: AnnData,
                                    classifier) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass predict_proba over the scref classifier, returning
    (modal_label, entropy) per cell. Shares the (normalize + scale +
    predict_proba) cost between the entropy and argmax outputs, which is the
    hot loop body in `_rows_for_permutations`.

    `classifier` is a `scref.CellTypeClassifier` (the reference's classifier);
    its `predict_proba` applies the same normalize -> scale pipeline the
    reference was fit with, so typing here matches every other scref-typed
    panel in the pipeline.
    """
    probs = classifier.predict_proba(adata)
    predicted = np.asarray(classifier.classes_)[probs.argmax(axis=1)]
    ent = scipy_entropy(probs, axis=-1)
    return predicted, ent


def _per_cell_enrichment_and_ratio(
        adata: AnnData,
        predicted: np.ndarray,
        markers: dict,
        wrong: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                np.ndarray, np.ndarray]:
    """Per-cell wrong_tx, marker_tx, total_tx, and the derived enrichment
    and ratio metrics in one pass.

    Returns (wrong_tx, marker_tx, total_tx, enrichment, ratio), each a
    (n_cells,) float array.

    `wrong_tx` is the sum of tx in `wrong[predicted[i]]` for each cell i,
    and analogously for `marker_tx`. `total_tx` is the row sum of adata.X.
    Cells whose predicted_annotation isn't a key in `markers` / `wrong`
    (i.e. classes excluded by `min_scrna_cells`) get NaN in the
    corresponding column; `total_tx` is always populated.

    Derived metrics:
        enrichment = wrong_tx / total_tx            (NaN if total_tx == 0)
        ratio      = wrong_tx / marker_tx           (NaN if marker_tx == 0)
    Matches the per-cell definitions used in
    `analyses.contamination._enrichment_rows` and `_ratio_rows`.
    """
    X = adata.X
    if not issparse(X):
        X = csr_matrix(X)
    X = X.tocsr()

    var_names = list(adata.var_names)
    var_to_col = {g: i for i, g in enumerate(var_names)}
    var_names_set = set(var_names)

    # Per-cell total tx (row sums) — needed for enrichment regardless of
    # whether the cell's type has markers/wrong-genes.
    total_tx = np.asarray(X.sum(axis=1)).flatten().astype(float)

    n = X.shape[0]
    wrong_tx = np.full(n, np.nan)
    marker_tx = np.full(n, np.nan)

    # Group cells by predicted type to vectorize the gene-subset sums.
    # Cells whose type is not a key in `markers` (or `wrong`) stay NaN.
    for ct in np.unique(predicted):
        mask = predicted == ct
        cell_idx = np.where(mask)[0]
        if cell_idx.size == 0:
            continue

        # Wrong-gene sum for this type. If the type is excluded from `wrong`
        # (e.g. dropped by min_scrna_cells), leave wrong_tx as NaN — we
        # cannot answer "how contaminated is this cell" for a class we
        # don't have a contamination dictionary for.
        if ct in wrong:
            wg = [g for g in wrong[ct] if g in var_names_set]
            if wg:
                wg_idx = [var_to_col[g] for g in wg]
                Xwg = X[cell_idx, :][:, wg_idx]
                w = (np.asarray(Xwg.sum(axis=1)).flatten()
                     if issparse(Xwg) else Xwg.sum(axis=1))
                wrong_tx[cell_idx] = w.astype(float)
            else:
                wrong_tx[cell_idx] = 0.0

        if ct in markers:
            mk = [g for g in markers[ct] if g in var_names_set]
            if mk:
                mk_idx = [var_to_col[g] for g in mk]
                Xmk = X[cell_idx, :][:, mk_idx]
                m = (np.asarray(Xmk.sum(axis=1)).flatten()
                     if issparse(Xmk) else Xmk.sum(axis=1))
                marker_tx[cell_idx] = m.astype(float)
            else:
                marker_tx[cell_idx] = 0.0

    enrichment = np.where(total_tx > 0, wrong_tx / np.where(total_tx > 0, total_tx, 1.0), np.nan)
    ratio = np.where(marker_tx > 0, wrong_tx / np.where(marker_tx > 0, marker_tx, 1.0), np.nan)

    return wrong_tx, marker_tx, total_tx, enrichment, ratio


# =============================================================================
# Per-variant row-builders
# =============================================================================

def _rows_for_adata(adata: AnnData,
                     variant: str,
                     classifier,
                     markers: dict,
                     wrong: dict,
                     cancer: str,
                     method: str,
                     version: Optional[str]) -> pd.DataFrame:
    """Compute all three per-cell metrics for one variant's adata.

    Returns a long-format DataFrame keyed by (parent_cell_id, daughter_id,
    variant) with one row per cell. Columns:
        cancer, method, version, parent_cell_id, daughter_id, variant,
        predicted_annotation, n_tx,
        entropy, wrong_tx, marker_tx, total_tx, enrichment, ratio
        [+ split-level annotations if present on adata.obs]
    """
    predicted, ent = _per_cell_predict_and_entropy(adata, classifier)
    wrong_tx, marker_tx, total_tx, enrichment, ratio = (
        _per_cell_enrichment_and_ratio(adata, predicted, markers, wrong)
    )

    out = pd.DataFrame({
        'cancer': cancer,
        'method': method,
        'version': version,
        'parent_cell_id': adata.obs['parent_cell_id'].values,
        'daughter_id': adata.obs['daughter_id'].values.astype(int),
        'variant': variant,
        'predicted_annotation': predicted,
        'n_tx': adata.obs['n_tx'].values.astype(float),
        'entropy': ent.astype(float),
        'wrong_tx': wrong_tx,
        'marker_tx': marker_tx,
        'total_tx': total_tx,
        'enrichment': enrichment,
        'ratio': ratio,
    })

    # Pass through per-daughter split annotations when present. The
    # family-level variants (sum_of_daughters, mm_parent) typically don't
    # carry these (they're a property of the daughter), so we leave them
    # absent rather than inventing values.
    for col in ('n_tx_edge', 'n_tx_parent', 'split_fraction',
                'cell_category', 'is_anchored', 'has_anchored_sibling'):
        if col in adata.obs.columns:
            out[col] = adata.obs[col].values

    return out


def _rows_for_permutations(
        daughter_adata: AnnData,
        families: pd.DataFrame,
        classifier,
        markers: dict,
        wrong: dict,
        n_permutations: int,
        seed: int,
        cancer: str,
        method: str,
        version: Optional[str]) -> pd.DataFrame:
    """Generate `n_permutations` shuffled-within-family draws of the daughter
    matrix, compute all three metrics per cell per draw, and aggregate to
    per-cell (mean, std) over draws.

    Returns two variants in long format:
        daughter_perm_mean : per-cell mean across permutations
        daughter_perm_std  : per-cell std (ddof=1) across permutations

    Entropy is computed per draw and aggregated. Enrichment / ratio are
    computed per draw using each draw's own per-cell predicted_annotation
    (so the wrong/marker lookup tracks how the type assignment moves under
    permutation — this is the meaningful null for the metric).

    Schema matches `_rows_for_adata` so the two variants stack cleanly.
    The predicted_annotation column is set to the modal prediction across
    permutations (most-frequent label per cell), which is informative for
    stratification but not used for any metric lookup.
    """
    parent_codes, _ = pd.factorize(families['parent_cell_id'].values, sort=True)
    X = daughter_adata.X
    if not issparse(X):
        X = csr_matrix(X)
    X = X.tocsr()
    sampler = _WithinFamilyPermSampler(X, parent_codes, seed=seed)

    n_cells = daughter_adata.n_obs

    # ---- Precompute gene-index mapping for classifier input ----
    # Each permutation draw produces an (n_cells x n_panel_genes) sparse
    # matrix on the daughter panel. The classifier expects
    # (n_cells x n_clf_genes) in the order of `classifier.genes`. We resolve
    # that mapping ONCE here so the inner loop just does a sparse column
    # gather instead of running a reindex + AnnData construction per draw.
    panel_genes = list(daughter_adata.var_names)
    panel_to_idx = {g: i for i, g in enumerate(panel_genes)}
    clf_genes = list(np.asarray(classifier.genes))
    # Columns to gather (in classifier-gene order); -1 sentinel for genes
    # missing from the daughter panel (these become zero columns).
    gather_idx = np.array(
        [panel_to_idx.get(g, -1) for g in clf_genes],
        dtype=np.int64,
    )
    present_mask = gather_idx >= 0
    present_gather = gather_idx[present_mask]
    # Position in the classifier-gene output where each present gene lands
    present_out_pos = np.where(present_mask)[0]
    n_clf_genes = len(clf_genes)

    scaler = classifier.scaler
    model = classifier.model

    # ---- Precompute wrong/marker gene-index lists per cell type ----
    # These live in the daughter panel space (used for the per-draw
    # contamination metrics). Building them once avoids the O(n_genes)
    # lookup loop inside `_per_cell_enrichment_and_ratio` per draw.
    panel_names_set = set(panel_genes)
    wrong_cols_by_type = {
        ct: np.array(sorted(panel_to_idx[g] for g in wrong[ct]
                              if g in panel_names_set),
                       dtype=np.int64)
        for ct in wrong
    }
    marker_cols_by_type = {
        ct: np.array(sorted(panel_to_idx[g] for g in markers[ct]
                              if g in panel_names_set),
                       dtype=np.int64)
        for ct in markers
    }

    # ---- Accumulators ----
    metric_sums = {k: np.zeros(n_cells, dtype=float)
                    for k in ('entropy', 'enrichment', 'ratio',
                              'wrong_tx', 'marker_tx', 'total_tx')}
    metric_sqsums = {k: np.zeros(n_cells, dtype=float)
                      for k in metric_sums.keys()}
    metric_counts = {k: np.zeros(n_cells, dtype=int)
                      for k in metric_sums.keys()}
    classes = np.asarray(model.classes_)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    label_tally = np.zeros((n_cells, len(classes)), dtype=np.int32)

    for _ in range(n_permutations):
        X_perm = sampler.sample()  # CSR (n_cells x n_panel_genes), int counts

        # Gather classifier-input columns directly from the permuted CSR. For
        # genes missing from the daughter panel we leave the corresponding
        # columns at zero, just as a panel reindex would do.
        if len(present_gather) == n_clf_genes:
            # No missing classifier genes — direct gather.
            X_clf = X_perm[:, present_gather]
        else:
            X_clf = csr_matrix(
                (n_cells, n_clf_genes), dtype=X_perm.dtype,
            ).tolil()
            X_clf[:, present_out_pos] = X_perm[:, present_gather]
            X_clf = X_clf.tocsr()

        # normalize_total: divide each row by its row sum, multiply by 1e4.
        # log1p: in-place on .data only (zeros stay zero).
        row_sums = np.asarray(X_clf.sum(axis=1)).ravel().astype(np.float64)
        # Avoid /0 — cells with no classifier-panel tx get a NaN row, which
        # predict_proba will resolve to whatever the model predicts on
        # an all-zero input. That matches the scref classifier's own
        # normalize path (scanpy also divides by the row sum).
        scale = np.where(row_sums > 0, 1e4 / row_sums, 0.0)
        X_norm = X_clf.multiply(scale[:, None]).tocsr()
        # log1p in place
        X_norm.data = np.log1p(X_norm.data)

        # StandardScaler with_mean=False — multiplies each column by 1/scale_.
        # Operates on sparse input; output is sparse.
        X_scaled = scaler.transform(X_norm)

        probs = model.predict_proba(X_scaled)
        predicted = classes[probs.argmax(axis=1)]
        ent = scipy_entropy(probs, axis=-1)

        # Per-cell totals on the permuted DAUGHTER-PANEL matrix (matches
        # the non-permuted enrichment definition).
        total_tx = np.asarray(X_perm.sum(axis=1)).ravel().astype(float)

        wrong_tx = np.full(n_cells, np.nan)
        marker_tx = np.full(n_cells, np.nan)
        for ct in np.unique(predicted):
            mask = predicted == ct
            cell_idx = np.where(mask)[0]
            if cell_idx.size == 0:
                continue
            if ct in wrong_cols_by_type:
                cols = wrong_cols_by_type[ct]
                if cols.size > 0:
                    Xwg = X_perm[cell_idx, :][:, cols]
                    wrong_tx[cell_idx] = (
                        np.asarray(Xwg.sum(axis=1)).ravel().astype(float)
                    )
                else:
                    wrong_tx[cell_idx] = 0.0
            if ct in marker_cols_by_type:
                cols = marker_cols_by_type[ct]
                if cols.size > 0:
                    Xmk = X_perm[cell_idx, :][:, cols]
                    marker_tx[cell_idx] = (
                        np.asarray(Xmk.sum(axis=1)).ravel().astype(float)
                    )
                else:
                    marker_tx[cell_idx] = 0.0

        with np.errstate(invalid='ignore', divide='ignore'):
            enrichment = np.where(total_tx > 0, wrong_tx / total_tx, np.nan)
            ratio = np.where(marker_tx > 0, wrong_tx / marker_tx, np.nan)

        values_by_metric = {
            'entropy':    ent,
            'enrichment': enrichment,
            'ratio':      ratio,
            'wrong_tx':   wrong_tx,
            'marker_tx':  marker_tx,
            'total_tx':   total_tx,
        }
        for k, v in values_by_metric.items():
            valid = ~np.isnan(v)
            metric_sums[k][valid] += v[valid]
            metric_sqsums[k][valid] += v[valid] ** 2
            metric_counts[k][valid] += 1

        label_idx = np.array([class_to_idx[lab] for lab in predicted])
        label_tally[np.arange(n_cells), label_idx] += 1

        # Free intermediates explicitly — these can be hundreds of MB on a
        # large lung-cohort sample and Python GC is not guaranteed to reclaim
        # them before the next iteration's allocations push memory higher.
        del X_perm, X_clf, X_norm, X_scaled, probs

    def _mean_std(k: str) -> tuple[np.ndarray, np.ndarray]:
        c = metric_counts[k]
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.where(c > 0, metric_sums[k] / np.maximum(c, 1), np.nan)
            var = np.where(
                c > 1,
                (metric_sqsums[k] - c * mean ** 2) / np.maximum(c - 1, 1),
                np.nan,
            )
            # Numerical clamp: var can drift slightly negative for nearly-
            # constant series. Floor at 0 before sqrt.
            var = np.where((c > 1) & (var < 0), 0.0, var)
            std = np.sqrt(var)
        return mean, std

    means = {k: _mean_std(k)[0] for k in metric_sums}
    stds = {k: _mean_std(k)[1] for k in metric_sums}

    # Modal predicted label per cell. argmax over the class-tally returns
    # the first index in case of ties, which is deterministic given a
    # stable classes_ ordering from sklearn.
    modal = classes[label_tally.argmax(axis=1)].astype(str)

    base_obs = {
        'cancer': cancer,
        'method': method,
        'version': version,
        'parent_cell_id': daughter_adata.obs['parent_cell_id'].values,
        'daughter_id': daughter_adata.obs['daughter_id'].values.astype(int),
        'predicted_annotation': modal,
        'n_tx': daughter_adata.obs['n_tx'].values.astype(float),
    }

    mean_df = pd.DataFrame({
        **base_obs,
        'variant': 'daughter_perm_mean',
        'entropy':    means['entropy'],
        'wrong_tx':   means['wrong_tx'],
        'marker_tx':  means['marker_tx'],
        'total_tx':   means['total_tx'],
        'enrichment': means['enrichment'],
        'ratio':      means['ratio'],
    })
    std_df = pd.DataFrame({
        **base_obs,
        'variant': 'daughter_perm_std',
        'entropy':    stds['entropy'],
        'wrong_tx':   stds['wrong_tx'],
        'marker_tx':  stds['marker_tx'],
        'total_tx':   stds['total_tx'],
        'enrichment': stds['enrichment'],
        'ratio':      stds['ratio'],
    })
    return pd.concat([mean_df, std_df], ignore_index=True)


# =============================================================================
# Geometry: nucleus / cell-boundary area & aspect ratio for split vs non-split
# =============================================================================

def _nucleus_shapes_path(cancer: str) -> str:
    return _io.boundaries_path(cancer, nuclear=True)


def _cell_boundary_shapes_path(cancer: str) -> str:
    return _io.boundaries_path(cancer, nuclear=False)


def _polygon_area_and_aspect_ratio(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """For each polygon in `gdf`, return its area and min-rotated-rectangle
    aspect ratio (max side / min side, always >= 1).
    """
    if len(gdf) == 0:
        return pd.DataFrame({
            'cell_id': [],
            'area': pd.Series(dtype=float),
            'aspect_ratio': pd.Series(dtype=float),
        })

    # Area
    area = gdf.geometry.area.values.astype(float)

    # Aspect ratio via minimum rotated rectangle. shapely.minimum_rotated_rectangle
    # vectorizes cleanly over a GeometryArray; coords come back as a closed ring
    # (5 points, last == first) so drop the closing vertex.
    rects = np.asarray(shapely.minimum_rotated_rectangle(gdf.geometry.values))
    coords = shapely.get_coordinates(rects).reshape(len(rects), 5, 2)[:, :4, :]
    edges = np.roll(coords, -1, axis=1) - coords
    lengths = np.linalg.norm(edges, axis=2)
    side1, side2 = lengths[:, 0], lengths[:, 1]
    # min(side1, side2) can be 0 for degenerate polygons; guard against /0.
    with np.errstate(invalid='ignore', divide='ignore'):
        ar = np.where(
            np.minimum(side1, side2) > 0,
            np.maximum(side1, side2) / np.minimum(side1, side2),
            np.nan,
        )

    return pd.DataFrame({
        'cell_id': gdf.index.astype(str).values,
        'area': area,
        'aspect_ratio': ar.astype(float),
    })


def _parent_geometry_rows(
        cancer: str,
        method: str,
        version: Optional[str],
        flow_adata: AnnData,
        families: pd.DataFrame) -> pd.DataFrame:
    """Build the geometry rows for every platform-segmentation cell.

    For every platform-segmentation cell in this cancer, we record:
      - is_split: whether EBB&Flow split this cell under the new family
                   definition (cell_id appears as a parent_cell_id in
                   `families`)
      - has_anchored_sibling: for split parents, whether any of the
                   daughters is nucleus-anchored (`is_anchored == True`).
                   NaN for non-split parents.
      - n_daughters_for_parent: # of qualifying daughters in the split
                   family. 0 for non-split parents.
      - nucleus_area, nucleus_aspect_ratio
      - cell_boundary_area, cell_boundary_aspect_ratio (NaN where
         cell_boundaries shapes don't exist — currently cosmx)
    """
    _ = flow_adata  # No longer needed for the split flag (lazyframe-driven).

    split_parents = (
        families[['parent_cell_id', 'has_anchored_sibling']]
        .drop_duplicates('parent_cell_id')
        .set_index('parent_cell_id')['has_anchored_sibling']
    )
    n_daughters = (
        families.groupby('parent_cell_id').size().rename('n_daughters_for_parent')
    )

    nuc_path = _nucleus_shapes_path(cancer)
    if not os.path.isfile(nuc_path):
        raise FileNotFoundError(
            f"Nucleus shapes not found at {nuc_path}; cannot compute "
            f"split-vs-non-split nucleus geometry.")
    nuc_gdf = gpd.read_parquet(nuc_path)
    nuc_df = _polygon_area_and_aspect_ratio(nuc_gdf).rename(columns={
        'area': 'nucleus_area',
        'aspect_ratio': 'nucleus_aspect_ratio',
    })

    cell_path = _cell_boundary_shapes_path(cancer)
    if os.path.isfile(cell_path):
        cell_gdf = gpd.read_parquet(cell_path)
        cell_df = _polygon_area_and_aspect_ratio(cell_gdf).rename(columns={
            'area': 'cell_boundary_area',
            'aspect_ratio': 'cell_boundary_aspect_ratio',
        })
    else:
        # cosmx (or any cancer without cell_boundaries): explicit NaN cols.
        print(f"[split_cell] {cancer}: no cell_boundaries shapes "
              f"at {cell_path}; cell_boundary_* columns will be NaN.",
              file=sys.stderr)
        cell_df = pd.DataFrame({
            'cell_id': nuc_df['cell_id'].values,
            'cell_boundary_area': np.nan,
            'cell_boundary_aspect_ratio': np.nan,
        })

    df = nuc_df.merge(cell_df, on='cell_id', how='outer')
    cell_id_str = df['cell_id'].astype(str)
    df['is_split'] = cell_id_str.isin(split_parents.index)
    df['has_anchored_sibling'] = cell_id_str.map(split_parents)
    df['n_daughters_for_parent'] = (
        cell_id_str.map(n_daughters).fillna(0).astype(int)
    )
    df['cancer'] = cancer
    df['method'] = method
    df['version'] = version

    # Column order
    df = df[['cancer', 'method', 'version', 'cell_id', 'is_split',
              'has_anchored_sibling', 'n_daughters_for_parent',
              'nucleus_area', 'nucleus_aspect_ratio',
              'cell_boundary_area', 'cell_boundary_aspect_ratio']]
    return df


# =============================================================================
# Params / cache keying
# =============================================================================
# Three analysis families share the split-family definition:
#   - 'split_cell_families' caches the raw `_split_families` table (one row
#     per qualifying daughter). It is the source-of-truth membership record;
#     the other two are derived from the same family definition.
#   - 'split_cell_metrics' covers entropy + enrichment + ratio in one cache
#     (they all need the same per-cell adata variants and the same scref classifier /
#     marker / wrong-gene artifacts; splitting them would triple the work).
#   - 'split_cell_geometry' is independent of marker/classifier setup.

_ALL_ANALYSES = (
    'split_cell_families',
    'split_cell_metrics',
    'split_cell_geometry',
)


def _metrics_params(*,
                     reference_hash: str,
                     min_scrna_cells: int,
                     n_permutations: int,
                     perm_seed: int,
                     scrna_reference: str,
                     annotation_col: str,
                     min_split_fraction: float,
                     min_daughter_n_tx: int,
                     min_parent_n_tx: int,
                     min_daughters: int) -> dict:
    """Params dict for the combined entropy+enrichment+ratio cache.

    Mirrors `analyses.contamination._metric_params`: the marker / wrong-gene
    / classifier construction parameters are NOT listed individually — they
    are all captured by `reference_hash` (`refh`), which identifies the scref
    reference object that produced markers, wrong-genes, and the classifier.
    Changing any reference-construction parameter changes the reference hash
    and therefore re-routes this cache, with no silent staleness. `ref` and
    `annot` are kept as explicit readable keys even though they also feed
    refh. The permutation params and split-definition thresholds are
    split-cell-specific and carried directly.
    """
    return {
        'min_scrna_cells': min_scrna_cells,
        'n_perm': n_permutations,
        'perm_seed': perm_seed,
        'min_sf': min_split_fraction,
        'min_d_n_tx': min_daughter_n_tx,
        'min_p_n_tx': min_parent_n_tx,
        'min_d': min_daughters,
        **annotation_col_param(annotation_col),
        'ref': scrna_reference,
        'refh': reference_hash,
    }


def _families_params(*,
                      min_split_fraction: float,
                      min_daughter_n_tx: int,
                      min_parent_n_tx: int,
                      min_daughters: int) -> dict:
    """The raw split-family table is fully determined by the split-family
    definition (the four threshold parameters). It has no dependence on the
    marker / wrong-gene / classifier setup, so its cache key carries only those
    four thresholds — identical in form to `_geometry_params`.
    """
    return {
        'min_sf': min_split_fraction,
        'min_d_n_tx': min_daughter_n_tx,
        'min_p_n_tx': min_parent_n_tx,
        'min_d': min_daughters,
    }


def _geometry_params(*,
                      min_split_fraction: float,
                      min_daughter_n_tx: int,
                      min_parent_n_tx: int,
                      min_daughters: int) -> dict:
    """Geometry depends on the split-family definition for is_split / has_anchored_sibling /
    n_daughters_for_parent. Encode those thresholds in the cache key.
    """
    return {
        'min_sf': min_split_fraction,
        'min_d_n_tx': min_daughter_n_tx,
        'min_p_n_tx': min_parent_n_tx,
        'min_d': min_daughters,
    }


# =============================================================================
# Public entry points
# =============================================================================

def split_cell_families(
    cancer: str,
    version: str,
    method: str = "EBB&Flow",
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    recompute: bool = False,
) -> pd.DataFrame:
    """Raw split-family membership table — one row per qualifying daughter.

    Returns the `_split_families` DataFrame verbatim (see that function's
    docstring for the precise schema), with `cancer`, `method`, `version`
    columns prepended so frames concatenate cleanly across datasets. The
    canonical columns are:

        cancer, method, version, cell_id, parent_cell_id, daughter_id,
        n_tx, n_tx_edge, n_tx_parent, split_fraction, cell_category,
        is_anchored, has_anchored_sibling

    Unlike `split_cell_metrics`, this table retains `cell_id` — the
    daughter's native EBB&Flow row index — which the metrics parquet
    discards in favour of the synthetic `{parent}__daughter__{id}` obs
    index. Use this entry point when you need to map split daughters back
    to EBB&Flow cells (e.g. daughter-cell transcriptional-identity
    validation).

    is_split is implicit: every cell_id / parent_cell_id in this table
    belongs to a split family by construction. For the complement (all platform-segmentation
    cells, split-flagged) use `split_cell_parent_geometry`.

    Depends only on the four split-definition thresholds, which are baked
    into the cache key. The first call for a given (cancer, version,
    thresholds) populates the cache; later calls are pure parquet reads.
    """
    _check_method(method)
    version = _normalize_version(method, version)
    params = _families_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    cache = _cache_path(cancer, method, version, 'split_cell_families', params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    compute_all_split_metrics(
        cancer=cancer, method=method, version=version,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        analyses=('split_cell_families',),
        recompute=recompute,
    )
    return pd.read_parquet(cache)


def split_cell_entropy(
    cancer: str,
    version: str,
    method: str = "EBB&Flow",
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    perm_seed: int = DEFAULT_PERM_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    recompute: bool = False,
) -> pd.DataFrame:
    """Per-cell classifier entropy over harmonized cell types, for split-cell
    families.

    Returns the full per-cell metrics DataFrame — all three metrics
    (entropy, enrichment, ratio) for all five variants (daughter,
    daughter_perm_mean, daughter_perm_std, sum_of_daughters, mm_parent).
    The three metric entry points are aliases over the same cache; pick
    the one whose name matches the metric you're framing the analysis
    around. See the module docstring for the variant taxonomy and the
    full schema.

    The first call for a given (cancer, version, params) populates the
    combined cache; subsequent calls via any of the three metric entry
    points are pure parquet reads.
    """
    return _split_metric_entry_point(
        cancer=cancer, method=method, version=version,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        wrong_lfc_threshold=wrong_lfc_threshold,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        n_permutations=n_permutations, perm_seed=perm_seed,
        annotation_col=annotation_col,
        scrna_reference=scrna_reference,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        recompute=recompute,
    )






def _split_metric_entry_point(
        cancer: str,
        method: str,
        version: str,
        lfc_floor: float,
        score_quantile: float,
        max_markers: int,
        pval_cutoff: float,
        wrong_lfc_threshold: float,
        min_markers_before_fallback: int,
        min_scrna_cells: int,
        n_permutations: int,
        perm_seed: int,
        annotation_col: str,
        scrna_reference: Optional[str],
        min_split_fraction: float,
        min_daughter_n_tx: int,
        min_parent_n_tx: int,
        min_daughters: int,
        recompute: bool,
) -> pd.DataFrame:
    """Shared implementation for entropy / enrichment / ratio entry points.
    All three return the same DataFrame — the columns the caller cares about
    are just a subset. Splitting the entry points keeps the public API
    parallel to analyses.contamination, but the cache is shared.
    """
    _check_method(method)
    version = _normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    # Resolve the reference (cheap on a cache hit) to get its params-hash,
    # which keys the metrics cache. On a miss the reference is built once and
    # reused by compute_all_split_metrics' shared pass.
    _, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold, recompute=recompute)
    params = _metrics_params(
        reference_hash=reference_hash,
        min_scrna_cells=min_scrna_cells,
        n_permutations=n_permutations, perm_seed=perm_seed,
        scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    cache = _cache_path(cancer, method, version, 'split_cell_metrics', params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    compute_all_split_metrics(
        cancer=cancer, method=method, version=version,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        wrong_lfc_threshold=wrong_lfc_threshold,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        n_permutations=n_permutations, perm_seed=perm_seed,
        annotation_col=annotation_col,
        scrna_reference=scrna_reference,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        analyses=('split_cell_metrics',),
        recompute=recompute,
    )
    return pd.read_parquet(cache)


def split_cell_parent_geometry(
    cancer: str,
    version: str,
    method: str = "EBB&Flow",
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    recompute: bool = False,
) -> pd.DataFrame:
    """Per platform-segmentation cell: nucleus and cell-boundary area / aspect ratio, with split
    annotations.

    Returns DataFrame with columns:
        cancer, method, version, cell_id, is_split,
        has_anchored_sibling, n_daughters_for_parent,
        nucleus_area, nucleus_aspect_ratio,
        cell_boundary_area, cell_boundary_aspect_ratio

    is_split / has_anchored_sibling / n_daughters_for_parent reflect the
    new split-family definition; their values depend on the threshold
    parameters and are baked into the cache key.

    cell_boundary_* are NaN for cancers without a cell_boundaries shapes
    file (currently cosmx).
    """
    _check_method(method)
    version = _normalize_version(method, version)
    params = _geometry_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    cache = _cache_path(cancer, method, version, 'split_cell_geometry', params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    compute_all_split_metrics(
        cancer=cancer, method=method, version=version,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
        analyses=('split_cell_geometry',),
        recompute=recompute,
    )
    return pd.read_parquet(cache)


# =============================================================================
# Cache-presence probes (let a reader skip datasets whose cache is absent
# instead of silently triggering a full recompute)
# =============================================================================

def is_cached_metrics(
    cancer: str, version: str, method: str = "EBB&Flow",
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    perm_seed: int = DEFAULT_PERM_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
) -> bool:
    """True iff `split_cell_entropy`/`_enrichment`/`_marker_ratio` would read
    the parquet cache rather than recompute. Resolving the reference hash is a
    cheap pickle-glob, not a rebuild."""
    _check_method(method)
    version = _normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold)
    params = _metrics_params(
        reference_hash=reference_hash, min_scrna_cells=min_scrna_cells,
        n_permutations=n_permutations, perm_seed=perm_seed,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters)
    return os.path.isfile(
        _cache_path(cancer, method, version, 'split_cell_metrics', params))


def is_cached_geometry(
    cancer: str, version: str, method: str = "EBB&Flow",
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
) -> bool:
    """True iff `split_cell_parent_geometry` would read the parquet cache."""
    _check_method(method)
    version = _normalize_version(method, version)
    params = _geometry_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters)
    return os.path.isfile(
        _cache_path(cancer, method, version, 'split_cell_geometry', params))


# =============================================================================
# Combined precompute
# =============================================================================

def compute_all_split_metrics(
    cancer: str,
    version: str,
    method: str = "EBB&Flow",
    # Marker / wrong-gene params (mirror analyses.contamination defaults)
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    # Permutation null
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    perm_seed: int = DEFAULT_PERM_SEED,
    # Cell-typing
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    # Split-family definition
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    # Scope
    analyses: Iterable[str] = _ALL_ANALYSES,
    recompute: bool = False,
) -> dict:
    """Compute (and cache) any subset of the split-cell analyses in a single
    pass.

    For the metrics analysis, shares the expensive setup across all five
    variants: scRNAseq + EBB&Flow + platform-segmentation adata loads, common-gene
    intersection, and the scref reference (markers + wrong-genes + classifier,
    built or loaded once). The geometry analysis needs the same family
    definition (so is_split / has_anchored_sibling agree across the two
    outputs) but is otherwise independent.

    Families are built once from the transcript lazyframe and reused by
    all three analyses. `min_split_fraction`, `min_daughter_n_tx`,
    `min_parent_n_tx`, and `min_daughters` define what counts as a split
    family; the defaults match the symmetric-daughter definition used
    elsewhere in the codebase (each daughter takes >= 30% of the parent's
    tx and has >= 50 tx itself; parent has >= 50 tx; >= 2 daughters per
    family). When 'split_cell_families' is requested, that built family
    table is persisted verbatim to its own cache (keyed only on the four
    thresholds) so split membership is recoverable without recomputing
    the lazyframe join.

    `min_scrna_cells`, `annotation_col`, and `scrna_reference` semantics
    match `analyses.contamination.compute_all_metrics`. The same scref
    reference is reused — when this module runs after analyses.contamination
    on the same (cancer, reference, panel, annot, params), the cached
    reference pickle in _shared/ is hit and no marker / wrong-gene /
    classifier work is repeated.
    """
    _check_method(method)
    version = _normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    # The reference hash keys the metrics cache (refh token). Resolving the
    # reference here is cheap on a hit and shares the build with
    # `_compute_metrics_df` on a miss (same _shared/ pickle, memoized).
    _, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold, recompute=recompute)

    analyses = tuple(analyses)
    unknown = set(analyses) - set(_ALL_ANALYSES)
    if unknown:
        raise ValueError(f"Unknown analyses requested: {sorted(unknown)}")

    # ---- Plan ----
    metrics_params = _metrics_params(
        reference_hash=reference_hash,
        min_scrna_cells=min_scrna_cells,
        n_permutations=n_permutations, perm_seed=perm_seed,
        scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    geometry_params_dict = _geometry_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    families_params_dict = _families_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    metrics_cache = _cache_path(
        cancer, method, version, 'split_cell_metrics', metrics_params)
    geometry_cache = _cache_path(
        cancer, method, version, 'split_cell_geometry', geometry_params_dict)
    families_cache = _cache_path(
        cancer, method, version, 'split_cell_families', families_params_dict)

    need_metrics = ('split_cell_metrics' in analyses) and (
        recompute or not os.path.isfile(metrics_cache))
    need_geometry = ('split_cell_geometry' in analyses) and (
        recompute or not os.path.isfile(geometry_cache))
    need_families = ('split_cell_families' in analyses) and (
        recompute or not os.path.isfile(families_cache))

    if not (need_metrics or need_geometry or need_families):
        out = {}
        if 'split_cell_families' in analyses:
            out['split_cell_families'] = pd.read_parquet(families_cache)
        if 'split_cell_metrics' in analyses:
            out['split_cell_metrics'] = pd.read_parquet(metrics_cache)
        if 'split_cell_geometry' in analyses:
            out['split_cell_geometry'] = pd.read_parquet(geometry_cache)
        return out

    print(f"[split_cell] Computing for {cancer}/{method}/{version} "
          f"(ref={scrna_reference}, annot={annotation_col}): "
          f"{[a for a, n in [('split_cell_families', need_families), ('split_cell_metrics', need_metrics), ('split_cell_geometry', need_geometry)] if n]}",
          file=sys.stderr)

    # The EBB&Flow adata is needed by all three analyses: geometry uses obs
    # columns, metrics uses the matrix, and `_split_families` itself reads
    # obs ('cell_category', 'n_tx'). Load once, with de novo / fragment cells
    # INCLUDED (families are defined from the non-anchored rows too).
    flow_adata = load_adata(cancer=cancer, method=method, version=version,
                              restrict_to_anchored=False)
    # Transcript lazyframe drives the family definition (split_fraction,
    # n_tx_edge, n_tx_parent).
    lf = load_tx_lazyframe(cancer=cancer, method=method, version=version)

    # Build families once — reused by all three analyses.
    families = _split_families(
        cancer, flow_adata, lf,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    print(f"[split_cell] {cancer}/{method}/{version}: "
          f"{families['parent_cell_id'].nunique() if len(families) else 0} split "
          f"MM parents, {len(families)} daughter rows",
          file=sys.stderr)

    out = {}

    if need_families:
        # The raw family table verbatim, with (cancer, method, version)
        # prepended for clean cross-dataset concatenation. `_split_families`
        # already guarantees the canonical schema (and an empty frame with
        # that schema when no families are found), so this is a thin wrap.
        fam_df = families.copy()
        fam_df.insert(0, 'version', version)
        fam_df.insert(0, 'method', method)
        fam_df.insert(0, 'cancer', cancer)
        fam_df.to_parquet(families_cache, index=False)
        out['split_cell_families'] = fam_df

    if need_geometry:
        df = _parent_geometry_rows(cancer, method, version, flow_adata, families)
        df.to_parquet(geometry_cache, index=False)
        out['split_cell_geometry'] = df

    if need_metrics:
        df = _compute_metrics_df(
            cancer=cancer, method=method, version=version,
            flow_adata=flow_adata,
            families=families,
            lfc_floor=lfc_floor, score_quantile=score_quantile,
            pval_cutoff=pval_cutoff, max_markers=max_markers,
            wrong_lfc_threshold=wrong_lfc_threshold,
            min_markers_before_fallback=min_markers_before_fallback,
            min_scrna_cells=min_scrna_cells,
            n_permutations=n_permutations, perm_seed=perm_seed,
            annotation_col=annotation_col,
            scrna_reference=scrna_reference,
        )
        df.to_parquet(metrics_cache, index=False)
        out['split_cell_metrics'] = df

    # Free the loaded EBB&Flow adata before any read-back paths run.
    del flow_adata

    # Reads-back for any analyses requested but already cached
    if 'split_cell_families' in analyses and 'split_cell_families' not in out:
        out['split_cell_families'] = pd.read_parquet(families_cache)
    if 'split_cell_metrics' in analyses and 'split_cell_metrics' not in out:
        out['split_cell_metrics'] = pd.read_parquet(metrics_cache)
    if 'split_cell_geometry' in analyses and 'split_cell_geometry' not in out:
        out['split_cell_geometry'] = pd.read_parquet(geometry_cache)
    return out


def _compute_metrics_df(
        cancer: str, method: str, version: Optional[str],
        flow_adata: AnnData,
        families: pd.DataFrame,
        lfc_floor: float, score_quantile: float,
        pval_cutoff: float, max_markers: int,
        wrong_lfc_threshold: float,
        min_markers_before_fallback: int,
        min_scrna_cells: int,
        n_permutations: int, perm_seed: int,
        annotation_col: str,
        scrna_reference: str,
) -> pd.DataFrame:
    """Build the long-format per-cell metrics DataFrame across all five
    variants. Called by `compute_all_split_metrics` on cache miss.

    `families` is the pre-built family DataFrame from `_split_families` —
    one row per qualifying daughter, with the canonical schema documented
    on `_split_families`.
    """
    if len(families) == 0:
        print(f"[split_cell] {cancer}/{method}/{version}: no split "
              f"families found; writing empty metrics frame.", file=sys.stderr)
        # Return an empty frame with the canonical schema so downstream
        # concatenation isn't surprised.
        return pd.DataFrame(columns=[
            'cancer', 'method', 'version', 'parent_cell_id', 'daughter_id',
            'variant', 'predicted_annotation', 'n_tx', 'entropy',
            'wrong_tx', 'marker_tx', 'total_tx', 'enrichment', 'ratio',
        ])

    # ---- scRNAseq + platform-segmentation-aligned common gene panel ----
    # The common-gene set is defined by scRNAseq ∩ EBB&Flow panel. Platform segmentation
    # uses the same Xenium panel as EBB&Flow on the same
    # cancer (both segment from the same transcripts), so platform segmentation's var_names
    # are a superset/equal to the EBB&Flow var_names. We intersect against
    # scRNAseq just like analyses.contamination does, and subset every
    # variant adata to that set so all variants share identical columns.
    #
    # NOTE: markers / wrong-genes / classifier come from the scref
    # reference (below), which is built on the contamination panel (platform segmentation ∩
    # scRNAseq, QC-filtered). For a given cancer the EBB&Flow panel and the
    # platform-segmentation panel are the same Xenium panel, so `common` here and the
    # reference's gene_universe coincide except for the reference's QC
    # exclusions (e.g. CCL5 on the lung cohort). Restricting the variants to
    # `common` keeps the per-cell matrices unchanged; the marker / wrong
    # sums in `_per_cell_enrichment_and_ratio` already skip any reference
    # gene that `common` lacks, so a QC-excluded gene simply never enters
    # the daughter contamination sums — by design, since the reference is
    # the single source of truth for the gene sets.
    scrna_adata = load_scrna_adata(cancer=cancer,
                                     scrna_reference=scrna_reference)
    common = _common_genes(scrna_adata, flow_adata)
    flow_adata_panel = flow_adata[:, common].copy()
    # scRNAseq is only needed to define `common`; markers / wrong-genes /
    # classifier are all carried by the scref reference, so release it now.
    del scrna_adata
    # The unfiltered flow_adata also held a reference in the caller; drop
    # both so the only EBB&Flow matrix alive from here on is the
    # panel-restricted copy.
    del flow_adata

    # ---- scref reference: markers + wrong-genes + classifier in one ----
    # `get_reference` is the pipeline's single source for the per-dataset
    # reference (built once on the fixed platform-segmentation panel ∩ scRNAseq, QC-filtered,
    # and cached in _shared/). Its markers, wrong-genes, and logistic-
    # regression classifier are byte-identical to those driving the
    # contamination metrics, so the split-cell entropy / enrichment / ratio
    # are scored against exactly the same artifacts. The default
    # marker/wrong/classifier params match analyses.contamination; pass
    # overrides through here only if the contamination run used them too.
    reference, _ = get_reference(
        cancer, scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold)
    markers = reference.markers.genes
    wrong = reference.wrong_genes.genes
    classifier = reference.classifier

    # ---- Per-cell rows for the non-permutation variants ----
    # We build each variant adata, run its row-builder, and immediately
    # drop the adata before constructing the next one. On a lung-cohort
    # cancer all four (daughter, sum, mm_parent, perm working memory) alive
    # simultaneously is roughly 4 * |flow_adata_panel|, which is where the
    # OOMs are coming from.
    pieces = []

    daughter_adata = _make_daughter_adata(flow_adata_panel, families)
    pieces.append(_rows_for_adata(
        daughter_adata, 'daughter', classifier, markers, wrong,
        cancer=cancer, method=method, version=version))

    sum_adata = _make_sum_of_daughters_adata(flow_adata_panel, families)
    pieces.append(_rows_for_adata(
        sum_adata, 'sum_of_daughters', classifier, markers, wrong,
        cancer=cancer, method=method, version=version))
    del sum_adata

    mm_parent_adata = _make_mm_parent_adata(
        cancer=cancer, method=method, version=version,
        families=families, common=common)
    pieces.append(_rows_for_adata(
        mm_parent_adata, 'mm_parent', classifier, markers, wrong,
        cancer=cancer, method=method, version=version))
    del mm_parent_adata

    # We no longer need the full panel-restricted flow adata — the
    # permutation loop works off `daughter_adata.X` alone. Free it
    # before entering the hot loop.
    del flow_adata_panel

    pieces.append(_rows_for_permutations(
        daughter_adata=daughter_adata,
        families=families,
        classifier=classifier, markers=markers, wrong=wrong,
        n_permutations=n_permutations, seed=perm_seed,
        cancer=cancer, method=method, version=version))
    del daughter_adata

    return pd.concat(pieces, ignore_index=True)
