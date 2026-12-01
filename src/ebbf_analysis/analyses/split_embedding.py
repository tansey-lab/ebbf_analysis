"""Standalone (reference-free) UMAP + neighbour-consistency panels for
split-cell platform-segmentation parents vs. EBB&Flow daughters.

This module produces two things, and only these two:

  1. `render_separate_umaps` — an independent UMAP of the platform-segmentation
     parents and an independent UMAP of the EBB&Flow daughters, side by
     side, each coloured by predicted cell type. The descriptive
     "cell-type landscape before vs. after splitting" view.
  2. `render_neighbor_consistency` (with `compute_neighbor_label_consistency`)
     — the quantitative companion: for each cell, the fraction of its k
     nearest neighbours in expression (PCA) space that share its
     predicted type, stratified by transcript count and split kind.

Both are built from a `SplitEmbeddingContext` produced by
`SplitEmbeddingContext.build_standalone`. There is NO scRNAseq reference
embedding and NO `sc.tl.ingest` here — each population is embedded
directly on its own gene panel. The only use of the scref reference is
the per-cell classifier that supplies `predicted_annotation` for
colouring, and that is optional (`annotate=False`).

Scoping
-------
* The parents are EXACTLY the platform-segmentation cells that EBB&Flow split (the
  `parent_cell_id`s of the admitted split families); the daughters are
  EXACTLY the daughter rows of those same families. Parent set and
  daughter set are the two ends of one families table.
* Parents come from platform segmentation via
  `load_adata(method='MM Segmentation')`; daughters from EBB&Flow (`restrict_to_anchored=False`).
* The split-family thresholds (`min_split_fraction`, `min_daughter_n_tx`,
  `min_parent_n_tx`, `min_daughters`) must match whatever built the
  `split_cell_metrics` parquet — they participate in the
  `split_cell_families` cache key.

Interpretive caveat (kept in code so it is not forgotten)
---------------------------------------------------------
Two independently fit UMAPs do NOT share a coordinate system. These
panels show the composition and within-population structure of each set;
they do NOT license cross-panel geometric comparison ("daughter clusters
look tighter" is the expected consequence of subdividing cells,
independent of whether the splits are correct). The quantitative test
is the neighbour-consistency panel (Fig. 3o), which
runs in PCA space and is stratified by the confounds (n_tx, same- vs
cross-type split).
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from ebbf_analysis.figures.output import attach_data
from ebbf_analysis.io import (load_adata)
from ebbf_analysis.references import (resolve_scrna_reference)
from ebbf_analysis.registry import (normalize_version as _shared_normalize_version)
from ebbf_analysis.cache import (cache_path as _shared_cache_path_fn, annotation_col_param)
from ebbf_analysis.references import (get_reference)
from ebbf_analysis.references.build import (DEFAULT_LFC_FLOOR, DEFAULT_SCORE_Q, DEFAULT_MAX_MARKERS, DEFAULT_WRONG_LFC)
from ebbf_analysis.analyses.split_cell import (DEFAULT_MIN_SPLIT_FRACTION, DEFAULT_MIN_DAUGHTER_N_TX, DEFAULT_MIN_PARENT_N_TX, DEFAULT_MIN_DAUGHTERS, split_cell_families)

from scref.preprocessing import normalize_log1p


# =============================================================================
# Embedding parameters
# =============================================================================
# Defaults for each population's independent UMAP fit. Ordinary scanpy
# values, deliberately exposed but not tuned — the two populations are
# embedded separately (see the caveat in the standalone section), so there
# is no shared-embedding invariant to preserve here; these only set the
# per-population PCA / neighbours / UMAP resolution.

DEFAULT_N_PCS = 50
DEFAULT_N_NEIGHBORS = 15
DEFAULT_EMBED_SEED = 0


# =============================================================================
# Context
# =============================================================================

@dataclass
class SplitEmbeddingContext:
    """Everything the standalone renderers need.

    Built by `SplitEmbeddingContext.build_standalone`; consumed by
    `render_separate_umaps` and `render_neighbor_consistency`.

    Attributes
    ----------
    cancer, version : the dataset / EBB&Flow version.
    scrna_reference : resolved reference id (e.g. 'public_10x') — provenance
                      for the classifier used for `predicted_annotation`.
    annotation_col  : reference cell-type column the classifier used.
    parent_adata    : platform-segmentation parents of the split families. obs
                      carries 'predicted_annotation', 'split_kind', 'n_tx'.
    daughter_adata  : EBB&Flow daughters of the same families. Same obs
                      schema as parent_adata, plus 'n_parents_for_daughter',
                      'parent_cell_ids' and 'daughter_id'.
    families        : the split-family table (one row per (parent, daughter)
                      family membership).
    """

    cancer: str
    version: str
    scrna_reference: str
    annotation_col: str
    parent_adata: AnnData
    daughter_adata: AnnData
    families: pd.DataFrame

    # -- summary helpers ----------------------------------------------------

    @property
    def n_parents(self) -> int:
        return self.parent_adata.n_obs

    @property
    def n_daughters(self) -> int:
        return self.daughter_adata.n_obs

    # -- constructor --------------------------------------------------------

    @classmethod
    def build_standalone(
        cls,
        cancer: str,
        version: str,
        *,
        annotation_col: str = "harmonized_annotation",
        scrna_reference: Optional[str] = None,
        annotate: bool = True,
        # scref reference-construction params — only used when annotate=True,
        # and then ONLY to build the classifier for `predicted_annotation`
        # (colouring). Pass the SAME values as the contamination /
        # split_cell_metrics runs so the predicted types match those panels.
        lfc_floor: float = DEFAULT_LFC_FLOOR,
        score_quantile: float = DEFAULT_SCORE_Q,
        max_markers: int = DEFAULT_MAX_MARKERS,
        pval_cutoff: float = 0.01,
        min_markers_before_fallback: int = 5,
        min_scrna_cells: int = 50,
        wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
        # Split-family definition — MUST match the metrics parquet.
        min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
        min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
        min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
        min_daughters: int = DEFAULT_MIN_DAUGHTERS,
        recompute_families: bool = False,
    ) -> "SplitEmbeddingContext":
        """Build the standalone (reference-free) context.

        This is the entry point for `render_separate_umaps` /
        `render_neighbor_consistency`. It does exactly what those renderers
        need and nothing more:

          1. Resolve the split families (defines the parent set and the
             daughter set).
          2. Load the platform-segmentation parents and the EBB&Flow daughters
             and subset them to those families.
          3. Attach the per-cell obs the renderers read:
             `predicted_annotation` (colour), `split_kind`
             (same/cross-type stratification), `n_tx` (bin stratification),
             plus the daughter family back-references.

        There is no reference UMAP and no `sc.tl.ingest`. Each population's
        UMAP is fit later, independently, on its OWN gene panel by
        `_fit_standalone_umap` (called from the renderer).

        The one touch of the scref reference is the classifier used for
        `predicted_annotation`, and only when `annotate=True` (the
        default). That is the same per-cell classifier the rest of the
        paper types cells with — a label, NOT the embedding — so keeping it
        makes the landscape panel colour-consistent with the other figures.
        Set `annotate=False` to skip the classifier entirely (then
        `predicted_annotation` is 'unassigned' and the panel renders as a
        single-colour structural view; `split_kind` collapses to
        'same_type' since it is derived from the predictions).
        """
        ref = resolve_scrna_reference(cancer, scrna_reference)
        print(f"[split_embedding] build_standalone for {cancer}/{version} "
              f"(ref={ref}, annotate={annotate})", file=sys.stderr)

        # ---- 1. Split families: parent set + daughter set. ----
        families = split_cell_families(
            cancer=cancer, version=version,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx,
            min_daughters=min_daughters,
            recompute=recompute_families,
        )
        if len(families) == 0:
            raise ValueError(
                f"[split_embedding] {cancer}/{version}: no split families "
                f"found at the given thresholds — nothing to embed.")
        families = families.copy()
        families['parent_cell_id'] = families['parent_cell_id'].astype(str)
        families['cell_id'] = families['cell_id'].astype(str)
        parent_ids = families['parent_cell_id'].drop_duplicates().tolist()
        print(f"[split_embedding] {len(parent_ids):,} split parents, "
              f"{len(families):,} daughter rows", file=sys.stderr)

        # ---- 2. Load + subset the two populations. ----
        mm_adata = load_adata(cancer=cancer, method='MM Segmentation',
                              version=None)
        parent_adata = _subset_by_ids(mm_adata, parent_ids, what='MM parent')
        del mm_adata

        flow_adata = load_adata(cancer=cancer, method='EBB&Flow',
                                version=version, restrict_to_anchored=False)
        daughter_adata = _subset_by_ids(
            flow_adata, families['cell_id'].tolist(), what='EBB&Flow daughter')
        del flow_adata

        # ---- 3a. predicted_annotation (classifier only; no embedding). ----
        if annotate:
            reference, _ = get_reference(
                cancer, scrna_reference=ref, annotation_col=annotation_col,
                lfc_floor=lfc_floor, score_quantile=score_quantile,
                max_markers=max_markers, pval_cutoff=pval_cutoff,
                min_markers_before_fallback=min_markers_before_fallback,
                min_scrna_cells=min_scrna_cells,
                wrong_lfc_threshold=wrong_lfc_threshold)
            parent_adata.obs['predicted_annotation'] = reference.predict(
                parent_adata)
            daughter_adata.obs['predicted_annotation'] = reference.predict(
                daughter_adata)
        else:
            parent_adata.obs['predicted_annotation'] = 'unassigned'
            daughter_adata.obs['predicted_annotation'] = 'unassigned'

        # ---- 3b. n_tx (bin stratification for the consistency panel). ----
        for ad in (parent_adata, daughter_adata):
            if 'n_tx' not in ad.obs.columns:
                ad.obs['n_tx'] = np.asarray(ad.X.sum(axis=1)).ravel()

        # ---- 3c. daughter family back-references. --
        fam_by_cell = families.groupby('cell_id')
        n_parents = fam_by_cell['parent_cell_id'].nunique()
        parents_joined = fam_by_cell['parent_cell_id'].apply(
            lambda s: ",".join(sorted(set(s.astype(str)))))
        first_daughter_id = fam_by_cell['daughter_id'].first()
        daughter_adata.obs['n_parents_for_daughter'] = (
            daughter_adata.obs_names.map(n_parents).astype('Int64').values)
        daughter_adata.obs['parent_cell_ids'] = (
            daughter_adata.obs_names.map(parents_joined).values)
        daughter_adata.obs['daughter_id'] = (
            daughter_adata.obs_names.map(first_daughter_id).values)

        # ---- 3d. split_kind. ----
        split_kind = _classify_split_kind(
            families=families,
            parent_pred=parent_adata.obs['predicted_annotation'],
            daughter_pred=pd.Series(
                daughter_adata.obs['predicted_annotation'].values,
                index=daughter_adata.obs_names),
        )
        parent_adata.obs['split_kind'] = (
            parent_adata.obs_names.map(split_kind).fillna('unknown').values)
        fam_kinds = families.copy()
        fam_kinds['split_kind'] = fam_kinds['parent_cell_id'].astype(str).map(
            split_kind)
        daughter_kind = (
            fam_kinds.groupby('cell_id')['split_kind']
            .apply(lambda s: s.iloc[0] if s.nunique() == 1 else 'mixed'))
        daughter_adata.obs['split_kind'] = (
            daughter_adata.obs_names.map(daughter_kind)
            .fillna('unknown').values)

        return cls(
            cancer=cancer, version=version, scrna_reference=ref,
            annotation_col=annotation_col,
            parent_adata=parent_adata,
            daughter_adata=daughter_adata,
            families=families,
        )


# =============================================================================
# Internal helpers
# =============================================================================

def _subset_by_ids(adata: AnnData, ids, *, what: str) -> AnnData:
    """Subset `adata` to the UNIQUE obs ids in `ids`, warning on any missing.

    `ids` MAY legitimately contain duplicates: a de novo daughter cell can
    be a daughter of more than one platform-segmentation parent (a daughter qualifies on
    `split_fraction` of *each* parent's tx independently), so it appears
    as multiple rows in the families table — one per parent. Its
    transcript profile, however, is whatever EBB&Flow assigned it, which
    does not depend on the parent attribution. So in the embedding it is
    ONE cell at ONE coordinate.

    This function therefore returns one row per *unique* id (deduplicated,
    order-stable on first appearance). The per-family fan-out — attaching
    a daughter's metric to each (parent, daughter) family it belongs to —
    is the caller's job, done by joining the families table back onto the
    per-cell frame by `cell_id` (as the neighbour-consistency panel does
    when it splits daughters by split_kind). Keeping that fan-out out of
    here is what lets the UMAP use the per-cell grain (one point per
    daughter).
    """
    idx = adata.obs.index.astype(str)
    adata = adata.copy()
    adata.obs.index = idx

    raw = pd.Index([str(i) for i in ids])
    # Deduplicate, keeping first appearance for a deterministic order.
    want = raw[~raw.duplicated()]
    n_dup = len(raw) - len(want)
    if n_dup > 0:
        print(f"[split_embedding] {what}: {len(raw):,} id references collapse "
              f"to {len(want):,} unique cells ({n_dup:,} are repeat family "
              f"memberships — e.g. de novo daughters shared by >1 parent).",
              file=sys.stderr)

    present_set = set(adata.obs.index)
    keep = [i for i in want if i in present_set]
    missing = len(want) - len(keep)
    if missing > 0:
        warnings.warn(
            f"[split_embedding] {what}: {missing}/{len(want)} unique ids not "
            f"found in the adata; dropped.", stacklevel=2)
    return adata[keep, :].copy()


def _classify_split_kind(families: pd.DataFrame,
                          parent_pred: pd.Series,
                          daughter_pred: pd.Series) -> dict:
    """Label each split family 'cross_type' or 'same_type'.

    A family is 'same_type' iff every one of its daughters is predicted
    the SAME cell type (a lateral split of two adjacent like cells —
    both daughters correctly land in one reference cluster). Otherwise
    'cross_type' (the parent's transcript cloud resolved into distinct
    identities).

    Returns {parent_cell_id: 'cross_type'|'same_type'}.

    Parameters
    ----------
    families
        The split-family table — one row per (parent, daughter) family
        membership, with `parent_cell_id` and `cell_id` columns. A de
        novo daughter shared by several parents appears in several rows;
        each parent's family is evaluated over its own daughter rows.
    parent_pred
        Predicted type per parent, indexed by the bare parent_cell_id
        (the platform-segmentation parent obs name). Currently unused for the same/cross
        decision — kept so a future refinement (e.g. flagging families
        where no daughter matches the parent type) has it to hand.
    daughter_pred
        Predicted type per UNIQUE daughter cell, indexed by daughter
        `cell_id`. A daughter's predicted type does not depend on which
        parent claims it, so a single per-cell prediction is correct
        even though the cell may sit in multiple families.
    """
    _ = parent_pred  # reserved for a future parent-vs-daughter refinement
    daughter_pred = daughter_pred.copy()
    daughter_pred.index = daughter_pred.index.astype(str)

    fam = families[['parent_cell_id', 'cell_id']].copy()
    fam['parent_cell_id'] = fam['parent_cell_id'].astype(str)
    fam['cell_id'] = fam['cell_id'].astype(str)
    fam['pred'] = fam['cell_id'].map(daughter_pred)

    out = {}
    for parent_id, grp in fam.groupby('parent_cell_id'):
        n_types = grp['pred'].dropna().nunique()
        # n_types == 0 only if every daughter's prediction is missing
        # (shouldn't happen); treat as same_type degenerate case.
        out[parent_id] = 'cross_type' if n_types > 1 else 'same_type'
    return out


# =============================================================================
# Standalone separate-UMAP panel
# =============================================================================
# Each population (platform-segmentation parents, EBB&Flow daughters) gets its OWN
# independently fit UMAP — separate neighbours graph, separate
# `sc.tl.umap` call, each on its own gene panel. This is the plain
# descriptive "cell-type landscape before vs after" panel.
#
# Caveat, stated once in code so it is not forgotten: two independently
# fit UMAPs do NOT share a coordinate system. The panel shows the
# composition and within-population structure of each set; it does NOT
# license cross-panel geometric comparison ("daughter clusters look
# tighter" is the expected consequence of subdividing cells, independent
# of correctness). The quantitative test is the
# neighbour-consistency panel below, not the UMAP geometry.

def _fit_standalone_umap(adata: AnnData,
                          *,
                          n_pcs: int = DEFAULT_N_PCS,
                          n_neighbors: int = DEFAULT_N_NEIGHBORS,
                          seed: int = DEFAULT_EMBED_SEED,
                          scale: bool = True,
                          min_dist: float = 0.5) -> dict:
    """Fit an independent normalize -> log1p -> (scale) -> PCA -> neighbours
    -> UMAP on `adata`, using `adata`'s OWN gene panel.

    For platform-segmentation parents vs EBB&Flow daughters on the same dataset the panel is
    the platform panel, identical for both, so the two inputs are already
    on the same feature space. The two populations still get SEPARATE UMAP
    fits and therefore do NOT share a coordinate system (see the module
    note above).

    `scale` toggles the z-score step before PCA (standard Seurat/scanpy
    order; on by default). n_pcs and n_neighbors are guarded down for
    small populations so a small split-family subset does not error.

    Returns a dict with 'X_umap' (n_obs, 2) and 'X_pca' (n_obs, n_comps).
    The PCA matrix is exposed so the kNN neighbour-label-consistency test
    can run in the same PCA space the UMAP saw — picture and numbers on
    one geometry.
    """
    # normalize_total(1e4) + log1p on adata's own panel, densified
    # (PCA / scaling / UMAP want dense).
    work = normalize_log1p(adata.copy())
    if hasattr(work.X, "toarray"):
        work.X = work.X.toarray()

    # Guards: arpack needs n_comps < min(n_obs, n_vars); neighbours needs
    # n_neighbors < n_obs.
    n_comps = max(2, min(n_pcs, work.n_vars - 1, work.n_obs - 1))
    nn = min(n_neighbors, work.n_obs - 1)
    if n_comps != n_pcs or nn != n_neighbors:
        print(f"[split_embedding] _fit_standalone_umap: n_obs={work.n_obs}, "
              f"n_vars={work.n_vars} -> n_pcs={n_comps}, n_neighbors={nn}",
              file=sys.stderr)

    if scale:
        sc.pp.scale(work, max_value=10)
    sc.tl.pca(work, n_comps=n_comps, svd_solver='arpack', random_state=seed)
    sc.pp.neighbors(work, n_neighbors=nn, n_pcs=n_comps, random_state=seed)
    sc.tl.umap(work, random_state=seed, min_dist=min_dist)
    return {
        'X_umap': np.asarray(work.obsm['X_umap']),
        'X_pca': np.asarray(work.obsm['X_pca']),
    }


# -----------------------------------------------------------------------------
# Fine -> coarse cell-class mapping and palettes
# -----------------------------------------------------------------------------
# The coarse scheme is a 7-class grouping (Epithelial / Fibroblast / SMC /
# Endothelial / Myeloid / Lymphoid / Tumor), the lineages of the Fig. 3i
# type-pair panel plus Tumor. A fine type not in this map falls back to itself, so a
# vocabulary change surfaces as an unmapped label rather than a silent
# miscolour.

_FINE_TO_COARSE = {
    'Tumor':       'Tumor',
    'Epithelial':  'Epithelial',
    'Fibroblast':  'Fibroblast',
    'SMC':         'SMC',
    'Endothelial': 'Endothelial',
    # Myeloid lineage
    'Macrophage':  'Myeloid',
    'Monocyte':    'Myeloid',
    'DC':          'Myeloid',
    'Mast':        'Myeloid',
    # Lymphoid lineage
    'CD4T':        'Lymphoid',
    'CD8T':        'Lymphoid',
    'B':           'Lymphoid',
    'Plasma':      'Lymphoid',
}

# Coarse palette — 7 well-separated, print-safe hues. The large masses
# (Tumor, Fibroblast, the lineages) get maximally distinct colours so the
# before/after gestalt reads without consulting the legend.
_COARSE_PALETTE = {
    'Tumor':       '#117733',  # green
    'Epithelial':  '#DDCC77',  # sand
    'Fibroblast':  '#CC6677',  # rose
    'SMC':         '#88CCEE',  # light blue
    'Endothelial': '#999933',  # olive
    'Myeloid':     '#AA4499',  # purple
    'Lymphoid':    '#332288',  # indigo
}

# Fine palette — 13 distinguishable hues. Paul Tol 'muted' is only 10
# colours and several collide at scatter-point size (e.g. CD8T and Tumor
# in teal); this is a 13-colour
# set chosen so no two abundant types share a near-hue. Not strictly
# colour-blind-safe at 13 classes — no qualitative palette is — but the
# big masses (Tumor, CD8T, Fibroblast, Macrophage) are pulled maximally
# apart, which is what the figure needs.
_FINE_PALETTE_13 = {
    'Tumor':       '#117733',  # green
    'CD8T':        '#EE7733',  # orange   (was teal — de-collided from Tumor)
    'CD4T':        '#88CCEE',  # light blue
    'B':           '#332288',  # indigo
    'Plasma':      '#EE3377',  # magenta  (de-collided from B)
    'Macrophage':  '#882255',  # wine
    'Monocyte':    '#DDDDDD',  # light grey
    'DC':          '#44AA99',  # teal
    'Mast':        '#AA4499',  # purple
    'Fibroblast':  '#CC6677',  # rose
    'SMC':         '#999933',  # olive    (de-collided from CD4T)
    'Endothelial': '#DDCC77',  # sand
    'Epithelial':  '#000000',  # black    (rare; needs to stand out)
}


def _resolve_palette_and_labels(adata_obs_pred: pd.Series,
                                 color_by: str) -> tuple[pd.Series, dict]:
    """Return (labels, palette) for a given `color_by` mode.

    color_by='fine'   -> labels are the predicted types as-is; palette is
                         the 13-colour de-collided set.
    color_by='coarse' -> labels are the predicted types mapped through
                         _FINE_TO_COARSE; palette is the 7-colour set.
    """
    pred = adata_obs_pred.astype(str)
    if color_by == 'fine':
        return pred, dict(_FINE_PALETTE_13)
    if color_by == 'coarse':
        coarse = pred.map(lambda t: _FINE_TO_COARSE.get(t, t))
        unmapped = sorted(set(pred[~pred.isin(_FINE_TO_COARSE)]))
        if unmapped:
            warnings.warn(
                f"[split_embedding] coarse mode: {len(unmapped)} predicted "
                f"type(s) not in the fine->coarse map, kept as-is: "
                f"{unmapped}", stacklevel=2)
        return coarse, dict(_COARSE_PALETTE)
    raise ValueError(
        f"color_by must be 'fine' or 'coarse', got {color_by!r}")


def render_separate_umaps(
    ctx: SplitEmbeddingContext,
    *,
    color_by: str = "fine",
    panel_size_in: float = 3.6,
    point_size: float = 2.5,
    alpha: float = 0.6,
    n_pcs: int = DEFAULT_N_PCS,
    n_neighbors: int = DEFAULT_N_NEIGHBORS,
    seed: int = DEFAULT_EMBED_SEED,
    scale: bool = True,
    min_dist: float = 0.5,
    show_titles: bool = True,
    title_parent: str = "Platform segmentation original",
    title_daughter: str = "EBB&Flow split",
    legend: bool = True,
    shuffle_draw: bool = True,
    shuffle_seed: Optional[int] = None,
    _cached_umaps: Optional[tuple] = None,
    save_path: Optional[str] = None,
    save_png: bool = True,
):
    """Two-panel figure: independent UMAP of platform-segmentation parents (left) and
    EBB&Flow daughters (right), each coloured by predicted cell type.

    Each panel is its OWN UMAP fit (see module note above — the two do
    not share a coordinate frame). This is the descriptive cell-type
    landscape view, before vs. after splitting.

    Parameters
    ----------
    color_by : {'fine', 'coarse'}
        'fine'   — colour by the 13 classifier-predicted types, using a
                   13-colour de-collided palette (`_FINE_PALETTE_13`).
        'coarse' — collapse the 13 types onto the 7-class scheme
                   (Epithelial / Fibroblast / SMC / Endothelial / Myeloid /
                   Lymphoid / Tumor) and colour with the 7-colour palette.
                   Fewer, maximally-separated hues, so the before/after
                   comparison reads without the legend.
    point_size : float
        Marker size. Default 2.5 — small, so dense regions stay legible.
    alpha : float
        Marker alpha. Default 0.6. With `shuffle_draw` on, this is what
        lets overlapping classes blend rather than the top one winning;
        lower it (~0.3-0.5) for very dense panels.
    shuffle_draw : bool
        If True (default), draw all points in a single scatter call in a
        random order instead of one scatter per class. This removes the
        systematic z-order bias where the last-drawn class always sits on
        top in overlap regions - no class is preferentially occluded.
        Set False to draw one class at a time (layered).
    shuffle_seed : optional int
        Seed for the draw-order permutation, so the (randomised) figure
        is reproducible. Defaults to `seed` when None.
    _cached_umaps : optional (parent_fit, daughter_fit)
        Precomputed UMAP fits, as returned by a prior call. Each is a
        dict with 'X_umap' and 'X_pca'. Pass these to skip the (slow)
        UMAP fit on a second call — e.g. when rendering the fine and
        coarse panels back to back, or to share the fit with
        `compute_neighbor_label_consistency`. See figure_2.py.

    Returns
    -------
    (Figure, (parent_fit, daughter_fit)) — the figure plus the fitted
    embeddings (each a dict with X_umap and X_pca), so a caller can feed
    them back via `_cached_umaps` and reuse them for downstream tests.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if color_by not in ("fine", "coarse"):
        raise ValueError(
            f"color_by must be 'fine' or 'coarse', got {color_by!r}")

    # ---- UMAP coordinates: fit once, or reuse cached ----
    # Each population is embedded independently on its own gene panel.
    if _cached_umaps is not None:
        parent_fit, daughter_fit = _cached_umaps
    else:
        print("[split_embedding] fitting independent UMAP for MM parents...",
              file=sys.stderr)
        parent_fit = _fit_standalone_umap(
            ctx.parent_adata,
            n_pcs=n_pcs, n_neighbors=n_neighbors, seed=seed,
            scale=scale, min_dist=min_dist)
        print("[split_embedding] fitting independent UMAP for EBB&Flow "
              "daughters...", file=sys.stderr)
        daughter_fit = _fit_standalone_umap(
            ctx.daughter_adata,
            n_pcs=n_pcs, n_neighbors=n_neighbors, seed=seed,
            scale=scale, min_dist=min_dist)
    parent_umap = parent_fit['X_umap']
    daughter_umap = daughter_fit['X_umap']

    # ---- resolve labels + palette for the chosen granularity ----
    parent_labels, palette = _resolve_palette_and_labels(
        ctx.parent_adata.obs['predicted_annotation'], color_by)
    daughter_labels, _ = _resolve_palette_and_labels(
        ctx.daughter_adata.obs['predicted_annotation'], color_by)

    # Consistent legend / draw order: palette order, restricted to labels
    # actually present in either panel.
    present = set(parent_labels) | set(daughter_labels)
    ordered_labels = [c for c in palette if c in present]
    # any label present but missing from the palette (unmapped) appended
    ordered_labels += sorted(present - set(palette))

    fig, axes = plt.subplots(
        1, 2, figsize=(2 * panel_size_in, panel_size_in))

    # Draw order matters: within a single Axes, points plotted later are
    # painted on top. A per-class loop would layer whole
    # classes - whichever class came last in `ordered_labels` always sat
    # on top, which visually inflates that class in the crowded overlap
    # regions. `shuffle_draw` instead paints every point in one scatter
    # call in a random order, so no class is systematically occluded;
    # combined with `alpha` the overlap regions blend fairly. Each panel
    # gets its own permutation from a seeded RNG so figures reproduce.
    rng = np.random.default_rng(
        shuffle_seed if shuffle_seed is not None else seed)

    for ax, labels, umap, title in (
        (axes[0], parent_labels, parent_umap, title_parent),
        (axes[1], daughter_labels, daughter_umap, title_daughter),
    ):
        labels = np.asarray(labels)
        if shuffle_draw:
            point_colors = np.array(
                [palette.get(ct, '#444444') for ct in labels], dtype=object)
            order = rng.permutation(len(labels))
            ax.scatter(umap[order, 0], umap[order, 1],
                       s=point_size,
                       c=list(point_colors[order]),
                       alpha=alpha, linewidths=0, rasterized=True)
        else:
            # one scatter per class, in palette draw order
            for ct in ordered_labels:
                m = labels == ct
                if m.sum() == 0:
                    continue
                ax.scatter(umap[m, 0], umap[m, 1],
                           s=point_size,
                           c=palette.get(ct, '#444444'),
                           alpha=alpha, linewidths=0, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        if ax is axes[0]:
            ax.set_ylabel("UMAP 2")
        if show_titles:
            ax.set_title(title)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)

    if legend:
        handles = [
            Line2D([0], [0], marker='o', linestyle='',
                   markerfacecolor=palette.get(ct, '#444444'),
                   markeredgecolor='none', markersize=6, label=ct)
            for ct in ordered_labels
        ]
        leg = fig.legend(handles=handles, loc='center right',
                         frameon=False, borderaxespad=0.1,
                         handletextpad=0.4, labelspacing=0.3)
        # Keep the panels clear of the legend at whatever size it renders.
        fig.canvas.draw()
        legend_frac = leg.get_window_extent().width / fig.bbox.width + 0.01
    else:
        legend_frac = 0.0

    fig.tight_layout(rect=(0, 0, 1.0 - legend_frac, 1.0))

    for part, ad, labels, umap in (
            ('platform_seg_cells', ctx.parent_adata, parent_labels, parent_umap),
            ('ebbf_split_cells', ctx.daughter_adata, daughter_labels, daughter_umap)):
        # labels is a Series on the obs index (named 'cell_id'); take its values so
        # the frame keeps a plain RangeIndex and the cell_id column is not duplicated.
        attach_data(fig, pd.DataFrame({'cell_id': ad.obs_names.astype(str),
                                       'cell_type': np.asarray(labels),
                                       'umap_1': umap[:, 0], 'umap_2': umap[:, 1]}), part)
    if save_path is not None:
        fig.savefig(f"{save_path}.pdf", bbox_inches='tight', dpi=300)
        if save_png:
            fig.savefig(f"{save_path}.png", bbox_inches='tight', dpi=200)
        print(f"[split_embedding] saved {save_path}.pdf"
              + (f" / .png" if save_png else ""), file=sys.stderr)

    return fig, (parent_fit, daughter_fit)


# =============================================================================
# Neighbour-label consistency — the quantitative companion to the
# separate-UMAP landscape panel.
# =============================================================================
# What the test measures, said precisely:
#
#   For each cell, find its k nearest neighbours IN PCA SPACE (the same
#   PCA the standalone UMAP saw — so the numbers and the picture are on
#   consistent geometry). Count the fraction of those k neighbours whose
#   `predicted_annotation` (the scref classifier call) equals the cell's own.
#
# This is NOT "purity" — purity assumes a ground-truth label. We don't
# have ground truth; we have predicted labels from the same classifier.
# The right name is `neighbor_label_consistency`: cells that are near
# each other in expression space are assigned the same type more often
# after splitting than before. It is the local-neighbourhood twin of
# the Fig. 3a entropy panel (which measures
# per-cell classifier ambiguity); this measures whether the classifier
# is locally CONSISTENT in expression space, not whether it is right.
#
# What this test cannot prove
# ---------------------------
# * That daughter labels are correct (no ground truth here).
# * That separation in the UMAP picture is "real" — UMAP geometry is its
#   own beast; the test is in PCA space precisely to keep these apart.
#
# Confounds that have to be controlled, and how
# ---------------------------------------------
# * n_tx. Smaller cells have noisier expression, noisier neighbourhoods,
#   lower consistency. Daughters are systematically smaller-n_tx than
#   parents. -> Stratify by n_tx bins (the SAME bins as Fig. 3a–c: <250 / 250–499 / 500–999 / 1000–1499 / >=1500). Within-bin
#   comparison is apples-to-apples; the pooled number is not.
# * same-type vs. cross-type splits. Same-type-split daughters land in
#   already-coherent neighbourhoods and trivially score high — that is
#   the EASY case. -> Split out the daughter side into same_type /
#   cross_type / mixed columns; report each separately. Cross-type
#   daughters scoring higher than parents is the substantive result.
# * Statistical power. n is in the tens of thousands; a paired Wilcoxon
#   would return p=0 and tell you nothing. -> Report per-bin mean with
#   bootstrap 95% CI; the visible gap between bars (relative to the CI
#   width) carries the effect size.

# n_tx bins — kept identical to Fig. 3a–c so this panel reads
# as the local-neighbourhood twin of those.
NTX_BIN_EDGES  = [0, 250, 500, 1000, 1500, np.inf]
NTX_BIN_LABELS = ['<250', '250-499', '500-999', '1000-1499', '>=1500']


def _assign_ntx_bin(n_tx: np.ndarray) -> np.ndarray:
    """Map an array of n_tx to the figure-2 a–c bin labels."""
    idx = np.digitize(np.asarray(n_tx), bins=NTX_BIN_EDGES[1:-1], right=False)
    return np.asarray(NTX_BIN_LABELS)[idx]


def _knn_self_label_match(X: np.ndarray,
                           labels: np.ndarray,
                           k: int) -> np.ndarray:
    """For each row of X, the fraction of its k nearest neighbours (in X
    itself, excluding self) whose label equals the row's own.

    Returned values lie in [0, 1].
    """
    from sklearn.neighbors import NearestNeighbors

    if k >= len(X):
        raise ValueError(
            f"k={k} must be < n_cells={len(X)} for self-excluding kNN")

    # k+1 because the closest neighbour of any point in its own set is
    # itself; we drop column 0 of the indices to exclude self.
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, idx = nn.kneighbors(X)
    idx = idx[:, 1:]  # drop self
    labels = np.asarray(labels)
    neigh_labels = labels[idx]                            # (n, k)
    matches = (neigh_labels == labels[:, None]).sum(axis=1)
    return matches / k


def compute_neighbor_label_consistency(
    ctx: SplitEmbeddingContext,
    umaps: tuple,
    *,
    k: int = 15,
    space: str = 'pca',
    granularity: str = 'fine',
) -> pd.DataFrame:
    """Compute the per-cell neighbour-label consistency for parents and
    daughters, returning a tidy long-format DataFrame.

    Parameters
    ----------
    ctx
        The split-embedding context.
    umaps
        (parent_fit, daughter_fit) from `render_separate_umaps`. Each is
        a dict carrying 'X_umap' and 'X_pca'.
    k
        Number of nearest neighbours, excluding self. Default 15 — the
        scanpy `n_neighbors` default.
    space : {'pca', 'umap'}
        Coordinate space the kNN runs in.
        * 'pca'  — the substantive test. The PCA matrix carries the full
                   transcriptional variation the UMAP was distilled
                   from; kNN here measures whether cells close in
                   expression get the same label.
        * 'umap' — the visualisation geometry. Kept available because a
                   reader looking at the separate-UMAP picture is doing
                   this test with their eyes; quantifying it matters.
                   But UMAP optimises local neighbourhood preservation,
                   so a kNN-in-UMAP test is partly measuring 'did UMAP
                   succeed at its job' — not an independent witness of
                   the PCA-space picture. Report it as a companion to the
                   PCA-space test.
    granularity : {'fine', 'coarse'}
        Which label resolution to score against.
        * 'fine'   — the 13 classifier-predicted types directly. The harder,
                     more substantive test: a Macrophage neighbour of a
                     Monocyte cell is a MISMATCH even though both are
                     Myeloid.
        * 'coarse' — labels collapsed to the 7-class scheme via
                     `_FINE_TO_COARSE` (the same scheme as the coarse UMAP).
                     Mechanically easier — within-lineage neighbours now
                     count as matches — and the right companion to the
                     coarse UMAP visual. Fine is the panel in the paper.

    Returns
    -------
    DataFrame with columns:
        population, split_kind, n_tx_bin, consistency, n_tx, space,
        granularity. One row per cell.
    """
    if space not in ('pca', 'umap'):
        raise ValueError(f"space must be 'pca' or 'umap', got {space!r}")
    if granularity not in ('fine', 'coarse'):
        raise ValueError(
            f"granularity must be 'fine' or 'coarse', got {granularity!r}")
    coord_key = 'X_pca' if space == 'pca' else 'X_umap'

    parent_fit, daughter_fit = umaps
    rows = []

    for pop_name, ad, fit in (
        ('MM parent',         ctx.parent_adata,   parent_fit),
        ('EBB&Flow daughter', ctx.daughter_adata, daughter_fit),
    ):
        X = fit[coord_key]
        fine_labels = ad.obs['predicted_annotation'].astype(str).values
        if granularity == 'coarse':
            # Same fine -> coarse map the separate-UMAP coarse panel uses.
            # Unmapped labels fall back to themselves — surfaces a vocab
            # change as a same-fine self-comparison rather than silently
            # collapsing it.
            labels = np.array(
                [_FINE_TO_COARSE.get(t, t) for t in fine_labels])
        else:
            labels = fine_labels
        cons = _knn_self_label_match(X, labels, k=k)
        n_tx = np.asarray(ad.obs['n_tx'].values, dtype=float)
        bins = _assign_ntx_bin(n_tx)
        sk = ad.obs['split_kind'].astype(str).values

        rows.append(pd.DataFrame({
            'population': pop_name,
            'split_kind': sk,
            'n_tx_bin':   bins,
            'consistency': cons,
            'n_tx': n_tx,
            'space': space,
            'granularity': granularity,
        }))

    out = pd.concat(rows, ignore_index=True)
    out['n_tx_bin'] = pd.Categorical(
        out['n_tx_bin'], categories=NTX_BIN_LABELS, ordered=True)
    return out


def _bootstrap_mean_ci(values: np.ndarray,
                        n_boot: int = 1000,
                        ci: float = 0.95,
                        seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap mean with a percentile CI. Returns (mean, lo, hi)."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = values[idx].mean()
    alpha = (1 - ci) / 2
    return (float(values.mean()),
            float(np.quantile(means, alpha)),
            float(np.quantile(means, 1 - alpha)))


# -----------------------------------------------------------------------------
# Significance-bracket helpers for the consistency panel.
#
# These mirror the bracket machinery in the figure-2 metric panels
# (and in ebbf_analysis.figures.split_multidataset) so the consistency figure typesets the
# same way: a per-comparison Mann-Whitney, star tiers by p, star colour by
# direction, and point-based bracket geometry sized to the settled axes.
#
# Caveat: at single-dataset cell counts
# (n up to ~70k here) a per-cell Mann-Whitney underflows, so any real gap
# prints '****' almost everywhere and the stars stop discriminating *degree*.
# The bootstrap CIs remain the quantitative read; the stars only certify the
# sign of the parent -> daughter change. Report both.
# -----------------------------------------------------------------------------
def _mannwhitney(values_a, values_b, alternative="greater"):
    """(n_a, n_b, p). Mann-Whitney U of a vs b; NaN p if either arm < 3."""
    from scipy import stats as _stats
    a = np.asarray(values_a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(values_b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return len(a), len(b), np.nan
    try:
        res = _stats.mannwhitneyu(a, b, alternative=alternative)
        return len(a), len(b), float(res.pvalue)
    except ValueError:
        return len(a), len(b), np.nan


def _p_to_stars(p):
    """Star tier + colour for a one-sided p. Small p (tested direction) is
    black; p near 1 (the opposite direction is significant) is red."""
    if pd.isna(p):
        return "ns", "tab:gray"
    if p < 1e-4:      return "****", "black"
    if p < 1e-3:      return "***",  "black"
    if p < 1e-2:      return "**",   "black"
    if p < 5e-2:      return "*",    "black"
    if p > 1 - 1e-4:  return "****", "red"
    if p > 1 - 1e-3:  return "***",  "red"
    if p > 1 - 1e-2:  return "**",   "red"
    if p > 1 - 5e-2:  return "*",    "red"
    return "ns", "tab:gray"


def _pt_to_data(ax, fig, y_max, pt):
    """Point offset -> data-unit offset on this Axes' y-axis. Call after layout
    is settled (``fig.canvas.draw()``) so ``ax.get_position`` is final."""
    ax_height_pt = fig.get_size_inches()[1] * 72 * ax.get_position().height
    return (pt / ax_height_pt) * y_max


def _fit_bracket_ymax(group_tops, ax_h_pt, *, step_pt, h_pt, pad_pt,
                      text_h_pt=9.0, bracket_frac=1.0, min_headroom=1.05,
                      safety=1.04, fallback=None):
    """Smallest ``y_max`` so no stacked bracket (line + star) clips. ``group_tops``
    is an iterable of ``(m, k)``: top CI and number of stacked brackets. Bracket
    offsets are point-relative to axis height, so the data space a stack consumes
    scales with ``y_max``; solve per group and take the max. Same solver as the
    metric-panel stacks."""
    per_bracket_extra = h_pt + pad_pt + text_h_pt
    req = 0.0
    for m, k in group_tops:
        if not np.isfinite(m):
            continue
        req = max(req, m * min_headroom)
        if k > 0:
            consumed = (bracket_frac * k * step_pt + per_bracket_extra) / ax_h_pt
            denom = 1.0 - consumed
            if denom <= 0.05:
                req = max(req, m * 2.8)
            else:
                req = max(req, m / denom)
    if req <= 0:
        return fallback
    return req * safety


def render_neighbor_consistency(
    ctx: SplitEmbeddingContext,
    umaps: tuple,
    *,
    k: int = 15,
    space: str = 'pca',
    granularity: str = 'fine',
    n_boot: int = 1000,
    split_daughter_by_kind: bool = True,
    figsize: tuple = (7.0, 3.2),
    parent_color: str = '#d62728',
    daughter_color: str = '#9467bd',
    daughter_cross_color: str = '#44AA99',
    daughter_same_color: str = '#88CCEE',
    show_brackets: bool = True,
    bracket_alternative: str = 'greater',
    show_values: bool = False,
    value_fmt: str = '{:.2f}',
    value_fontsize: float = 6.5,
    save_path: Optional[str] = None,
    save_png: bool = True,
):
    """Render neighbour-label consistency as grouped bars per n_tx bin.

    See `compute_neighbor_label_consistency` for the metric. `space`
    selects PCA (substantive) or UMAP (visualisation-geometry companion).
    `granularity` selects fine (13-class, the harder test) or coarse
    (7-class, the companion to the coarse UMAP visual). Same n_tx bins
    as figure-2 panels a–c. Bootstrap 95% CIs.

    `show_brackets` overlays a per-bin Mann-Whitney bracket testing each
    EBB&Flow group against the platform-segmentation parent baseline, with
    star tiers by p and star *colour* by direction (`_p_to_stars`);
    `bracket_alternative='greater'` scores daughter > parent, so higher
    post-split consistency reads as black stars and a drop reads red. At these
    single-dataset n the per-cell test underflows and prints '****' for almost
    every non-trivial gap (see the note above the helpers) --- the stars certify
    the *sign* of the change; the bootstrap CIs carry the magnitude. The p-value
    of each EBB&Flow group vs the baseline is also returned in the summary's
    `pval_vs_parent` column (NaN for the baseline row).

    `show_values` prints each bar's mean (`value_fmt`) inside the bar, just
    below its lower CI whisker so it never meets the error bar or the
    brackets; text is white or black by the bar colour's luminance. A bar too
    short to hold its label gets it just above its upper CI instead.

    Returns (Figure, summary DataFrame).
    """
    import matplotlib.pyplot as plt

    df = compute_neighbor_label_consistency(
        ctx, umaps, k=k, space=space, granularity=granularity)

    # ---- build the per-(bin, group) summary table ----
    # The platform-segmentation parent is the common comparator every EBB&Flow group is bracketed
    # against; it heads both layouts (baseline flag = 4th tuple element).
    _BASELINE = 'Platform segmentation original'
    if split_daughter_by_kind:
        groups = [
            (_BASELINE,
             lambda r: r['population'] == 'MM parent',
             parent_color, True),
            ('EBB&Flow split (cross-type)',
             lambda r: (r['population'] == 'EBB&Flow daughter')
                       & (r['split_kind'] == 'cross_type'),
             daughter_cross_color, False),
            ('EBB&Flow split (same-type)',
             lambda r: (r['population'] == 'EBB&Flow daughter')
                       & (r['split_kind'] == 'same_type'),
             daughter_same_color, False),
        ]
    else:
        groups = [
            (_BASELINE,
             lambda r: r['population'] == 'MM parent',
             parent_color, True),
            ('EBB&Flow split',
             lambda r: r['population'] == 'EBB&Flow daughter',
             daughter_color, False),
        ]

    # Per-(group, bin) bootstrap-mean CI + the raw per-cell arrays for the
    # Mann-Whitney brackets.
    raw = {}
    for group_name, mask_fn, _c, _is_base in groups:
        sub = df[mask_fn(df)]
        for ntx_bin in NTX_BIN_LABELS:
            vals = np.asarray(
                sub.loc[sub['n_tx_bin'] == ntx_bin, 'consistency'].values,
                dtype=float)
            raw[group_name, ntx_bin] = vals[~np.isnan(vals)]

    summary_rows = []
    for group_name, _mask_fn, _c, is_base in groups:
        for ntx_bin in NTX_BIN_LABELS:
            vals = raw[group_name, ntx_bin]
            mean, lo, hi = _bootstrap_mean_ci(vals, n_boot=n_boot)
            if is_base:
                pval = np.nan
            else:
                _, _, pval = _mannwhitney(
                    vals, raw[_BASELINE, ntx_bin],
                    alternative=bracket_alternative)
            summary_rows.append({
                'group': group_name, 'n_tx_bin': ntx_bin,
                'mean': mean, 'ci_lo': lo, 'ci_hi': hi, 'n': len(vals),
                'pval_vs_parent': pval,
            })
    summary = pd.DataFrame(summary_rows)

    # ---- plot ----
    fig, ax = plt.subplots(figsize=figsize)
    n_groups = len(groups)
    bin_centers = np.arange(len(NTX_BIN_LABELS))
    bar_w = 0.8 / n_groups

    pos_lookup = {}
    for i, (group_name, _mask_fn, color, _is_base) in enumerate(groups):
        s = summary[summary['group'] == group_name].set_index('n_tx_bin')
        means = s.loc[NTX_BIN_LABELS, 'mean'].values
        lo = s.loc[NTX_BIN_LABELS, 'ci_lo'].values
        hi = s.loc[NTX_BIN_LABELS, 'ci_hi'].values
        x = bin_centers + (i - (n_groups - 1) / 2) * bar_w
        for b, xb in zip(NTX_BIN_LABELS, x):
            pos_lookup[group_name, b] = xb
        ax.bar(x, means, width=bar_w * 0.9, color=color,
               edgecolor='white', linewidth=0.5, label=group_name, zorder=2)
        ax.errorbar(x, means, yerr=[means - lo, hi - means],
                    fmt='none', ecolor='black', elinewidth=0.6,
                    capsize=1.5, zorder=3)

    ax.set_xticks(bin_centers)
    ax.set_xticklabels(NTX_BIN_LABELS)
    ax.set_xlabel("Assigned transcript count")
    ax.set_ylabel("Neighbor-label consistency")
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    leg = fig.legend(*ax.get_legend_handles_labels(), loc='upper center',
                     bbox_to_anchor=(0.5, 1.0), ncol=n_groups, frameon=False,
                     columnspacing=1.0, handlelength=1.2, borderaxespad=0.2)
    fig.canvas.draw()
    legend_frac = leg.get_window_extent().height / fig.bbox.height

    # ---- size the y-axis and draw the significance brackets ----
    ci_his = summary['ci_hi'].values
    top_ci = float(np.nanmax(ci_his)) if np.isfinite(ci_his).any() else 1.0
    y_max = max(1.0, top_ci * 1.05)
    ax.set_ylim(0, y_max)
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_frac))

    if show_brackets:
        fig.canvas.draw()               # settle layout for point-based geometry
        ax_h_pt = fig.get_size_inches()[1] * 72 * ax.get_position().height
        # (m, k) per bin: tallest CI, and how many EBB&Flow groups sit above it.
        non_baseline = [g for g, _f, _c, ib in groups if not ib]
        tops = []
        for b in NTX_BIN_LABELS:
            his = [summary.loc[(summary['group'] == g)
                               & (summary['n_tx_bin'] == b), 'ci_hi'].values
                   for g, _f, _c, _ib in groups]
            his = [float(v[0]) for v in his if len(v) and np.isfinite(v[0])]
            if not his:
                continue
            k = sum(len(raw[g, b]) >= 3 for g in non_baseline) \
                if len(raw[_BASELINE, b]) >= 3 else 0
            tops.append((max(his), k))
        fitted = _fit_bracket_ymax(tops, ax_h_pt, step_pt=14, h_pt=5,
                                   pad_pt=3.5, fallback=y_max)
        y_max = max(y_max, fitted) if fitted else y_max
        ax.set_ylim(0, y_max)
        fig.canvas.draw()

        if y_max > 1.0:                 # mark the attainable ceiling
            ax.axhline(1.0, color='0.6', lw=0.6, ls=':', zorder=1)

        h = _pt_to_data(ax, fig, y_max, 5)
        step = _pt_to_data(ax, fig, y_max, 14)
        text_pad = _pt_to_data(ax, fig, y_max, 3.5)
        adrop = _pt_to_data(ax, fig, y_max, 2.5)
        for b in NTX_BIN_LABELS:
            if len(raw[_BASELINE, b]) < 3:
                continue
            x_base = pos_lookup[_BASELINE, b]
            his = [float(summary.loc[(summary['group'] == g)
                                     & (summary['n_tx_bin'] == b),
                                     'ci_hi'].values[0])
                   for g, _f, _c, _ib in groups]
            his = [v for v in his if np.isfinite(v)]
            if not his:
                continue
            y = max(his)
            for g in reversed(non_baseline):
                if len(raw[g, b]) < 3:
                    continue
                x2 = pos_lookup[g, b]
                y = y + step
                _, _, p = _mannwhitney(raw[g, b], raw[_BASELINE, b],
                                       alternative=bracket_alternative)
                txt, color = _p_to_stars(p)
                cur_pad = text_pad - (adrop if '*' in txt else 0)
                ax.plot([x_base, x_base, x2, x2], [y, y + h, y + h, y],
                        lw=0.9, color='k')
                ax.text((x_base + x2) / 2, y + h + cur_pad, txt, ha='center',
                        va='bottom', color=color, fontsize=8)

    if show_values:
        # Runs after the brackets so the y-limit, and hence the point->data
        # conversion, is final.
        fig.canvas.draw()
        y_top = ax.get_ylim()[1]
        pad = _pt_to_data(ax, fig, y_top, 2.0)
        text_h = _pt_to_data(ax, fig, y_top, value_fontsize * 1.25)
        for group_name, _mask_fn, color, _is_base in groups:
            s = summary[summary['group'] == group_name].set_index('n_tx_bin')
            inside_color = _contrast_text_color(color)
            for b in NTX_BIN_LABELS:
                m, lo, hi = s.loc[b, ['mean', 'ci_lo', 'ci_hi']]
                if not np.isfinite(m):
                    continue
                x = pos_lookup[group_name, b]
                lo = lo if np.isfinite(lo) else m
                hi = hi if np.isfinite(hi) else m
                if lo - pad - text_h >= pad:      # fits inside the bar
                    ax.text(x, lo - pad, value_fmt.format(m), ha='center',
                            va='top', color=inside_color,
                            fontsize=value_fontsize, zorder=4)
                else:                             # too short: sit above CI
                    ax.text(x, hi + pad, value_fmt.format(m), ha='center',
                            va='bottom', color='black',
                            fontsize=value_fontsize, zorder=4)

    attach_data(fig, df[['population', 'split_kind', 'n_tx_bin', 'n_tx', 'consistency']], 'per_cell')
    attach_data(fig, summary.assign(test=f'one-sided Mann-Whitney U ({bracket_alternative}) '
                                         'vs platform segmentation original'), 'bars')
    if save_path is not None:
        fig.savefig(f"{save_path}.pdf", bbox_inches='tight', dpi=300)
        if save_png:
            fig.savefig(f"{save_path}.png", bbox_inches='tight', dpi=200)
        print(f"[split_embedding] saved {save_path}.pdf"
              + (f" / .png" if save_png else ""), file=sys.stderr)

    return fig, summary


def _contrast_text_color(color) -> str:
    """'white' on dark fills, 'black' on light ones (WCAG relative luminance)."""
    from matplotlib.colors import to_rgb
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in to_rgb(color)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return 'black' if lum > 0.4 else 'white'

# =============================================================================
# Cached neighbour-consistency table (per-cell UMAP coords + consistency)
# =============================================================================
#
# `render_neighbor_consistency` / `compute_neighbor_label_consistency` above are
# the interactive path: build the context in a figure script, fit the two UMAPs,
# score, and plot. For the all-cancer sweep we instead cache one tidy parquet
# per cancer holding, per cell:
#
#     population ('MM parent' | 'EBB&Flow daughter'), cell_id,
#     predicted_annotation, split_kind, n_tx, n_tx_bin,
#     umap_1, umap_2, and the neighbour-label consistency in every
#     (space, granularity) combination as cons_<space>_<gran>.
#
# The parent vs. daughter grouping the summary figure reduces on is the
# `population` column. Caching follows the sibling analysis modules: a
# params-hashed parquet under the EBB&Flow results folder, with the scref
# reference hash (`refh`) folded into the key so the table can never outlive
# the classifier that produced its `predicted_annotation` labels.

METHOD = "EBB&Flow"

DEFAULT_KNN_K = 15
DEFAULT_UMAP_MIN_DIST = 0.5
DEFAULT_SCALE = True
_ALL_SPACES = ("pca", "umap")
_ALL_GRANULARITIES = ("fine", "coarse")


def _normalize_version(version: Optional[str]) -> Optional[str]:
    return _shared_normalize_version(METHOD, version)


def _write_parquet(df: pd.DataFrame, path: str) -> None:
    """Atomic parquet write (tmp-then-replace); mirrors the sibling modules."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _consistency_cache_path(
    cancer: str, version: Optional[str], *,
    reference_hash: str, scrna_reference: str, annotation_col: str,
    min_split_fraction: float, min_daughter_n_tx: int, min_parent_n_tx: int,
    min_daughters: int, k: int, n_pcs: int, n_neighbors: int,
    umap_min_dist: float, scale: bool, seed: int,
) -> str:
    params = {
        "msf": min_split_fraction, "mdtx": min_daughter_n_tx,
        "mptx": min_parent_n_tx, "mdau": min_daughters,
        "k": k, "npcs": n_pcs, "nnb": n_neighbors,
        "umd": umap_min_dist, "scale": int(bool(scale)), "seed": seed,
        **annotation_col_param(annotation_col),
        "ref": scrna_reference, "refh": reference_hash,
    }
    return _shared_cache_path_fn(
        cancer, METHOD, _normalize_version(version),
        "split_neighbor_consistency", params)


def _resolve_consistency_path(
    cancer: str, version: Optional[str] = None, *,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    k: int = DEFAULT_KNN_K, n_pcs: int = DEFAULT_N_PCS,
    n_neighbors: int = DEFAULT_N_NEIGHBORS,
    umap_min_dist: float = DEFAULT_UMAP_MIN_DIST, scale: bool = DEFAULT_SCALE,
    seed: int = DEFAULT_EMBED_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
) -> str:
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col)
    return _consistency_cache_path(
        cancer, _normalize_version(version), reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        k=k, n_pcs=n_pcs, n_neighbors=n_neighbors,
        umap_min_dist=umap_min_dist, scale=scale, seed=seed)


def is_cached_neighbor_consistency(cancer: str, version: Optional[str] = None,
                                   **kwargs) -> bool:
    """True if `neighbor_consistency_table` would hit its parquet cache."""
    return os.path.isfile(_resolve_consistency_path(cancer, version, **kwargs))


def neighbor_consistency_table(
    cancer: str,
    version: Optional[str] = None,
    *,
    k: int = DEFAULT_KNN_K,
    n_pcs: int = DEFAULT_N_PCS,
    n_neighbors: int = DEFAULT_N_NEIGHBORS,
    umap_min_dist: float = DEFAULT_UMAP_MIN_DIST,
    scale: bool = DEFAULT_SCALE,
    seed: int = DEFAULT_EMBED_SEED,
    spaces: tuple = _ALL_SPACES,
    granularities: tuple = _ALL_GRANULARITIES,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    ctx: Optional["SplitEmbeddingContext"] = None,
    recompute: bool = False,
    recompute_references: bool = False,
) -> pd.DataFrame:
    """Per-cell UMAP coordinates + neighbour-label consistency, cached.

    One row per cell across BOTH populations (platform-segmentation parents and EBB&Flow
    daughters), distinguished by the `population` column. Each population's
    UMAP is fit independently on its own gene panel (see the module note); the
    kNN consistency is scored in each requested `space` ('pca' is the
    substantive test, 'umap' the visual companion) at each `granularity`
    ('fine' = 13 predicted types, 'coarse' = 7-class lineage collapse), and
    written as one `cons_<space>_<gran>` column per combination.

    `ctx` optionally passes a pre-built `SplitEmbeddingContext` (annotate=True)
    to skip the rebuild; when omitted it is built here. The split-family
    thresholds must match the metrics parquet, exactly as for the renderers.

    Returns the tidy DataFrame; also written to a params-hashed parquet.
    """
    version = _normalize_version(version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col,
        recompute=recompute_references)

    cache = _consistency_cache_path(
        cancer, version, reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        k=k, n_pcs=n_pcs, n_neighbors=n_neighbors,
        umap_min_dist=umap_min_dist, scale=scale, seed=seed)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    if ctx is None:
        ctx = SplitEmbeddingContext.build_standalone(
            cancer, version, annotation_col=annotation_col,
            scrna_reference=scrna_reference, annotate=True,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
            recompute_families=recompute)

    parent_fit = _fit_standalone_umap(
        ctx.parent_adata, n_pcs=n_pcs, n_neighbors=n_neighbors, seed=seed,
        scale=scale, min_dist=umap_min_dist)
    daughter_fit = _fit_standalone_umap(
        ctx.daughter_adata, n_pcs=n_pcs, n_neighbors=n_neighbors, seed=seed,
        scale=scale, min_dist=umap_min_dist)

    frames = []
    for pop_name, ad, fit in (
        ("MM parent", ctx.parent_adata, parent_fit),
        ("EBB&Flow daughter", ctx.daughter_adata, daughter_fit),
    ):
        fine = ad.obs["predicted_annotation"].astype(str).values
        n_tx = np.asarray(ad.obs["n_tx"].values, dtype=float)
        df = pd.DataFrame({
            "cancer": cancer,
            "version": version,
            "population": pop_name,
            "cell_id": ad.obs_names.astype(str).values,
            "predicted_annotation": fine,
            "split_kind": ad.obs["split_kind"].astype(str).values,
            "n_tx": n_tx,
            "n_tx_bin": _assign_ntx_bin(n_tx).astype(str),
            "umap_1": fit["X_umap"][:, 0],
            "umap_2": fit["X_umap"][:, 1],
        })
        # kNN guarded down for tiny populations (self-excluding kNN needs
        # k < n_cells); a population too small to score gets NaN consistency
        # rather than raising, so one degenerate cancer never aborts a worker.
        kk = min(k, len(df) - 1) if len(df) > 1 else 0
        for space in spaces:
            X = fit["X_pca"] if space == "pca" else fit["X_umap"]
            for gran in granularities:
                labels = (np.array([_FINE_TO_COARSE.get(t, t) for t in fine])
                          if gran == "coarse" else fine)
                col = f"cons_{space}_{gran}"
                df[col] = (_knn_self_label_match(X, labels, k=kk)
                           if kk >= 1 else np.nan)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["k"] = k

    n_par = int((out["population"] == "MM parent").sum())
    n_dau = int((out["population"] == "EBB&Flow daughter").sum())
    if "cons_pca_fine" in out.columns:
        mp = out.loc[out["population"] == "MM parent", "cons_pca_fine"].mean()
        md = out.loc[out["population"] == "EBB&Flow daughter",
                     "cons_pca_fine"].mean()
        print(f"[split_embedding] {cancer}/{version}: {n_par:,} parents, "
              f"{n_dau:,} daughters; mean cons_pca_fine "
              f"parent={mp:.3f} daughter={md:.3f} (Δ {md - mp:+.3f})",
              file=sys.stderr)

    _write_parquet(out, cache)
    return out


def compute_all_split_embedding(
    cancer: str,
    version: Optional[str] = None,
    method: str = METHOD,
    *,
    k: int = DEFAULT_KNN_K,
    n_pcs: int = DEFAULT_N_PCS,
    n_neighbors: int = DEFAULT_N_NEIGHBORS,
    umap_min_dist: float = DEFAULT_UMAP_MIN_DIST,
    scale: bool = DEFAULT_SCALE,
    seed: int = DEFAULT_EMBED_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS,
    recompute: bool = False,
    recompute_references: bool = False,
) -> dict:
    """Compute (and cache) the neighbour-consistency table for one cancer.

    `method` is accepted for signature symmetry with the sibling modules'
    `compute_all_*`; this module is EBB&Flow-only.
    """
    if method not in (METHOD, "EBB&Flow (cross)"):
        raise ValueError(
            f"split_embedding is EBB&Flow-only; got method={method!r}")
    out = neighbor_consistency_table(
        cancer, version, k=k, n_pcs=n_pcs, n_neighbors=n_neighbors,
        umap_min_dist=umap_min_dist, scale=scale, seed=seed,
        annotation_col=annotation_col, scrna_reference=scrna_reference,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        recompute=recompute, recompute_references=recompute_references)
    return {"split_neighbor_consistency": out}
