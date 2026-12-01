"""De novo cell analyses (Fig. 4): what EBB&Flow's non-anchored cells carry.

EBB&Flow cells are either anchored on a segmented nucleus or built without one
("de novo"). Only that distinction matters here, so the module works with any
cell_category vocabulary (see ebbf_analysis.cells).

Entry points
------------
denovo_cell_loads(cancer, version, ...)
    Per-cell transcript budget for every EBB&Flow cell (no de novo floor):
    predicted type, anchored flag, n_tx, on-panel total and on-target marker
    transcripts.
denovo_quality_comparator_table(cancer, version, ...)
    Per-cell quality metrics for three populations -- EBB&Flow de novo (n_tx >=
    denovo_min_ntx), EBB&Flow anchored, and platform segmentation -- typed and scored
    by one scref reference, as the yardstick for the matched-n_tx comparison.

Typing and markers come from the sample's scref reference
(ebbf_analysis.references.get_reference), the object every contamination metric
uses; every cache key carries its refh. Results are cached per (cancer,
EBB&Flow, version) under cache_root.

The de novo floor (DEFAULT_DENOVO_MIN_NTX = 50 transcripts) keeps a non-anchored
cell only if its n_tx clears it; anchored cells are never filtered.
"""

from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np
import pandas as pd
from anndata import AnnData

from ebbf_analysis.io import load_adata
from ebbf_analysis.references import resolve_scrna_reference
from ebbf_analysis.registry import normalize_version as _shared_normalize_version
from ebbf_analysis.cache import (cache_path as _shared_cache_path_fn, annotation_col_param)
from ebbf_analysis.references.build import (DEFAULT_LFC_FLOOR, DEFAULT_SCORE_Q, DEFAULT_MAX_MARKERS, DEFAULT_WRONG_LFC, CLASSIFIER_RANDOM_STATE)
from ebbf_analysis.references import (get_reference)
from ebbf_analysis.cells import ANCHORED_LABELS as _ANCHORED_LABEL_SET
from ebbf_analysis.cells import is_anchored as _is_anchored
_ANCHORED_LABELS = sorted(_ANCHORED_LABEL_SET)


# =============================================================================
# Defaults
# =============================================================================
# De novo n_tx filter: an absolute transcript floor below which non-anchored
# cells are dropped before counting. None disables. Applied to non-anchored
# cells only; anchored cells are never filtered.
#
# Default 50. Chosen from a marker-consistency diagnostic by n_tx: below
# ~50 transcripts, cells of EITHER
# segmentation mode (anchored and de novo track each other) carry too few
# transcripts to type reliably, so this is a "don't type near-empty cells"
# hygiene floor rather than a de-novo-specific correction. It is a raw count,
# not a percentile of the anchored size distribution — anchored cells are
# nucleus-backed and systematically larger, so a percentile of their n_tx
# would be an awkward bar for de novo cells, and the diagnostic curve is in
# raw transcripts.
DEFAULT_DENOVO_MIN_NTX: Optional[float] = 50




# =============================================================================
# scref reference access
# =============================================================================
# Every de novo analysis needs the per-dataset scref reference for two things:
# the per-cell-type marker sets (`reference.markers`) and the cell-type
# classifier (`reference.predict` / `reference.predict_proba`). Both come from
# the SAME object analyses.contamination builds and caches, so the markers and
# typing are byte-identical across the two modules. We forward the
# marker-construction params so the cache key (and therefore the reference
# identity) matches analyses.contamination's defaults and the lung cohort
# reuses its single shared LuCA reference.
def _get_reference(cancer: str, *,
                   scrna_reference: Optional[str],
                   annotation_col: str,
                   lfc_floor: float,
                   score_quantile: float,
                   max_markers: int,
                   pval_cutoff: float,
                   min_markers_before_fallback: int,
                   min_scrna_cells: int,
                   recompute: bool):
    """Build-or-load the per-dataset scref reference (markers + classifier +
    panel). Thin forwarder onto analyses.contamination.get_reference so the de
    novo analyses share that module's cached reference exactly.

    Returns ``(reference, reference_hash)``. The hash (the `refh` token from
    get_reference) is the SINGLE identifier of the reference object: it folds
    in every marker / wrong-gene / classifier construction parameter, including
    the count-thinning classifier augmentation (on by default for every
    reference). De novo caches key on this hash (via
    `_ref_params`), exactly like analyses.contamination's result caches, so a
    change to the reference -- e.g. the augmented classifier -- re-routes every
    de novo result cache instead of silently serving a stale parquet.
    """
    ref, reference_hash = get_reference(
        cancer,
        scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        lfc_floor=lfc_floor,
        score_quantile=score_quantile,
        max_markers=max_markers,
        pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells,
        # wrong-gene params are irrelevant to the de novo analyses (no wrong
        # genes used here) but DO enter the reference hash, so pass the same
        # defaults analyses.contamination uses to land on the identical cached
        # reference rather than building a second copy.
        wrong_lfc_threshold=DEFAULT_WRONG_LFC,
        classifier_random_state=CLASSIFIER_RANDOM_STATE,
        recompute=recompute,
    )
    return ref, reference_hash


def _ref_params(reference_hash: str, scrna_reference: str,
                annotation_col: str) -> dict:
    """Reference-identity fragment for every de novo cache key.

    Mirrors `analyses.contamination._metric_params`: the marker / wrong-gene /
    classifier construction params are NOT listed individually -- they are all
    captured by `reference_hash` (`refh`), which identifies the scref reference
    object. `ref` (the reference id) and `annot` are kept as explicit keys for
    readable cache filenames even though they also feed `refh`.

    So de novo caches invalidate on any reference change exactly like the
    contamination caches.
    """
    out = {'ref': scrna_reference, 'refh': reference_hash}
    out.update(annotation_col_param(annotation_col))
    return out


def _markers_as_dict(reference) -> dict:
    """`reference.markers` (a scref.MarkerSet) as a plain {cell_type: list}
    dict, the shape this module's transcript-binning code expects.

    The MarkerSet is indexable and iterable; it is materialized to a dict for
    the downstream polars join and per-cell summation.
    """
    return {ct: sorted(reference.markers[ct]) for ct in reference.markers}


# =============================================================================
# Method / version handling
# =============================================================================
def _normalize_version(method: str, version: Optional[str]) -> Optional[str]:
    return _shared_normalize_version(method, version)






# =============================================================================
# Internal utilities
# =============================================================================


def _cache_path(cancer: str, method: str, version: Optional[str],
                analysis: str, params: dict) -> str:
    return _shared_cache_path_fn(cancer, method, version, analysis, params)










# =============================================================================
# Per-cell marker load
# =============================================================================
# Each EBB&Flow cell's on-target marker transcripts and its per-cell
# load table (used by denovo_cell_loads).




def _per_cell_marker_tx(adata: AnnData, predicted: np.ndarray,
                        markers: dict) -> np.ndarray:
    """Per-cell sum of transcripts in markers[predicted_type].

    Vectorized by grouping cells by predicted type and summing the marker
    columns for that type. Cells whose predicted type is not a key in
    `markers` (a class with no marker set) get 0. Mirrors the marker side of
    the scref contamination metrics (sum of on-target marker counts per cell).
    """
    from scipy.sparse import issparse
    X = adata.X
    if not issparse(X):
        from scipy.sparse import csr_matrix
        X = csr_matrix(X)
    X = X.tocsr()
    var_names = list(adata.var_names)
    var_to_col = {g: i for i, g in enumerate(var_names)}
    var_set = set(var_names)

    n = X.shape[0]
    marker_tx = np.zeros(n, dtype=float)
    for ct in np.unique(predicted):
        if ct not in markers:
            continue
        cols = [var_to_col[g] for g in markers[ct] if g in var_set]
        if not cols:
            continue
        idx = np.where(predicted == ct)[0]
        sub = X[idx, :][:, cols]
        s = np.asarray(sub.sum(axis=1)).flatten() if issparse(sub) else sub.sum(axis=1)
        marker_tx[idx] = s.astype(float)
    return marker_tx


def _per_cell_load_table(
        cancer, method, norm_version, *,
        reference, annotation_col, scrna_reference):
    """Per-cell load table for EBB&Flow (non-anchored cells included, NO de
    novo floor): one row per cell with predicted type, anchored flag, total
    transcript count, and on-target marker transcript count.

    Returned unbinned by `denovo_cell_loads` for the transcript-budget
    analysis. `n_tx` is the obs assignment count — the quantity the
    `denovo_min_ntx` floor acts on; `total_tx` is the on-panel expression row
    sum used as the marker-fraction denominator.

    Typing is done by the reference classifier on the RAW adata, the same
    typing every contamination metric uses. Markers come from the same
    reference (`reference.markers`), restricted to the fixed panel.

    Returns columns:
        ef_cell_id, cell_type, is_anchored, n_tx, total_tx, marker_tx, marker_frac
    """
    adata = load_adata(
        cancer=cancer, method=method, version=norm_version,
        restrict_to_anchored=False,
    )
    obs = adata.obs
    if "n_tx" not in obs.columns:
        raise ValueError("EBB&Flow adata.obs missing 'n_tx'.")
    if "cell_category" not in obs.columns:
        raise ValueError("EBB&Flow adata.obs missing 'cell_category'.")

    markers = _markers_as_dict(reference)
    predicted = reference.predict(adata)

    from scipy.sparse import issparse
    X = adata.X
    total_tx = (np.asarray(X.sum(axis=1)).flatten() if issparse(X)
                else np.asarray(X).sum(axis=1)).astype(float)
    marker_tx = _per_cell_marker_tx(adata, predicted, markers)
    with np.errstate(invalid='ignore', divide='ignore'):
        marker_frac = np.where(total_tx > 0, marker_tx / total_tx, np.nan)

    return pd.DataFrame({
        'ef_cell_id': np.asarray(obs.index.values),
        'cell_type': predicted,
        'is_anchored': _is_anchored(obs["cell_category"]),
        'n_tx': obs["n_tx"].values.astype(float),
        'total_tx': total_tx,
        'marker_tx': marker_tx,
        'marker_frac': marker_frac,
    })




# =============================================================================
# De novo cell loads (per-cell transcript budget)
# =============================================================================
# The transcript-budget view: a bin's marker mass is a fixed pool partitioned
# between nucleus-anchored and de novo cells, and the `denovo_min_ntx` floor is
# the only real constraint on how many de novo cells can be carved out. This
# entry point returns the per-cell transcript loads (no floor) so a figure
# script can ask whether de novo cells carry normal transcript loads or sit at
# the floor, and sweep the floor in memory.


def _cell_loads_params(reference_hash, scrna_reference, annotation_col) -> dict:
    """Cache key for denovo_cell_loads: scref reference identity (`refh`) + annot.
    No bin/floor/edges — the per-cell loads are independent of those."""
    return _ref_params(reference_hash, scrna_reference, annotation_col)


def denovo_cell_loads(
    cancer: str,
    version: str,
    *,
    cross: bool = False,
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    recompute: bool = False,
) -> pd.DataFrame:
    """Per-cell transcript loads for EBB&Flow, anchored vs de novo, NO n_tx
    floor applied. Raw material for the transcript-budget analysis: how the
    local transcript pool is partitioned between nucleus-anchored and de novo
    cells, and whether de novo cells carry normal loads or sit at the floor.

    No de novo n_tx floor is applied — callers apply candidate floors as an
    in-memory filter on `n_tx`, which is exactly the sweep the floor-robustness
    analysis needs (one load, all floors).

    EBB&Flow-only by construction. `cross=True` selects the cross-dataset
    inference variant ("EBB&Flow (cross)"); there is no general `method`
    argument because no other segmentation has de novo cells.

    Returns one row per cell:
        cancer, method, version, ef_cell_id, cell_type, is_anchored,
        n_tx, total_tx, marker_tx, marker_frac
    """
    method = "EBB&Flow (cross)" if cross else "EBB&Flow"
    norm_version = _normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)

    reference, reference_hash = _get_reference(
        cancer,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells, recompute=recompute,
    )

    params = _cell_loads_params(
        reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
    )
    cache = _cache_path(cancer, method, norm_version,
                        'denovo_cell_loads', params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    cell = _per_cell_load_table(
        cancer, method, norm_version,
        reference=reference,
        annotation_col=annotation_col, scrna_reference=scrna_reference,
    )
    cell.insert(0, 'version', norm_version)
    cell.insert(0, 'method', method)
    cell.insert(0, 'cancer', cancer)
    cell.to_parquet(cache, index=False)
    return cell


# =============================================================================
# Cross-method quality comparator (the yardstick)
# =============================================================================
# A bare anchored-vs-de novo gap has no scale: a Cliff's delta or a marker-
# fraction difference is only "large" or "small" relative to differences this
# same metric assigns between two segmentations everyone already treats as
# producing real cells. This comparator supplies that yardstick by scoring
# THREE populations through the IDENTICAL scref reference, classifier, and
# per-cell metrics:
#
#   ef_denovo    EBB&Flow non-anchored cells   (the population in question)
#   ef_anchored  EBB&Flow nucleus-anchored cells (the real-cell baseline)
#   mm_anchored  platform-segmentation cells          (a DIFFERENT segmentation's
#                                                real cells — the scale bar)
#
# The interpretive move: read the de-novo-vs-ef_anchored gap against the
# ef_anchored-vs-mm_anchored gap, at the SAME n_tx stratum. If the former is
# within the envelope of the latter, the de novo gap is no larger than an
# ordinary between-method difference. Platform segmentation has no de novo cells, so this is the
# UNPAIRED, same-predicted-type comparator (chosen for robustness: no nucleus-
# id join required). Both EBB and platform-segmentation cells are typed by reference.predict, so a
# population difference cannot be a typing artifact.
#
# Size axis: cells are binned on `n_total_tx` (the on-panel expression row sum
# the fraction metrics use as their denominator), NOT obs['n_tx'] — n_total_tx
# is defined identically for any method's adata, whereas obs['n_tx'] is an
# EBB&Flow assignment count that platform segmentation need not carry or define the same way. The
# figure script bins n_total_tx with the shared split-cell edges so all three
# populations sit on identical strata in every cell-type panel.

def _score_three_metrics(reference, adata, *, min_cells: int):
    """Score the three scref per-cell metrics on `adata` and merge to one frame
    keyed on positional cell_index. Shared by the EBB quality table and the
    cross-method comparator so EBB and platform segmentation are scored byte-identically.

    Returns columns: cell_index, cell_type, marker_enrichment, n_total_tx,
    contamination_enrichment, contam_to_marker_ratio, has_marker_tx.
    """
    me = reference.marker_enrichment(adata, per="cell", min_cells=min_cells)
    me = me[["cell_index", "cell_type", "enrichment", "n_total_tx"]].rename(
        columns={"enrichment": "marker_enrichment"})
    ce = reference.contamination_enrichment(adata, per="cell",
                                            min_cells=min_cells)
    ce = ce[["cell_index", "enrichment"]].rename(
        columns={"enrichment": "contamination_enrichment"})
    cr = reference.contamination_to_marker_ratio(adata, per="cell",
                                                 min_cells=min_cells)
    cr = cr[["cell_index", "ratio"]].rename(
        columns={"ratio": "contam_to_marker_ratio"})
    m = (me.merge(ce, on="cell_index", how="left")
            .merge(cr, on="cell_index", how="left"))
    m["has_marker_tx"] = m["contam_to_marker_ratio"].notna()
    return m


def _comparator_params(denovo_min_ntx: Optional[float],
                       min_cells: int, mm_method: str,
                       reference_hash: str,
                       scrna_reference: str, annotation_col: str) -> dict:
    """Cache key for denovo_quality_comparator_table. The floor / min_cells key plus
    the comparator (platform segmentation) method token so a different
    reference segmentation gets its own cache entry. The scref reference identity
    is captured by `refh` (via `_ref_params`)."""
    mm_tok = re.sub(r"[^0-9A-Za-z]+", "-", str(mm_method)).strip("-") or "none"
    params = {
        'dmn': (-1.0 if denovo_min_ntx is None else float(denovo_min_ntx)),
        'min_cells': min_cells,
        'cmp': mm_tok,
    }
    params.update(_ref_params(reference_hash, scrna_reference, annotation_col))
    return params


def denovo_quality_comparator_table(
    cancer: str,
    version: str,
    *,
    cross: bool = False,
    mm_method: str = "MM Segmentation",
    denovo_min_ntx: Optional[float] = DEFAULT_DENOVO_MIN_NTX,
    min_cells: int = 50,
    lfc_floor: float = DEFAULT_LFC_FLOOR,
    score_quantile: float = DEFAULT_SCORE_Q,
    max_markers: int = DEFAULT_MAX_MARKERS,
    pval_cutoff: float = 0.01,
    min_markers_before_fallback: int = 5,
    min_scrna_cells: int = 50,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    recompute: bool = False,
) -> pd.DataFrame:
    """Per-cell quality table for THREE populations — EBB&Flow de novo, EBB&Flow
    anchored, and platform segmentation anchored — scored through one scref reference,
    for the cross-method yardstick (see section header).

    EBB cells come from a RAW load with the de novo floor applied (de novo
    floored, anchored never filtered). Platform-segmentation cells come from
    `load_adata(method=mm_method, restrict_to_anchored=True)` and are typed +
    scored by the SAME reference, so any difference is a segmentation difference,
    not a typing one. No floor is applied to platform segmentation (it has no de novo cells).

    `population` labels each row: 'ef_denovo' | 'ef_anchored' | 'mm_anchored'.
    Size is carried as `n_total_tx` (method-agnostic metric denominator) for
    cross-method binning, plus `n_tx` for EBB rows (NaN for platform segmentation, which need not
    define it). `cell_index` is positional within each population's own adata
    (not a cross-population key).

    `cross=True` selects the EBB cross-dataset variant for the EBB rows; the platform segmentation
    comparator is unaffected.

    Returns one row per kept cell:
        cancer, version, population, ef_method, mm_method, cell_index,
        cell_type, n_tx, n_total_tx, marker_enrichment,
        contamination_enrichment, contam_to_marker_ratio, has_marker_tx
    """
    ef_method = "EBB&Flow (cross)" if cross else "EBB&Flow"
    ef_version = _normalize_version(ef_method, version)
    mm_version = _normalize_version(mm_method, None)  # Platform segmentation is versionless
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)

    reference, reference_hash = _get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile,
        max_markers=max_markers, pval_cutoff=pval_cutoff,
        min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells, recompute=recompute)

    params = _comparator_params(
        denovo_min_ntx=denovo_min_ntx, min_cells=min_cells,
        mm_method=mm_method, reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col)
    cache = _cache_path(cancer, ef_method, ef_version,
                        'denovo_quality_comparator_table', params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    frames = []

    # ---- EBB&Flow: de novo (floored) + anchored ----------------------------
    ef_ad = load_adata(cancer=cancer, method=ef_method, version=ef_version,
                       restrict_to_anchored=False)
    ef_obs = ef_ad.obs
    if "cell_category" not in ef_obs.columns:
        raise ValueError("EBB&Flow adata.obs missing 'cell_category'.")
    if "n_tx" not in ef_obs.columns:
        raise ValueError("EBB&Flow adata.obs missing 'n_tx'.")
    ef = _score_three_metrics(reference, ef_ad, min_cells=min_cells)
    ci = ef["cell_index"].to_numpy()
    is_anch = _is_anchored(ef_obs["cell_category"].to_numpy()[ci])
    ef["n_tx"] = ef_obs["n_tx"].to_numpy()[ci].astype(float)
    ef["population"] = np.where(is_anch, "ef_anchored", "ef_denovo")
    if denovo_min_ntx is not None:
        ef = ef[is_anch | (ef["n_tx"] >= float(denovo_min_ntx))]
    frames.append(ef)

    # ---- platform segmentation: anchored cells (its only cells) ------------------
    mm_ad = load_adata(cancer=cancer, method=mm_method, version=mm_version,
                       restrict_to_anchored=True)
    mm = _score_three_metrics(reference, mm_ad, min_cells=min_cells)
    mm["n_tx"] = np.nan          # Platform segmentation need not define EBB's assignment count
    mm["population"] = "mm_anchored"
    frames.append(mm)

    out = pd.concat(frames, ignore_index=True)
    out["cancer"] = cancer
    out["version"] = ef_version
    out["ef_method"] = ef_method
    out["mm_method"] = mm_method
    out = out[[
        "cancer", "version", "population", "ef_method", "mm_method",
        "cell_index", "cell_type", "n_tx", "n_total_tx", "marker_enrichment",
        "contamination_enrichment", "contam_to_marker_ratio", "has_marker_tx",
    ]].reset_index(drop=True)
    out.to_parquet(cache, index=False)
    return out
