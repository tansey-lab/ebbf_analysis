"""Contamination analyses (Fig. 2): every method scored against one reference.

Five metrics per (cancer, method, version), all computed in one shared pass by
`compute_all_metrics` and cached as parquet:

    contamination_enrichment       per type: mean per-cell fraction of
                                   transcripts that are wrong for that type
    contamination_to_marker_ratio  per type: mean per-cell wrong / own-marker tx
    marker_specificity             per (type, marker): fraction of the marker's
                                   transcripts landing in cells of that type
    de_concordance                 per type pair: Spearman of reference vs
                                   spatial log fold changes
    bleed_df                       per (source, sink, sink cell): eligible
                                   source-marker counts vs distance to the
                                   nearest source-type cell

All scoring uses the sample's scref reference (`references.get_reference`):
its markers and wrong-genes define contamination and its classifier types the
cells. Every result cache key carries the reference's refh.

Spatial cells are nucleus-anchored only (EBB&Flow de novo cells are not
scored). On CosMx cohorts the four per-cell metrics are measured on the FOV
interior; bleed scans the full point pattern for nearest sources and uses the
interior only as the set of sink cells measured (border correction).

The scRNAseq reference scored against its own labels can be appended as a
baseline (method == "scRNAseq", include_scrna=True); the figures do not use it.
"""
from __future__ import annotations

import os
import sys
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import scref
from anndata import AnnData

from ebbf_analysis import cache, io
from ebbf_analysis import registry as reg
from ebbf_analysis.fov import apply_fov_margin, fov_interior_mask, fov_margin_for_cancer
from ebbf_analysis.references import get_reference, load_scrna_adata, resolve_scrna_reference
from ebbf_analysis.references.build import (
    DEFAULT_LFC_FLOOR, DEFAULT_MAX_MARKERS, DEFAULT_SCORE_Q, DEFAULT_WRONG_FRAC_FLOOR,
    DEFAULT_WRONG_LFC)

ANNOTATION_COL = "harmonized_annotation"

BLEED_MAX_DIST = 20.0        # um; scan radius ceiling
BLEED_MIN_SINK_CELLS = 50    # per-type minimum sink cells
BLEED_N_GRID = 200           # cumulative-curve grid resolution

ALL_METRICS = ("contamination_enrichment", "contamination_to_marker_ratio",
               "marker_specificity", "de_concordance", "bleed_df")
_EXPRESSION_METRICS = ALL_METRICS[:4]


# =============================================================================
# Spatial load
# =============================================================================
def load_spatial(cancer: str, method: str, version: Optional[str],
                 fov_margin: Optional[float] = None) -> AnnData:
    """Nucleus-anchored cells for scoring (untyped), FOV-filtered at the
    resolved margin (pass 0.0 for the full point pattern)."""
    adata = io.load_adata(cancer, method, version, restrict_to_anchored=True)
    return apply_fov_margin(adata, cancer, fov_margin)


# =============================================================================
# Cache keys
# =============================================================================
def metric_params(metric: str, *, reference_hash: str, min_cells: int = 50,
                  min_total_counts: int = 0, min_expr_frac: float = 0.0,
                  min_scrna_cells: int = 50, bleed_max_dist: float = BLEED_MAX_DIST,
                  bleed_min_sink_cells: int = BLEED_MIN_SINK_CELLS,
                  scrna_reference: str, annotation_col: str = ANNOTATION_COL,
                  fov_margin: Optional[float] = None) -> dict:
    """Params encoded in the result filename. Reference-construction params are
    all captured by refh; annot and ref are repeated for readability."""
    tail = {"annot": annotation_col, "ref": scrna_reference, "refh": reference_hash}
    fov = {"fov_m": float(fov_margin)} if fov_margin not in (None, 0.0) else {}
    if metric in ("contamination_enrichment", "contamination_to_marker_ratio"):
        return {"min_cells": min_cells, "min_scrna_cells": min_scrna_cells, **fov, **tail}
    if metric == "marker_specificity":
        return {"min_total_counts": min_total_counts, "min_scrna_cells": min_scrna_cells,
                **fov, **tail}
    if metric == "de_concordance":
        return {"min_cells": min_cells, "min_expr_frac": min_expr_frac,
                "min_scrna_cells": min_scrna_cells, **fov, **tail}
    if metric == "bleed_df":
        # CosMx bleed uses the border-corrected scan; keyed so it can never be
        # confused with a scan of the interior subset.
        edge = {"bleed_edge": "buffer"} if fov else {}
        return {"max_dist": bleed_max_dist, "min_sink": bleed_min_sink_cells,
                "min_scrna_cells": min_scrna_cells, **edge, **fov, **tail}
    raise ValueError(f"Unknown metric: {metric}")


# =============================================================================
# Output schema (scref column names -> the names the figures read)
# =============================================================================
def _rename_ce(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={"enrichment": "enrichment_rate",
                              "enrichment_std": "enrichment_rate_std",
                              "n_enrichment_tx": "n_wrong_tx"})


def _rename_cmr(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={"n_cells_with_denominator": "n_cells_with_markers",
                              "n_numerator_tx": "n_wrong_tx",
                              "n_denominator_tx": "n_marker_tx"})


def _sort_markers(df: pd.DataFrame) -> pd.DataFrame:
    """scref returns marker rows in set-iteration order, which changes between
    processes; sort so the cached table is reproducible."""
    return df.sort_values(["cell_type", "marker"], kind="stable").reset_index(drop=True)


def _stamp(df: pd.DataFrame, cancer: str, method: str, version: Optional[str]) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "version", version)
    df.insert(0, "method", method)
    df.insert(0, "cancer", cancer)
    return df


# =============================================================================
# scRNAseq self-baseline
# =============================================================================
def _scrna_baseline(ref, scrna_adata, analysis, *, min_cells, min_total_counts,
                    min_expr_frac, annotation_col, cancer) -> pd.DataFrame:
    if analysis == "contamination_enrichment":
        df = _rename_ce(ref.contamination_enrichment(
            scrna_adata, group_by=annotation_col, min_cells=min_cells, pad_query=False))
    elif analysis == "contamination_to_marker_ratio":
        df = _rename_cmr(ref.contamination_to_marker_ratio(
            scrna_adata, group_by=annotation_col, min_cells=min_cells, pad_query=False))
    elif analysis == "marker_specificity":
        df = _sort_markers(ref.marker_specificity(scrna_adata, group_by=annotation_col,
                                                  min_total_counts=min_total_counts,
                                                  pad_query=False))
    elif analysis == "de_concordance":
        df = ref.de_concordance(scrna_adata, group_by=annotation_col, min_cells=min_cells,
                                min_expr_frac=min_expr_frac, pad_query=False)
    else:
        raise ValueError(f"Unknown analysis: {analysis}")
    return _stamp(df, cancer, reg.SCRNASEQ, None)


def _scrna_baseline_cached(cancer, analysis, params, ref, scrna_adata, *, min_cells,
                           min_total_counts, min_expr_frac, annotation_col,
                           recompute) -> pd.DataFrame:
    # The reference has no FOVs: one baseline is shared across margins.
    path = cache.scrna_cache_path(cancer, analysis,
                                  {k: v for k, v in params.items() if k != "fov_m"})
    if os.path.isfile(path) and not recompute:
        return pd.read_parquet(path)
    df = _scrna_baseline(ref, scrna_adata, analysis, min_cells=min_cells,
                         min_total_counts=min_total_counts, min_expr_frac=min_expr_frac,
                         annotation_col=annotation_col, cancer=cancer)
    df.to_parquet(path, index=False)
    return df


# =============================================================================
# Shared pass
# =============================================================================
def compute_all_metrics(
        cancer: str,
        method: str,
        version: Optional[str] = None,
        min_cells: int = 50,
        min_scrna_cells: int = 50,
        lfc_floor: float = DEFAULT_LFC_FLOOR,
        score_quantile: float = DEFAULT_SCORE_Q,
        max_markers: int = DEFAULT_MAX_MARKERS,
        pval_cutoff: float = 0.01,
        min_markers_before_fallback: int = 5,
        wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
        wrong_frac_floor: float = DEFAULT_WRONG_FRAC_FLOOR,
        min_total_counts: int = 50,
        min_expr_frac: float = 0.05,
        bleed_max_dist: float = BLEED_MAX_DIST,
        bleed_min_sink_cells: int = BLEED_MIN_SINK_CELLS,
        annotation_col: str = ANNOTATION_COL,
        scrna_reference: Optional[str] = None,
        fov_margin: Optional[float] = None,
        metrics: Iterable[str] = ALL_METRICS,
        include_scrna: bool = False,
        recompute: bool = False,
) -> dict:
    """Compute (and cache) any subset of the five metrics with one reference
    load, one spatial load and one typing pass. Returns {metric: DataFrame}."""
    version = reg.normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    fov_margin = fov_margin_for_cancer(cancer, fov_margin)
    metrics = tuple(metrics)
    unknown = set(metrics) - set(ALL_METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics requested: {sorted(unknown)}")

    ref, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile, max_markers=max_markers,
        pval_cutoff=pval_cutoff, min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells, wrong_lfc_threshold=wrong_lfc_threshold,
        wrong_frac_floor=wrong_frac_floor)
    params = {m: metric_params(
        m, reference_hash=reference_hash, min_cells=min_cells,
        min_total_counts=min_total_counts, min_expr_frac=min_expr_frac,
        min_scrna_cells=min_scrna_cells, bleed_max_dist=bleed_max_dist,
        bleed_min_sink_cells=bleed_min_sink_cells, scrna_reference=scrna_reference,
        annotation_col=annotation_col, fov_margin=fov_margin) for m in metrics}
    paths = {m: cache.cache_path(cancer, method, version, m, params[m]) for m in metrics}
    need = {m: recompute or not os.path.isfile(paths[m]) for m in metrics}

    if any(need.values()):
        print(f"[contamination] {cancer}/{method}/{version} (ref={scrna_reference}, "
              f"refh={reference_hash}): computing {sorted(m for m in metrics if need[m])}",
              file=sys.stderr)
        # One load of the full point pattern, typed once. Typing is per cell, so
        # typing then taking the FOV interior equals the reverse; bleed needs the
        # full pattern as its source pool.
        spatial = load_spatial(cancer, method, version, fov_margin=0.0)
        spatial.obs["predicted_annotation"] = ref.predict(spatial)
        interior = fov_interior_mask(spatial, cancer, fov_margin)
        need_expr = any(need.get(m, False) for m in _EXPRESSION_METRICS)
        inner = spatial[interior].copy() if (need_expr and not interior.all()) else spatial

        def write(metric, df):
            _stamp(df, cancer, method, version).to_parquet(paths[metric], index=False)

        if need.get("contamination_enrichment"):
            write("contamination_enrichment", _rename_ce(ref.contamination_enrichment(
                inner, group_by="predicted_annotation", min_cells=min_cells)))
        if need.get("contamination_to_marker_ratio"):
            write("contamination_to_marker_ratio", _rename_cmr(
                ref.contamination_to_marker_ratio(
                    inner, group_by="predicted_annotation", min_cells=min_cells)))
        if need.get("marker_specificity"):
            write("marker_specificity", _sort_markers(ref.marker_specificity(
                inner, group_by="predicted_annotation", min_total_counts=min_total_counts)))
        if need.get("de_concordance"):
            write("de_concordance", ref.de_concordance(
                inner, group_by="predicted_annotation", min_cells=min_cells,
                min_expr_frac=min_expr_frac))
        if need.get("bleed_df"):
            # Cells without a finite centroid cannot be placed: drop them from
            # both roles, keeping the sink mask aligned.
            xy = spatial.obs[["x_centroid", "y_centroid"]].values.astype(float)
            finite = np.isfinite(xy).all(axis=1)
            sp, sink = (spatial, interior) if finite.all() else (
                spatial[finite, :].copy(), interior[finite])
            write("bleed_df", ref.bleed_scan(
                sp, group_by="predicted_annotation", max_dist=bleed_max_dist,
                min_sink_cells=bleed_min_sink_cells, sink_mask=sink))

    results = {m: pd.read_parquet(paths[m]) for m in metrics}
    if include_scrna:
        scrna_adata = load_scrna_adata(cancer=cancer, scrna_reference=scrna_reference)
        for m in metrics:
            if m != "bleed_df":
                _scrna_baseline_cached(
                    cancer, m, params[m], ref, scrna_adata, min_cells=min_cells,
                    min_total_counts=min_total_counts, min_expr_frac=min_expr_frac,
                    annotation_col=annotation_col, recompute=recompute)
    return results


def _dispatch_single(analysis, cancer, method, version, *, min_cells=50,
                     lfc_floor=DEFAULT_LFC_FLOOR, score_quantile=DEFAULT_SCORE_Q,
                     max_markers=DEFAULT_MAX_MARKERS, pval_cutoff=0.01,
                     wrong_lfc_threshold=DEFAULT_WRONG_LFC,
                     wrong_frac_floor=DEFAULT_WRONG_FRAC_FLOOR,
                     min_markers_before_fallback=5, min_total_counts=50,
                     min_expr_frac=0.05, min_scrna_cells=50, annotation_col=ANNOTATION_COL,
                     scrna_reference=None, fov_margin=None, include_scrna=False,
                     recompute=False) -> pd.DataFrame:
    """One metric: from cache, else via the shared pass. Optionally with the
    scRNAseq baseline rows appended."""
    version = reg.normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    fov_margin = fov_margin_for_cancer(cancer, fov_margin)
    ref_kwargs = dict(scrna_reference=scrna_reference, annotation_col=annotation_col,
                      lfc_floor=lfc_floor, score_quantile=score_quantile,
                      max_markers=max_markers, pval_cutoff=pval_cutoff,
                      min_markers_before_fallback=min_markers_before_fallback,
                      min_scrna_cells=min_scrna_cells, wrong_lfc_threshold=wrong_lfc_threshold,
                      wrong_frac_floor=wrong_frac_floor)
    ref, reference_hash = get_reference(cancer, **ref_kwargs)
    params = metric_params(analysis, reference_hash=reference_hash, min_cells=min_cells,
                           min_total_counts=min_total_counts, min_expr_frac=min_expr_frac,
                           min_scrna_cells=min_scrna_cells, scrna_reference=scrna_reference,
                           annotation_col=annotation_col, fov_margin=fov_margin)
    path = cache.cache_path(cancer, method, version, analysis, params)
    if recompute or not os.path.isfile(path):
        compute_all_metrics(cancer=cancer, method=method, version=version,
                            min_cells=min_cells, min_total_counts=min_total_counts,
                            min_expr_frac=min_expr_frac, fov_margin=fov_margin,
                            recompute=recompute, **ref_kwargs)
    df = pd.read_parquet(path)
    if not include_scrna:
        return df
    scrna_adata = load_scrna_adata(cancer=cancer, scrna_reference=scrna_reference)
    scrna_df = _scrna_baseline_cached(
        cancer, analysis, params, ref, scrna_adata, min_cells=min_cells,
        min_total_counts=min_total_counts, min_expr_frac=min_expr_frac,
        annotation_col=annotation_col, recompute=recompute)
    return pd.concat([df, scrna_df], ignore_index=True)


# =============================================================================
# Public entry points
# =============================================================================
def contamination_enrichment(cancer: str, method: str, version: Optional[str] = None,
                             min_cells: int = 50, min_scrna_cells: int = 50,
                             annotation_col: str = ANNOTATION_COL,
                             scrna_reference: Optional[str] = None,
                             fov_margin: Optional[float] = None, include_scrna: bool = False,
                             recompute: bool = False, **reference_params) -> pd.DataFrame:
    """Per cell type: mean per-cell wrong_tx / n_tx (each cell weighted equally),
    over types with >= min_scrna_cells reference cells.

    Columns: cancer, method, version, cell_type, n_cells, n_wrong_tx, n_total_tx,
    enrichment_rate, enrichment_rate_std
    """
    return _dispatch_single("contamination_enrichment", cancer, method, version,
                            min_cells=min_cells, min_scrna_cells=min_scrna_cells,
                            annotation_col=annotation_col, scrna_reference=scrna_reference,
                            fov_margin=fov_margin, include_scrna=include_scrna,
                            recompute=recompute, **reference_params)


def contamination_to_marker_ratio(cancer: str, method: str, version: Optional[str] = None,
                                  min_cells: int = 50, min_scrna_cells: int = 50,
                                  annotation_col: str = ANNOTATION_COL,
                                  scrna_reference: Optional[str] = None,
                                  fov_margin: Optional[float] = None,
                                  include_scrna: bool = False, recompute: bool = False,
                                  **reference_params) -> pd.DataFrame:
    """Per cell type: mean per-cell wrong-gene tx / own-marker tx.

    Columns: cancer, method, version, cell_type, n_cells, n_cells_with_markers,
    n_wrong_tx, n_marker_tx, ratio, ratio_std
    """
    return _dispatch_single("contamination_to_marker_ratio", cancer, method, version,
                            min_cells=min_cells, min_scrna_cells=min_scrna_cells,
                            annotation_col=annotation_col, scrna_reference=scrna_reference,
                            fov_margin=fov_margin, include_scrna=include_scrna,
                            recompute=recompute, **reference_params)


def marker_specificity(cancer: str, method: str, version: Optional[str] = None,
                       min_total_counts: int = 50, min_scrna_cells: int = 50,
                       annotation_col: str = ANNOTATION_COL,
                       scrna_reference: Optional[str] = None,
                       fov_margin: Optional[float] = None, include_scrna: bool = False,
                       recompute: bool = False, **reference_params) -> pd.DataFrame:
    """Per (cell type, marker): fraction of the marker's transcripts that land
    in cells typed as that cell type.

    Columns: cancer, method, version, cell_type, marker, total_counts,
    correct_counts, specificity
    """
    return _dispatch_single("marker_specificity", cancer, method, version,
                            min_total_counts=min_total_counts,
                            min_scrna_cells=min_scrna_cells, annotation_col=annotation_col,
                            scrna_reference=scrna_reference, fov_margin=fov_margin,
                            include_scrna=include_scrna, recompute=recompute,
                            **reference_params)


def de_concordance(cancer: str, method: str, version: Optional[str] = None,
                   min_cells: int = 50, min_expr_frac: float = 0.05,
                   min_scrna_cells: int = 50, annotation_col: str = ANNOTATION_COL,
                   scrna_reference: Optional[str] = None, fov_margin: Optional[float] = None,
                   include_scrna: bool = False, recompute: bool = False) -> pd.DataFrame:
    """Per cell-type pair: Spearman of reference vs spatial log fold changes.
    (The scRNAseq self-concordance is trivially 1, hence include_scrna=False.)

    Columns: cancer, method, version, type_a, type_b, pair, n_cells_a,
    n_cells_b, n_genes, spearman
    """
    return _dispatch_single("de_concordance", cancer, method, version,
                            min_cells=min_cells, min_expr_frac=min_expr_frac,
                            min_scrna_cells=min_scrna_cells, annotation_col=annotation_col,
                            scrna_reference=scrna_reference, fov_margin=fov_margin,
                            include_scrna=include_scrna, recompute=recompute)


# =============================================================================
# Bleed
# =============================================================================
def bleed_df(cancer: str, method: str, version: Optional[str] = None,
             max_dist: float = BLEED_MAX_DIST, min_sink_cells: int = BLEED_MIN_SINK_CELLS,
             min_scrna_cells: int = 50, annotation_col: str = ANNOTATION_COL,
             scrna_reference: Optional[str] = None, fov_margin: Optional[float] = None,
             recompute: bool = False) -> pd.DataFrame:
    """Per (source type, sink type, sink cell) with a source-type neighbour
    within max_dist: the distance and the sink cell's counts of genes that are
    markers of the source type and wrong for the sink type.

    Columns: cancer, method, version, source_type, sink_type, sink_cell_row,
    distance, eligible_counts, sink_total_tx, n_eligible_markers,
    n_sink_cells_total
    """
    version = reg.normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    fov_margin = fov_margin_for_cancer(cancer, fov_margin)
    _, reference_hash = get_reference(cancer, scrna_reference=scrna_reference,
                                      annotation_col=annotation_col,
                                      min_scrna_cells=min_scrna_cells)
    params = metric_params("bleed_df", reference_hash=reference_hash,
                           min_scrna_cells=min_scrna_cells, bleed_max_dist=max_dist,
                           bleed_min_sink_cells=min_sink_cells, scrna_reference=scrna_reference,
                           annotation_col=annotation_col, fov_margin=fov_margin)
    path = cache.cache_path(cancer, method, version, "bleed_df", params)
    if recompute or not os.path.isfile(path):
        compute_all_metrics(cancer=cancer, method=method, version=version,
                            min_scrna_cells=min_scrna_cells, bleed_max_dist=max_dist,
                            bleed_min_sink_cells=min_sink_cells, annotation_col=annotation_col,
                            scrna_reference=scrna_reference, fov_margin=fov_margin,
                            metrics=("bleed_df",), recompute=recompute)
    return pd.read_parquet(path)


def bleed_at_radius(cancer: str, method: str, version: Optional[str] = None,
                    r: float = 10.0, direction: str = "sink", normalize: bool = False,
                    **bleed_kwargs) -> pd.DataFrame:
    """Class-balanced mean bleed per cell within radius r, per sink (or source)
    type, aggregated from the cached bleed_df."""
    version = reg.normalize_version(method, version)
    df = bleed_df(cancer=cancer, method=method, version=version, **bleed_kwargs)
    if df.empty:
        return pd.DataFrame()
    out = scref.spatial.bleed_at_radius(df, r=r, direction=direction, normalize=normalize)
    out.insert(0, "version", version)
    out.insert(0, "method", method)
    out.insert(0, "cancer", cancer)
    return out


def bleed_cumulative(cancer: str, method: str, version: Optional[str] = None,
                     n_grid: int = BLEED_N_GRID, groupby: Optional[str] = None,
                     normalize: bool = False, direction: str = "sink",
                     **bleed_kwargs) -> pd.DataFrame:
    """Cumulative bleed curve B(r) on np.linspace(0, max_dist, n_grid).
    Columns: r, cum_mean, n_denom[, group]."""
    max_dist = bleed_kwargs.get("max_dist", BLEED_MAX_DIST)
    df = bleed_df(cancer=cancer, method=method, version=version, **bleed_kwargs)
    if df.empty:
        return pd.DataFrame(columns=["r", "cum_mean", "n_denom"])
    return scref.spatial.bleed_cumulative(
        df, r_grid=np.linspace(0.0, max_dist, n_grid), max_dist=max_dist,
        groupby=groupby, normalize=normalize, direction=direction)


def bleed_null_comparison(cancer: str, method: str, version: Optional[str] = None,
                          n_null_draws: int = 5, n_expr_bins: int = 20, seed: int = 42,
                          n_grid: int = BLEED_N_GRID, max_dist: float = BLEED_MAX_DIST,
                          min_sink_cells: int = BLEED_MIN_SINK_CELLS,
                          min_scrna_cells: int = 50, annotation_col: str = ANNOTATION_COL,
                          scrna_reference: Optional[str] = None,
                          fov_margin: Optional[float] = None,
                          recompute: bool = False) -> pd.DataFrame:
    """True vs expression-matched-null cumulative bleed curves (supplement).
    Columns: r, cum_mean, variant ('true'|'null'), draw, sink_type, cancer,
    method, version."""
    version = reg.normalize_version(method, version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    fov_margin = fov_margin_for_cancer(cancer, fov_margin)
    ref, reference_hash = get_reference(cancer, scrna_reference=scrna_reference,
                                        annotation_col=annotation_col,
                                        min_scrna_cells=min_scrna_cells)
    params = metric_params("bleed_df", reference_hash=reference_hash,
                           min_scrna_cells=min_scrna_cells, bleed_max_dist=max_dist,
                           bleed_min_sink_cells=min_sink_cells, scrna_reference=scrna_reference,
                           annotation_col=annotation_col, fov_margin=fov_margin)
    params.update(n_draws=n_null_draws, n_ebins=n_expr_bins, seed=seed)
    path = cache.cache_path(cancer, method, version, "bleed_null", params)
    if os.path.isfile(path) and not recompute:
        return pd.read_parquet(path)

    print(f"[contamination] bleed null for {cancer}/{method}/{version} "
          f"(n_draws={n_null_draws})", file=sys.stderr)
    spatial = load_spatial(cancer, method, version, fov_margin=0.0)
    spatial.obs["predicted_annotation"] = ref.predict(spatial)
    interior = fov_interior_mask(spatial, cancer, fov_margin)
    xy = spatial.obs[["x_centroid", "y_centroid"]].values.astype(float)
    finite = np.isfinite(xy).all(axis=1)
    if not finite.all():
        spatial, interior = spatial[finite, :].copy(), interior[finite]
    out = ref.bleed_null_comparison(
        spatial, group_by="predicted_annotation", max_dist=max_dist,
        min_sink_cells=min_sink_cells, sink_mask=interior, n_null_draws=n_null_draws,
        n_expr_bins=n_expr_bins, seed=seed, r_grid=np.linspace(0.0, max_dist, n_grid))
    out = _stamp(out, cancer, method, version)
    out.to_parquet(path, index=False)
    return out


# =============================================================================
# Tasks the figures read
# =============================================================================
BENCHMARK_METHODS = ((reg.MM_SEGMENTATION, None), (reg.PROSEG, None), (reg.SEGGER, None),
                     (reg.EBBF, reg.RELEASE))
NULL_METHOD = reg.EBBF   # the bleed null is only shown for EBB&Flow


def benchmark_tasks() -> list[tuple[str, Optional[str], str]]:
    """Every benchmark method per sample."""
    return [(c, v, m) for c in reg.ALL_CANCERS for m, v in BENCHMARK_METHODS]


def cross_tasks() -> list[tuple[str, Optional[str], str]]:
    """EBB&Flow (cross) for every cross-application pair."""
    return [(target, reg.cross_version(model), reg.EBBF_CROSS)
            for model, target in reg.cross_pairs()]


def tasks(source: str = "both") -> list[tuple[str, Optional[str], str]]:
    out = {"benchmark": benchmark_tasks, "cross": cross_tasks,
           "both": lambda: benchmark_tasks() + cross_tasks()}[source]()
    return list(dict.fromkeys(out))
