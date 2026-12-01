"""
Cell size vs. de novo share, per cell type, with marker-confirmed typing.

Question: do cell types whose cells are larger also have a larger share of
EBB&Flow cells built WITHOUT a nucleus anchor (de novo)? Per sample and cell
type we report

    size      = median, over the type's platform-segmentation cells, of the
                mean distance of the cell's transcripts to their centroid
    de novo   = confirmed de novo / (confirmed de novo + confirmed anchored)
    share       among EBB&Flow cells of that type

and the figure script correlates the two across types.

Design choices (each one is there to remove a specific artifact):

  * SIZE COMES FROM THE PLATFORM SEGMENTATION ONLY. Radius is computed from the
    platform-segmentation transcript table (`cell_id`, `x`, `y`) and the cells that
    represent a type are typed and confirmed from their OWN platform-segmentation counts. EBB&Flow
    never enters the size axis, so there is no chicken-and-egg between
    EBB&Flow's assignments and the size they are compared against. Transcript
    radius is used instead of polygon area because platform boundary
    conventions differ (CosMx polygons are ~1.5x larger in area than the
    transcripts they hold; Xenium polygons are not).

  * TYPING = reference classifier label, kept only if CONFIRMED by the label's
    own markers. A cell is confirmed as type T iff
        (a) >= `min_marker_tx` of its transcripts are markers of T, and
        (b) its T-marker share (marker tx / total tx) is >= `fold_min` x the
            pooled T-marker share in cells labelled a DIFFERENT lineage
            (same method, same sample).
    (a) controls noise: at de novo depths, (b) is met by ~1 marker transcript,
    so the count floor is what stops cells passing on background-level marker
    counts. With the default of 5, chance passes at background marker rates are
    <~1% for immune labels at <=200 tx on both Xenium and CosMx; 3 is too
    permissive on CosMx, whose immune-marker background is ~2.7x Xenium's.
    (b) is an effect size (it means the same at 80 tx and 2,000 tx) against a
    baseline that EXCLUDES the cell's own lineage, so abundant types (Tumor) are
    not held to a baseline they inflate themselves. CD4T/CD8T are one lineage
    (`LINEAGE`). Not checked: exclusivity (a mixed cell whose own markers are
    enriched still passes) and subtype (CD4T vs CD8T marker sets overlap).

  * Markers and classifier are the per-dataset scref reference shared with
    analyses.contamination / analyses.denovo_cell (`_get_reference`), so labels
    are identical to every other analysis. EBB&Flow labels come from
    `denovo_cell_loads` (same classifier, no floor).

  * De novo floor: a de novo cell counts iff its `n_tx` (obs assignment count,
    the quantity the pipeline floor acts on) >= `denovo_min_ntx`. Confirmation
    baselines are computed on the pipeline-kept EBB&Flow cells
    (anchored, or de novo with n_tx >= DEFAULT_DENOVO_MIN_NTX) BEFORE an
    analysis-specific floor is applied, so changing the floor changes which de
    novo cells count, not how any cell is confirmed.

Expensive per-sample caches (built by `ebbf-analysis denovo-size`, read by the figure script):
    mm_transcript_radius     per platform-segmentation cell: n_tx_mm, mean_d   (reference-free)
    cell_marker_counts       per cell, per method (EBB&Flow / platform segmentation): label,
                             total_tx, per-type marker counts  (keyed by refh)
The per-type summary (`size_vs_denovo`) is computed in memory from those caches
in well under a second, so threshold sweeps need no recompute.

Entry points
------------
    mm_transcript_radius(cancer, *, recompute=False)
    cell_marker_counts(cancer, method, version, *, ...)
    confirm_cells(df, *, fold_min, min_marker_tx)
    size_vs_denovo(cancer, version, *, fold_min, min_marker_tx, denovo_min_ntx,
                   min_cells, cache_only=False, ...)
    compute_all(cancer, version, *, recompute=False, ...)

Transcript files are scanned lazily (polars) and only per-cell aggregates are
collected. Cache writes are atomic (tmp + os.replace).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import issparse, csr_matrix

from ebbf_analysis.io import (load_adata, load_tx_lazyframe)
from ebbf_analysis.references import (resolve_scrna_reference)
from ebbf_analysis.cache import (cache_path)
from ebbf_analysis.registry import RELEASE
from ebbf_analysis.references.build import (DEFAULT_LFC_FLOOR, DEFAULT_SCORE_Q, DEFAULT_MAX_MARKERS)
from ebbf_analysis.analyses.denovo_cell import (DEFAULT_DENOVO_MIN_NTX, _get_reference, _ref_params, denovo_cell_loads)


# =============================================================================
# Defaults
# =============================================================================
EF_METHOD = "EBB&Flow"
MM_METHOD = "MM Segmentation"
DEFAULT_VERSION = RELEASE

DEFAULT_FOLD_MIN = 2.0          # own-marker share >= 2x the other-lineage share
DEFAULT_MIN_MARKER_TX = 5       # >= 5 own-marker transcripts
DEFAULT_MIN_CELLS = 100         # >= 100 confirmed anchored EBB&Flow cells AND >= 100
                                # confirmed platform-segmentation cells for a type to be reported
MIN_TOTAL_TX = 20               # cells with fewer transcripts are never typed

# Lineages that share one confirmation baseline (their marker sets overlap).
LINEAGE = {"CD4T": "T", "CD8T": "T"}

# Platform-segmentation transcript table columns (platform-segmentation x/y are in the same units as EBB&Flow's
# x_initial/y_initial; see analyses.denovo_cell).
_MM_CELL, _MM_X, _MM_Y = "cell_id", "x", "y"
_MM_UNASSIGNED = "UNASSIGNED"

_MK = "mk_"                     # prefix of per-type marker-count columns
_PREDICT_BATCH = 200_000


def _lineage(t: str) -> str:
    return LINEAGE.get(t, t)


def _atomic_write_parquet(df: pd.DataFrame, path: str) -> None:
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except TypeError:                      # older polars
        return lf.collect(streaming=True)


# =============================================================================
# Platform-segmentation transcript radius (reference-free)
# =============================================================================
def mm_transcript_radius(cancer: str, *, recompute: bool = False,
                         cache_only: bool = False) -> pd.DataFrame:
    """Per platform-segmentation cell: number of assigned transcripts and the mean distance of
    those transcripts to their centroid. Lazy: centroid pass, join, distance
    pass, one streaming collect of the per-cell table.

    Returns columns: cell_id (str), n_tx_mm, mean_d
    """
    cache = cache_path(cancer, MM_METHOD, None, "mm_transcript_radius",
                       {"stat": "meandist"})
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)
    if cache_only:
        raise FileNotFoundError(cache)

    base = (load_tx_lazyframe(cancer=cancer, method=MM_METHOD)
            .select(pl.col(_MM_CELL).cast(pl.Utf8).alias("cell_id"),
                    pl.col(_MM_X).cast(pl.Float64).alias("x"),
                    pl.col(_MM_Y).cast(pl.Float64).alias("y"))
            .filter(pl.col("cell_id").is_not_null()
                    & (pl.col("cell_id") != _MM_UNASSIGNED)))
    cen = base.group_by("cell_id").agg(pl.col("x").mean().alias("cx"),
                                       pl.col("y").mean().alias("cy"),
                                       pl.len().alias("n_tx_mm"))
    q = (base.join(cen, on="cell_id")
             .with_columns(((pl.col("x") - pl.col("cx")) ** 2
                            + (pl.col("y") - pl.col("cy")) ** 2).sqrt().alias("d"))
             .group_by("cell_id")
             .agg(pl.col("n_tx_mm").first(), pl.col("d").mean().alias("mean_d")))
    out = _collect(q).to_pandas()
    _atomic_write_parquet(out, cache)
    return out


# =============================================================================
# Per-cell marker counts (EBB&Flow or platform segmentation)
# =============================================================================
def _marker_count_frame(adata, markers: dict) -> pd.DataFrame:
    """total_tx (row sum) and one marker-count column per cell type."""
    X = adata.X if issparse(adata.X) else csr_matrix(adata.X)
    X = X.tocsc()
    var = pd.Index(np.asarray(adata.var_names).astype(str))
    out = {"total_tx": np.asarray(X.sum(axis=1)).ravel().astype(float)}
    for ct, genes in markers.items():
        cols = np.flatnonzero(var.isin(list(genes)))
        out[f"{_MK}{ct}"] = (np.asarray(X[:, cols].sum(axis=1)).ravel().astype(float)
                             if len(cols) else np.zeros(X.shape[0]))
    return pd.DataFrame(out)


def cell_marker_counts(cancer: str, method: str, version: Optional[str], *,
                       lfc_floor: float = DEFAULT_LFC_FLOOR,
                       score_quantile: float = DEFAULT_SCORE_Q,
                       max_markers: int = DEFAULT_MAX_MARKERS,
                       pval_cutoff: float = 0.01,
                       min_markers_before_fallback: int = 5,
                       min_scrna_cells: int = 50,
                       annotation_col: str = "harmonized_annotation",
                       scrna_reference: Optional[str] = None,
                       recompute: bool = False,
                       cache_only: bool = False) -> pd.DataFrame:
    """Per-cell label, depth and per-type marker counts for one method.

    EBB&Flow: every cell (no floor), label from `denovo_cell_loads`, plus
              is_anchored and the obs `n_tx`.
    Platform segmentation:       every platform-segmentation cell, label from `reference.predict` on its platform-segmentation counts.

    Returns columns: cell_id, cell_type, total_tx, mk_<type>...,
                     and for EBB&Flow additionally is_anchored, n_tx.
    """
    if method not in (EF_METHOD, MM_METHOD):
        raise ValueError(f"method must be {EF_METHOD!r} or {MM_METHOD!r}")
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    ref_kw = dict(lfc_floor=lfc_floor, score_quantile=score_quantile,
                  max_markers=max_markers, pval_cutoff=pval_cutoff,
                  min_markers_before_fallback=min_markers_before_fallback,
                  min_scrna_cells=min_scrna_cells)
    reference, reference_hash = _get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col,
        recompute=False, **ref_kw)
    params = _ref_params(reference_hash, scrna_reference, annotation_col)
    version = version if method == EF_METHOD else None
    cache = cache_path(cancer, method, version, "cell_marker_counts", params)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)
    if cache_only:
        raise FileNotFoundError(cache)

    markers = {ct: sorted(reference.markers[ct]) for ct in reference.markers}
    if method == EF_METHOD:
        loads = denovo_cell_loads(cancer, version, annotation_col=annotation_col,
                                  scrna_reference=scrna_reference, **ref_kw)
        adata = load_adata(cancer=cancer, method=EF_METHOD, version=version,
                           restrict_to_anchored=False)
        ids = pd.Index(np.asarray(adata.obs_names).astype(str))
        lab = (loads.assign(ef_cell_id=loads["ef_cell_id"].astype(str))
                    .set_index("ef_cell_id").reindex(ids))
        if lab["cell_type"].isna().any():
            raise ValueError(f"{cancer}: {int(lab['cell_type'].isna().sum())} "
                             "EBB&Flow cells missing from denovo_cell_loads")
        out = _marker_count_frame(adata, markers)
        out.insert(0, "cell_id", ids.to_numpy())
        out.insert(1, "cell_type", lab["cell_type"].astype(str).to_numpy())
        out.insert(2, "is_anchored", lab["is_anchored"].astype(bool).to_numpy())
        out.insert(3, "n_tx", lab["n_tx"].astype(float).to_numpy())
    else:
        adata = load_adata(cancer=cancer, method=MM_METHOD)
        ids = pd.Index(np.asarray(adata.obs_names).astype(str))
        labels = np.concatenate([
            np.asarray(reference.predict(adata[s:s + _PREDICT_BATCH]))
            for s in range(0, adata.n_obs, _PREDICT_BATCH)])
        out = _marker_count_frame(adata, markers)
        out.insert(0, "cell_id", ids.to_numpy())
        out.insert(1, "cell_type", labels.astype(str))
    del adata
    _atomic_write_parquet(out, cache)
    return out


# =============================================================================
# Confirmation rule
# =============================================================================
def confirm_cells(df: pd.DataFrame, *, fold_min: float = DEFAULT_FOLD_MIN,
                  min_marker_tx: int = DEFAULT_MIN_MARKER_TX,
                  baseline_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Boolean mask: cell keeps its label iff >= `min_marker_tx` of its
    transcripts are markers of its label AND its marker share is >= `fold_min`
    x the pooled marker share of that set in cells labelled a different lineage.

    `baseline_mask` restricts which cells define the baselines (default: all
    rows with total_tx >= MIN_TOTAL_TX). Cells below MIN_TOTAL_TX never pass.
    """
    types = [c[len(_MK):] for c in df.columns if c.startswith(_MK)]
    lab = df["cell_type"].astype(str).to_numpy()
    lab_lin = np.array([_lineage(t) for t in lab])
    n = df["total_tx"].to_numpy(float)
    deep = n >= MIN_TOTAL_TX
    base_ok = deep if baseline_mask is None else (deep & baseline_mask)
    ok = np.zeros(len(df), bool)
    for t in types:
        is_t = (lab == t) & deep
        if not is_t.any():
            continue
        c = df[f"{_MK}{t}"].to_numpy(float)
        other = base_ok & (lab_lin != _lineage(t))
        baseline = c[other].sum() / max(n[other].sum(), 1.0)
        ok[is_t] = ((c[is_t] >= min_marker_tx)
                    & (c[is_t] / n[is_t] >= fold_min * baseline))
    return ok


# =============================================================================
# Per-type summary
# =============================================================================
def size_vs_denovo(cancer: str, version: str = DEFAULT_VERSION, *,
                   fold_min: float = DEFAULT_FOLD_MIN,
                   min_marker_tx: int = DEFAULT_MIN_MARKER_TX,
                   denovo_min_ntx: float = DEFAULT_DENOVO_MIN_NTX,
                   min_cells: int = DEFAULT_MIN_CELLS,
                   annotation_col: str = "harmonized_annotation",
                   scrna_reference: Optional[str] = None,
                   cache_only: bool = False) -> pd.DataFrame:
    """Per cell type: confirmed EBB&Flow anchored / de novo counts, de novo
    share, confirmed platform-segmentation cell count and median platform-segmentation transcript radius.

    Types are kept iff they have >= `min_cells` confirmed anchored EBB&Flow
    cells AND >= `min_cells` confirmed platform-segmentation cells. `cache_only=True` raises
    FileNotFoundError instead of computing a missing per-cell cache (use in
    figure scripts).
    """
    kw = dict(annotation_col=annotation_col, scrna_reference=scrna_reference,
              cache_only=cache_only)
    ef = cell_marker_counts(cancer, EF_METHOD, version, **kw)
    mm = cell_marker_counts(cancer, MM_METHOD, None, **kw)
    rad = (mm_transcript_radius(cancer, cache_only=cache_only)
           .assign(cell_id=lambda d: d["cell_id"].astype(str))
           .set_index("cell_id"))

    # EBB&Flow: baselines on pipeline-kept cells, then the analysis floor
    pipeline_kept = (ef["is_anchored"].to_numpy(bool)
                     | (ef["n_tx"].to_numpy(float) >= DEFAULT_DENOVO_MIN_NTX))
    ef_conf = confirm_cells(ef, fold_min=fold_min, min_marker_tx=min_marker_tx,
                            baseline_mask=pipeline_kept)
    anc = ef["is_anchored"].to_numpy(bool)
    keep = ef_conf & (anc | (ef["n_tx"].to_numpy(float) >= denovo_min_ntx))
    e = ef.loc[keep, ["cell_type", "is_anchored"]]
    counts = pd.DataFrame({
        "n_anchored": e["is_anchored"].groupby(e["cell_type"]).sum().astype(int),
        "n_denovo": (~e["is_anchored"]).groupby(e["cell_type"]).sum().astype(int),
    })
    counts["dn_share"] = counts["n_denovo"] / (counts["n_anchored"] + counts["n_denovo"])

    # Platform segmentation: type and confirm from platform-segmentation counts only; size = median transcript radius
    mm_conf = confirm_cells(mm, fold_min=fold_min, min_marker_tx=min_marker_tx)
    m = mm.loc[mm_conf, ["cell_id", "cell_type"]].copy()
    m["radius"] = rad["mean_d"].reindex(m["cell_id"].astype(str)).to_numpy()
    m = m.dropna(subset=["radius"])
    size = m.groupby("cell_type")["radius"].agg(["median", "size"]).rename(
        columns={"median": "radius_um", "size": "n_mm_confirmed"})

    t = counts.join(size, how="inner")
    t = t[(t["n_anchored"] >= min_cells) & (t["n_mm_confirmed"] >= min_cells)]
    t = t.reset_index().rename(columns={"index": "cell_type"})
    t.insert(0, "version", version)
    t.insert(0, "cancer", cancer)
    t["fold_min"], t["min_marker_tx"] = fold_min, min_marker_tx
    t["denovo_min_ntx"], t["min_cells"] = denovo_min_ntx, min_cells
    t.attrs["ef_confirmed_frac"] = float(ef_conf[pipeline_kept].mean())
    t.attrs["mm_confirmed_frac"] = float(mm_conf.mean())
    return t


def compute_all(cancer: str, version: str = DEFAULT_VERSION, *,
                annotation_col: str = "harmonized_annotation",
                scrna_reference: Optional[str] = None,
                recompute: bool = False) -> pd.DataFrame:
    """Build the three per-sample caches, then return the default summary."""
    kw = dict(annotation_col=annotation_col, scrna_reference=scrna_reference,
              recompute=recompute)
    mm_transcript_radius(cancer, recompute=recompute)
    cell_marker_counts(cancer, EF_METHOD, version, **kw)
    cell_marker_counts(cancer, MM_METHOD, None, **kw)
    return size_vs_denovo(cancer, version, annotation_col=annotation_col,
                          scrna_reference=scrna_reference)
