"""Bleed attribution (supplement): how EBB&Flow removes platform segmentation's
contamination.

Every transcript that is contaminating in its platform-segmentation cell but not in
its EBB&Flow cell is attributed to one mechanism:

    reassigned_to_correct_type    moved to a different nucleus-anchored cell
    retyped_cell                  same nucleus, relabelled to a type it does not
                                  contaminate
    not_assigned_to_nucleus_cell  noise, unassigned, or placed in a cell that is
                                  not nucleus-anchored (de novo / fragment)

and given a bleed distance: centroid-to-centroid distance from its platform-segmentation cell to
the nearest platform-segmentation cell of a type the gene marks. Platform segmentation and EBB&Flow anchored cells
share nuclei (and ids), so ef_cell_id == mm_cell_id tests "same nucleus".

Conventions match the contamination analyses: same reference, typing, FOV
margin and nucleus-anchored cells. A transcript contaminates a cell iff its gene
is in wrong_genes[the cell's predicted type].

Only two small summaries per dataset are cached (cumulative curves per
mechanism, and bleed-distance percentiles over the reassigned + retyped pool);
the per-transcript table is recomputed on a cache miss.
"""
from __future__ import annotations

import hashlib
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
import polars as pl
from scipy.spatial import cKDTree

from ebbf_analysis import cache, io
from ebbf_analysis import registry as reg
from ebbf_analysis.analyses.contamination import ANNOTATION_COL, load_spatial
from ebbf_analysis.fov import fov_margin_for_cancer
from ebbf_analysis.references import get_reference, resolve_scrna_reference

EF_VERSION = reg.RELEASE
UNASSIGNED = io.UNASSIGNED

MECH_ORDER = ["reassigned_to_correct_type", "retyped_cell", "not_assigned_to_nucleus_cell"]
ASSIGNED_MECHS = ["reassigned_to_correct_type", "retyped_cell"]

GRID_CEIL = 200.0   # um
GRID_N = 400
CURVE_GRID = np.linspace(0.0, GRID_CEIL, GRID_N)
PERCENTILES = [50, 75, 90, 95, 99]

# The figure's cohort: every dataset outside the lung cohort, platform-sorted.
DATASETS = reg.sort_cancers_by_platform(
    [c for c in reg.ALL_CANCERS if c not in reg.LINGHUA_CANCERS])


def _analysis_key(reference_hash: str, annotation_col: str = ANNOTATION_COL) -> str:
    """Hash of everything the summaries depend on besides cancer / version."""
    s = (f"refh={reference_hash}"
         f"|mech={','.join(MECH_ORDER)}"
         f"|assigned={','.join(ASSIGNED_MECHS)}"
         f"|grid={GRID_CEIL:g},{GRID_N}"
         f"|pctl={','.join(map(str, PERCENTILES))}"
         f"|annot={annotation_col}")
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def _cache_paths(cancer: str, ef_version: str, key: str) -> tuple[str, str]:
    folder = os.path.join(cache.cache_root(), "bleed_attribution")
    os.makedirs(folder, exist_ok=True)
    stem = f"{cancer}_{ef_version}_{key}"
    return (os.path.join(folder, f"curve_{stem}.parquet"),
            os.path.join(folder, f"pctl_{stem}.parquet"))


def _typed_obs(ref, cancer, method, version, fov_margin) -> pd.DataFrame:
    adata = load_spatial(cancer, method, version, fov_margin=fov_margin)
    adata.obs["predicted_annotation"] = ref.predict(adata)
    obs = adata.obs[["predicted_annotation", "x_centroid", "y_centroid"]].copy()
    obs.index = adata.obs_names.astype(str)
    obs.index.name = "cell_id"
    return obs


def fixed_transcripts(cancer: str, ref, ef_version: str = EF_VERSION,
                      fov_margin: Optional[float] = None) -> pd.DataFrame:
    """Per-transcript table of platform-segmentation contaminating, not-EBB&Flow-contaminating
    transcripts with `mechanism` and `bleed_distance` (NaN when the gene marks
    no type present). The heavy step; not cached."""
    fov_margin = fov_margin_for_cancer(cancer, fov_margin)
    mm_obs = _typed_obs(ref, cancer, reg.MM_SEGMENTATION, None, fov_margin)
    ef_obs = _typed_obs(ref, cancer, reg.EBBF, ef_version, fov_margin)

    mm_ids, ef_ids = set(mm_obs.index), set(ef_obs.index)
    jac = len(mm_ids & ef_ids) / len(mm_ids | ef_ids)
    assert jac > 0.999, (f"{cancer}: MM / EBB&Flow anchored cell ids do not coincide "
                         f"(Jaccard {jac:.4f}); the same-nucleus test is invalid")

    wrong_lf = (pl.from_pandas(ref.wrong_genes.to_frame())
                .rename({"cell_type": "wrong_type", "gene": "feature_name"})
                .with_columns(is_wrong=pl.lit(True)).lazy())
    marker_types_by_gene = (ref.markers.to_frame()
                            .groupby("gene")["cell_type"].agg(set).to_dict())

    mm_tx = (io.load_tx_lazyframe(cancer, reg.MM_SEGMENTATION)
             .filter(pl.col("is_gene"))
             .select(["transcript_id", "cell_id", "feature_name"])
             .rename({"cell_id": "mm_cell_id"}))
    ef_tx = (io.load_tx_lazyframe(cancer, reg.EBBF, ef_version)
             .select(["transcript_id", "is_noise", "ef_cell_id"]))
    mm_type = pl.LazyFrame({"mm_cell_id": mm_obs.index.to_numpy(),
                            "mm_type": mm_obs["predicted_annotation"].astype(str).to_numpy()})
    ef_type = pl.LazyFrame({"ef_cell_id": ef_obs.index.to_numpy(),
                            "ef_type": ef_obs["predicted_annotation"].astype(str).to_numpy()})

    tx = (mm_tx.join(ef_tx, on="transcript_id", how="left")
          .with_columns(mm_cell_id=pl.col("mm_cell_id").cast(pl.String),
                        ef_cell_id=pl.col("ef_cell_id").cast(pl.String),
                        is_noise=pl.col("is_noise").fill_null(False))
          .with_columns(same_nucleus=((pl.col("mm_cell_id") == pl.col("ef_cell_id"))
                                      & (pl.col("mm_cell_id") != UNASSIGNED)
                                      & (pl.col("ef_cell_id") != UNASSIGNED)))
          .with_columns(
              mm_cell_id=pl.when(pl.col("mm_cell_id") == UNASSIGNED).then(None)
              .otherwise(pl.col("mm_cell_id")),
              ef_cell_id=pl.when(pl.col("ef_cell_id") == UNASSIGNED).then(None)
              .otherwise(pl.col("ef_cell_id")))
          .join(mm_type, on="mm_cell_id", how="left")
          .join(ef_type, on="ef_cell_id", how="left")
          .with_columns(in_ef_nucleus_cell=(pl.col("ef_cell_id").is_not_null()
                                            & pl.col("ef_type").is_not_null()))
          .join(wrong_lf.rename({"wrong_type": "mm_type", "is_wrong": "mm_is_wrong"}),
                on=["mm_type", "feature_name"], how="left")
          .join(wrong_lf.rename({"wrong_type": "ef_type", "is_wrong": "ef_is_wrong"}),
                on=["ef_type", "feature_name"], how="left")
          .with_columns(mm_contam=pl.col("mm_is_wrong").fill_null(False),
                        ef_contam=pl.col("ef_is_wrong").fill_null(False)))

    fixed = (tx.filter(pl.col("mm_contam") & ~pl.col("ef_contam")).collect()
             .with_columns(mechanism=pl.when(pl.col("same_nucleus"))
                           .then(pl.lit("retyped_cell"))
                           .when(pl.col("in_ef_nucleus_cell"))
                           .then(pl.lit("reassigned_to_correct_type"))
                           .otherwise(pl.lit("not_assigned_to_nucleus_cell"))))

    # Bleed distance: nearest platform-segmentation cell of any type the gene marks.
    mm_xy = mm_obs[["x_centroid", "y_centroid"]].to_numpy().astype(float)
    mm_types = mm_obs["predicted_annotation"].astype(str).to_numpy()
    row_of = {c: i for i, c in enumerate(mm_obs.index.to_numpy())}
    trees = {t: cKDTree(mm_xy[np.where(mm_types == t)[0]]) for t in np.unique(mm_types)}

    fixed_pd = fixed.to_pandas()
    bleed = np.full(fixed_pd.shape[0], np.nan)
    for gene, grp in fixed_pd.groupby("feature_name"):
        correct = [t for t in marker_types_by_gene.get(gene, set()) if t in trees]
        if not correct:
            continue
        rows = grp.index.to_numpy()
        q_rows = fixed_pd.loc[rows, "mm_cell_id"].map(row_of).to_numpy()
        valid = ~pd.isna(q_rows)
        if not valid.any():
            continue
        q_xy = mm_xy[q_rows[valid].astype(int)]
        dmin = np.full(q_xy.shape[0], np.inf)
        for t in correct:
            dmin = np.minimum(dmin, trees[t].query(q_xy, k=1)[0])
        bleed[rows[valid]] = dmin
    fixed_pd["bleed_distance"] = bleed
    return fixed_pd


def summarize(fixed_pd: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(curve_df, pctl_df): cumulative fraction per mechanism on CURVE_GRID
    (denominator = all of that mechanism's transcripts), and bleed-distance
    percentiles over the reassigned + retyped pool."""
    d = fixed_pd["bleed_distance"].to_numpy()
    mech = fixed_pd["mechanism"].to_numpy()
    curves = []
    for m in MECH_ORDER:
        dm = d[mech == m]
        n_total = int(dm.size)
        finite = np.sort(dm[np.isfinite(dm)])
        F = (np.searchsorted(finite, CURVE_GRID, side="right") / n_total
             if n_total else np.zeros_like(CURVE_GRID))
        curves.append(pd.DataFrame({"d": CURVE_GRID, "mechanism": m,
                                    "cum_frac": F, "n_total": n_total}))
    da = d[np.isin(mech, ASSIGNED_MECHS) & np.isfinite(d)]
    vals = np.percentile(da, PERCENTILES) if da.size else [np.nan] * len(PERCENTILES)
    pctl_df = pd.DataFrame({"percentile": PERCENTILES, "bleed_distance": vals,
                            "n_assigned": int(da.size)})
    return pd.concat(curves, ignore_index=True), pctl_df


def dataset_summaries(cancer: str, ef_version: str = EF_VERSION,
                      scrna_reference: Optional[str] = None,
                      annotation_col: str = ANNOTATION_COL,
                      fov_margin: Optional[float] = None,
                      recompute: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(curve_df, pctl_df) for one dataset, from cache when available."""
    ref, refh = get_reference(cancer,
                              scrna_reference=resolve_scrna_reference(cancer, scrna_reference),
                              annotation_col=annotation_col)
    curve_path, pctl_path = _cache_paths(cancer, ef_version, _analysis_key(refh, annotation_col))
    if not recompute and os.path.isfile(curve_path) and os.path.isfile(pctl_path):
        return pd.read_parquet(curve_path), pd.read_parquet(pctl_path)
    print(f"[bleed_attribution] {cancer}: computing", file=sys.stderr)
    curve_df, pctl_df = summarize(fixed_transcripts(cancer, ref, ef_version, fov_margin))
    curve_df.to_parquet(curve_path, index=False)
    pctl_df.to_parquet(pctl_path, index=False)
    return curve_df, pctl_df
