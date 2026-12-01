"""Turn each baseline's native output into the canonical cell x gene AnnData.

Canonical form, written to <output>/outputs/adapted/<method dir>/<cancer>/adata.h5ad
(the baselines' own outputs under results_root are only read):
    X                 raw transcript counts (sparse)
    obs index         cell id; nucleus-anchored cells use the nucleus cell id
    obs x_centroid,   the nucleus centroid from tma.npz (NaN for cells without
        y_centroid    a matching nucleus)
    obs n_tx          total counts
    obsm spatial      (x_centroid, y_centroid)

EBB&Flow needs no adapter: ef.h5ad / ef.parquet are read directly.
"""
from __future__ import annotations

import os
from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix

from ebbf_analysis import io
from ebbf_analysis import registry as reg

PROSEG_OUTPUT = "proseg-output.zarr"
SEGGER_OUTPUT = "segger_anndata.h5ad"


def counts_from_lazyframe(lf: pl.LazyFrame, cell_id2idx: dict, gene2idx: dict,
                          cell_id_col: str = "cell_id",
                          gene_col: str = "feature_name") -> ad.AnnData:
    """Count transcripts per (cell, gene) into a fixed cell x gene grid.

    Rows and columns follow `cell_id2idx` / `gene2idx`; transcripts whose cell
    or gene is not in those maps are dropped.
    """
    counts = (lf.filter(pl.col(cell_id_col).is_in(list(cell_id2idx)))
                .group_by([cell_id_col, gene_col]).len(name="count")
                .collect().to_pandas())
    rows = counts[cell_id_col].map(cell_id2idx).to_numpy(dtype=float)
    cols = counts[gene_col].map(gene2idx).to_numpy(dtype=float)
    keep = ~np.isnan(rows) & ~np.isnan(cols)

    n_cells, n_genes = max(cell_id2idx.values()) + 1, max(gene2idx.values()) + 1
    mat = csr_matrix((counts["count"].to_numpy()[keep],
                      (rows[keep].astype(int), cols[keep].astype(int))),
                     shape=(n_cells, n_genes))

    idx2cell = {v: k for k, v in cell_id2idx.items()}
    idx2gene = {v: k for k, v in gene2idx.items()}
    obs = pd.DataFrame(index=pd.Index([idx2cell[i] for i in range(n_cells)], name="cell_id"))
    var = pd.DataFrame(index=pd.Index([idx2gene[i] for i in range(n_genes)], name="feature_name"))
    return ad.AnnData(X=mat, obs=obs, var=var)


def _finalize(adata: ad.AnnData, nuc_cell_id, nuc_xy: np.ndarray) -> ad.AnnData:
    x = dict(zip(nuc_cell_id, nuc_xy[:, 0]))
    y = dict(zip(nuc_cell_id, nuc_xy[:, 1]))
    adata.obs["x_centroid"] = adata.obs.index.map(x)
    adata.obs["y_centroid"] = adata.obs.index.map(y)
    adata.obs["n_tx"] = np.asarray(adata.X.sum(axis=1)).ravel().astype(int)
    adata.obsm["spatial"] = np.column_stack([
        adata.obs["x_centroid"].to_numpy(dtype=float),
        adata.obs["y_centroid"].to_numpy(dtype=float),
    ])
    return adata


def _from_platform_transcripts(cancer: str, nuclear_only: bool) -> ad.AnnData:
    tma = io.load_tma(cancer)
    lf = (pl.scan_parquet(io.transcripts_path(cancer))
          .filter(pl.col("is_gene"))
          .filter(pl.col("cell_id") != io.UNASSIGNED))
    if nuclear_only:
        lf = lf.filter(pl.col("overlaps_nucleus") == 1)
    adata = counts_from_lazyframe(
        lf,
        cell_id2idx={c: i for i, c in enumerate(tma.nuc_cell_id)},
        gene2idx={g: i for i, g in enumerate(tma.genes)})
    return _finalize(adata, tma.nuc_cell_id, tma.nuc_xy)


def build_nuclear(cancer: str) -> ad.AnnData:
    """Platform segmentation restricted to nucleus-overlapping transcripts."""
    return _from_platform_transcripts(cancer, nuclear_only=True)


def build_mm_segmentation(cancer: str) -> ad.AnnData:
    """Platform (multimodal) segmentation, all assigned transcripts."""
    return _from_platform_transcripts(cancer, nuclear_only=False)


def build_proseg(cancer: str, source: Optional[str] = None) -> ad.AnnData:
    """Proseg: the count table inside its spatialdata output, re-keyed by the
    original (nucleus) cell id."""
    source = source or os.path.join(io.get_results_folder(cancer, reg.PROSEG), PROSEG_OUTPUT)
    adata = ad.read_zarr(os.path.join(source, "tables", "table"))
    if reg.cancer2dataset(cancer) == "spatch_cosmx":
        # Proseg prefixes CosMx ids with "<slide>_<fov>_"; strip back to ours.
        adata.obs["original_cell_id"] = ["_".join(x.split("_")[2:])
                                         for x in adata.obs["original_cell_id"]]
    adata.obs = adata.obs.set_index("original_cell_id").rename_axis("cell_id")
    tma = io.load_tma(cancer)
    return _finalize(adata, tma.nuc_cell_id, tma.nuc_xy)


def build_segger(cancer: str, source: Optional[str] = None) -> ad.AnnData:
    """Segger: its own AnnData, with centroids attached from the nuclei."""
    source = source or os.path.join(io.get_results_folder(cancer, reg.SEGGER), SEGGER_OUTPUT)
    adata = ad.read_h5ad(source)
    adata.obs = adata.obs.rename_axis("cell_id")
    tma = io.load_tma(cancer)
    nuc_cell_id = tma.nuc_cell_id
    if reg.cancer2dataset(cancer) == "spatch_cosmx":
        # Segger keeps CosMx ids as "c_1_<id>"; match that form for centroids.
        nuc_cell_id = np.array(["c_1_" + str(x) for x in nuc_cell_id])
    return _finalize(adata, nuc_cell_id, tma.nuc_xy)


ADAPTERS = {
    reg.NUCLEAR: build_nuclear,
    reg.MM_SEGMENTATION: build_mm_segmentation,
    reg.PROSEG: build_proseg,
    reg.SEGGER: build_segger,
}


def adapt(cancer: str, method: str, recompute: bool = False) -> str:
    """Build and write the canonical adata for (cancer, method); return its path."""
    out = io.adata_path(cancer, method)
    if os.path.isfile(out) and not recompute:
        return out
    adata = ADAPTERS[method](cancer)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    adata.write_h5ad(tmp, compression="lzf")
    os.replace(tmp, out)
    return out
