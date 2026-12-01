"""Synthetic spatial samples (platform segmentation + EBB&Flow outputs) whose cells
share the marker structure of synthetic_atlases, for analysis tests."""
import os

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shapely.geometry import box

import synthetic_atlases as synth
from ebbf_analysis import io
from ebbf_analysis import registry as reg

MAJORS = ['Epithelial', 'T cell', 'Myeloid', 'Fibroblast', 'Endothelial', 'Tprolif']
PANEL = synth.GENES[:60]


def make_sample(data_root, results_root, cancer, dataset, *, n=800, extent=1000.0,
                cosmx=False, nan_centroids=0, seed=3):
    """Write tma.npz, tma_shapes, transcripts, an adapted platform-segmentation adata and an
    EBB&Flow run (ef.h5ad + ef.parquet) for one sample."""
    rng = np.random.default_rng(seed)
    d = f"{data_root}/{dataset}/{cancer}"
    os.makedirs(f"{d}/spatialdata.zarr/points/transcripts", exist_ok=True)
    labels = list(rng.choice(MAJORS[:5], n))
    X = synth.counts(labels, MAJORS, rng)[:, [synth.GENES.index(g) for g in PANEL]]
    xy = rng.uniform(0, extent, (n, 2))
    nb = cKDTree(xy).query(xy, k=2)[1][:, 1]
    X = X + rng.binomial(X[nb].astype(int), 0.15)       # neighbour contamination
    ids = np.array([f"c{i}" for i in range(n)], dtype=object)
    np.savez_compressed(f"{d}/tma.npz", genes=np.array(PANEL, dtype=object), nuc_cell_id=ids,
                        nuc_xy=xy, boxes=np.array([[0, 0, extent, extent]]))
    tiles = ([box(x + 60, y + 60, x + 440, y + 440) for x in (0, 500) for y in (0, 500)]
             if cosmx else [box(0, 0, extent, extent)])
    gpd.GeoDataFrame(geometry=tiles).to_parquet(f"{d}/tma_shapes.parquet")

    obs = pd.DataFrame({"x_centroid": xy[:, 0], "y_centroid": xy[:, 1]},
                       index=pd.Index(ids, name="cell_id"))
    obs.iloc[:nan_centroids, :] = np.nan
    obs["n_tx"] = X.sum(1).astype(int)
    mm = ad.AnnData(X=csr_matrix(X), obs=obs, var=pd.DataFrame(index=PANEL))
    mm.obsm["spatial"] = obs[["x_centroid", "y_centroid"]].to_numpy()
    p = io.adapted_path(cancer, reg.MM_SEGMENTATION)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    mm.write_h5ad(p)

    rows = [(c, g) for c in range(n) for g in range(len(PANEL)) for _ in range(int(X[c, g]))]
    cell = np.array([r[0] for r in rows]); gene = np.array([r[1] for r in rows])
    T = len(rows); tid = np.arange(T, dtype=np.uint64)
    pl.DataFrame({"transcript_id": tid, "cell_id": ids[cell],
                  "feature_name": np.array(PANEL)[gene], "is_gene": np.ones(T, bool),
                  "x": xy[cell, 0], "y": xy[cell, 1],
                  "overlaps_nucleus": rng.integers(0, 2, T)}).write_parquet(
        f"{d}/spatialdata.zarr/points/transcripts/points.parquet")

    u = rng.uniform(size=T)
    ef_cell = ids[cell].copy()
    move = u < 0.08
    ef_cell[move] = ids[nb[cell[move]]]
    dn = (u >= 0.08) & (u < 0.12)
    ef_cell[dn] = np.array([f"denovo_{i % 25}" for i in np.where(dn)[0]])
    noise = (u >= 0.12) & (u < 0.15)
    ef_cell[noise] = "UNASSIGNED"
    ef_dir = f"{results_root}/{cancer}/v7"
    os.makedirs(ef_dir, exist_ok=True)
    pl.DataFrame({"transcript_id": tid, "feature_name": np.array(PANEL)[gene],
                  "ef_cell_id": ef_cell, "is_noise": noise}).write_parquet(f"{ef_dir}/ef.parquet")
    keep = ~noise
    ef_ids = np.unique(ef_cell[keep])
    col = {c: i for i, c in enumerate(ef_ids)}
    Xe = np.zeros((len(ef_ids), len(PANEL)))
    np.add.at(Xe, (np.array([col[c] for c in ef_cell[keep]]), gene[keep]), 1)
    is_dn = np.char.startswith(ef_ids.astype(str), "denovo_")
    ef_xy = np.array([obs.loc[c, ["x_centroid", "y_centroid"]].to_numpy(float) if not dn_
                      else rng.uniform(0, extent, 2) for c, dn_ in zip(ef_ids, is_dn)])
    n_tx = Xe.sum(1).astype(int)
    cat = np.where(~is_dn, "nucleus_anchored", np.where(n_tx >= 50, "denovo", "fragment"))
    eobs = pd.DataFrame({"cell_category": cat, "x_centroid": ef_xy[:, 0],
                         "y_centroid": ef_xy[:, 1], "n_tx": n_tx},
                        index=pd.Index(ef_ids.astype(str), name="cell_id"))
    ad.AnnData(X=csr_matrix(Xe), obs=eobs, var=pd.DataFrame(index=PANEL)).write_h5ad(
        f"{ef_dir}/ef.h5ad")
