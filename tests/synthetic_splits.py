"""Synthetic sample where EBB&Flow splits platform-segmentation cells: some platform-segmentation cells
hold transcripts of two cell types, and EBB&Flow gives the second type its own
daughter cell. Cells sit on a jittered grid so boundaries touch neighbours."""
import os

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
from scipy.sparse import csr_matrix
from shapely.geometry import Point, box

import synthetic_atlases as synth
from ebbf_analysis import io
from ebbf_analysis import registry as reg

MAJORS = ['Epithelial', 'T cell', 'Myeloid', 'Fibroblast', 'Endothelial', 'Tprolif']
PANEL = synth.GENES[:60]


def _profile(k, rng, depth):
    lam = np.full(len(synth.GENES), 0.3)
    lam[(6 * k) % 78:(6 * k) % 78 + 6] = 6.0
    return rng.poisson(lam * depth)[[synth.GENES.index(g) for g in PANEL]]


def make_split_sample(data_root, cancer="coad", dataset="spatch", *, side=60, spacing=15.0,
                      split_frac=0.4, seed=11):
    rng = np.random.default_rng(seed)
    d = f"{data_root}/{dataset}/{cancer}"
    os.makedirs(f"{d}/spatialdata.zarr/points/transcripts", exist_ok=True)
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    xy = np.column_stack([gx.ravel(), gy.ravel()]) * spacing + rng.normal(0, 1.0, (side * side, 2))
    n = len(xy)
    ids = np.array([f"c{i}" for i in range(n)], dtype=object)
    types = rng.integers(0, 5, n)
    split = rng.uniform(size=n) < split_frac
    other = (types + rng.integers(1, 5, n)) % 5

    own = np.array([_profile(t, rng, rng.uniform(2.0, 3.5)) for t in types])
    second = np.array([_profile(o, rng, rng.uniform(1.5, 3.0)) if s else np.zeros(len(PANEL), int)
                       for o, s in zip(other, split)])
    mm_X = own + second

    np.savez_compressed(f"{d}/tma.npz", genes=np.array(PANEL, dtype=object), nuc_cell_id=ids,
                        nuc_xy=xy, boxes=np.array([[xy.min(), xy.min(), xy.max(), xy.max()]]))
    gpd.GeoDataFrame(geometry=[box(-50, -50, side * spacing + 50, side * spacing + 50)]).to_parquet(
        f"{d}/tma_shapes.parquet")
    for kind, r in (("nucleus_boundaries", 3.0), ("cell_boundaries", 8.0)):
        os.makedirs(f"{d}/spatialdata.zarr/shapes/{kind}", exist_ok=True)
        gpd.GeoDataFrame(geometry=[Point(p).buffer(r * rng.uniform(0.8, 1.2)) for p in xy],
                         index=pd.Index(ids, name="cell_id")).to_parquet(
            f"{d}/spatialdata.zarr/shapes/{kind}/shapes.parquet")

    obs = pd.DataFrame({"x_centroid": xy[:, 0], "y_centroid": xy[:, 1],
                        "n_tx": mm_X.sum(1).astype(int)}, index=pd.Index(ids, name="cell_id"))
    mm = ad.AnnData(X=csr_matrix(mm_X.astype(float)), obs=obs, var=pd.DataFrame(index=PANEL))
    mm.obsm["spatial"] = xy
    p = io.adapted_path(cancer, reg.MM_SEGMENTATION)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    mm.write_h5ad(p)

    # transcripts: the second-type component goes to a daughter of its own
    rows = []
    for c in range(n):
        for g in range(len(PANEL)):
            rows += [(c, g, 0)] * int(own[c, g]) + [(c, g, 1)] * int(second[c, g])
    rows = np.array(rows)
    cell, gene, part = rows[:, 0], rows[:, 1], rows[:, 2]
    T = len(rows)
    tid = np.arange(T, dtype=np.uint64)
    jitter = rng.normal(0, 2.0, (T, 2))
    pl.DataFrame({"transcript_id": tid, "cell_id": ids[cell], "feature_name": np.array(PANEL)[gene],
                  "is_gene": np.ones(T, bool), "x": xy[cell, 0] + jitter[:, 0],
                  "y": xy[cell, 1] + jitter[:, 1],
                  "overlaps_nucleus": (np.hypot(*jitter.T) < 3).astype(np.uint8)}).write_parquet(
        f"{d}/spatialdata.zarr/points/transcripts/points.parquet")
    daughter = np.where(part == 1, np.char.add(ids[cell].astype(str), "_split_0"), ids[cell].astype(str))
    noise = rng.uniform(size=T) < 0.02
    ef_cell = np.where(noise, "UNASSIGNED", daughter)
    tx_xy = np.column_stack([xy[cell, 0] + jitter[:, 0], xy[cell, 1] + jitter[:, 1]])
    return {"rows": (tid, ef_cell, noise, gene, cell, part), "xy": xy, "ids": ids,
            "tx_xy": tx_xy, "cancer": cancer}


def write_ebbf_run(results_root, built, version="v7"):
    tid, ef_cell, noise, gene, cell, part = built["rows"]
    xy, ids = built["xy"], built["ids"]
    ef_dir = f"{results_root}/{built['cancer']}/{version}"
    os.makedirs(ef_dir, exist_ok=True)
    # cell_id in ef.parquet is EBB&Flow's nearest-nucleus id, not the platform-segmentation cell
    tx_xy = built["tx_xy"]
    pl.DataFrame({"transcript_id": tid, "feature_name": np.array(PANEL)[gene],
                  "cell_id": ids[cell], "ef_cell_id": ef_cell, "is_noise": noise,
                  "x": tx_xy[:, 0], "y": tx_xy[:, 1],                 # flowed (here: unmoved)
                  "x_initial": tx_xy[:, 0], "y_initial": tx_xy[:, 1]}).write_parquet(
        f"{ef_dir}/ef.parquet")
    keep = ~noise
    cells_ = np.unique(ef_cell[keep])
    col = {c: i for i, c in enumerate(cells_)}
    X = np.zeros((len(cells_), len(PANEL)))
    np.add.at(X, (np.array([col[c] for c in ef_cell[keep]]), gene[keep]), 1)
    is_d = np.char.endswith(cells_.astype(str), "_split_0")
    parent_row = np.array([int(c.split("_")[0][1:]) for c in cells_])
    cxy = xy[parent_row] + np.where(is_d[:, None], 3.0, 0.0)
    n_tx = X.sum(1).astype(int)
    cat = np.where(~is_d, "nucleus_anchored", np.where(n_tx >= 50, "denovo", "fragment"))
    obs = pd.DataFrame({"cell_category": pd.Categorical(cat), "x_centroid": cxy[:, 0],
                        "y_centroid": cxy[:, 1], "n_tx": n_tx},
                       index=pd.Index(cells_.astype(str), name="cell_id"))
    a = ad.AnnData(X=csr_matrix(X), obs=obs, var=pd.DataFrame(index=PANEL))
    a.obsm["spatial"] = cxy
    a.write_h5ad(f"{ef_dir}/ef.h5ad")
