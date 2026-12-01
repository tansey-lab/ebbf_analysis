"""Synthetic fixtures: a tiny preprocessed bundle plus one output per method."""
import os

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.sparse import csr_matrix
from shapely.geometry import Point, box

from ebbf_analysis.config import configure

GENES = np.array(["GA", "GB", "GC"])
NUC_IDS = np.array(["c1", "c2", "c3"], dtype=object)  # c3 gets no transcripts
NUC_XY = np.array([[10.0, 10.0], [30.0, 10.0], [50.0, 50.0]])

# (cell_id, gene, is_gene, overlaps_nucleus)
TRANSCRIPTS = [
    ("c1", "GA", True, 1), ("c1", "GA", True, 0), ("c1", "GB", True, 1),
    ("c2", "GC", True, 1), ("c2", "GC", True, 0), ("c2", "GA", True, 0),
    ("UNASSIGNED", "GA", True, 0),
    ("c1", "NegControl", False, 1),
]


def write_bundle(data_root, dataset, cancer, nuc_ids=NUC_IDS):
    d = os.path.join(data_root, dataset, cancer)
    pts = os.path.join(d, "spatialdata.zarr/points/transcripts")
    os.makedirs(pts)
    pl.DataFrame({
        "transcript_id": np.arange(len(TRANSCRIPTS), dtype=np.uint64),
        "cell_id": [t[0] for t in TRANSCRIPTS],
        "feature_name": [t[1] for t in TRANSCRIPTS],
        "x": np.linspace(5, 35, len(TRANSCRIPTS)),
        "y": np.full(len(TRANSCRIPTS), 10.0),
        "is_gene": [t[2] for t in TRANSCRIPTS],
        "overlaps_nucleus": [t[3] for t in TRANSCRIPTS],
    }).write_parquet(os.path.join(pts, "points.parquet"))
    for kind, r in (("nucleus_boundaries", 3.0), ("cell_boundaries", 8.0)):
        sd = os.path.join(d, f"spatialdata.zarr/shapes/{kind}")
        os.makedirs(sd)
        gpd.GeoDataFrame(geometry=[Point(xy).buffer(r) for xy in NUC_XY],
                         index=pd.Index(nuc_ids, name="cell_id")).to_parquet(
            os.path.join(sd, "shapes.parquet"))
    np.savez_compressed(os.path.join(d, "tma.npz"), genes=GENES, nuc_cell_id=nuc_ids,
                        nuc_xy=NUC_XY, boxes=np.array([[0, 0, 100, 100]]), max_dist=40)
    gpd.GeoDataFrame(geometry=[box(0, 0, 100, 100)]).to_parquet(
        os.path.join(d, "tma_shapes.parquet"))


def deposit(root, references=None):
    """A deposit at `root` with its output folder at root/out; returns its locations.
    `references`, if given, is linked in as the deposit's references/ folder."""
    root = str(root)
    if references:
        os.makedirs(root, exist_ok=True)
        os.symlink(references, os.path.join(root, "references"))
    configure(deposit=root, output=os.path.join(root, "out"))
    return {"data": os.path.join(root, "data"), "results": os.path.join(root, "results"),
            "raw": os.path.join(root, "raw"), "refs": os.path.join(root, "references"),
            "vessels": os.path.join(root, "vessel_curation"), "out": os.path.join(root, "out"),
            "cache": os.path.join(root, "out", "cache")}


@pytest.fixture
def roots(tmp_path):
    r = deposit(tmp_path)
    write_bundle(r["data"], "spatch", "coad")
    write_bundle(r["data"], "spatch_cosmx", "coad_cosmx")
    return {**r, "tmp": tmp_path}


def write_proseg(results_root, cancer, original_ids):
    out = os.path.join(results_root, "proseg", cancer, "proseg-output.zarr", "tables", "table")
    os.makedirs(os.path.dirname(out))
    a = ad.AnnData(X=csr_matrix(np.array([[1, 0, 2], [0, 3, 0]])),
                   obs=pd.DataFrame({"original_cell_id": original_ids},
                                    index=["0", "1"]),
                   var=pd.DataFrame(index=GENES))
    a.write_zarr(out)


def write_segger(results_root, cancer, ids):
    out = os.path.join(results_root, "new_segger", cancer)
    os.makedirs(out)
    ad.AnnData(X=csr_matrix(np.array([[2, 0, 0], [0, 0, 4]])),
               obs=pd.DataFrame(index=ids), var=pd.DataFrame(index=GENES)).write_h5ad(
        os.path.join(out, "segger_anndata.h5ad"))


def write_ebbf(folder):
    """An ebbf run: c1 anchored (2 clusters), one de novo cell, one fragment, noise."""
    os.makedirs(folder, exist_ok=True)
    tx = pl.DataFrame({
        "transcript_id": np.arange(6, dtype=np.uint64),
        "feature_name": ["GA", "GA", "GB", "GC", "GC", "GA"],
        "cell_id": ["c1", "c1", "c1", "c2", "c2", None],
        "ef_cluster_id": [0, 0, 1, 2, 2, None],
        "mahalanobis_distance": [0.2, 0.2, 0.8, 3.0, 3.0, None],
        "is_noise": [False, False, False, False, False, True],
        "ef_cell_id": ["c1", "c1", "c1", "denovo_2", "denovo_2", "UNASSIGNED"],
    })
    tx.write_parquet(os.path.join(folder, "ef.parquet"))
    ad.AnnData(
        X=csr_matrix(np.array([[60, 1, 0], [0, 0, 70], [0, 0, 10]])),
        obs=pd.DataFrame({"cell_category": ["nucleus_anchored", "denovo", "fragment"],
                          "n_tx": [61, 70, 10]},
                         index=["c1", "denovo_2", "fragment_9"]),
        var=pd.DataFrame(index=GENES)).write_h5ad(os.path.join(folder, "ef.h5ad"))
