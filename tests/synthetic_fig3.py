"""Synthetic lung-cohort-like sample for the Fig. 4 analyses.

Three curated vessels, each walled by anchored Endothelial / SMC / Fibroblast
rings plus some de novo mural cells; anchored and de novo cells of other types
around them; sub-floor fragments; an aSMA morphology channel with bright rings
at the SMC radius; and a LuCA-shaped atlas whose classes carry the real vessel
marker genes."""
import json
import os

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import tifffile
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shapely.geometry import Point, box

from ebbf_analysis.references import files
from ebbf_analysis import io
from ebbf_analysis import registry as reg

NAMED = {"Endothelial": ["PECAM1", "VWF", "CDH5", "CLDN5"], "SMC": ["ACTA2", "MYH11"],
         "Fibroblast": ["PDGFRA", "DPT", "FBLN5"]}
GENERIC = [f"G{i:02d}" for i in range(40)]
GENES = sum(NAMED.values(), []) + GENERIC + ["CCL5"]
TYPES = ["Tumor", "Fibroblast", "SMC", "Endothelial", "Macrophage", "CD4T"]
LUCA_LABEL = {"Tumor": "Tumor cells LUAD", "Fibroblast": "Fibroblast alveolar",
              "SMC": "Smooth muscle cell", "Endothelial": "Endothelial cell capillary",
              "Macrophage": "Macrophage alveolar", "CD4T": "T cell CD4"}
MARKERS = {"Tumor": GENERIC[0:6], "Fibroblast": NAMED["Fibroblast"] + GENERIC[6:9],
           "SMC": NAMED["SMC"] + GENERIC[9:13], "Endothelial": NAMED["Endothelial"] + GENERIC[13:15],
           "Macrophage": GENERIC[15:21], "CD4T": GENERIC[21:27]}
VESSELS = [(120.0, 120.0), (350.0, 150.0), (250.0, 370.0)]
LUMEN_R = 12.0
EXTENT = 500.0
UM_PER_PX = 0.2125


def _lam(t, depth):
    lam = np.full(len(GENES), 0.25)
    lam[[GENES.index(g) for g in MARKERS[t]]] = 5.0
    return lam * depth


def write_luca(path, rng, n_per=220):
    labs = [t for t in TYPES for _ in range(n_per)]
    X = np.array([rng.poisson(_lam(t, rng.uniform(0.6, 1.6))) for t in labs], dtype=np.float32)
    a = ad.AnnData(
        X=csr_matrix(np.log1p(X)),
        obs=pd.DataFrame({"cell_type_tumor": [LUCA_LABEL[t] for t in labs],
                          "platform": rng.choice(["10x", "Drop-seq", "BD"], len(labs))},
                         index=[f"l{i}" for i in range(len(labs))]),
        var=pd.DataFrame({"feature_name": GENES}, index=[f"ENSG{i:05d}" for i in range(len(GENES))]),
        layers={"count": csr_matrix(X)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a.write_h5ad(path)


def _ring(cx, cy, r, n, rng):
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]) + rng.normal(0, 0.8, (n, 2))


def make_fig3_sample(data_root, results_root, raw_root, vessel_dir, cancer="P17_LUAD",
                     seed=5):
    rng = np.random.default_rng(seed)
    write_luca(files.reference_file("luca_raw"), rng)

    # ---- cells: (x, y, type, anchored, depth)
    cells = []
    for (cx, cy) in VESSELS:
        for t, r, n, anch in (("Endothelial", 16, 10, True), ("SMC", 22, 14, True),
                              ("Fibroblast", 29, 18, True), ("SMC", 25, 8, False),
                              ("Fibroblast", 33, 8, False)):
            for p in _ring(cx, cy, r, n, rng):
                cells.append((p[0], p[1], t, anch, rng.uniform(2.0, 3.5) if anch else rng.uniform(1.4, 2.6)))
    far = lambda p: min(np.hypot(p[0] - vx, p[1] - vy) for vx, vy in VESSELS) > 42
    bg_types = ["Tumor", "Fibroblast", "Macrophage", "CD4T", "Endothelial", "SMC"]
    while sum(1 for c in cells if c[3]) < 1500:
        p = rng.uniform(5, EXTENT - 5, 2)
        if far(p):
            cells.append((p[0], p[1], rng.choice(bg_types, p=[.4, .2, .15, .15, .05, .05]), True,
                          rng.uniform(2.0, 4.0)))
    n_dn = 0
    while n_dn < 700:
        p = rng.uniform(5, EXTENT - 5, 2)
        if far(p):
            cells.append((p[0], p[1], rng.choice(["Tumor", "Fibroblast", "Macrophage"]), False,
                          rng.uniform(1.3, 3.0)))
            n_dn += 1
    for _ in range(150):                                           # fragments
        p = rng.uniform(5, EXTENT - 5, 2)
        cells.append((p[0], p[1], rng.choice(TYPES), False, rng.uniform(0.15, 0.45)))

    xy = np.array([[c[0], c[1]] for c in cells])
    ctype = np.array([c[2] for c in cells])
    anch = np.array([c[3] for c in cells])
    counts = np.array([rng.poisson(_lam(t, d)) for t, d in zip(ctype, [c[4] for c in cells])])
    nuc_rows = np.flatnonzero(anch)
    nuc_ids = np.array([f"n{i}" for i in range(len(nuc_rows))], dtype=object)
    ef_ids = np.empty(len(cells), dtype=object)
    ef_ids[nuc_rows] = nuc_ids
    ef_ids[~anch] = [f"denovo_{i}" for i in range(int((~anch).sum()))]

    # ---- transcripts
    rows = [(c, g) for c in range(len(cells)) for g in range(len(GENES)) for _ in range(int(counts[c, g]))]
    cell = np.array([r[0] for r in rows]); gene = np.array([r[1] for r in rows])
    T = len(rows)
    off = rng.normal(0, 2.5, (T, 2))
    txy = xy[cell] + off
    near_nuc = anch[cell] & (np.hypot(*off.T) < 3.0)
    noise = rng.uniform(size=T) < 0.02
    tid = np.arange(T, dtype=np.uint64)
    feat = np.array(GENES)[gene]
    nuc_tree = cKDTree(xy[nuc_rows])
    nearest_nuc = nuc_ids[nuc_tree.query(txy)[1]]

    d = f"{data_root}/linghua/{cancer}"
    os.makedirs(f"{d}/spatialdata.zarr/points/transcripts", exist_ok=True)
    mm_cell = np.where(anch[cell], ef_ids[cell], "UNASSIGNED").astype(object)
    pl.DataFrame({"transcript_id": tid, "cell_id": mm_cell, "feature_name": feat,
                  "is_gene": np.ones(T, bool), "x": txy[:, 0], "y": txy[:, 1],
                  "overlaps_nucleus": near_nuc.astype(np.uint8)}).write_parquet(
        f"{d}/spatialdata.zarr/points/transcripts/points.parquet")
    ang = rng.uniform(0, np.pi, len(nuc_rows))
    rad = rng.uniform(2.5, 4.0, (len(nuc_rows), 2))
    rot = np.stack([np.stack([np.cos(ang), -np.sin(ang)], -1), np.stack([np.sin(ang), np.cos(ang)], -1)], 1)
    ellipse = rot * rad[:, None, :]                      # maps the unit circle onto each nucleus
    np.savez_compressed(f"{d}/tma.npz", genes=np.array(GENES, dtype=object), nuc_cell_id=nuc_ids,
                        nuc_xy=xy[nuc_rows], boxes=np.array([[0, 0, EXTENT, EXTENT]]),
                        nuc_ellipse_mat=ellipse, nuc_ctype_idx=np.zeros(len(nuc_rows), dtype=np.int64))
    gpd.GeoDataFrame(geometry=[box(0, 0, EXTENT, EXTENT)]).to_parquet(f"{d}/tma_shapes.parquet")
    # 10x nucleus-free cells: cell polygons with no nucleus polygon -- most at de novo
    # cells (what EBB&Flow should recover), some at random places.
    dn_rows = np.flatnonzero(~anch)
    orph_xy = np.vstack([xy[rng.choice(dn_rows, 300, replace=False)],
                         rng.uniform(5, EXTENT - 5, (100, 2))])
    orph_ids = np.array([f"o{i}" for i in range(len(orph_xy))], dtype=object)
    for kind, r in (("nucleus_boundaries", 3.0), ("cell_boundaries", 7.0)):
        os.makedirs(f"{d}/spatialdata.zarr/shapes/{kind}", exist_ok=True)
        pts, ids_ = xy[nuc_rows], nuc_ids
        if kind == "cell_boundaries":
            pts, ids_ = np.vstack([pts, orph_xy]), np.concatenate([nuc_ids, orph_ids])
        gpd.GeoDataFrame(geometry=[Point(p).buffer(r) for p in pts],
                         index=pd.Index(ids_, name="cell_id")).to_parquet(
            f"{d}/spatialdata.zarr/shapes/{kind}/shapes.parquet")

    # ---- platform segmentation (adapted form): nuclei only, anchored transcripts
    mm_counts = counts[nuc_rows].astype(float)
    mm = ad.AnnData(X=csr_matrix(mm_counts),
                    obs=pd.DataFrame({"x_centroid": xy[nuc_rows, 0], "y_centroid": xy[nuc_rows, 1],
                                      "n_tx": mm_counts.sum(1).astype(int)},
                                     index=pd.Index(nuc_ids, name="cell_id")),
                    var=pd.DataFrame(index=GENES))
    mm.obsm["spatial"] = xy[nuc_rows]
    p = io.adapted_path(cancer, reg.MM_SEGMENTATION)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    mm.write_h5ad(p)

    # ---- EBB&Flow run
    ef_dir = f"{results_root}/{cancer}/v7"
    os.makedirs(ef_dir, exist_ok=True)
    ef_cell = np.where(noise, "UNASSIGNED", ef_ids[cell]).astype(object)
    pl.DataFrame({"transcript_id": tid, "feature_name": feat, "cell_id": nearest_nuc,
                  "ef_cell_id": ef_cell, "is_noise": noise, "x": txy[:, 0], "y": txy[:, 1],
                  "x_initial": txy[:, 0], "y_initial": txy[:, 1],
                  "overlaps_nucleus": near_nuc.astype(np.uint8)}).write_parquet(f"{ef_dir}/ef.parquet")
    keep = ~noise
    ids_u = np.array(sorted(set(ef_cell[keep])), dtype=object)
    col = {c: i for i, c in enumerate(ids_u)}
    Xe = np.zeros((len(ids_u), len(GENES)))
    np.add.at(Xe, (np.array([col[c] for c in ef_cell[keep]]), gene[keep]), 1)
    is_dn = np.array([c.startswith("denovo_") for c in ids_u])
    row_of = {c: i for i, c in enumerate(ef_ids)}
    cxy = np.array([xy[row_of[c]] for c in ids_u])
    n_tx = Xe.sum(1).astype(int)
    cat = np.where(~is_dn, "nucleus_anchored", np.where(n_tx >= 50, "denovo", "fragment"))
    obs = pd.DataFrame({"cell_category": pd.Categorical(cat), "x_centroid": cxy[:, 0],
                        "y_centroid": cxy[:, 1], "n_tx": n_tx},
                       index=pd.Index(ids_u.astype(str), name="cell_id"))
    e = ad.AnnData(X=csr_matrix(Xe), obs=obs, var=pd.DataFrame(index=GENES))
    e.obsm["spatial"] = cxy
    e.write_h5ad(f"{ef_dir}/ef.h5ad")

    # ---- aSMA channel (lung-cohort morphology_stains, channel 3)
    folder = (f"{raw_root}/linghua/j.ccell.2025.10.004/{reg.LINGHUA_CANCER2RAW_FOLDER[cancer]}"
              f"/morphology_stains")
    os.makedirs(folder, exist_ok=True)
    npx = int(EXTENT / UM_PER_PX)
    yy, xx = np.mgrid[0:npx, 0:npx] * UM_PER_PX
    img = rng.gamma(2.0, 150.0, (npx, npx))
    for vx, vy in VESSELS:
        r = np.hypot(xx - vx, yy - vy)
        img += 3000.0 * np.exp(-((r - 23.0) / 3.0) ** 2)
    tifffile.imwrite(f"{folder}/morphology_focus_0003.ome.tif", img.astype(np.uint16))

    # ---- vessel curation (patch_curator output)
    os.makedirs(vessel_dir, exist_ok=True)
    reg_rows, lum_rows = [], []
    for i, (vx, vy) in enumerate(VESSELS):
        h = 45.0
        reg_rows.append(dict(cancer=cancer, note="",
                             corner0_x_um=vx - h, corner0_y_um=vy - h, corner1_x_um=vx + h,
                             corner1_y_um=vy - h, corner2_x_um=vx + h, corner2_y_um=vy + h,
                             corner3_x_um=vx - h, corner3_y_um=vy + h))
        ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        poly = np.column_stack([vx + LUMEN_R * np.cos(ang), vy + LUMEN_R * np.sin(ang)])
        lum_rows.append(dict(vessel_id=f"{cancer}__{i}", poly_world_json=json.dumps(poly.tolist()),
                             lumen_area_um2=float(np.pi * LUMEN_R ** 2)))
    pd.DataFrame(reg_rows).to_parquet(f"{vessel_dir}/{cancer}_vessels.parquet")
    pd.DataFrame(lum_rows).to_parquet(f"{vessel_dir}/{cancer}_lumens.parquet")
    return dict(n_anchored=int(anch.sum()), n_denovo=int((~anch).sum()), n_tx=T)
