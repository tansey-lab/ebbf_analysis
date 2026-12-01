"""De novo vs anchored cells in one embedding (Fig. 4h,i and Supp. Fig. 14).

Per lung-cohort sample and per profile, a population-balanced draw of nucleus-
anchored and de novo EBB&Flow cells is embedded jointly (UMAP) and their
mixing is tested against a within-stratum label permutation:

    full          the cells' full transcript profiles
    extranuclear  only transcripts outside any segmented nucleus
                  (overlaps_nucleus == 0), so anchored cells cannot be told apart
                  by their nuclear content

Stratified draw. Strata are (predicted type x n_tx bin). Per stratum the
matchable count is m = min(n_anchored, n_denovo); strata with m <
MIN_PER_STRATUM are dropped, then types whose surviving m sums below
MIN_PER_TYPE. If the surviving total exceeds N_PER_POPULATION, per-stratum
draws are allocated proportionally to m (largest remainder). Each stratum
contributes the same number of anchored and de novo cells.

Mixing. For each cell, the fraction of its MIX_K UMAP neighbours from the other
population, averaged overall and per n_tx band, against N_PERM permutations of
the population labels within strata.

Caching: one parquet per (sample, analysis) in the EBB&Flow cache folder, named
by a hash of the full params with a JSON sidecar holding them; refh is part of
every key.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from ebbf_analysis import registry as reg
from ebbf_analysis.analyses.split_embedding import (
    DEFAULT_EMBED_SEED, DEFAULT_N_NEIGHBORS, DEFAULT_N_PCS, _fit_standalone_umap)
from ebbf_analysis.cache import get_cache_folder
from ebbf_analysis.cells import is_anchored as _is_anchored
from ebbf_analysis.io import load_adata, load_tx_lazyframe
from ebbf_analysis.references import get_reference, resolve_scrna_reference
from ebbf_analysis.references.build import QC_EXCLUSION_GENES

VERSION = reg.RELEASE
EBB_METHOD = reg.EBBF
SAMPLES = list(reg.LINGHUA_CANCERS)
SCRNA_REFERENCE = None              # None -> dataset default (LuCA on the lung cohort)
ANNOTATION_COL = "harmonized_annotation"
DENOVO_MIN_NTX = 50                 # floor on the profile's own depth, both populations

PROFILE_FULL = "full"
PROFILE_XN = "extranuclear"
PROFILES = (PROFILE_FULL, PROFILE_XN)

XN_POOL_PER_POPULATION = 60_000
XN_POOL_SEED = 0

STRAT_NTX_EDGES = (50, 100, 200, 500, 1000, np.inf)
STRAT_NTX_LABELS = ("50–99", "100–199", "200–499", "500–999", "≥1000")

N_PER_POPULATION = 10_000   # target cells per population (UMAP has 2x this)
MIN_PER_STRATUM = 20        # per population; strata with fewer available cells are dropped
MIN_PER_TYPE = 50           # per population, summed over surviving strata; rarer types dropped
SAMPLE_SEED = 0

N_PCS = DEFAULT_N_PCS
N_NEIGHBORS = DEFAULT_N_NEIGHBORS
UMAP_MIN_DIST = 0.5
UMAP_SCALE = True
UMAP_SEED = DEFAULT_EMBED_SEED

MIX_K = 15
N_PERM = 1000
PERM_SEED = 0
PERM_CHUNK = 50             # permutations per vectorized batch (bounds memory)

REPORT_NTX_EDGES = (0, 250, 500, 1000, 1500, np.inf)
REPORT_NTX_LABELS = ("<250", "250–499", "500–999", "1000–1499", "≥1500")
ALL_LABEL = "All"


# =============================================================================
# Caching
# =============================================================================
def _canon(params: dict) -> dict:
    """JSON round-trip so tuples/inf/numpy scalars compare equal to the sidecar."""
    return json.loads(json.dumps(params, sort_keys=True, default=str))


def _key(params: dict) -> str:
    return hashlib.sha1(json.dumps(_canon(params), sort_keys=True).encode()).hexdigest()[:12]


def _cache_paths(cancer: str, analysis: str, params: dict, version: str = VERSION):
    folder = get_cache_folder(cancer, EBB_METHOD, version, create=True)
    stem = os.path.join(folder, f"{analysis}_{_key(params)}")
    return stem + ".parquet", stem + ".json"


def _load_cached(cancer: str, analysis: str, params: dict, recompute: bool = False,
                 version: str = VERSION):
    pq, js = _cache_paths(cancer, analysis, params, version)
    if recompute or not (os.path.isfile(pq) and os.path.isfile(js)):
        return None
    with open(js) as f:
        side = json.load(f)
    if side.get("params") != _canon(params):
        print(f"  [stale] {os.path.basename(pq)}: sidecar params differ, recomputing")
        return None
    return pd.read_parquet(pq)


def _write_cached(df: pd.DataFrame, cancer: str, analysis: str, params: dict,
                  version: str = VERSION):
    pq, js = _cache_paths(cancer, analysis, params, version)
    tmp_pq, tmp_js = pq + ".tmp", js + ".tmp"
    df.to_parquet(tmp_pq, index=False)
    with open(tmp_js, "w") as f:
        json.dump({"params": _canon(params), "n_rows": int(len(df)),
                   "written": datetime.now().isoformat(timespec="seconds")},
                  f, indent=1, sort_keys=True)
    os.replace(tmp_pq, pq)
    os.replace(tmp_js, js)


# =============================================================================
# Stratified, population-balanced draw
# =============================================================================
def stratified_draw(cell_type: np.ndarray, n_tx: np.ndarray,
                    is_anchored: np.ndarray, rng: np.random.Generator):
    """Return (positional indices of drawn cells, per-stratum table)."""
    ntx_bin = pd.cut(n_tx, bins=STRAT_NTX_EDGES, right=False, labels=STRAT_NTX_LABELS)
    df = pd.DataFrame({"cell_type": cell_type, "ntx_bin": ntx_bin, "is_anchored": is_anchored})
    groups = df.groupby(["cell_type", "ntx_bin", "is_anchored"], observed=True).indices

    strata = sorted({(ct, b) for (ct, b, _) in groups},
                    key=lambda s: (s[0], STRAT_NTX_LABELS.index(s[1])))
    tab = pd.DataFrame(
        [(ct, b, len(groups.get((ct, b, True), ())), len(groups.get((ct, b, False), ())))
         for ct, b in strata],
        columns=["cell_type", "ntx_bin", "n_anchored_avail", "n_denovo_avail"])
    tab["m"] = tab[["n_anchored_avail", "n_denovo_avail"]].min(axis=1)
    tab["keep_stratum"] = tab["m"] >= MIN_PER_STRATUM
    type_m = tab.loc[tab["keep_stratum"]].groupby("cell_type")["m"].sum()
    keep_types = set(type_m.index[type_m >= MIN_PER_TYPE])
    tab["keep_type"] = tab["cell_type"].isin(keep_types)
    tab["keep"] = tab["keep_stratum"] & tab["keep_type"]

    m = np.where(tab["keep"], tab["m"], 0).astype(int)
    total = int(m.sum())
    if total == 0:
        raise ValueError("no stratum survives the MIN_PER_STRATUM / MIN_PER_TYPE filters")
    if total <= N_PER_POPULATION:
        n = m.copy()
    else:
        raw = m * (N_PER_POPULATION / total)
        n = np.floor(raw).astype(int)
        rem = N_PER_POPULATION - int(n.sum())
        n[np.argsort(-(raw - n), kind="stable")[:rem]] += 1
    assert (n <= m).all()
    tab["n_drawn"] = n

    picks = []
    for (ct, b), n_s in zip(strata, n):
        if n_s == 0:
            continue
        for anch in (True, False):
            picks.append(rng.choice(groups[(ct, b, anch)], size=n_s, replace=False))
    return np.sort(np.concatenate(picks)), tab


# =============================================================================
# Profiles
# =============================================================================
def _load_full_adata(cancer: str, version: str = VERSION) -> ad.AnnData:
    adata = load_adata(cancer=cancer, method=EBB_METHOD, version=version,
                       restrict_to_anchored=False)
    adata.obs_names = adata.obs_names.astype(str)
    if "n_tx" not in adata.obs.columns:
        adata.obs["n_tx"] = np.asarray(adata.X.sum(axis=1)).ravel()
    adata.obs["is_anchored"] = _is_anchored(adata.obs["cell_category"])
    return adata


def _extranuclear_counts(cancer: str, cell_ids: np.ndarray, var_names: pd.Index,
                         version: str = VERSION) -> ad.AnnData:
    """Cells x panel genes, counting only transcripts with overlaps_nucleus == 0."""
    lf = load_tx_lazyframe(cancer=cancer, method=EBB_METHOD, version=version)
    if "overlaps_nucleus" not in lf.collect_schema().names():
        mm = (load_tx_lazyframe(cancer=cancer, method=reg.MM_SEGMENTATION)
              .select(["transcript_id", "overlaps_nucleus"]))
        lf = (lf.select(["transcript_id", "ef_cell_id", "feature_name"])
              .join(mm, on="transcript_id", how="inner"))
    ids = pl.DataFrame({"ef_cell_id": cell_ids.astype(str)}).lazy()
    agg = (lf.select(["ef_cell_id", "feature_name", "overlaps_nucleus"])
             .filter(pl.col("overlaps_nucleus") == 0)
             .with_columns(pl.col("ef_cell_id").cast(pl.Utf8),
                           pl.col("feature_name").cast(pl.Utf8))
             .join(ids, on="ef_cell_id", how="inner")
             .group_by(["ef_cell_id", "feature_name"])
             .agg(pl.len().alias("n"))
             .collect())
    rows = pd.Index(cell_ids.astype(str)).get_indexer(agg["ef_cell_id"].to_numpy())
    cols = var_names.get_indexer(agg["feature_name"].to_numpy())
    ok = cols >= 0                                   # control probes are not in var
    X = sp.csr_matrix((agg["n"].to_numpy()[ok].astype(np.float32), (rows[ok], cols[ok])),
                      shape=(len(cell_ids), len(var_names)))
    return ad.AnnData(X=X, obs=pd.DataFrame(index=pd.Index(cell_ids.astype(str))),
                      var=pd.DataFrame(index=var_names))


def _print_pool(adata: ad.AnnData, what: str):
    for flag, lab in ((True, "anchored"), (False, "de novo")):
        m = adata.obs["is_anchored"].to_numpy() == flag
        ntx = adata.obs["n_tx"].to_numpy()[m]
        print(f"  {lab:>8} {what}: {int(m.sum()):,} cells, median n_tx {int(np.median(ntx))}, "
              f"{int((ntx >= DENOVO_MIN_NTX).sum()):,} >= {DENOVO_MIN_NTX}")


def build_profile(cancer: str, profile: str, version: str = VERSION) -> ad.AnnData:
    """Raw counts over the full panel with obs is_anchored / n_tx, floored at
    DENOVO_MIN_NTX on the profile's own depth."""
    full = _load_full_adata(cancer, version)
    eligible = full.obs["n_tx"].to_numpy() >= DENOVO_MIN_NTX
    if profile == PROFILE_FULL:
        _print_pool(full, "all cells")
        return full[eligible].copy()

    anch = full.obs["is_anchored"].to_numpy()
    rng = np.random.default_rng(XN_POOL_SEED)
    pool = np.sort(np.concatenate([
        rng.choice(idx, size=min(XN_POOL_PER_POPULATION, len(idx)), replace=False)
        for idx in (np.flatnonzero(eligible & anch), np.flatnonzero(eligible & ~anch))]))
    pool_ids = full.obs_names.to_numpy()[pool]
    var_names = pd.Index(full.var_names.astype(str))
    del full

    xn = _extranuclear_counts(cancer, pool_ids, var_names, version)
    xn.obs["is_anchored"] = anch[pool]
    xn.obs["n_tx"] = np.asarray(xn.X.sum(axis=1)).ravel().astype(int)
    _print_pool(xn, "extranuclear pool")
    return xn[xn.obs["n_tx"].to_numpy() >= DENOVO_MIN_NTX].copy()


# =============================================================================
# Embedding + mixing
# =============================================================================
_CACHE_NAMES = {PROFILE_FULL: ("denovo_umap_embedding", "denovo_umap_strata"),
                PROFILE_XN: ("denovo_umap_xn_embedding", "denovo_umap_xn_strata")}


def _report_bin(n_tx: np.ndarray) -> np.ndarray:
    return np.asarray(pd.cut(n_tx, bins=REPORT_NTX_EDGES, right=False,
                             labels=REPORT_NTX_LABELS).astype(str))


def embedding_params(cancer: str, refh: str, ref_name: str, profile: str,
                     version: str = VERSION) -> dict:
    p = dict(
        analysis="denovo_umap", cancer=cancer, version=version, refh=refh,
        scrna_reference=ref_name, annotation_col=ANNOTATION_COL,
        denovo_min_ntx=DENOVO_MIN_NTX, strat_edges=STRAT_NTX_EDGES,
        n_per_population=N_PER_POPULATION, min_per_stratum=MIN_PER_STRATUM,
        min_per_type=MIN_PER_TYPE, sample_seed=SAMPLE_SEED,
        genes="full_panel_minus_qc", n_pcs=N_PCS, n_neighbors=N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST, scale=UMAP_SCALE, umap_seed=UMAP_SEED,
    )
    if profile == PROFILE_XN:
        p.update(analysis="denovo_umap_extranuclear",
                 profiles="overlaps_nucleus==0, both populations",
                 typing="extranuclear profile",
                 pool_per_population=XN_POOL_PER_POPULATION, pool_seed=XN_POOL_SEED)
    return p


def compute_embedding(cancer: str, profile: str, recompute: bool = False,
                      version: str = VERSION):
    """(embedding frame, per-stratum table, params) for one sample and profile.
    Cells are typed on the profile itself by the sample's scref reference."""
    ref_name = resolve_scrna_reference(cancer, SCRNA_REFERENCE)
    reference, refh = get_reference(cancer, scrna_reference=ref_name,
                                    annotation_col=ANNOTATION_COL)
    params = embedding_params(cancer, refh, ref_name, profile, version)
    emb_name, strata_name = _CACHE_NAMES[profile]
    emb = _load_cached(cancer, emb_name, params, recompute, version)
    strata = _load_cached(cancer, strata_name, params, recompute, version)
    if emb is not None and strata is not None:
        print(f"  [cache] embedding {_key(params)}")
        return emb, strata, params

    adata = build_profile(cancer, profile, version)
    cell_type = np.asarray(reference.predict(adata)).astype(str)
    n_tx = adata.obs["n_tx"].to_numpy()
    is_anch = adata.obs["is_anchored"].to_numpy()
    pick, strata = stratified_draw(cell_type, n_tx, is_anch, np.random.default_rng(SAMPLE_SEED))

    qc_drop = {g for (g, c) in QC_EXCLUSION_GENES if c == cancer}
    sub = adata[pick][:, ~adata.var_names.isin(qc_drop)].copy()
    del adata
    print(f"  embedding {sub.n_obs:,} cells x {sub.n_vars:,} genes "
          f"(dropped QC genes: {sorted(qc_drop) or 'none'})")
    fit = _fit_standalone_umap(sub, n_pcs=N_PCS, n_neighbors=N_NEIGHBORS, seed=UMAP_SEED,
                               scale=UMAP_SCALE, min_dist=UMAP_MIN_DIST)

    emb = pd.DataFrame({
        "cell_id": sub.obs_names.to_numpy(),
        "is_anchored": is_anch[pick],
        "cell_type": cell_type[pick],
        "n_tx": n_tx[pick].astype(int),
        "strat_bin": np.asarray(pd.cut(n_tx[pick], bins=STRAT_NTX_EDGES, right=False,
                                       labels=STRAT_NTX_LABELS).astype(str)),
        "report_bin": _report_bin(n_tx[pick]),
        "umap1": fit["X_umap"][:, 0],
        "umap2": fit["X_umap"][:, 1],
    })
    strata = strata.assign(ntx_bin=strata["ntx_bin"].astype(str))
    _write_cached(emb, cancer, emb_name, params, version)
    _write_cached(strata, cancer, strata_name, params, version)
    return emb, strata, params


def _knn_excluding_self(X: np.ndarray, k: int) -> np.ndarray:
    n = X.shape[0]
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    self_mask = idx == np.arange(n)[:, None]
    # Exact duplicates can push self out of the k+1 list: drop the farthest instead.
    self_mask[~self_mask.any(axis=1), -1] = True
    return idx[~self_mask].reshape(n, k)


def compute_mixing(cancer: str, emb: pd.DataFrame, emb_params: dict,
                   recompute: bool = False, version: str = VERSION) -> pd.DataFrame:
    """Long table: group, draw (-1 = observed, 0..N_PERM-1 = null), value."""
    params = dict(analysis="denovo_umap_mixing", embedding_key=_key(emb_params),
                  k=MIX_K, n_perm=N_PERM, perm_seed=PERM_SEED, report_edges=REPORT_NTX_EDGES)
    hit = _load_cached(cancer, "denovo_umap_mixing", params, recompute, version)
    if hit is not None:
        print(f"  [cache] mixing {_key(params)}")
        return hit

    X = emb[["umap1", "umap2"]].to_numpy()
    nb = _knn_excluding_self(X, MIX_K)
    lab = emb["is_anchored"].to_numpy().astype(np.int8)
    stratum = pd.factorize(emb["cell_type"] + "|" + emb["strat_bin"])[0]

    groups = [ALL_LABEL] + [b for b in REPORT_NTX_LABELS if (emb["report_bin"] == b).any()]
    member = np.stack([np.ones(len(emb), bool) if g == ALL_LABEL
                       else (emb["report_bin"] == g).to_numpy()
                       for g in groups], axis=1).astype(float)
    member /= member.sum(axis=0, keepdims=True)          # column means

    obs_cross = (lab[nb] != lab[:, None]).mean(axis=1)
    observed = obs_cross @ member

    rng = np.random.default_rng(PERM_SEED)
    base = np.argsort(stratum, kind="stable")
    null = np.empty((N_PERM, len(groups)))
    for start in range(0, N_PERM, PERM_CHUNK):
        b = min(PERM_CHUNK, N_PERM - start)
        keys = rng.random((b, len(lab)))
        order = np.lexsort((keys, np.broadcast_to(stratum, keys.shape)), axis=-1)
        perm = np.empty((b, len(lab)), dtype=np.int8)
        perm[:, base] = lab[order]                       # shuffle within strata
        cross = (perm[:, nb] != perm[:, :, None]).mean(axis=2)
        null[start:start + b] = cross @ member

    out = pd.concat([
        pd.DataFrame({"group": groups, "draw": -1, "value": observed}),
        pd.DataFrame({"group": np.tile(groups, N_PERM),
                      "draw": np.repeat(np.arange(N_PERM), len(groups)),
                      "value": null.ravel()}),
    ], ignore_index=True)
    _write_cached(out, cancer, "denovo_umap_mixing", params, version)
    return out


def summarize_mixing(mix: pd.DataFrame, emb: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, d in mix.groupby("group", sort=False):
        obs = float(d.loc[d["draw"] == -1, "value"].iloc[0])
        nv = d.loc[d["draw"] >= 0, "value"].to_numpy()
        sel = emb if g == ALL_LABEL else emb[emb["report_bin"] == g]
        rows.append({
            "group": g, "n_cells": len(sel),
            "n_denovo": int((~sel["is_anchored"]).sum()),
            "observed": obs, "null_mean": nv.mean(),
            "null_lo": np.quantile(nv, 0.025), "null_hi": np.quantile(nv, 0.975),
            "ratio": obs / nv.mean(),
            # one-sided: is the observed mixing LOWER than exchangeable labels?
            "p_segregation": (1 + int((nv <= obs).sum())) / (len(nv) + 1),
        })
    return pd.DataFrame(rows)


def run_sample(cancer: str, profile: str, recompute: bool = False,
               version: str = VERSION) -> dict:
    """Embedding, strata, permutation draws and summary for one sample / profile."""
    emb, strata, params = compute_embedding(cancer, profile, recompute, version)
    mix = compute_mixing(cancer, emb, params, recompute, version)
    return dict(emb=emb, strata=strata, mix=mix, summary=summarize_mixing(mix, emb),
                params=params)
