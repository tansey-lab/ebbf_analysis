"""
nuclear_ablation_example_search.py — find a Figure-A seed cell whose N_ABLATE-way
simultaneous ablation is FULLY recovered (5/5), robustly, with clean boundaries.

Reuses analyses.nuclear_ablation.compute_example unchanged: for each candidate seed we
re-point its TARGET_CID global and call it on one shared AblationCtx, so the pick
logic, paired inference, production noise filter and boundary construction are
exactly what the cached `example` artifact will do once a seed is adopted. Nothing is
written to the nuclear_ablation cache.

PIPELINE
  1. Candidate prefilter (CPU, cheap). Replays compute_example's greedy pick logic on
     the global nucleus table for every annotated seed, and keeps seeds whose picks
       - need no MIN_SEP_UM relaxation,
       - span >= N_TYPES_MIN_SEARCH distinct cell types,
       - are all cells with >= MIN_PICK_TX Platform-Segmentation transcripts.
     Seeds are visited in a fixed shuffled order (CANDIDATE_SEED) until
     N_CANDIDATES pass, so every SLURM worker derives the same global list.
  2. Search (GPU, sharded). One compute_example per candidate. A cell counts as
     recovered only if its ablated-run match is (a) de novo (NOT anchored to some
     other provided nucleus — that would be a neighbour, not a reconstruction),
     (b) not shared with another ablated cell, and (c) the full run also has it.
     5/5 hits are re-run twice more (a plain repeat, and ODE tol ROBUST_TOL), since
     the inference is not bit-reproducible; `robust` = 5/5 in all three runs.
  3. Rank (CPU). Robust hits sorted by boundary quality — smooth-density polygons
     only, then worst-cell IoU(ablated, full), then mean IoU(ablated, Platform cell) —
     plus a contact sheet drawn in the Figure-A right-panel style for eyeballing.

USAGE
    # search, sharded over a SLURM array (GPU)
    ebbf-analysis nuclear-ablation-example-search --search \
        --n-workers $SLURM_ARRAY_TASK_COUNT --worker-id $SLURM_ARRAY_TASK_ID
    # rank + contact sheet (CPU; idempotent, works on partial results)
    ebbf-analysis nuclear-ablation-example-search --rank

ADOPTING A SEED
    In analyses/nuclear_ablation.py set TARGET_CID = "<seed>" and
    N_TYPES_MIN = N_TYPES_MIN_SEARCH, then rebuild `example` (both are in its hash,
    so the existing artifact is not overwritten).
"""

from __future__ import annotations
import os
import sys
import glob
import math
import time
import pickle

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from ebbf_analysis.analyses import nuclear_ablation as na
from ebbf_analysis import cache as _cache


# ---- search parameters --------------------------------------------------------
N_TYPES_MIN_SEARCH = 4        # > 3 distinct cell types among the N_ABLATE picks
MIN_PICK_TX        = 50       # every picked cell has at least this many tx
N_CANDIDATES       = 400      # prefilter-passing seeds to try
CANDIDATE_SEED     = 0xE6A    # visiting order of seeds (deterministic across workers)
ROBUST_TOL         = 1e-7     # ODE atol/rtol for the robustness re-run
CONTACT_TOP_K      = 24       # panels in the contact sheet

def search_dir() -> str:
    return os.path.join(_cache.cache_root(), "nuclear_ablation_example_search")


def shard_dir() -> str:
    return os.path.join(search_dir(), "shards")


def hit_dir() -> str:
    return os.path.join(search_dir(), "hits")


# =============================================================================
# 1. Candidate prefilter (CPU)
# =============================================================================
def _predict_picks(s, xy, ann, tree, r_tx):
    """CPU replay of compute_example's greedy picks around seed index `s`.
    Returns pick indices, or None if the seed would need MIN_SEP relaxation or
    cannot reach N_TYPES_MIN_SEARCH types."""
    c = xy[s]
    nb = np.asarray(tree.query_ball_point(c, r_tx), dtype=int)
    nb = nb[ann[nb] != "Unassigned"]
    if s not in nb:
        nb = np.append(nb, s)
    d_center = {int(i): float(np.linalg.norm(xy[i] - c)) for i in nb}

    picked, types = [int(s)], [ann[s]]
    while len(picked) < na.N_ABLATE:
        cands = [int(i) for i in nb if i not in picked and
                 np.linalg.norm(xy[i] - xy[picked], axis=1).min() >= na.MIN_SEP_UM]
        if not cands:
            return None
        if len(set(types)) < N_TYPES_MIN_SEARCH:
            new = [i for i in cands if ann[i] not in set(types)]
            pool = new if new else cands
        else:
            pool = cands
        ch = min(pool, key=lambda i: (d_center[i], i))
        picked.append(ch); types.append(ann[ch])
    return picked if len(set(types)) >= N_TYPES_MIN_SEARCH else None


def candidate_seeds(ctx, n_candidates=N_CANDIDATES, seed=CANDIDATE_SEED):
    g = ctx.nuc_gdf
    g = g[np.isfinite(g["x"].values) & np.isfinite(g["y"].values)]
    idx = g.index
    xy = g[["x", "y"]].values.astype(float)
    ann = np.array([ctx.cell_id2annotation.get(c, "Unassigned") for c in idx])

    ad = ctx.spatial_adata
    ntx_map = dict(zip(ad.obs_names.astype(str),
                       np.asarray(ad.X.sum(axis=1)).ravel()))
    ntx = np.array([ntx_map.get(str(c), 0) for c in idx])

    tree = cKDTree(xy)
    usable = np.where((ann != "Unassigned") & (ntx >= MIN_PICK_TX))[0]
    usable = usable[np.argsort(idx.astype(str).values[usable], kind="stable")]
    order = np.random.default_rng(seed).permutation(usable)

    out, n_seen = [], 0
    for s in order:
        n_seen += 1
        picks = _predict_picks(s, xy, ann, tree, ctx.R_TX)
        if picks is None or (ntx[picks] < MIN_PICK_TX).any():
            continue
        out.append(dict(seed_cid=idx[s], pred_annots=",".join(ann[picks])))
        if len(out) >= n_candidates:
            break
    print(f"[search] prefilter: {len(out)} candidates from {n_seen} seeds visited "
          f"({len(usable)} usable)", file=sys.stderr)
    return out


# =============================================================================
# 2. Scoring + search (GPU)
# =============================================================================
def _poly(ring):
    p = Polygon(ring)
    return p if p.is_valid else p.buffer(0)


def _iou(a, b):
    if a is None or b is None:
        return np.nan
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else np.nan


def score_example(E) -> pd.DataFrame:
    """Per ablated cell: recovered flag + boundary-quality metrics."""
    bf, ba = E["boundaries_full"], E["boundaries_abl"]
    labels = [ba[i]["label"] for i in ba]
    shared = {l for l in labels if labels.count(l) > 1}
    rows = []
    for i, cid in enumerate(E["ablated_cids"]):
        f = bf.get(i); a = ba.get(i)
        plat = _poly(E["cell_rings"][cid]) if cid in E["cell_rings"] else None
        ok = (f is not None and a is not None and not a["anchored"]
              and a["label"] not in shared)
        rows.append(dict(
            i=i, cid=cid, annot=E["ablated_annots"][i], recovered=bool(ok),
            iou_abl_full=_iou(a and a["poly"], f and f["poly"]),
            iou_abl_plat=_iou(a and a["poly"], plat),
            iou_full_plat=_iou(f and f["poly"], plat),
            size_full=f["size"] if f else 0, size_abl=a["size"] if a else 0,
            method_abl=a["method"] if a else None,
            d_abl=a["d_to_nuc"] if a else np.nan))
    return pd.DataFrame(rows)


def summarize(E, per) -> dict:
    ratio = per["size_abl"] / per["size_full"].replace(0, np.nan)
    return dict(
        n_types=len(set(E["ablated_annots"])),
        annots=",".join(E["ablated_annots"]),
        ablated_cids=",".join(E["ablated_cids"]),
        min_sep_um=float(E["min_pairwise_sep_um"]),
        n_full=len(E["boundaries_full"]), n_abl=len(E["boundaries_abl"]),
        n_recovered=int(per["recovered"].sum()),
        min_iou_abl_full=float(per["iou_abl_full"].fillna(0).min()),
        mean_iou_abl_full=float(per["iou_abl_full"].fillna(0).mean()),
        min_iou_abl_plat=float(per["iou_abl_plat"].fillna(0).min()),
        mean_iou_abl_plat=float(per["iou_abl_plat"].fillna(0).mean()),
        mean_iou_full_plat=float(per["iou_full_plat"].fillna(0).mean()),
        min_size_ratio=float(ratio.fillna(0).min()),
        all_smooth=bool((per["method_abl"] == "smooth_density").all()),
        abl_threshold=int(E["info_abl_threshold"]))


def _run(ctx, cid, tol=None):
    """compute_example for seed `cid` on the shared ctx (optionally at tighter tol)."""
    na.TARGET_CID = cid
    fi = ctx.flow_inference
    old = (fi.atol, fi.rtol)
    if tol is not None:
        fi.atol = fi.rtol = tol
    try:
        return na.compute_example(ctx)
    finally:
        fi.atol, fi.rtol = old


def _safe(cid) -> str:
    return str(cid).replace("/", "_")


def search(n_workers=1, worker_id=0, n_candidates=N_CANDIDATES):
    os.makedirs(shard_dir(), exist_ok=True); os.makedirs(hit_dir(), exist_ok=True)
    na.N_TYPES_MIN = N_TYPES_MIN_SEARCH
    shard_path = os.path.join(shard_dir(), f"shard_{worker_id:03d}of{n_workers:03d}.parquet")
    ctx = na.AblationCtx(need_model=True)
    try:
        mine = na._shard(candidate_seeds(ctx, n_candidates), n_workers, worker_id)
        print(f"[search] worker {worker_id}/{n_workers}: {len(mine)} candidates",
              file=sys.stderr)
        rows = []
        for k, c in enumerate(mine, 1):
            cid, t0 = c["seed_cid"], time.time()
            row = dict(seed_cid=str(cid),
                       seed_annot=str(ctx.cell_id2annotation.get(cid, "Unassigned")),
                       pred_annots=c["pred_annots"], robust=False, robust_n_rec="",
                       error="")
            try:
                E = _run(ctx, cid)
                per = score_example(E)
                row.update(summarize(E, per))
                if row["n_recovered"] == na.N_ABLATE:
                    reps = [int(score_example(_run(ctx, cid))["recovered"].sum()),
                            int(score_example(_run(ctx, cid, tol=ROBUST_TOL))
                                ["recovered"].sum())]
                    row["robust_n_rec"] = ",".join(map(str, reps))
                    row["robust"] = all(r == na.N_ABLATE for r in reps)
                    E["search_per_cell"] = per
                    with open(os.path.join(hit_dir(), f"{_safe(cid)}.pkl"), "wb") as fh:
                        pickle.dump(E, fh)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            row["sec"] = round(time.time() - t0, 1)
            rows.append(row)
            pd.DataFrame(rows).to_parquet(shard_path, index=False)  # survive preemption
            print(f"  ({k}/{len(mine)}) {cid}: "
                  + (row["error"] or f"{row['n_recovered']}/{na.N_ABLATE} "
                     f"robust={row['robust']} [{row['annots']}]")
                  + f"  {row['sec']}s", file=sys.stderr)
    finally:
        ctx.release()
    print(f"[search] worker {worker_id} done -> {shard_path}", file=sys.stderr)


# =============================================================================
# 3. Rank + contact sheet (CPU)
# =============================================================================
def load_results() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(shard_dir(), "shard_*.parquet")))
    if not files:
        raise FileNotFoundError(f"no search shards under {shard_dir()}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def rank(top_k=CONTACT_TOP_K) -> pd.DataFrame:
    df = load_results()
    ok = df[df["error"] == ""]
    print(f"[rank] {len(df)} candidates run, {len(df) - len(ok)} errors, "
          f"{int((ok['n_recovered'] == na.N_ABLATE).sum())} were 5/5 once, "
          f"{int(ok['robust'].sum())} robust 5/5", file=sys.stderr)
    if len(ok):
        print("[rank] recovered-count distribution:\n"
              + ok["n_recovered"].value_counts().sort_index().to_string(), file=sys.stderr)

    hits = ok[ok["robust"] & (ok["n_types"] >= N_TYPES_MIN_SEARCH)].copy()
    hits = hits.sort_values(["all_smooth", "min_iou_abl_full", "mean_iou_abl_plat"],
                            ascending=[False, False, False]).reset_index(drop=True)
    hits.index += 1
    out_csv = os.path.join(search_dir(), "ranked_hits.csv")
    hits.to_csv(out_csv, index_label="rank")
    cols = ["seed_cid", "annots", "min_iou_abl_full", "mean_iou_abl_plat",
            "min_size_ratio", "all_smooth", "min_sep_um"]
    print(hits[cols].head(top_k).round(3).to_string(), file=sys.stderr)
    print(f"[rank] -> {out_csv}", file=sys.stderr)
    if len(hits):
        contact_sheet(hits.head(top_k))
    return hits


def contact_sheet(ranked: pd.DataFrame):
    """Figure-A right-panel style thumbnails: Platform cell (red dotted), full
    (blue solid), ablated (orange dashed), context cells/nuclei in grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(ranked); ncol = 4; nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4.4 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()

    def _draw(ax, geom, **kw):
        for g in getattr(geom, "geoms", [geom]):
            xs, ys = g.exterior.xy
            ax.plot(xs, ys, **kw)

    for ax, (r, row) in zip(axes.flat, ranked.iterrows()):
        with open(os.path.join(hit_dir(), f"{_safe(row['seed_cid'])}.pkl"), "rb") as fh:
            E = pickle.load(fh)
        abl = set(E["ablated_cids"])
        for cid, ring in E["nuc_rings"].items():
            if cid not in abl:
                ax.fill(ring[:, 0], ring[:, 1], color="0.85", lw=0, zorder=1)
        for cid, ring in E["cell_rings"].items():
            if cid in abl:
                ax.plot(ring[:, 0], ring[:, 1], color="#c62828", lw=1.2,
                        ls=(0, (1.2, 1.8)), zorder=4)
            else:
                ax.plot(ring[:, 0], ring[:, 1], color="0.55", lw=0.6, zorder=2)
        for i in range(E["n_ablate"]):
            f = E["boundaries_full"].get(i); a = E["boundaries_abl"].get(i)
            if f: _draw(ax, f["poly"], color="#1f77b4", lw=1.6, alpha=0.75, zorder=5)
            if a: _draw(ax, a["poly"], color="#ff7f0e", lw=1.6, ls=(0, (5, 3)),
                        alpha=0.85, zorder=6)
        x0, x1, y0, y1 = E["paper_extent"]
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        ax.set_title(f"#{r}  {row['seed_cid']}\n{row['annots']}\n"
                     f"min IoU(abl,full)={row['min_iou_abl_full']:.2f}  "
                     f"mean IoU(abl,plat)={row['mean_iou_abl_plat']:.2f}", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(search_dir(), f"contact_sheet.{ext}")
        fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"[rank] contact sheet -> {search_dir()}/contact_sheet.{{png,pdf}}",
          file=sys.stderr)
    plt.close(fig)
