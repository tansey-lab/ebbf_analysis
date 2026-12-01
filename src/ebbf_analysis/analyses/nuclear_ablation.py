"""Cross-inference nucleus-ablation experiments with a chained, params-hashed cache.

Mirrors the caching discipline of ebbf_analysis.analyses.vessel_wall, applied to
the nuclear-ablation experiments. Within a single (model, data) pair there is no
per-sample shard dimension and no merge pass: each artifact is a single file, keyed
by a params-hash of only its own parameters (plus its upstream artifact's hash), so
re-tuning one stage never invalidates the stages above it. The cross-inference pair
itself is folded into that hash (via _pair_knobs), so DIFFERENT pairs land on
DIFFERENT cache files with no collisions.

The pair defaults to P17_LUAD -> P21_LUAD, but is configurable
(configure_pair / --model-cancer / --data-cancer), and --all-pairs sweeps every
ordered pair over the lung cohort. The shard dimension in this module is therefore
ACROSS PAIRS (a SLURM-array split over the task list, --n_workers / --worker_id), not
within a pair. The single-pair `example` artifact — pinned to a hardcoded TARGET_CID —
is excluded from the sweep.

CROSS-INFERENCE. The flow model is the one TRAINED on MODEL_CANCER (P17_LUAD),
applied to held-out DATA_CANCER (P21_LUAD) data. The model never trained on
DATA_CANCER, so any reconstruction of its ablated cells cannot be memorization.
The gene panels are asserted byte-identical (symbols AND order) before any
transcript is fed to the model.

SIX CACHED ARTIFACTS (a linear dependency chain):

  manifest    — the multi-holdout sampling plan: for each (density tertile x k)
                stratum, up to N_PER_STRATUM_MULTI anchors, each with k held-out
                nuclei drawn from within R_TARGET. CPU. Parameters: the sampling parameters.

  transcripts — [GPU] The paired (full, ablated) inference for every
                manifest row, emitted as one row per transcript with BOTH runs'
                reconstructed position + noise prob. This is the only GPU stage;
                everything below is CPU and re-derivable from it without a model.
                Parameters: manifest hash + the inference parameters.

  clusters    — Single-linkage clusters for both runs of every experiment,
                with centroid / raw gene-count vector / tx count / anchored flag.
                The SINGLE producer of the per-transcript cluster labelling, so the
                ablation metrics and the recovery analysis cannot drift apart.
                Parameters: transcripts hash + the clustering parameters.

  ablation    — The metric panel (ARI, Hungarian gene-count L1) over every
                (box_W x subset x comparison) combination, plus the held-out-cell
                centroid-drift diagnostic. Consumes the `clusters` labelling.
                Parameters: clusters hash + the metric parameters.

  recovery    — Per held-out cell: d_obs (cosine distance from the held-out
                cell's full-run anchored target to the best de novo cluster the
                ablated run put near its nucleus) and the FULL RAW null distance
                vectors under both nulls. Parameters: clusters hash + the recovery parameters.

  example     — [GPU] A single-cell qualitative example (no figure script draws
                it; the paper's examples come from nuclear_ablation_example_search): one
                paired inference on a hardcoded seed cell with N_ABLATE spread-out,
                multi-type nuclei ablated at once, plus everything the figure needs
                (transcript table, pipeline-filtered EBBF boundaries, the in-box
                cell/nucleus polygons). Independent of the chain above.
                Parameters: the example parameters.

HASH CHAINING. Each artifact's identity includes its upstream's hash, so
invalidation flows strictly downward:

    manifest -> transcripts -> clusters -> {ablation, recovery}
    example  (independent)

Re-tuning RECOVERY_RADIUS re-caches `recovery` alone. Re-tuning CLUSTER_EPS
re-caches `clusters`, `ablation`, and `recovery` but NOT the GPU `transcripts`
pass. Re-tuning the sampling plan re-caches everything (correctly — it is a
different experiment).

ADDITIVE PRIMITIVES. `recovery` persists the FULL raw null distance vectors
(o1_null_d / o3_null_d), not a quantile summary: the pooled-null ECDF, the per-cell
null min/median, and the Wilcoxon tests are then all EXACT, and derived scalars
(recovery_percentile, recovered_specific) are computed on the read side so
RECOVERY_PCTL_THRESH is a read-side parameter rather than a cache key. This is the same
discipline as vessel_wall's null_draws / null_cov_area.

CONVENTIONS:
  - Gene-panel equality between model and data TMA is ASSERTED, never remapped.
  - Transcript initial (measured) positions come from the transcripts parquet's
    x/y; the model's reconstructed positions are separate columns (x_full/x_abl).
  - Held-out cells with no de novo candidate are recovery FAILURES at the cosine
    ceiling (d_obs = 1.0), penalised rather than dropped.

USAGE
-----
Cluster precompute — ONE run, on a GPU node, builds everything for the default pair:

    ebbf-analysis nuclear-ablation --build

A different single pair:

    ebbf-analysis nuclear-ablation --build \
        --model-cancer P17_LUAD --data-cancer P24_LUAD

Rebuild just one stage (e.g. after re-tuning the recovery radius):

    ebbf-analysis nuclear-ablation --build \
        --artifacts recovery --recompute

All ordered lung-cohort pairs, split across a 16-way SLURM array (each task sets
$SLURM_ARRAY_TASK_ID as --worker_id). `example` is auto-excluded from the sweep:

    ebbf-analysis nuclear-ablation --build --all-pairs \
        --n-workers 16 --worker-id $SLURM_ARRAY_TASK_ID

Check what is materialized (single pair, or per-pair across a worker's slice):

    ebbf-analysis nuclear-ablation --status
    ebbf-analysis nuclear-ablation --status --all-pairs \
        --n-workers 16 --worker-id 0

Read side, used by the figure scripts (CPU only — never touches the GPU, the model, or the raw data):

    from ebbf_analysis.analyses.nuclear_ablation import (
        load_manifest, load_ablation, load_recovery, load_example, cache_status,
    )
"""

from __future__ import annotations
import os
import sys
import json
import pickle
import hashlib
import itertools
from typing import Optional, Iterable, Callable


# =============================================================================
# [A] CONFIG — the fixed cross-inference pair + every parameter, grouped by the
#     artifact whose cache identity it belongs to.
# =============================================================================

import numpy as np
import pandas as pd

# ---- the active cross-inference pair -----------------------------------------
# These are module-level globals that every consumer (_data_paths, _model_directory,
# AblationCtx, and _pair_knobs -> the whole cache-hash chain) reads at CALL time, not
# import time. The single-pair CLI and the read side (figure scripts) use the defaults below;
# the all-pairs sweep re-points them per task via configure_pair() before each build().
# Because the pair is folded into _pair_knobs() (and thus every artifact's chained
# hash), distinct pairs get distinct cache files automatically — no collisions, and a
# resumed sweep skips pairs already on disk. The DEFAULTS are the pair the example
# search (nuclear_ablation_example_search) runs on.
MODEL_CANCER = "P17_LUAD"   # supplies config, checkpoint, training TMA + gene panel
DATA_CANCER  = "P21_LUAD"   # supplies tx / nuclei / cells / TMA boxes / reference

METHOD  = "EBB&Flow (cross)"          # spatial method identity for outputs
from ebbf_analysis.registry import RELEASE
VERSION = RELEASE                     # the released EBB&Flow models
CROSS_VERSION = f"{VERSION}/from_{MODEL_CANCER}"

SCRNA_REFERENCE = "luca"              # LuCA is the lung-cohort LUAD default
ANNOTATION_COL  = "harmonized_annotation"
MIN_SCRNA_CELLS = 50


def configure_pair(model_cancer: str, data_cancer: str,
                   scrna_reference: Optional[str] = None) -> None:
    """Re-point the active cross-inference pair (model trained on `model_cancer`,
    applied to held-out `data_cancer`).

    Mutating module globals is intentional and safe here: nothing derived from the
    pair is memoised at import time (CROSS_VERSION, the one exception, is recomputed
    below and is otherwise unused), and a fresh AblationCtx is built per build() call,
    so no stale pair-specific state survives across tasks. `scrna_reference=None`
    leaves the current reference in place (LuCA is correct for the lung
    cohort); pass an override only if a non-LUAD dataset ever enters the sweep.
    """
    global MODEL_CANCER, DATA_CANCER, CROSS_VERSION, SCRNA_REFERENCE
    MODEL_CANCER = str(model_cancer)
    DATA_CANCER = str(data_cancer)
    CROSS_VERSION = f"{VERSION}/from_{MODEL_CANCER}"
    if scrna_reference is not None:
        SCRNA_REFERENCE = str(scrna_reference)

# ---- manifest: multi-holdout sampling plan ----
K_VALUES            = [1, 2, 5, 10, 20]   # nuclei held out simultaneously
N_PER_STRATUM_MULTI = 50                  # anchors per (density x k) stratum
MIN_TARGET_TX       = 30                  # skip anchor/eligible cells below this tx count
TOP_K_CTYPES        = 5                   # eligible-pool cell types (most abundant)
DENSITY_RADIUS      = 30.0                # um, for local-density measurement
DENSITY_BINS        = 3                   # tertiles -> low / medium / high
TARGET_RADIUS_FRACTION = 0.5              # holdouts drawn within R_TX * fraction of anchor
SAMPLING_SEED_MULTI = 0xBEEF

# ---- transcripts (GPU): the paired inference ----
SUBSAMPLE_SEED        = 103   # deterministic transcript subsampling within a patch
EXPERIMENTS_PER_BATCH = 4     # each experiment is (full + ablated) -> 2 patches.
                              # Throughput only; NOT part of the cache identity.
PATCH_OVERLAP         = 20.0  # production tiling overlap (um)

# ---- clusters: single-linkage clustering + anchoring ----
CLUSTER_EPS      = 1.5    # single-linkage radius (um)
MIN_CLUSTER_SIZE = 3      # clusters smaller than this are noise
NOISE_THRESH     = 0.5    # model noise-prob threshold
ANCHOR_DIST_UM   = 2.0    # cluster centroid within this of a PROVIDED nucleus -> anchored

# ---- ablation: the metric panel ----
MIN_SUBSET   = 30                             # subsets smaller than this are skipped
BOX_WS_MULTI = [5.0, 10.0, 20.0, 40.0, None]  # None = full patch within R_TX

# ---- recovery: the de novo recovery test + its two within-patch nulls ----
RECOVERY_RADIUS = 10.0   # de-novo cluster within this of a held-out nucleus -> candidate

# ---- example (GPU): the single-cell qualitative figure ----
TARGET_CID  = "aaeknnnb-1"   # hardcoded seed cell (no candidate search)
N_ABLATE    = 5              # nuclei ablated simultaneously in the example
MIN_SEP_UM  = 15.0           # pairwise separation floor between example ablations
N_TYPES_MIN = 3              # distinct cell types the example's ablation set must span

# example figure post-processing (mirrors the production pipeline's de novo filter,
# which is DIFFERENT from the flat MIN_CLUSTER_SIZE used by the quantitative side:
# there, un-anchored clusters survive only if they beat a percentile of the anchored
# cluster sizes in the same run. Kept distinct on purpose — the example panel is
# showing what the production pipeline would emit.)
DENOVO_PCTILE       = 20.0
DENOVO_MIN_TX_FLOOR = 3
MAX_MATCH_DIST_UM   = 5.0    # how far a cluster may sit from an ablated nucleus and
                             # still be called "its" reconstruction
PAPER_PAD        = 6.0       # um of padding around the example's ablation bbox
PAPER_MIN_RADIUS = 18.0      # floor to avoid over-zoom when the picks land tight


# =============================================================================
# [B] COMPUTE LOGIC
# =============================================================================

# torch / ebbf are imported on first GPU use (see analyses._gpu), so the CPU
# stages and the figure scripts run without them.
from ebbf_analysis.analyses._gpu import F, torch, tx_patch_collate_fn
import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl
import geopandas as gpd
from copy import deepcopy
from tqdm import tqdm
from omegaconf import OmegaConf

from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter
from scipy.interpolate import splprep, splev
from skimage.measure import find_contours
from shapely.geometry import Polygon, MultiPoint
from sklearn.metrics import adjusted_rand_score

from ebbf_analysis.registry import LINGHUA_CANCERS
from ebbf_analysis.references import (get_reference)
from ebbf_analysis.analyses.contamination import (load_spatial as _load_spatial_raw)
from ebbf_analysis import cache as _cache
from ebbf_analysis import io as _io
from ebbf_analysis.analyses import _gpu


# ---- paths ------------------------------------------------------------------
def _model_directory():
    """The model trained on MODEL_CANCER (config.yaml + chkpoint.pt), kept with
    that sample's EBB&Flow run: <results_root>/<model cancer>/<version>/."""
    return _io.get_results_folder(MODEL_CANCER, "EBB&Flow", VERSION)


def _data_paths():
    return dict(
        transcripts=_io.transcripts_path(DATA_CANCER),
        nuc_shapes=_io.boundaries_path(DATA_CANCER, nuclear=True),
        cell_shapes=_io.boundaries_path(DATA_CANCER, nuclear=False),
    )


# ---- the shared context -----------------------------------------------------
# The analogue of vessel_wall's SampleCtx: the expensive, shared setup (typed
# spatial adata, shapes, model, patch dataset) built ONCE and reused across
# whichever artifacts a single build process needs, then released.

class AblationCtx:
    """Cross-inference context: MODEL_CANCER's model applied to DATA_CANCER's data.

    `need_model=False` builds only the CPU side (adata, shapes, reference, TMA
    geometry) — enough for the manifest and every downstream CPU artifact — and
    skips the GPU model load entirely.
    """

    def __init__(self, need_model: bool = True):
        paths = _data_paths()
        self.paths = paths
        self.need_model = need_model

        # ---- lazy transcript scan (used for the per-batch static-field join)
        self.lf = pl.scan_parquet(paths["transcripts"])

        # ---- DATA-side reference + typed platform-segmentation spatial adata.
        # We type the platform-segmentation adata because the ablation experiment matches transcripts
        # back to platform-segmentation parent cells (nuc_gdf / cell_gdf are the platform-segmentation boundaries).
        # fov_margin=None: the lung cohort is not CosMx, so no FOV-boundary exclusion.
        self.ref, self.reference_hash = get_reference(
            DATA_CANCER, scrna_reference=SCRNA_REFERENCE,
            annotation_col=ANNOTATION_COL, min_scrna_cells=MIN_SCRNA_CELLS)
        self.spatial_adata = _load_spatial_raw(
            DATA_CANCER, "MM Segmentation", None, fov_margin=None)
        self.spatial_adata.obs["predicted_annotation"] = \
            self.ref.predict(self.spatial_adata)
        self.cell_id2annotation = \
            self.spatial_adata.obs["predicted_annotation"].to_dict()

        # ---- shapes
        self.nuc_gdf = gpd.read_parquet(paths["nuc_shapes"])
        self.cell_gdf = gpd.read_parquet(paths["cell_shapes"])
        for gdf in (self.nuc_gdf, self.cell_gdf):
            gdf["predicted_annotation"] = gdf.index.map(self.cell_id2annotation)
            gdf.fillna("Unassigned", inplace=True)

        # ---- TMAs + HARD gene-panel equality assert (no remap; order included).
        # The P17 model's input embedding is indexed by the gene ordering of the TMA
        # it TRAINED on. Feeding P21 transcripts indexed by a different ordering
        # would silently scramble transcript identities, so we fail loudly instead.
        self.config = OmegaConf.load(os.path.join(_model_directory(), "config.yaml"))
        tma_model = _load_tma(MODEL_CANCER)
        self.tma = _load_tma(DATA_CANCER)

        genes_model = np.asarray(tma_model.genes)
        genes_data = np.asarray(self.tma.genes)
        assert genes_model.shape == genes_data.shape, (
            f"Gene-panel size mismatch: model({MODEL_CANCER})={genes_model.shape} "
            f"vs data({DATA_CANCER})={genes_data.shape}.")
        assert np.array_equal(genes_model, genes_data), (
            f"Gene-panel ORDER/content mismatch between {MODEL_CANCER} and "
            f"{DATA_CANCER}. First differing index: "
            f"{int(np.argmax(genes_model != genes_data))}.")
        # Use the MODEL's ordering (identical to data's by the assert above, but
        # sourced from the model to be explicit about whose embedding we match).
        self.genes = tma_model.genes
        self.n_genes = int(self.genes.shape[0])

        # ---- patch geometry, from the model config (the patch dataset itself is
        # only built for inference, below)
        self.n_max_tx = self.config.data.max_tx
        self.patch_size = self.config.data.patch_size
        self.radius = 0.5 * self.patch_size

        # Production tiling geometry (ignores patch_padding).
        self.R_TX = (self.patch_size - PATCH_OVERLAP) / 2.0
        self.R_TARGET = TARGET_RADIUS_FRACTION * self.R_TX

        # ---- overwrite nuc_gdf centroids with the TMA's, so that density,
        # anchor selection, patch centering, and in-patch matching all use the
        # same centroid convention the model conditions on.
        xmap = dict(zip(self.tma.nuc_cell_id, self.tma.nuc_xy[:, 0]))
        ymap = dict(zip(self.tma.nuc_cell_id, self.tma.nuc_xy[:, 1]))
        self.nuc_gdf["x"] = self.nuc_gdf.index.map(xmap)
        self.nuc_gdf["y"] = self.nuc_gdf.index.map(ymap)
        n_missing = int(self.nuc_gdf["x"].isna().sum())
        if n_missing:
            print(f"  note: {n_missing} nuclei not in tma.nuc_cell_id "
                  f"(NaN x/y; unusable as anchors/holdouts)", file=sys.stderr)

        # ---- local nuclear density (count within DENSITY_RADIUS, excluding self)
        nuc_xy_all = self.nuc_gdf[["x", "y"]].values
        tree = cKDTree(nuc_xy_all)
        density = tree.query_ball_point(
            nuc_xy_all, r=DENSITY_RADIUS, return_length=True) - 1
        self.nuc_gdf["local_density"] = density

        # ---- the model (GPU) — only when asked for
        self.flow_inference = None
        self.dataset = None
        if need_model:
            self.dataset = _gpu.make_patch_dataset(
                self.tma, paths["transcripts"], self.config, self.genes)
            self.flow_inference = _gpu.load_flow_inference(
                _model_directory(), self.config, n_genes=self.n_genes)

    # ---- patch construction / ablation ----------------------------------------
    def build_patch_for_cell(self, cell_id, seed=SUBSAMPLE_SEED):
        """Patch centered on a cell's nucleus centroid; deterministic subsampling."""
        patch_center = self.nuc_gdf.loc[cell_id, ["x", "y"]].values.astype(float)
        xmin, ymin = patch_center - self.radius
        xmax, ymax = patch_center + self.radius
        patch = _gpu.retrieve_patch(self.dataset, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        n_tx = patch["tx_xy"].shape[0]
        if n_tx > self.n_max_tx:
            perm = torch.randperm(
                n_tx, generator=torch.Generator().manual_seed(seed))
            sel = perm[:(self.n_max_tx - 1)]
            for k in ("tx_xy", "tx_gene_idx", "tx_nuc_idx", "tx_idx"):
                patch[k] = patch[k][sel]
        patch["patch_center"] = torch.from_numpy(patch_center).unsqueeze(0).float()
        patch["n_tx"] = patch["tx_xy"].shape[0]
        return patch, patch_center

    def nuc_pos_global(self, patch, patch_center):
        """In-patch nucleus positions, mapped back to global (um) coordinates."""
        return 0.5 * self.patch_size * patch["nuc_xy"].numpy() + patch_center[None, :]

    def find_local_indices(self, patch, patch_center, target_xys):
        """Local nucleus index for each global target xy. None when not
        unambiguously matched (absent from the patch, or a near-tie)."""
        npg = self.nuc_pos_global(patch, patch_center)
        out = []
        for txy in target_xys:
            dists = np.linalg.norm(npg - txy[None, :], axis=1)
            k = int(np.argmin(dists))
            if dists[k] > 0.5:
                out.append(None); continue
            second = np.partition(dists, 1)[1] if len(dists) > 1 else np.inf
            if second - dists[k] < 1.0:
                out.append(None); continue
            out.append(k)
        return out

    def provided_nuclei(self, anchor_cid, holdout_cids):
        """Nuclei PROVIDED to a run: those in the patch bbox around the anchor,
        minus the held-out set. (Full run: pass holdout_cids=[].)"""
        pc = self.nuc_gdf.loc[anchor_cid, ["x", "y"]].values.astype(float)
        xmin, ymin = pc - self.radius
        xmax, ymax = pc + self.radius
        g = self.nuc_gdf
        in_box = g[(g["x"] >= xmin) & (g["x"] <= xmax) &
                   (g["y"] >= ymin) & (g["y"] <= ymax)]
        hold = {str(c) for c in holdout_cids}
        return in_box[~in_box.index.astype(str).isin(hold)]

    def release(self):
        self.flow_inference = None
        self.spatial_adata = None


def ablate_nuclei_in_patch(patch, ks):
    """Deep copy of `patch` with the nuclei at local indices `ks` removed.

    `tx_nuc_idx` is all -1 (bookkeeping only; the model does not condition on it),
    so no reindexing is needed. `n_nuc` is recomputed from the post-ablation tensor
    rather than decremented, so duplicate indices in `ks` cannot desync it.
    """
    p = {k: (v.clone() if isinstance(v, torch.Tensor) else deepcopy(v))
         for k, v in patch.items()}
    if isinstance(ks, (int, np.integer)):
        ks = [int(ks)]
    ks = list({int(k) for k in ks})           # dedupe
    n_nuc = p["nuc_xy"].shape[0]
    keep = torch.ones(n_nuc, dtype=torch.bool)
    for k in ks:
        if not (0 <= k < n_nuc):
            raise IndexError(f"ablation index {k} out of range for {n_nuc} nuclei")
        keep[k] = False
    p["nuc_xy"] = p["nuc_xy"][keep]
    p["nuc_ctype"] = p["nuc_ctype"][keep]
    p["nuc_ellipse_mat"] = p["nuc_ellipse_mat"][keep]
    p["n_nuc"] = int(keep.sum().item())
    return p


# ---- clustering primitives ---------------------------------------------------
def single_linkage_labels(xy, eps=CLUSTER_EPS):
    """Connected components on the eps-graph over points in `xy`."""
    n = xy.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=eps, output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(n)
    row = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col = np.concatenate([pairs[:, 1], pairs[:, 0]])
    g = csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels


def cluster_with_noise(xy, noise_prob, eps=CLUSTER_EPS,
                       min_cluster_size=MIN_CLUSTER_SIZE,
                       noise_thresh=NOISE_THRESH):
    """Single-linkage labels over the non-noise transcripts; -1 = noise (either
    model-noise, or a surviving cluster below min_cluster_size)."""
    n = xy.shape[0]
    labels = np.full(n, -1, dtype=int)
    keep = noise_prob < noise_thresh
    if keep.sum() == 0:
        return labels
    sub_lab = single_linkage_labels(xy[keep], eps=eps)
    uniq, counts = np.unique(sub_lab, return_counts=True)
    too_small = set(uniq[counts < min_cluster_size].tolist())
    labels[keep] = np.array([-1 if l in too_small else l for l in sub_lab], dtype=int)
    return labels


def cluster_count_matrix(labels, gene_idx, n_genes):
    uniq = sorted([l for l in np.unique(labels) if l != -1])
    label_order = [-1] + uniq
    mat = np.zeros((len(label_order), n_genes), dtype=np.int64)
    for i, l in enumerate(label_order):
        m = labels == l
        if m.sum() == 0:
            continue
        np.add.at(mat[i], gene_idx[m], 1)
    return mat, label_order


def hungarian_l1(mat_a, mat_b):
    """Optimal-assignment gene-count L1 between two clusterings' count matrices."""
    na, nb = mat_a.shape[0], mat_b.shape[0]
    n = max(na, nb)
    pad_a = np.zeros((n, mat_a.shape[1]), dtype=mat_a.dtype); pad_a[:na] = mat_a
    pad_b = np.zeros((n, mat_b.shape[1]), dtype=mat_b.dtype); pad_b[:nb] = mat_b
    cost = np.abs(pad_a[:, None, :] - pad_b[None, :, :]).sum(axis=-1)
    r, c = linear_sum_assignment(cost)
    return int(cost[r, c].sum())


def safe_ari(la, lb):
    """ARI, but NaN when either labelling is degenerate (a single label)."""
    if len(set(la.tolist())) < 2 or len(set(lb.tolist())) < 2:
        return np.nan
    return float(adjusted_rand_score(la, lb))


def compute_consistency(la, lb, gene_idx, n_genes, mask):
    n = int(mask.sum())
    if n < MIN_SUBSET:
        return None
    la_m, lb_m, gi = la[mask], lb[mask], gene_idx[mask]
    mat_a, _ = cluster_count_matrix(la_m, gi, n_genes)
    mat_b, _ = cluster_count_matrix(lb_m, gi, n_genes)
    l1 = hungarian_l1(mat_a, mat_b)
    return dict(
        n_tx=n,
        n_clusters_a=mat_a.shape[0] - 1, n_clusters_b=mat_b.shape[0] - 1,
        n_noise_a=int((la_m == -1).sum()), n_noise_b=int((lb_m == -1).sum()),
        ari=safe_ari(la_m, lb_m), gL1=l1, gL1_per_tx=l1 / n)


def _cosine_dist(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


# =============================================================================
# [C] CACHE LAYER — chained, params-hashed, atomic. Mirrors analyses.vessel_wall.
# =============================================================================

def _cache_dir() -> str:
    return os.path.join(_cache.cache_root(), "nuclear_ablation")


def _load_tma(cancer: str):
    """A sample's tma.npz with every field (the patch dataset needs the
    nucleus ellipses)."""
    from types import SimpleNamespace
    with np.load(os.path.join(_io.sample_dir(cancer), "tma.npz"), allow_pickle=True) as z:
        return SimpleNamespace(**{k: z[k] for k in z.files})

# Build order matters: each artifact's hash chains onto its upstream's.
ARTIFACTS = ["manifest", "transcripts", "clusters", "ablation", "recovery", "example"]

_EXT = {"manifest": "parquet", "transcripts": "parquet", "clusters": "pkl",
        "ablation": "parquet", "recovery": "parquet", "example": "pkl"}

# Which artifacts require a GPU (the model load + flow_inference).
_NEEDS_GPU = {"transcripts", "example"}

# Upstream dependency — the hash of the parent is folded into the child's identity,
# so invalidation flows strictly downward and never upward.
_PARENT = {
    "manifest":    None,
    "transcripts": "manifest",
    "clusters":    "transcripts",
    "ablation":    "clusters",
    "recovery":    "clusters",
    "example":     None,          # independent of the multi-holdout chain
}


# ---- the parameter subset each artifact's cache identity depends on ---------------
# Only the params an artifact actually consumes go into its hash (plus its parent's
# hash), so re-tuning one stage never re-routes the stages above it.

def _pair_knobs() -> dict:
    """Identity of the cross-inference pair itself — in every artifact's hash."""
    return dict(MODEL_CANCER=MODEL_CANCER, DATA_CANCER=DATA_CANCER,
                VERSION=VERSION, SCRNA_REFERENCE=SCRNA_REFERENCE,
                ANNOTATION_COL=ANNOTATION_COL, MIN_SCRNA_CELLS=MIN_SCRNA_CELLS)


def _manifest_knobs() -> dict:
    return {**_pair_knobs(),
            "K_VALUES": list(K_VALUES),
            "N_PER_STRATUM_MULTI": N_PER_STRATUM_MULTI,
            "MIN_TARGET_TX": MIN_TARGET_TX, "TOP_K_CTYPES": TOP_K_CTYPES,
            "DENSITY_RADIUS": DENSITY_RADIUS, "DENSITY_BINS": DENSITY_BINS,
            "TARGET_RADIUS_FRACTION": TARGET_RADIUS_FRACTION,
            "SAMPLING_SEED_MULTI": SAMPLING_SEED_MULTI,
            "PATCH_OVERLAP": PATCH_OVERLAP}


def _transcripts_knobs() -> dict:
    # EXPERIMENTS_PER_BATCH is deliberately absent: batching changes throughput, not
    # the result (each experiment's patches are independent within a batch), so it
    # must not re-key the GPU pass.
    return {"SUBSAMPLE_SEED": SUBSAMPLE_SEED, "SCHEMA": 1}


def _clusters_knobs() -> dict:
    return {"CLUSTER_EPS": CLUSTER_EPS, "MIN_CLUSTER_SIZE": MIN_CLUSTER_SIZE,
            "NOISE_THRESH": NOISE_THRESH, "ANCHOR_DIST_UM": ANCHOR_DIST_UM,
            "SCHEMA": 1}


def _ablation_knobs() -> dict:
    return {"MIN_SUBSET": MIN_SUBSET,
            "BOX_WS_MULTI": [(-1.0 if w is None else float(w))
                             for w in BOX_WS_MULTI],
            "SCHEMA": 1}


def _recovery_knobs() -> dict:
    # RECOVERY_PCTL_THRESH and N_NULL_MIN_POOL are NOT here: the cache stores the raw
    # null vectors, so both are read-side parameters, changeable without a
    # recompute. SCHEMA bumps if the persisted columns change.
    return {"RECOVERY_RADIUS": RECOVERY_RADIUS, "SCHEMA": 1}


def _example_knobs() -> dict:
    return {**_pair_knobs(),
            "TARGET_CID": TARGET_CID, "N_ABLATE": N_ABLATE,
            "MIN_SEP_UM": MIN_SEP_UM, "N_TYPES_MIN": N_TYPES_MIN,
            "SUBSAMPLE_SEED": SUBSAMPLE_SEED, "PATCH_OVERLAP": PATCH_OVERLAP,
            "CLUSTER_EPS": CLUSTER_EPS, "NOISE_THRESH": NOISE_THRESH,
            "ANCHOR_DIST_UM": ANCHOR_DIST_UM,
            "DENOVO_PCTILE": DENOVO_PCTILE,
            "DENOVO_MIN_TX_FLOOR": DENOVO_MIN_TX_FLOOR,
            "MAX_MATCH_DIST_UM": MAX_MATCH_DIST_UM,
            "PAPER_PAD": PAPER_PAD, "PAPER_MIN_RADIUS": PAPER_MIN_RADIUS,
            "SCHEMA": 1}


_KNOBS: dict[str, Callable[[], dict]] = {
    "manifest": _manifest_knobs, "transcripts": _transcripts_knobs,
    "clusters": _clusters_knobs, "ablation": _ablation_knobs,
    "recovery": _recovery_knobs, "example": _example_knobs,
}


def _hash(obj) -> str:
    """Stable short hash of a JSON-serializable spec (sorted keys)."""
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def _artifact_hash(artifact: str) -> str:
    """Params-hash of an artifact, CHAINED onto its parent's hash so that
    invalidating an upstream stage invalidates everything downstream of it."""
    spec = {"knobs": _KNOBS[artifact]()}
    parent = _PARENT[artifact]
    if parent is not None:
        spec["parent"] = {parent: _artifact_hash(parent)}
    return _hash(spec)


def _path(artifact: str) -> str:
    return os.path.join(
        _cache_dir(), f"{artifact}_{_artifact_hash(artifact)}.{_EXT[artifact]}")


def _meta_path(artifact: str) -> str:
    return os.path.join(_cache_dir(), f"{artifact}_{_artifact_hash(artifact)}.meta.json")


def _write_meta(artifact: str, **extra) -> None:
    parent = _PARENT[artifact]
    with open(_meta_path(artifact), "w") as fh:
        json.dump(dict(artifact=artifact, hash=_artifact_hash(artifact),
                       parent=parent,
                       parent_hash=_artifact_hash(parent) if parent else None,
                       knobs=_KNOBS[artifact](), **extra),
                  fh, indent=2, default=str)


def _atomic_write_parquet(df: "pd.DataFrame", path: str) -> None:
    """tmp-then-replace atomic write, so a crashed run never leaves a partial file
    that a later read mistakes for a complete cache."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.parquet"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_pickle(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.pkl"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


# =============================================================================
# [D] PER-ARTIFACT COMPUTE
# =============================================================================

def compute_manifest(ctx: AblationCtx) -> "pd.DataFrame":
    """The multi-holdout sampling plan.

    For each (density tertile x k) stratum, sample up to N_PER_STRATUM_MULTI anchors
    from the eligible pool; for each anchor draw k distinct eligible nuclei from
    within R_TARGET of it. Anchors without enough in-radius neighbours are skipped.
    k=1 serves as the calibration baseline.
    """
    obs = ctx.spatial_adata.obs.copy()
    obs["n_tx"] = np.asarray(ctx.spatial_adata.X.sum(axis=1)).ravel()
    obs["local_density"] = obs.index.map(
        pd.Series(ctx.nuc_gdf["local_density"].values, index=ctx.nuc_gdf.index))

    # Eligibility: has a (non-NaN) TMA centroid and enough transcripts.
    ng = ctx.nuc_gdf
    obs["has_centroid"] = obs.index.map(
        lambda c: c in ng.index and not np.isnan(ng.loc[c, "x"]))
    elig = obs[obs["has_centroid"] & (obs["n_tx"] >= MIN_TARGET_TX)].copy()

    elig["density_bin"] = pd.qcut(
        elig["local_density"], q=DENSITY_BINS,
        labels=["low", "medium", "high"][:DENSITY_BINS])
    top_ctypes = (elig["predicted_annotation"].value_counts()
                  .head(TOP_K_CTYPES).index.tolist())
    elig = elig[elig["predicted_annotation"].isin(top_ctypes)]
    print(f"  eligible cells: {len(elig)}; top {TOP_K_CTYPES} types: {top_ctypes}",
          file=sys.stderr)

    elig_xy = ng.loc[elig.index, ["x", "y"]].values.astype(float)
    elig_tree = cKDTree(elig_xy)
    elig_ids = elig.index.to_numpy()

    rng = np.random.default_rng(SAMPLING_SEED_MULTI)
    rows, exp_id = [], 0
    for density_bin, grp in elig.groupby("density_bin", observed=True):
        for k in K_VALUES:
            take = min(N_PER_STRATUM_MULTI * 3, len(grp))   # oversample, filter later
            cand_idx = rng.choice(grp.index.values, size=take, replace=False)
            kept = 0
            for anchor_cid in cand_idx:
                if kept >= N_PER_STRATUM_MULTI:
                    break
                ax, ay = ng.loc[anchor_cid, "x"], ng.loc[anchor_cid, "y"]
                nb = elig_ids[elig_tree.query_ball_point([ax, ay], r=ctx.R_TARGET)]
                if len(nb) < k:
                    continue
                holdout = rng.choice(nb, size=k, replace=False)
                rows.append(dict(
                    experiment_id=exp_id, anchor_cid=str(anchor_cid),
                    anchor_x=float(ax), anchor_y=float(ay), k=int(k),
                    density_bin=str(density_bin),
                    local_density=int(elig.loc[anchor_cid, "local_density"]),
                    anchor_ctype=str(elig.loc[anchor_cid, "predicted_annotation"]),
                    holdout_cids=",".join(str(c) for c in holdout),
                    n_neighbors_in_box=len(nb)))
                exp_id += 1
                kept += 1
    man = pd.DataFrame(rows)
    print(f"  planned {len(man)} multi-holdout experiments", file=sys.stderr)
    return man


# ---- transcripts (GPU) ------------------------------------------------------
_TX_SCHEMA = pa.schema([
    ("experiment_id", pa.int64()), ("anchor_cid", pa.string()),
    ("transcript_id", pa.int64()), ("feature_name", pa.string()),
    ("overlaps_nucleus", pa.int8()), ("cell_id", pa.string()),
    ("is_holdout_tx", pa.bool_()),
    ("init_x", pa.float64()), ("init_y", pa.float64()),
    ("x_full", pa.float64()), ("y_full", pa.float64()), ("noise_full", pa.float64()),
    ("x_abl", pa.float64()), ("y_abl", pa.float64()), ("noise_abl", pa.float64()),
])


def _slice_to_numpy(inference_pair, sl):
    return (inference_pair["tx_pos"][sl].cpu().numpy(),
            inference_pair["tx_noise_prob"][1][sl].cpu().numpy(),
            inference_pair["tx_idx"][sl].cpu().numpy())


def _build_sub_for_batch(ctx, all_tx_idx):
    """ONE parquet scan per batch: the static per-transcript fields for the union of
    transcript_ids across the batch. Per-experiment slicing is then an in-memory
    .loc rather than another file scan."""
    uniq = np.unique(all_tx_idx)
    return (ctx.lf
            .select(["transcript_id", "cell_id", "overlaps_nucleus",
                     "feature_name", "x", "y"])
            .filter(pl.col("transcript_id").is_in(uniq))
            .collect().to_pandas().set_index("transcript_id"))


def compute_transcripts(ctx: AblationCtx, manifest: "pd.DataFrame") -> "pd.DataFrame":
    """[GPU] `transcripts`: the paired (full, ablated) inference for every manifest row.

    For each experiment we build a paired batch — identical transcripts and identical
    subsampling, differing ONLY in the nucleus conditioning set — and run both items
    through flow_inference.flow in a single call, so any run-level variability is
    shared between them.

    Emits one row per transcript per experiment with BOTH runs' reconstructed position
    and noise prob, plus the static per-transcript attributes. Everything downstream
    (clustering, de novo identification, typing, the nulls) is re-derivable from this
    on CPU without ever re-running the model.

    Streamed to a ParquetWriter per experiment, so the transcript-scale table is never
    accumulated in RAM.
    """
    path = _path("transcripts")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".partial"
    writer = pq.ParquetWriter(tmp, _TX_SCHEMA, compression="zstd")
    failed, n_written = [], 0

    try:
        for start in tqdm(range(0, len(manifest), EXPERIMENTS_PER_BATCH),
                          desc="paired inference", file=sys.stderr):
            batch_rows = manifest.iloc[start:start + EXPERIMENTS_PER_BATCH]
            exps, patches = [], []
            for _, row in batch_rows.iterrows():
                anchor_cid = row["anchor_cid"]
                holdout_cids = row["holdout_cids"].split(",")
                patch_full, patch_center = ctx.build_patch_for_cell(anchor_cid)
                holdout_xys = np.array(
                    [[ctx.nuc_gdf.loc[h, "x"], ctx.nuc_gdf.loc[h, "y"]]
                     for h in holdout_cids], dtype=float)
                local_ks = ctx.find_local_indices(
                    patch_full, patch_center, holdout_xys)
                if any(k is None for k in local_ks):
                    failed.append((anchor_cid, "holdout_not_in_patch"))
                    continue
                patch_abl = ablate_nuclei_in_patch(patch_full, local_ks)
                exps.append(dict(experiment_id=int(row["experiment_id"]),
                                 anchor_cid=anchor_cid,
                                 holdout_cids=holdout_cids))
                patches += [patch_full, patch_abl]
            if not patches:
                continue

            try:
                collated = tx_patch_collate_fn(patches)
                inference_pair = ctx.flow_inference.flow(collated)
            except Exception as e:
                for exp in exps:
                    failed.append((exp["anchor_cid"], f"inference_error: {e}"))
                continue

            cu = F.pad(collated["tx_seqlens"].cumsum(-1), pad=(1, 0), value=0)
            per_exp, idx_union = [], []
            for i, exp in enumerate(exps):
                sf = slice(int(cu[2 * i]), int(cu[2 * i + 1]))
                sa = slice(int(cu[2 * i + 1]), int(cu[2 * i + 2]))
                pos_f, noise_f, txidx_f = _slice_to_numpy(inference_pair, sf)
                pos_a, noise_a, txidx_a = _slice_to_numpy(inference_pair, sa)
                if not np.array_equal(txidx_f, txidx_a):
                    failed.append((exp["anchor_cid"], "tx_idx_mismatch"))
                    continue
                per_exp.append((exp, pos_f, pos_a, noise_f, noise_a, txidx_f))
                idx_union.append(txidx_f)
            if not per_exp:
                continue

            try:
                batch_sub = _build_sub_for_batch(ctx, np.concatenate(idx_union))
            except Exception as e:
                for exp, *_ in per_exp:
                    failed.append((exp["anchor_cid"], f"scan_error: {e}"))
                continue

            # free the GPU tensors before the CPU-side table assembly
            del inference_pair, collated

            for exp, pos_f, pos_a, noise_f, noise_a, txidx in per_exp:
                try:
                    sub = batch_sub.loc[txidx]         # ordered like txidx
                    holdout_str = {str(c) for c in exp["holdout_cids"]}
                    cell_ids = sub["cell_id"].astype(str).values
                    tbl = pd.DataFrame({
                        "experiment_id": np.int64(exp["experiment_id"]),
                        "anchor_cid": str(exp["anchor_cid"]),
                        "transcript_id": sub.index.values,
                        "feature_name": sub["feature_name"].astype(str).values,
                        "overlaps_nucleus":
                            sub["overlaps_nucleus"].values.astype(np.int8),
                        "cell_id": cell_ids,
                        "is_holdout_tx":
                            np.array([c in holdout_str for c in cell_ids]),
                        "init_x": sub["x"].values, "init_y": sub["y"].values,
                        "x_full": pos_f[:, 0], "y_full": pos_f[:, 1],
                        "noise_full": noise_f,
                        "x_abl": pos_a[:, 0], "y_abl": pos_a[:, 1],
                        "noise_abl": noise_a,
                    })
                    if len(tbl):
                        writer.write_table(pa.Table.from_pandas(
                            tbl, schema=_TX_SCHEMA, preserve_index=False))
                        n_written += len(tbl)
                except Exception as e:
                    failed.append((exp["anchor_cid"], f"emit_error: {e}"))
    finally:
        writer.close()

    os.replace(tmp, path)   # atomic: only a complete file ever appears
    print(f"  streamed {n_written:,} transcript rows -> {path}", file=sys.stderr)
    if failed:
        print(f"  failed experiments: {len(failed)}", file=sys.stderr)
        for cid, why in failed[:10]:
            print(f"    {cid}: {why}", file=sys.stderr)
    return pd.read_parquet(path)


# ---- clusters ---------------------------------------------------------------
def compute_clusters(ctx: AblationCtx, manifest: "pd.DataFrame",
                     tx_cache: "pd.DataFrame") -> dict:
    """`clusters`: rebuild clusters (CPU) from the `transcripts` cache.

    The SINGLE producer of the per-transcript cluster labelling. Both the ablation
    metric panel and the recovery analysis consume this, so the two can never drift
    apart on a clustering-parameter change, and the ~15 min rebuild happens once.

    For each experiment and each run (full, ablated) we single-linkage cluster the
    non-noise transcripts, then record per cluster: centroid, raw gene-count vector
    (over the GLOBAL gene panel, so vectors are directly comparable across clusters
    and experiments), transcript count, and an anchored/de-novo flag. Anchored =
    centroid within ANCHOR_DIST_UM of a PROVIDED nucleus centroid (full run: all
    nuclei provided; ablated run: all but the held-out set).

    Returns {"full": {exp_id: DataFrame}, "abl": {...}, "labels": {exp_id: {...}}},
    where `labels` carries the per-transcript label arrays (aligned to the tx_cache
    row order within an experiment) that compute_ablation consumes.
    """
    gene2idx = {str(g): i for i, g in enumerate(ctx.genes)}
    n_genes = len(gene2idx)

    def gene_count_vector(feature_names):
        v = np.zeros(n_genes, dtype=np.float64)
        idx = [gene2idx[g] for g in feature_names if g in gene2idx]
        if idx:
            np.add.at(v, np.asarray(idx, dtype=int), 1.0)
        return v

    exp_holdouts = {int(r["experiment_id"]): r["holdout_cids"].split(",")
                    for _, r in manifest.iterrows()}

    full_clusters, abl_clusters, labels_by_exp = {}, {}, {}
    grouped = tx_cache.groupby("experiment_id", sort=True)
    for exp_id, g in tqdm(grouped, desc="rebuilding clusters", file=sys.stderr):
        exp_id = int(exp_id)
        if len(g) == 0:
            continue
        anchor_cid = g["anchor_cid"].iloc[0]
        holdouts = exp_holdouts.get(exp_id, [])
        feat = g["feature_name"].values

        out, labs = {}, {}
        for run, xcol, ycol, ncol, prov_holdouts in [
                ("full", "x_full", "y_full", "noise_full", []),
                ("abl",  "x_abl",  "y_abl",  "noise_abl",  holdouts)]:
            pos = g[[xcol, ycol]].values
            noise = g[ncol].values
            labels = cluster_with_noise(pos, noise)
            labs[run] = labels.astype(np.int32)

            prov = ctx.provided_nuclei(anchor_cid, prov_holdouts)
            prov_xy = prov[["x", "y"]].values if len(prov) else np.zeros((0, 2))
            prov_ids = (prov.index.astype(str).to_numpy() if len(prov)
                        else np.array([]))
            prov_tree = cKDTree(prov_xy) if len(prov_xy) else None

            rows = []
            for lab in sorted(set(labels.tolist())):
                if lab == -1:
                    continue
                m = labels == lab
                cxy = pos[m].mean(axis=0)
                anchored, anchor_cell = False, None
                if prov_tree is not None:
                    d, j = prov_tree.query(cxy, k=1)
                    if d <= ANCHOR_DIST_UM:
                        anchored, anchor_cell = True, str(prov_ids[j])
                rows.append(dict(
                    cluster_id=int(lab), run=run,
                    cx=float(cxy[0]), cy=float(cxy[1]),
                    n_tx=int(m.sum()), anchored=anchored,
                    anchored_cell_id=anchor_cell,
                    vec=gene_count_vector(feat[m])))
            out[run] = pd.DataFrame(rows)

        full_clusters[exp_id] = out["full"]
        abl_clusters[exp_id] = out["abl"]
        labels_by_exp[exp_id] = labs

    n_f = sum(len(v) for v in full_clusters.values())
    n_a = sum(len(v) for v in abl_clusters.values())
    n_dn = sum(int((~v["anchored"]).sum()) for v in abl_clusters.values())
    print(f"  {len(full_clusters)} experiments: full={n_f} clusters "
          f"({sum(int(v['anchored'].sum()) for v in full_clusters.values())} anchored), "
          f"ablated={n_a} ({n_dn} de novo)", file=sys.stderr)
    return dict(full=full_clusters, abl=abl_clusters, labels=labels_by_exp)


# ---- ablation ---------------------------------------------------------------
def compute_ablation(ctx: AblationCtx, manifest: "pd.DataFrame",
                     tx_cache: "pd.DataFrame", clusters: dict) -> "pd.DataFrame":
    """`ablation`: the metric panel, on the labelling produced by compute_clusters.

    Per experiment, on every (box_W x subset x comparison) combination:
      ari         — adjusted Rand index between the two labellings (Supp. Fig. 9a,c)
      gL1_per_tx  — Hungarian-matched gene-count L1, per transcript: the average
                    number of per-transcript gene-count reassignments needed to
                    reconcile the two clusterings

    The three comparisons:
      full_vs_abl    — self-consistency of the EBB&Flow clustering before vs. after
                       ablation (the ablation effect itself)
      full_vs_mmseg  — full (non-ablated) EBB&Flow vs. the platform-segmentation assignment.
                       k-INDEPENDENT, so it is the dashed reference line on every
                       figure: the method-to-method disagreement when nothing is held
                       out. An ablation curve near its reference means holding out k
                       nuclei perturbs the clustering no more than that baseline.
      abl_vs_mmseg   — ablated EBB&Flow vs. platform segmentation

    Plus a per-experiment diagnostic row: the mean centroid drift of the held-out
    cells (distance from the centroid of a held-out cell's reconstructed non-noise
    transcripts to its true nucleus), in both runs.
    """
    man = manifest.set_index("experiment_id")
    labels_by_exp = clusters["labels"]
    rows = []

    grouped = tx_cache.groupby("experiment_id", sort=True)
    for exp_id, sub in tqdm(grouped, desc="ablation metrics", file=sys.stderr):
        exp_id = int(exp_id)
        if exp_id not in labels_by_exp or len(sub) == 0:
            continue
        r = man.loc[exp_id]
        anchor_cid = str(r["anchor_cid"])
        anchor_xy = np.array([r["anchor_x"], r["anchor_y"]], dtype=float)
        holdout_cids = r["holdout_cids"].split(",")

        n_tx = len(sub)
        # Gene index is LOCAL to the experiment here (only the genes present in this
        # patch), which is all the Hungarian L1 needs and keeps the cost matrix small.
        gene_names = sorted(sub["feature_name"].astype(str).unique().tolist())
        g2i = {g: i for i, g in enumerate(gene_names)}
        gene_idx = sub["feature_name"].astype(str).map(g2i).values.astype(int)
        n_genes_local = len(gene_names)

        labels_full = labels_by_exp[exp_id]["full"].astype(int)
        labels_abl = labels_by_exp[exp_id]["abl"].astype(int)

        cell_ids = sub["cell_id"].astype(str).values
        unique_real = sorted({c for c in cell_ids if c != "UNASSIGNED"})
        cid_to_int = {c: i for i, c in enumerate(unique_real)}
        labels_mmseg = np.array(
            [cid_to_int.get(c, -1) if c != "UNASSIGNED" else -1 for c in cell_ids],
            dtype=int)

        init_xy = sub[["init_x", "init_y"]].values
        nuclear_mask = (sub["overlaps_nucleus"].values == 1)
        holdout_str = {str(c) for c in holdout_cids}
        mmseg_target_mask = np.array([c in holdout_str for c in cell_ids])

        def box_mask(W):
            half = ctx.R_TX if W is None else 0.5 * W
            return ((np.abs(init_xy[:, 0] - anchor_xy[0]) <= half) &
                    (np.abs(init_xy[:, 1] - anchor_xy[1]) <= half))

        comparisons = [("full_vs_abl", labels_full, labels_abl),
                       ("full_vs_mmseg", labels_full, labels_mmseg),
                       ("abl_vs_mmseg", labels_abl, labels_mmseg)]
        subsets = [("all", np.ones(n_tx, dtype=bool)),
                   ("nuclear", nuclear_mask),
                   ("mmseg_target", mmseg_target_mask),
                   ("mmseg_tgt_nuc", mmseg_target_mask & nuclear_mask)]

        for W in BOX_WS_MULTI:
            bmask = box_mask(W)
            for sname, smask in subsets:
                combined = bmask & smask
                for cname, la, lb in comparisons:
                    res = compute_consistency(la, lb, gene_idx, n_genes_local,
                                              combined)
                    base = dict(experiment_id=exp_id, anchor_cid=anchor_cid,
                                box_W=(-1.0 if W is None else float(W)),
                                subset=sname, comparison=cname)
                    if res is None:
                        base.update(n_tx=int(combined.sum()), ari=np.nan,
                                    gL1=np.nan, gL1_per_tx=np.nan)
                    else:
                        base.update(res)
                    rows.append(base)

        # ---- diagnostic: held-out cell centroid drift, both runs
        pos_full = sub[["x_full", "y_full"]].values
        pos_abl = sub[["x_abl", "y_abl"]].values
        noise_full = sub["noise_full"].values
        noise_abl = sub["noise_abl"].values
        drift_f, drift_a = [], []
        for hc in holdout_cids:
            m = (cell_ids == str(hc))
            if m.sum() == 0:
                continue
            hxy = ctx.nuc_gdf.loc[str(hc), ["x", "y"]].values.astype(float)
            nnf = (noise_full < NOISE_THRESH) & m
            nna = (noise_abl < NOISE_THRESH) & m
            if nnf.sum():
                drift_f.append(float(np.linalg.norm(
                    pos_full[nnf].mean(axis=0) - hxy)))
            if nna.sum():
                drift_a.append(float(np.linalg.norm(
                    pos_abl[nna].mean(axis=0) - hxy)))
        rows.append(dict(
            experiment_id=exp_id, anchor_cid=anchor_cid, box_W=-1.0,
            subset="diagnostic", comparison="target_centroid",
            n_tx=int(mmseg_target_mask.sum()),
            target_drift_full=(np.mean(drift_f) if drift_f else np.nan),
            target_drift_abl=(np.mean(drift_a) if drift_a else np.nan),
            n_held_out_found_full=len(drift_f),
            n_held_out_found_abl=len(drift_a)))

    df = pd.DataFrame(rows)
    # attach the manifest strata so the figure script never needs the manifest to plot
    return df.merge(
        manifest[["experiment_id", "k", "density_bin", "local_density",
                  "anchor_ctype", "n_neighbors_in_box"]],
        on="experiment_id", how="left")


# ---- recovery ---------------------------------------------------------------
def compute_recovery(ctx: AblationCtx, manifest: "pd.DataFrame",
                     clusters: dict) -> "pd.DataFrame":
    """`recovery`: does the model recover a held-out cell better than chance?

    The construction is deliberately DECOY-FREE: we never treat "no nucleus here" as
    "no cell here" (de novo cells may be real), so the null is built on COMPOSITION
    SPECIFICITY rather than spatial scarcity.

    Typing. Every full-run anchored cluster is typed with ref.predict on its raw
    gene-count vector — the model's own reconstruction with the nucleus present. A
    held-out cell's stratifier is the full-run type of its OWN anchored cluster, so
    it is well-defined even when the ablated run recovers nothing. Typing slices the
    RESULTS; it never filters the null pool.

    Recovery (per held-out cell). In the ablated run, take the de novo clusters
    (clusters not anchored to any PROVIDED nucleus) whose centroid lies within
    RECOVERY_RADIUS of the held-out nucleus. The recovered cluster is the candidate
    with the smallest cosine distance (on raw gene-count vectors) to the TARGET: the
    held-out cell's full-run anchored reconstruction. Matching is greedy and
    independent per held-out cell — collisions are allowed, because a cluster generic
    enough to collide also matches the null pool well and so earns no recovery
    credit (greedy is more conservative than Hungarian here). If no candidate exists,
    d_obs = 1.0 (the cosine ceiling for non-negative count vectors) and the cell is a
    recovery FAILURE, penalised rather than dropped.

    Null pool (within-patch, anchored). The null pool for a held-out cell is ALL
    OTHER nucleus-anchored full-run clusters within R_TX of the patch centre — the
    same inner radius used everywhere else (the target excluded; NOT type-filtered).
    Restricting to the inner box keeps the pool at the same reconstruction
    quality as the core-sampled targets; edge-margin cells reconstruct worse and would
    make the null artificially easy to beat. The pool is small, so we score against
    every member — no subsampling, and the persisted null is exact.

    TWO NULLS, both compared against the same d_obs = cos(target, recovered):

      o3 — the target-cell null (Supp. Fig. 8a). null = cos(target, neighbour): fix
        the target, let each anchored neighbour stand in as an ALTERNATIVE
        reconstruction of the held-out cell. Beating it means the de novo cluster
        reconstructs the missing cell better than the neighbouring anchored cells its
        transcripts could otherwise have been assigned to. d_obs and this null share
        the same right operand (the target), so the transcript overlap between the
        recovered cluster and its target is the signal, not a confound. This is the
        stricter test: a same-type neighbour can be a good reconstruction on
        composition alone, so recovery must beat the best-matching real cell nearby.

      o1 — the recovered-cell null (Fig. 4b). null = cos(recovered, neighbour): fix
        the recovered cluster and ask whether it is generic (close to many cells) or a
        specific match to its own target. Lenient on same-type neighbours, i.e. it
        fails in the opposite direction to o3. Undefined when no candidate exists.

    PERSISTED PRIMITIVE: the FULL raw null distance vectors (o1_null_d / o3_null_d),
    one per held-out cell. Everything derived — percentiles, per-cell null min/median,
    the pooled-null ECDF, the Wilcoxon tests — is then EXACT and computed on the read
    side, so RECOVERY_PCTL_THRESH and the min-pool filter are read-side parameters that
    need no recompute.
    """
    import anndata as ad
    from scipy.sparse import csr_matrix as _csr

    full_clusters = clusters["full"]
    abl_clusters = clusters["abl"]
    man = manifest.set_index("experiment_id")
    exp_holdouts = {int(r["experiment_id"]): r["holdout_cids"].split(",")
                    for _, r in manifest.iterrows()}

    # ---- type every full-run anchored cluster via ref.predict on its count vector
    gene_panel = [str(g) for g in ctx.genes]
    rows_idx, vec_stack = [], []
    for exp_id, cf in full_clusters.items():
        for _, r in cf[cf["anchored"]].iterrows():
            rows_idx.append((int(exp_id), r["anchored_cell_id"], int(r["cluster_id"])))
            vec_stack.append(r["vec"])

    fulltype = {}
    if vec_stack:
        obs = pd.DataFrame(rows_idx,
                           columns=["experiment_id", "cell_id", "cluster_id"])
        obs.index = obs.index.astype(str)
        adata = ad.AnnData(X=_csr(np.vstack(vec_stack)), obs=obs,
                           var=pd.DataFrame(index=gene_panel))
        adata.obs["full_type"] = ctx.ref.predict(adata)
        for eid, cid, t in zip(adata.obs["experiment_id"], adata.obs["cell_id"],
                               adata.obs["full_type"]):
            fulltype[(int(eid), str(cid))] = str(t)
        print(f"  typed {len(fulltype)} full-run anchored clusters", file=sys.stderr)

        # diagnostic: agreement between full-run EBB&Flow types and the platform-segmentation annotation
        agree = np.mean([
            fulltype[(e, c)] == ctx.cell_id2annotation.get(c, "Unassigned")
            for (e, c) in fulltype])
        print(f"  full-run vs MM-Seg type agreement: {agree:.1%}", file=sys.stderr)
    else:
        print("  WARNING: no anchored full-run clusters to type", file=sys.stderr)

    rows = []
    for exp_id in tqdm(sorted(full_clusters.keys()), desc="recovery + null",
                       file=sys.stderr):
        cf, ca = full_clusters[exp_id], abl_clusters[exp_id]
        anchor_cid = str(man.loc[exp_id, "anchor_cid"])
        pc = ctx.nuc_gdf.loc[anchor_cid, ["x", "y"]].values.astype(float)

        for holdout_cid in exp_holdouts.get(exp_id, []):
            hc = str(holdout_cid)

            # target: the held-out cell's full-run anchored cluster. Without one we
            # cannot define recovery at all, so the cell is EXCLUDED (not a failure).
            tgt = cf[cf["anchored"] & (cf["anchored_cell_id"] == hc)]
            if len(tgt) == 0:
                continue
            target_vec = tgt.iloc[0]["vec"]

            # null pool: other full-run anchored clusters within R_TX of the centre
            anchored = cf[cf["anchored"] & (cf["anchored_cell_id"] != hc)]
            if len(anchored):
                d_center = np.linalg.norm(
                    anchored[["cx", "cy"]].values - pc[None, :], axis=1)
                pool = anchored[d_center <= ctx.R_TX]
            else:
                pool = anchored
            pool_vecs = list(pool["vec"].values)

            # candidates: ablated de novo clusters within RECOVERY_RADIUS
            hxy = ctx.nuc_gdf.loc[hc, ["x", "y"]].values.astype(float)
            denovo = ca[~ca["anchored"]]
            if len(denovo):
                dd = np.linalg.norm(
                    denovo[["cx", "cy"]].values - hxy[None, :], axis=1)
                cand = denovo[dd <= RECOVERY_RADIUS]
            else:
                cand = denovo.iloc[0:0]

            if len(cand) == 0:
                d_obs, recovered_vec = 1.0, None
                rec_cluster_id, rec_n_tx = -1, 0
            else:
                cand_vecs = list(cand["vec"].values)
                cand_d = np.array([_cosine_dist(target_vec, cv) for cv in cand_vecs])
                j = int(np.argmin(cand_d))
                d_obs = float(cand_d[j])
                recovered_vec = cand_vecs[j]
                rec_cluster_id = int(cand.iloc[j]["cluster_id"])
                rec_n_tx = int(cand.iloc[j]["n_tx"])

            null3 = (np.array([_cosine_dist(target_vec, pv) for pv in pool_vecs])
                     if pool_vecs else np.array([]))
            null1 = (np.array([_cosine_dist(recovered_vec, pv) for pv in pool_vecs])
                     if (pool_vecs and recovered_vec is not None) else np.array([]))

            rows.append(dict(
                experiment_id=int(exp_id), holdout_cid=hc, d_obs=d_obs,
                recovered=bool(len(cand) > 0),
                recovered_cluster_id=rec_cluster_id, recovered_n_tx=rec_n_tx,
                target_n_tx=int(tgt.iloc[0]["n_tx"]),
                null_pool_size=len(pool_vecs),
                full_type=fulltype.get((int(exp_id), hc), "Unassigned"),
                # ---- the additive primitives: the FULL raw null vectors.
                o3_null_d=null3.astype(np.float32),
                o1_null_d=null1.astype(np.float32)))

    df = pd.DataFrame(rows)
    if len(df):
        df = df.merge(
            manifest[["experiment_id", "k", "density_bin", "local_density"]],
            on="experiment_id", how="left")
        df["recovery_radius"] = RECOVERY_RADIUS
    print(f"  {len(df)} held-out cells scored; a de novo candidate was found for "
          f"{df['recovered'].mean():.1%}" if len(df) else "  no rows",
          file=sys.stderr)
    return df


# ---- example (GPU) ----------------------------------------------------------
def _smooth_density_region(points, grid_size=256, bandwidth=None, threshold_rel=0.2,
                           spline_smooth=5.0, spline_points=300, padding=0.08):
    """Smooth enclosing boundary from 2D points via KDE + contour + spline.
    Pulled from the production build_ebbf_boundaries helper; logic unchanged."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    dx = max(xmax - xmin, 1e-6); dy = max(ymax - ymin, 1e-6)
    xmin -= padding * dx; xmax += padding * dx
    ymin -= padding * dy; ymax += padding * dy
    xx = np.linspace(xmin, xmax, grid_size)
    yy = np.linspace(ymin, ymax, grid_size)
    if bandwidth is None:
        bandwidth = max(0.5 * (np.std(x) + np.std(y)) * 0.2, 1e-6)
    Z, _, _ = np.histogram2d(y, x, bins=[yy, xx])
    Z = gaussian_filter(Z.astype(float), sigma=[
        bandwidth / ((ymax - ymin) / grid_size),
        bandwidth / ((xmax - xmin) / grid_size)])
    contours = find_contours(Z, level=threshold_rel * Z.max())
    if not contours:
        return None
    contour = max(contours, key=len)
    bcx = 0.5 * (xx[:-1] + xx[1:]); bcy = 0.5 * (yy[:-1] + yy[1:])
    cx_ = np.interp(contour[:, 1], np.arange(grid_size - 1), bcx)
    cy_ = np.interp(contour[:, 0], np.arange(grid_size - 1), bcy)
    boundary = np.column_stack([cx_, cy_])
    if np.linalg.norm(boundary[0] - boundary[-1]) > 1e-9:
        boundary = np.vstack([boundary, boundary[0]])
    try:
        tck, _ = splprep([boundary[:, 0], boundary[:, 1]], s=spline_smooth, per=True)
        xs, ys = splev(np.linspace(0, 1, spline_points, endpoint=False), tck)
        boundary = np.column_stack([xs, ys])
    except Exception:
        pass
    try:
        poly = Polygon(boundary)
        return poly.buffer(0) if not poly.is_valid else poly
    except Exception:
        return None


def _boundary_from_members(member_init_xy, n_pts):
    """Fallback hierarchy, identical to build_ebbf_boundaries: <3 pts fails;
    <10 pts convex hull; else smooth density (grid scaled to n), hull on failure."""
    if n_pts < 3:
        return None, "failed"
    if n_pts < 10:
        hull = MultiPoint([tuple(p) for p in member_init_xy]).convex_hull
        return (hull, "convex_hull") if hull.geom_type == "Polygon" else (None, "failed")
    gs = 64 if n_pts < 50 else (128 if n_pts < 200 else 256)
    poly = _smooth_density_region(member_init_xy, grid_size=gs, threshold_rel=0.15,
                                  spline_smooth=3.0, spline_points=200)
    if poly is not None and poly.geom_type == "Polygon" and poly.area > 0:
        return poly, "smooth_density"
    hull = MultiPoint([tuple(p) for p in member_init_xy]).convex_hull
    return (hull, "convex_hull") if hull.geom_type == "Polygon" else (None, "failed")


def _pipeline_noise_mask(xy, model_noise, provided_nuc_xy, return_info=False):
    """The downstream PRODUCTION pipeline's noise filter (distinct from the flat
    MIN_CLUSTER_SIZE used by the quantitative side):

      1. drop tx with model_noise >= NOISE_THRESH
      2. single-linkage cluster the survivors at CLUSTER_EPS
      3. a cluster is anchored iff its centroid is within ANCHOR_DIST_UM of ANY
         PROVIDED nucleus centroid
      4. un-anchored clusters survive iff their tx count exceeds
         max(DENOVO_MIN_TX_FLOOR, percentile(anchored sizes, DENOVO_PCTILE))
      5. tx in dropped clusters are pipeline-noise; model-noise tx stay flagged

    This is what the example figure shows, because it is what production emits.
    """
    n = len(xy)
    pipeline_noise = np.ones(n, dtype=bool)
    keep = model_noise < NOISE_THRESH
    pipeline_noise[keep] = False
    if keep.sum() == 0:
        info = {"threshold": 0, "clusters": []}
        return (pipeline_noise, info) if return_info else pipeline_noise

    xy_keep = xy[keep]
    labels = single_linkage_labels(xy_keep, eps=CLUSTER_EPS)
    clusters = []
    for u in np.unique(labels):
        m = labels == u
        centroid = xy_keep[m].mean(axis=0)
        anchored = (bool(np.linalg.norm(
            provided_nuc_xy - centroid[None, :], axis=1).min() <= ANCHOR_DIST_UM)
            if provided_nuc_xy.shape[0] > 0 else False)
        clusters.append(dict(label=int(u), size=int(m.sum()),
                             centroid=centroid, anchored=anchored))

    anchored_sizes = [c["size"] for c in clusters if c["anchored"]]
    thresh = (max(DENOVO_MIN_TX_FLOOR,
                  int(np.ceil(np.percentile(anchored_sizes, DENOVO_PCTILE))))
              if anchored_sizes else DENOVO_MIN_TX_FLOOR)

    keep_idx = np.where(keep)[0]
    for c in clusters:
        if not c["anchored"] and c["size"] < thresh:
            pipeline_noise[keep_idx[labels == c["label"]]] = True

    if return_info:
        return pipeline_noise, dict(threshold=int(thresh), clusters=clusters)
    return pipeline_noise


def compute_example(ctx: AblationCtx) -> dict:
    """[GPU] A single-cell qualitative example for the seed cell TARGET_CID.

    The seed cell is HARDCODED to TARGET_CID; there is no candidate search. From that
    seed's nucleus we greedily pick N_ABLATE-1 more nuclei under three constraints:

      * Spread — pairwise centroid distance >= MIN_SEP_UM, so each ablation's expected
        perturbation field is approximately non-overlapping and each ablated cell's
        reconstruction can be read independently.
      * Trusted radius — every pick lies within R_TX of the patch centre, so inference
        quality is not compromised by patch-boundary effects.
      * Cell-type diversity — the picks must span >= N_TYPES_MIN distinct annotations.

    Ties broken by lowest local index (stable). One paired inference (full vs ablated)
    is then run; both items share transcripts, subsampling, and initial conditions and
    differ only in the nucleus conditioning set.

    Everything the figure needs is returned and cached — the transcript table, the
    pipeline-filtered EBBF boundaries for both runs, and the in-box cell/nucleus
    polygons — so it can be redrawn with no GPU, no model, and no access
    to the raw spatial data.
    """
    target_cid = TARGET_CID
    assert target_cid in ctx.nuc_gdf.index, \
        f"hardcoded TARGET_CID {target_cid!r} not in nuc_gdf for {DATA_CANCER}"

    patch_full, patch_center = ctx.build_patch_for_cell(target_cid)
    npg = ctx.nuc_pos_global(patch_full, patch_center)

    # locate the seed nucleus in the patch (must be unambiguous)
    target_xy = ctx.nuc_gdf.loc[target_cid, ["x", "y"]].values.astype(float)
    dists = np.linalg.norm(npg - target_xy[None, :], axis=1)
    k_seed = int(np.argmin(dists))
    second = np.partition(dists, 1)[1]
    assert dists[k_seed] < 0.1, f"seed nucleus not in patch (d={dists[k_seed]:.4f})"
    assert second - dists[k_seed] > 1.0, "seed nucleus match is ambiguous"

    # match every in-patch nucleus back to a global cell_id + annotation
    gdf_tree = cKDTree(ctx.nuc_gdf[["x", "y"]].values)
    d_match, i_match = gdf_tree.query(npg, k=1)
    assert d_match.max() < 1.0, \
        f"patch nucleus -> nuc_gdf match failed (max d={d_match.max():.3f} um)"
    patch_cids = [ctx.nuc_gdf.index[i] for i in i_match]
    patch_annots = np.array([ctx.cell_id2annotation.get(c, "Unassigned")
                             for c in patch_cids])

    dist_to_center = np.linalg.norm(npg - patch_center[None, :], axis=1)
    valid = (dist_to_center <= ctx.R_TX) & (patch_annots != "Unassigned")
    valid[k_seed] = True

    def sep_ok(i, picked, min_sep):
        if not picked:
            return True
        return np.linalg.norm(npg[i] - npg[picked], axis=1).min() >= min_sep

    picked, picked_types = [k_seed], [patch_annots[k_seed]]
    while len(picked) < N_ABLATE:
        cands = [i for i in range(len(patch_annots))
                 if valid[i] and i not in picked and sep_ok(i, picked, MIN_SEP_UM)]
        if not cands:
            print(f"  [warn] no candidate satisfies MIN_SEP_UM={MIN_SEP_UM}; "
                  f"relaxing to half for pick #{len(picked)+1}", file=sys.stderr)
            cands = [i for i in range(len(patch_annots))
                     if valid[i] and i not in picked
                     and sep_ok(i, picked, MIN_SEP_UM / 2.0)]
            if not cands:
                raise RuntimeError("no valid candidates remain for ablation pick")
        if len(set(picked_types)) < N_TYPES_MIN:
            new_type = [i for i in cands if patch_annots[i] not in set(picked_types)]
            pool = new_type if new_type else cands
        else:
            pool = cands
        chosen = sorted(pool, key=lambda i: (dist_to_center[i], i))[0]
        picked.append(chosen)
        picked_types.append(patch_annots[chosen])

    k_ablate = list(picked)
    ablated_xy = npg[k_ablate]
    ablated_cids = [patch_cids[k] for k in k_ablate]
    ablated_annots = [patch_annots[k] for k in k_ablate]

    pair_d = np.linalg.norm(ablated_xy[:, None, :] - ablated_xy[None, :, :], axis=2)
    min_sep = pair_d[np.triu_indices(N_ABLATE, k=1)].min()
    print(f"  example ablation set (N={N_ABLATE}): min pairwise sep={min_sep:.2f} um, "
          f"{len(set(ablated_annots))} distinct types", file=sys.stderr)

    patch_abl = ablate_nuclei_in_patch(patch_full, k_ablate)
    assert patch_abl["n_nuc"] == patch_full["n_nuc"] - N_ABLATE, "n_nuc accounting off"

    # ---- one paired inference
    batch_pair = tx_patch_collate_fn([patch_full, patch_abl])
    inference_pair = ctx.flow_inference.flow(batch_pair)

    cu = F.pad(batch_pair["tx_seqlens"].cumsum(-1), pad=(1, 0), value=0)
    pos_all = inference_pair["tx_pos"].cpu().numpy()
    noise_all = inference_pair["tx_noise_prob"][1].cpu().numpy()
    idx_all = inference_pair["tx_idx"].cpu().numpy()
    pos_full, pos_abl = pos_all[cu[0]:cu[1]], pos_all[cu[1]:cu[2]]
    noise_full, noise_abl = noise_all[cu[0]:cu[1]], noise_all[cu[1]:cu[2]]
    tx_idx, tx_idx_abl = idx_all[cu[0]:cu[1]], idx_all[cu[1]:cu[2]]
    assert np.array_equal(tx_idx, tx_idx_abl), \
        "transcript ordering differs between the full and ablated items"

    sub_df = (ctx.lf
              .select(["transcript_id", "cell_id", "overlaps_nucleus",
                       "feature_name", "x", "y"])
              .filter(pl.col("transcript_id").is_in(tx_idx))
              .collect().to_pandas().set_index("transcript_id")
              .loc[tx_idx].copy())
    sub_df["x_full"], sub_df["y_full"] = pos_full[:, 0], pos_full[:, 1]
    sub_df["x_abl"], sub_df["y_abl"] = pos_abl[:, 0], pos_abl[:, 1]
    sub_df["noise_full"], sub_df["noise_abl"] = noise_full, noise_abl

    cid_to_ablidx = {str(c): i for i, c in enumerate(ablated_cids)}
    sub_df["ablated_cell_idx"] = (sub_df["cell_id"].astype(str)
                                  .map(cid_to_ablidx).fillna(-1).astype(int))
    sub_df["is_ablated_tx"] = sub_df["ablated_cell_idx"] >= 0
    sub_df["tx_annot"] = (sub_df["cell_id"].astype(str)
                          .map(ctx.cell_id2annotation).fillna("Unassigned"))

    # ---- production pipeline filter, both runs
    provided_full = npg
    abl_mask_nuc = np.zeros(npg.shape[0], dtype=bool)
    abl_mask_nuc[k_ablate] = True
    provided_abl = npg[~abl_mask_nuc]

    xy_full = sub_df[["x_full", "y_full"]].values
    xy_abl = sub_df[["x_abl", "y_abl"]].values
    pn_full, info_full = _pipeline_noise_mask(
        xy_full, sub_df["noise_full"].values, provided_full, return_info=True)
    pn_abl, info_abl = _pipeline_noise_mask(
        xy_abl, sub_df["noise_abl"].values, provided_abl, return_info=True)
    sub_df["pipeline_noise_full"] = pn_full
    sub_df["pipeline_noise_abl"] = pn_abl

    # ---- per-tx cluster ids (deterministic; identical to the labelling the filter
    # used internally, which discards the mapping after use)
    def cluster_ids_per_tx(xy_pred, model_noise):
        keep = model_noise < NOISE_THRESH
        out = np.full(len(xy_pred), -1, dtype=int)
        if keep.sum():
            out[np.where(keep)[0]] = single_linkage_labels(
                xy_pred[keep], eps=CLUSTER_EPS)
        return out

    cid_full = cluster_ids_per_tx(xy_full, sub_df["noise_full"].values)
    cid_abl = cluster_ids_per_tx(xy_abl, sub_df["noise_abl"].values)

    # ---- match each ablated cell to its nearest surviving cluster; build the
    # boundary from the members' INITIAL (measured) positions, as production does.
    init_xy = sub_df[["x", "y"]].values

    def match_and_build(info, cluster_id_per_tx):
        results, built = {}, {}
        for i in range(N_ABLATE):
            axy = ablated_xy[i]
            eligible = [c for c in info["clusters"]
                        if c["anchored"] or c["size"] >= info["threshold"]]
            if not eligible:
                continue
            dists = np.array([np.linalg.norm(c["centroid"] - axy) for c in eligible])
            j = int(np.argmin(dists))
            c, d = eligible[j], float(dists[j])
            if d > MAX_MATCH_DIST_UM:
                continue
            label = c["label"]
            if label in built:      # two ablated cells nominated the same cluster
                results[i] = dict(built[label]); results[i]["d_to_nuc"] = d
                continue
            member = (cluster_id_per_tx == label)
            poly, method = _boundary_from_members(init_xy[member], int(member.sum()))
            if poly is None:
                continue
            rec = dict(poly=poly, method=method, label=label, size=c["size"],
                       d_to_nuc=d, anchored=c["anchored"],
                       init_centroid=init_xy[member].mean(axis=0),
                       n_members=int(member.sum()))
            results[i] = rec
            built[label] = rec
        return results

    bnd_full = match_and_build(info_full, cid_full)
    bnd_abl = match_and_build(info_abl, cid_abl)
    print(f"  example boundaries: {len(bnd_full)} full, {len(bnd_abl)} ablated",
          file=sys.stderr)

    # ---- the paper panel extent, sized to cover all ablated centroids + padding
    cx, cy = target_xy
    x_half = max(PAPER_MIN_RADIUS,
                 max(abs(ablated_xy[:, 0].max() - cx),
                     abs(cx - ablated_xy[:, 0].min())) + PAPER_PAD)
    y_half = max(PAPER_MIN_RADIUS,
                 max(abs(ablated_xy[:, 1].max() - cy),
                     abs(cy - ablated_xy[:, 1].min())) + PAPER_PAD)
    R = max(x_half, y_half)
    extent = [cx - R, cx + R, cy - R, cy + R]

    import shapely.geometry as _sg
    paper_box = _sg.box(cx - R, cy - R, cx + R, cy + R)
    cells_paper = ctx.cell_gdf[ctx.cell_gdf.intersects(paper_box)]
    nuc_paper = ctx.nuc_gdf[ctx.nuc_gdf.intersects(paper_box)]

    # Only the geometry the figure draws is cached — not the whole GeoDataFrames.
    def _rings(gdf):
        out = {}
        for cid, row in gdf.iterrows():
            g = row.geometry
            if g is None or not hasattr(g, "exterior"):
                continue
            xs, ys = g.exterior.xy
            out[str(cid)] = np.column_stack([np.asarray(xs), np.asarray(ys)])
        return out

    return dict(
        target_cid=target_cid, n_ablate=int(N_ABLATE),
        ablated_cids=[str(c) for c in ablated_cids],
        ablated_annots=[str(a) for a in ablated_annots],
        ablated_xy=ablated_xy, min_pairwise_sep_um=float(min_sep),
        sub_df=sub_df,
        boundaries_full=bnd_full, boundaries_abl=bnd_abl,
        paper_extent=extent, paper_radius=float(R),
        cell_rings=_rings(cells_paper), nuc_rings=_rings(nuc_paper),
        info_full_threshold=int(info_full["threshold"]),
        info_abl_threshold=int(info_abl["threshold"]),
        R_TX=float(ctx.R_TX))


# =============================================================================
# [E] BUILD
# =============================================================================
def build(artifacts: Optional[Iterable[str]] = None, *,
          recompute: bool = False) -> None:
    """Build the requested artifacts (default all), in dependency order.

    A single AblationCtx is built once and shared across every artifact this process
    needs, then released. The GPU model is loaded only if a GPU artifact is actually
    being built (so a CPU-only rebuild of `recovery` needs no GPU node).

    Upstream artifacts are read from cache when present and not recomputing; when an
    upstream is itself being rebuilt in this same run, the in-memory result is passed
    straight down rather than round-tripping through disk.
    """
    want = list(artifacts) if artifacts is not None else list(ARTIFACTS)
    unknown = [a for a in want if a not in ARTIFACTS]
    if unknown:
        raise ValueError(f"unknown artifact(s) {unknown}; choices: {ARTIFACTS}")
    # canonical (dependency) order regardless of how they were listed
    want = [a for a in ARTIFACTS if a in want]

    todo = [a for a in want if recompute or not os.path.exists(_path(a))]
    for a in want:
        if a not in todo:
            print(f"[hit]   {a} -> {_path(a)}", file=sys.stderr)
    if not todo:
        print("[nuclear_ablation] nothing to build.", file=sys.stderr)
        return

    need_model = any(a in _NEEDS_GPU for a in todo)
    print(f"[nuclear_ablation] building {todo} "
          f"(model={'yes' if need_model else 'no'})", file=sys.stderr)
    os.makedirs(_cache_dir(), exist_ok=True)

    ctx = AblationCtx(need_model=need_model)
    mem: dict[str, object] = {}   # artifacts built in THIS process

    def _need(name: str):
        """Fetch an upstream artifact: from this run's memory, else from cache."""
        if name in mem:
            return mem[name]
        p = _path(name)
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"[nuclear_ablation] '{name}' is required by a requested artifact "
                f"but is not cached at {p}. Build it first (or just run --build "
                f"with no --artifacts to build the whole chain).")
        obj = (pd.read_parquet(p) if _EXT[name] == "parquet"
               else pickle.load(open(p, "rb")))
        mem[name] = obj
        return obj

    try:
        for a in todo:
            print(f"[build] {a}", file=sys.stderr)
            if a == "manifest":
                out = compute_manifest(ctx)
                _atomic_write_parquet(out, _path(a))
                _write_meta(a, n_rows=int(len(out)))
            elif a == "transcripts":
                out = compute_transcripts(ctx, _need("manifest"))
                # compute_transcripts streams straight to _path("transcripts")
                _write_meta(a, n_rows=int(len(out)))
            elif a == "clusters":
                out = compute_clusters(ctx, _need("manifest"), _need("transcripts"))
                _atomic_write_pickle(out, _path(a))
                _write_meta(a, n_experiments=int(len(out["full"])))
            elif a == "ablation":
                out = compute_ablation(ctx, _need("manifest"), _need("transcripts"),
                                       _need("clusters"))
                _atomic_write_parquet(out, _path(a))
                _write_meta(a, n_rows=int(len(out)))
            elif a == "recovery":
                out = compute_recovery(ctx, _need("manifest"), _need("clusters"))
                _atomic_write_parquet(out, _path(a))
                _write_meta(a, n_rows=int(len(out)))
            elif a == "example":
                out = compute_example(ctx)
                _atomic_write_pickle(out, _path(a))
                _write_meta(a, target_cid=TARGET_CID, n_ablate=N_ABLATE)
            mem[a] = out
            print(f"[done]  {a} -> {_path(a)}", file=sys.stderr)
            # transcripts is the only artifact large enough to be worth dropping
            # once its consumers below have been built; keep it if they still need it.
            if a == "ablation" and "recovery" not in todo:
                mem.pop("transcripts", None)
    finally:
        ctx.release()
    print("[nuclear_ablation] build done.", file=sys.stderr)


# =============================================================================
# [F] NOTEBOOK READ SIDE — CPU only. Never touches the GPU, the model, or the
#     raw spatial data.
# =============================================================================
def _read(artifact: str):
    path = _path(artifact)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[nuclear_ablation] cached '{artifact}' not found at {path}. "
            f"Run the precompute on a GPU node first:\n"
            f"    ebbf-analysis nuclear-ablation --build")
    if _EXT[artifact] == "parquet":
        return pd.read_parquet(path)
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_manifest():
    """The multi-holdout sampling plan (one row per experiment)."""
    return _read("manifest")


def load_transcripts():
    """`transcripts`: one row per (experiment, transcript), both runs' reconstructions.

    Large. The figures never need it — `ablation` and `recovery` are its reductions —
    so load it only for ad-hoc inspection.
    """
    return _read("transcripts")


def load_clusters():
    """`clusters`: {"full": {exp_id: DataFrame}, "abl": {...}, "labels": {...}}."""
    return _read("clusters")


def load_ablation():
    """`ablation`: the metric panel + the drift diagnostic, with manifest strata joined.

    Rows are long-format over (experiment x box_W x subset x comparison), plus one
    `subset="diagnostic"` row per experiment carrying the centroid drift.
    """
    return _read("ablation")


def load_recovery():
    """`recovery`: per held-out cell, with the FULL raw null vectors.

    Carries `o3_null_d` / `o1_null_d` (variable-length float arrays), so every
    derived statistic below is exact rather than reconstructed from quantiles.
    """
    return _read("recovery")


def load_example():
    """The single-cell qualitative example (everything needed to draw it)."""
    return _read("example")


# ---- derived reducers (no recompute; all read off the cached primitives) -----
def ablation_main(df=None, box_W=-1.0):
    """The metric rows on one box (default -1.0 = the full patch within R_TX),
    with the diagnostic rows dropped. This is what the ablation curves plot."""
    A = load_ablation() if df is None else df
    A = A[A["comparison"] != "target_centroid"]
    return A[A["box_W"] == box_W].copy()


def ablation_drift(df=None):
    """The held-out-cell centroid-drift diagnostic rows."""
    A = load_ablation() if df is None else df
    return A[A["comparison"] == "target_centroid"].copy()


def mmseg_reference(df=None, metric="ari", subset="all", by="density_bin"):
    """The k-INDEPENDENT reference line: the median of the FULL (non-ablated)
    EBB&Flow vs platform segmentation comparison, per level of `by` (plus a pooled value
    under the "__pooled__" key). Drawn as a dashed horizontal line on every ablation
    figure — an ablation curve near its reference means holding out k nuclei perturbs
    the clustering no more than the baseline method-to-method disagreement."""
    M = ablation_main(df)
    ref = M[(M["comparison"] == "full_vs_mmseg") & (M["subset"] == subset)]
    out = {}
    for lvl in ref[by].dropna().unique():
        vals = ref[ref[by] == lvl][metric].dropna()
        out[str(lvl)] = float(vals.median()) if len(vals) else np.nan
    pooled = ref[metric].dropna()
    out["__pooled__"] = float(pooled.median()) if len(pooled) else np.nan
    return out


def _as_arr(v):
    return np.asarray(v, dtype=float) if v is not None else np.empty(0)


def recovery_scored(df=None, prefix="o3", min_pool=3, pctl_thresh=0.05):
    """Per held-out cell, with the derived statistics for one null.

    `prefix` selects the null: "o3" = the target-cell null
    (null = cos(target, neighbour)); "o1" = the recovered-cell null
    (null = cos(recovered, neighbour)).

    Adds, computed EXACTLY from the stored raw null vector:
      percentile          — the fraction of the cell's null pool at or below d_obs.
                            Uniform on [0,1] under the null, so recovery above chance
                            shows as left-shifted mass (median << 0.5).
      null_min/null_median/null_mean
      gap_min             — d_obs - null_min. Negative = the recovery beats even the
                            single closest neighbouring cell in the patch.
      gap_median          — d_obs - null_median
      recovered_specific  — percentile <= pctl_thresh (the "recovered" flag)

    Cells whose null pool is smaller than `min_pool` are dropped: the percentile
    resolution is too coarse to trust. Both `min_pool` and `pctl_thresh` are read-side
    parameters — changing either needs no recompute.
    """
    R = load_recovery() if df is None else df
    if len(R) == 0:
        return R
    R = R[R["null_pool_size"] >= min_pool].copy()
    nulls = R[f"{prefix}_null_d"].apply(_as_arr)
    R = R[nulls.apply(len) > 0].copy()
    nulls = nulls[nulls.apply(len) > 0]
    d = R["d_obs"].to_numpy(float)
    R["percentile"] = [float((n <= dv).mean()) for n, dv in zip(nulls, d)]
    R["null_min"] = [float(n.min()) for n in nulls]
    R["null_median"] = [float(np.median(n)) for n in nulls]
    R["null_mean"] = [float(n.mean()) for n in nulls]
    R["gap_min"] = R["d_obs"] - R["null_min"]
    R["gap_median"] = R["d_obs"] - R["null_median"]
    R["recovered_specific"] = R["percentile"] <= pctl_thresh
    R["null_prefix"] = prefix
    return R


def recovery_pooled_null(df=None, prefix="o3", min_pool=3):
    """The EXACT pooled null: every raw null distance across every usable cell,
    concatenated into one flat vector. This is the null the observed d_obs CDF is
    drawn against; because the raw vectors are cached, no quantile reconstruction is
    involved and the null keeps its true spread and tails."""
    R = load_recovery() if df is None else df
    if len(R) == 0:
        return np.empty(0)
    R = R[R["null_pool_size"] >= min_pool]
    arrs = [_as_arr(v) for v in R[f"{prefix}_null_d"]]
    arrs = [a for a in arrs if a.size]
    if not arrs:
        return np.empty(0)
    pooled = np.concatenate(arrs)
    return pooled[np.isfinite(pooled)]


def recovery_by_k(df=None, prefix="o3", min_pool=3, pctl_thresh=0.05):
    """Per-k summary of the recovery test.

    Reports `had_candidate` (the model produced a de novo cluster near the held-out
    site at all) separately from `recovered` (that cluster was SPECIFIC to the target),
    because they are distinct failures: "produced nothing" and "produced a generic
    blob" are scientifically different. `recovered_given_candidate` conditions on the
    former, so it isolates the latter.
    """
    from scipy import stats as _st
    S = recovery_scored(df, prefix=prefix, min_pool=min_pool,
                        pctl_thresh=pctl_thresh)
    rows = []
    for k, g in S.groupby("k"):
        cand = g[g["recovered"]]
        gap = g["gap_min"].to_numpy(float)
        gap = gap[np.isfinite(gap)]
        n_better = int((gap < 0).sum())
        # one-sided binomial: do MORE than half of the cells beat their closest neighbouring cell?
        sign_p = (_st.binomtest(n_better, len(gap), 0.5, alternative="greater").pvalue
                  if len(gap) else np.nan)
        rows.append(dict(
            k=int(k), n=len(g),
            median_percentile=float(g["percentile"].median()),
            ks_p=float(_st.kstest(g["percentile"].to_numpy(float), "uniform",
                                  alternative="greater").pvalue) if len(g) else np.nan,
            had_candidate=float(g["recovered"].mean()),
            recovered=float(g["recovered_specific"].mean()),
            recovered_given_candidate=(float(cand["recovered_specific"].mean())
                                       if len(cand) else np.nan),
            frac_beat_toughest=(n_better / len(gap)) if len(gap) else np.nan,
            beat_toughest_p=sign_p))
    return pd.DataFrame(rows).sort_values("k").reset_index(drop=True)


def cache_status():
    """One row per artifact: whether it exists, its size, and its chained hash."""
    rows = []
    for a in ARTIFACTS:
        p = _path(a)
        exists = os.path.exists(p)
        size = ""
        if exists:
            try:
                if _EXT[a] == "parquet":
                    size = f"{len(pd.read_parquet(p)):,} rows"
                else:
                    size = f"{os.path.getsize(p) / 1e6:.1f} MB"
            except Exception as e:
                size = f"unreadable: {e}"
        rows.append(dict(artifact=a, exists=exists, size=size, gpu=(a in _NEEDS_GPU),
                         hash=_artifact_hash(a), path=p))
    return pd.DataFrame(rows)


# =============================================================================
# CLI
# =============================================================================

# The all-pairs sweep builds the QUANTITATIVE chain only. `example` is excluded on
# purpose: it pins a hardcoded TARGET_CID that exists in exactly one data cancer's
# nuc_gdf (the paper's Figure-A cell), so it stays a single-pair, opt-in artifact.
_SWEEP_ARTIFACTS = [a for a in ARTIFACTS if a != "example"]


def linghua_pairs() -> "list[tuple[str, str]]":
    """Every cross-inference (model_cancer, data_cancer) task over the lung cohort.

    Cross-inference is DIRECTIONAL — the model trained on A applied to B is a different
    experiment from B applied to A — so "all pairs" means all ORDERED pairs with
    model != data (n*(n-1) of them). The list is SORTED and therefore deterministic, so
    every SLURM worker slicing it by index agrees on the same global ordering.
    """
    cancers = sorted(LINGHUA_CANCERS)
    return [(m, d) for m, d in itertools.permutations(cancers, 2)]
