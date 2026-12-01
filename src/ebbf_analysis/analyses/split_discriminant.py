"""
Split-cell discriminant analyses for EBB&Flow (Fig. 3).

Two entry points, both cached:

    discriminant_embedding(cancer, type_a, type_b, version, ...)
        -> (emb_df, meta) for the UMAP panel: anchored background cloud of the
           two pole types plus the {A, B} split families (platform-segmentation parents and
           daughters) projected into the same manifold and scored on an A<->B
           logistic discriminant.

    bracket_statistics(cancer, version, ...)
        -> per-family DataFrame with the real bracket indicator and the
           within-family count-shuffle permutation bracket fraction, for every
           eligible two-type split pair.

This module is EBB&Flow-only, so there is no `method` axis on the public API:
the split-family definition is inherently a property of the EBB&Flow-vs-platform-segmentation
transcript redistribution. The platform-segmentation parent objects are still loaded
internally (they are the parents of the split families), but the caller never
selects a method.

Caching follows `ebbf_analysis.analyses.contamination`: params-hashed parquet
filenames under the per-method results folder, with the scref reference
params-hash (`refh`) folded into every cache key so a result can never outlive
the reference that produced it. `recompute=True` invalidates result caches;
reference rebuilds remain gated by `recompute_references`.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse
from scipy.sparse import csr_matrix, issparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from ebbf_analysis.io import (load_adata, load_tx_lazyframe)
from ebbf_analysis.references import (load_scrna_adata, common_genes as _shared_common_genes, resolve_scrna_reference)
from ebbf_analysis.registry import (normalize_version as _shared_normalize_version)
from ebbf_analysis.cache import (cache_path as _shared_cache_path_fn, annotation_col_param)
from ebbf_analysis.references import (get_reference)
from ebbf_analysis.analyses.split_cell import (_split_families, _make_daughter_adata, _make_mm_parent_adata)
from ebbf_analysis.cells import ANCHORED_LABELS as _ANCHORED_LABEL_SET
from ebbf_analysis.cells import is_anchored as _is_anchored
_ANCHORED_LABELS = sorted(_ANCHORED_LABEL_SET)
import zlib

# The only method this module ever touches.
METHOD = "EBB&Flow"
MM_METHOD = "MM Segmentation"

# ---- Split-family definition (must match the Figure-2 metric caches) --------
DEFAULT_MIN_SPLIT_FRACTION = 0.30
DEFAULT_MIN_DAUGHTER_N_TX = 50
DEFAULT_MIN_PARENT_N_TX = 50
DEFAULT_MIN_DAUGHTERS_PER_PARENT = 2

# ---- Discriminant / manifold defaults --------------------------------------
DEFAULT_MIN_SPLIT_FAMILIES = 15      # >= this many {A,B} families per pair
DEFAULT_MIN_ANCHORED_PER_TYPE = 50   # >= this many anchored singlets of each
DEFAULT_N_PCA = 30
DEFAULT_PCA_SVD = "randomized"
DEFAULT_FIT_N_ANCHORED = 40_000      # cap on anchored cells used to fit PCA
DEFAULT_BACKGROUND_N = 40_000        # cap on anchored cells in the UMAP cloud
DEFAULT_N_PERM = 50                  # count-shuffle permutations per family
DEFAULT_MIN_FAM = 5                  # families required to score a pair
DEFAULT_SEED = 0

DEFAULT_UMAP_N_NEIGHBORS = 15
DEFAULT_UMAP_MIN_DIST = 0.3

TYPING_BLOCK = 50_000


# =============================================================================
# Cache helpers (thin forwarders, mirroring analyses.contamination)
# =============================================================================

def _normalize_version(version: Optional[str]) -> Optional[str]:
    return _shared_normalize_version(METHOD, version)


def _cache_path(cancer: str, version: Optional[str], analysis: str,
                params: dict) -> str:
    return _shared_cache_path_fn(cancer, METHOD, version, analysis, params)


def _common_genes(scrna_adata: AnnData, spatial_adata: AnnData) -> np.ndarray:
    return _shared_common_genes(scrna_adata, spatial_adata)


def _family_params(*, min_split_fraction: float, min_daughter_n_tx: int,
                   min_parent_n_tx: int, min_daughters: int) -> dict:
    """Keys identifying the split-family definition (shared by both analyses)."""
    return {
        "msf": min_split_fraction,
        "mdtx": min_daughter_n_tx,
        "mptx": min_parent_n_tx,
        "mdau": min_daughters,
    }


def _basis_params(*, n_pca: int, fit_n_anchored: int, seed: int) -> dict:
    """Keys identifying the shared anchored PCA basis."""
    return {"npca": n_pca, "fitn": fit_n_anchored, "seed": seed}


def _analysis_params(analysis: str, *, reference_hash: str,
                     scrna_reference: str, annotation_col: str,
                     family: dict, basis: dict, **extra) -> dict:
    """Result cache key for `analysis`.

    As in analyses.contamination, marker / wrong-gene / classifier construction
    parameters are not listed individually: they are captured by
    `reference_hash` (refh). `ref` and `annot` are kept as explicit keys for
    filename readability even though they also feed refh.
    """
    annot = annotation_col_param(annotation_col)
    return {**family, **basis, **extra, **annot,
            "ref": scrna_reference, "refh": reference_hash}


def _embedding_cache_path(
    cancer: str, type_a: str, type_b: str, version: Optional[str], *,
    reference_hash: str, scrna_reference: str, annotation_col: str,
    min_split_fraction: float, min_daughter_n_tx: int, min_parent_n_tx: int,
    min_daughters: int, n_pca: int, fit_n: int, background_n: int,
    umap_n_neighbors: int, umap_min_dist: float, seed: int,
) -> str:
    params = _analysis_params(
        "split_discriminant_embedding", reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        family=_family_params(
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters),
        basis=_basis_params(n_pca=n_pca, fit_n_anchored=fit_n, seed=seed),
        pair="+".join(sorted([str(type_a), str(type_b)])),
        bgn=background_n, unn=umap_n_neighbors, umd=umap_min_dist,
    )
    return _cache_path(cancer, version, "split_discriminant_embedding", params)


def _bracket_cache_path(
    cancer: str, version: Optional[str], *,
    reference_hash: str, scrna_reference: str, annotation_col: str,
    min_split_fraction: float, min_daughter_n_tx: int, min_parent_n_tx: int,
    min_daughters: int, min_split_families: int, min_anchored_per_type: int,
    min_fam: int, n_perm: int, n_pca: int, fit_n_anchored: int, seed: int,
) -> str:
    params = _analysis_params(
        "split_bracket_stats", reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        family=_family_params(
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters),
        basis=_basis_params(n_pca=n_pca, fit_n_anchored=fit_n_anchored,
                            seed=seed),
        minfam=min_split_families, minanc=min_anchored_per_type,
        minfamplot=min_fam, nperm=n_perm,
    )
    return _cache_path(cancer, version, "split_bracket_stats", params)


def is_cached_embedding(cancer: str, type_a: str, type_b: str,
                        version: Optional[str] = None, **kwargs) -> bool:
    """True if `discriminant_embedding` would hit its parquet cache.

    Lets a caller skip the (expensive, uncached) AnnData build on a warm run.
    Accepts the same keyword parameters as the analysis; anything omitted takes
    the analysis default, so a probe and a call with matching arguments always
    agree. Resolving the reference hash is a cheap pickle-glob, not a rebuild.
    """
    return os.path.isfile(_resolve_embedding_path(
        cancer, type_a, type_b, version, **kwargs))


def is_cached_bracket(cancer: str, version: Optional[str] = None,
                      **kwargs) -> bool:
    """True if `bracket_statistics` would hit its parquet cache."""
    return os.path.isfile(_resolve_bracket_path(cancer, version, **kwargs))


def _resolve_embedding_path(
    cancer: str, type_a: str, type_b: str, version: Optional[str] = None, *,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS_PER_PARENT,
    n_pca: int = DEFAULT_N_PCA,
    fit_n: int = DEFAULT_FIT_N_ANCHORED,
    background_n: int = DEFAULT_BACKGROUND_N,
    umap_n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
    umap_min_dist: float = DEFAULT_UMAP_MIN_DIST,
    seed: int = DEFAULT_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
) -> str:
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col)
    return _embedding_cache_path(
        cancer, type_a, type_b, _normalize_version(version),
        reference_hash=reference_hash, scrna_reference=scrna_reference,
        annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        n_pca=n_pca, fit_n=fit_n, background_n=background_n,
        umap_n_neighbors=umap_n_neighbors, umap_min_dist=umap_min_dist,
        seed=seed)


def _resolve_bracket_path(
    cancer: str, version: Optional[str] = None, *,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS_PER_PARENT,
    min_split_families: int = DEFAULT_MIN_SPLIT_FAMILIES,
    min_anchored_per_type: int = DEFAULT_MIN_ANCHORED_PER_TYPE,
    min_fam: int = DEFAULT_MIN_FAM,
    n_perm: int = DEFAULT_N_PERM,
    n_pca: int = DEFAULT_N_PCA,
    fit_n_anchored: int = DEFAULT_FIT_N_ANCHORED,
    seed: int = DEFAULT_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
) -> str:
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    _, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col)
    return _bracket_cache_path(
        cancer, _normalize_version(version), reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        min_split_families=min_split_families,
        min_anchored_per_type=min_anchored_per_type, min_fam=min_fam,
        n_perm=n_perm, n_pca=n_pca, fit_n_anchored=fit_n_anchored, seed=seed)


# =============================================================================
# Build: anchored singlets + split families (parents and daughters)
# =============================================================================

def _type_adata(adata: AnnData, classifier, block: int = TYPING_BLOCK) -> AnnData:
    """Attach `predicted_annotation` in place via the scref classifier.

    Blocked over rows to bound peak memory on the large anchored population.
    Assumes `adata` is already restricted to the classifier's gene panel.
    """
    n = adata.n_obs
    pred = np.empty(n, dtype=object)
    classes = np.asarray(classifier.classes_)
    for start in range(0, n, block):
        stop = min(start + block, n)
        probs = classifier.predict_proba(adata[start:stop])
        pred[start:stop] = classes[probs.argmax(axis=1)]
    adata.obs["predicted_annotation"] = pd.Categorical(
        pred, categories=list(classes))
    return adata


def build_split_and_anchored(
    cancer: str,
    version: Optional[str] = None,
    *,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS_PER_PARENT,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    recompute: bool = False,
    recompute_references: bool = False,
) -> tuple[AnnData, AnnData, str]:
    """Build the two in-memory objects both analyses run off.

    Returns (split_adata, anchored_adata, reference_hash).

    `split_adata` stacks each split family's platform-segmentation parent and its daughters,
    distinguished by the `role` obs column ('mm_parent' / 'daughter') and
    grouped by `parent_cell_id`. `anchored_adata` is the nucleus-anchored
    singlet population (`cell_category == 'nucleus_anchored'`). Both are restricted to
    the shared scRNAseq-intersected gene panel and typed with the same scref
    classifier that drives every other Figure-2 panel.

    This is deliberately NOT parquet-cached: the products are AnnData objects,
    and the expensive downstream results (embedding, bracket stats) are the
    things worth caching. Callers running both analyses should build once and
    pass the objects through.
    """
    version = _normalize_version(version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)

    # EBB&Flow adata WITH split/de novo cells (needed to reach the daughters).
    flow_adata_full = load_adata(
        cancer=cancer, method=METHOD, version=version,
        restrict_to_anchored=False,
    )

    # Transcript lazyframe drives the split-family edge definition.
    lf = load_tx_lazyframe(cancer=cancer, method=METHOD, version=version)

    # Common gene panel (scRNAseq intersection EBB&Flow), as used by the metrics.
    scrna_adata = load_scrna_adata(cancer=cancer, scrna_reference=scrna_reference)
    common = _common_genes(scrna_adata, flow_adata_full)
    del scrna_adata

    reference, reference_hash = get_reference(
        cancer, scrna_reference=scrna_reference, annotation_col=annotation_col,
        recompute=recompute, recompute_references=recompute_references,
    )
    classifier = reference.classifier

    flow_adata_panel = flow_adata_full[:, common].copy()

    families = _split_families(
        cancer, flow_adata_full, lf,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    print(f"[split_discriminant] {families['parent_cell_id'].nunique():,} split "
          f"parents, {len(families):,} daughter edges", file=sys.stderr)

    # Daughter side: one row per (parent, daughter) edge.
    daughter_adata = _make_daughter_adata(flow_adata_panel, families)
    daughter_adata.obs["role"] = "daughter"

    # Parent side: platform-segmentation cells for each split parent, on `common`.
    mm_parent_adata = _make_mm_parent_adata(
        cancer=cancer, method=METHOD, version=version,
        families=families, common=common,
    )
    mm_parent_adata.obs["role"] = "mm_parent"
    assert list(daughter_adata.var_names) == list(mm_parent_adata.var_names)

    _type_adata(daughter_adata, classifier)
    _type_adata(mm_parent_adata, classifier)

    # join='outer' keeps the side-specific obs columns.
    split_adata = sc.concat(
        {"mm_parent": mm_parent_adata, "daughter": daughter_adata},
        join="outer", label="role_src", index_unique=None,
    )
    split_adata.obs["role"] = split_adata.obs["role"].astype("category")

    is_anchored = _is_anchored(flow_adata_full.obs["cell_category"])
    anchored_adata = flow_adata_panel[is_anchored, :].copy()
    anchored_adata.obs["role"] = "anchored"
    _type_adata(anchored_adata, classifier)

    print(f"[split_discriminant] split_adata {split_adata.n_obs:,} x "
          f"{split_adata.n_vars:,}; anchored_adata {anchored_adata.n_obs:,} x "
          f"{anchored_adata.n_vars:,}", file=sys.stderr)
    return split_adata, anchored_adata, reference_hash


# =============================================================================
# Shared numerical primitives
# =============================================================================

def _dense(X) -> np.ndarray:
    return X.toarray() if issparse(X) else np.asarray(X)


def _lognorm_dense(adata: AnnData) -> np.ndarray:
    """counts -> CP10K -> log1p, as a dense array."""
    a = adata.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return _dense(a.X)


def _fit_anchored_pca(anchored_adata: AnnData, *, n_pca: int, pca_svd: str,
                      fit_n_anchored: int, seed: int
                      ) -> tuple[PCA, np.ndarray, np.ndarray]:
    """Fit ONE PCA basis on a subsample of anchored cells.

    A shared basis keeps every pair's discriminant axis commensurable. Returns
    (pca, anc_pca, fit_idx) where `anc_pca` is every anchored cell projected in.
    """
    X = _lognorm_dense(anchored_adata)
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(anchored_adata.n_obs,
                         size=min(fit_n_anchored, anchored_adata.n_obs),
                         replace=False)
    pca = PCA(n_components=n_pca, svd_solver=pca_svd, random_state=seed)
    pca.fit(X[fit_idx])
    return pca, pca.transform(X), fit_idx


def _daughter_type_sets(split_adata: AnnData) -> pd.Series:
    """parent_cell_id -> frozenset of the daughters' predicted types."""
    dau = split_adata.obs[split_adata.obs["role"] == "daughter"]
    return (
        dau.assign(pt=dau["predicted_annotation"].astype(str))
           .groupby("parent_cell_id")["pt"]
           .agg(lambda s: frozenset(s.dropna().unique()))
    )


def eligible_pairs(
    split_adata: AnnData,
    anchored_adata: AnnData,
    *,
    min_split_families: int = DEFAULT_MIN_SPLIT_FAMILIES,
    min_anchored_per_type: int = DEFAULT_MIN_ANCHORED_PER_TYPE,
) -> set[str]:
    """Two-type split pairs with enough families AND enough anchored poles.

    Returned as 'A+B' strings with A, B sorted.
    """
    dau_types = _daughter_type_sets(split_adata)
    two_type = dau_types[dau_types.map(len) == 2]
    pair_counts = two_type.map(lambda s: tuple(sorted(s))).value_counts()

    anc_counts = (anchored_adata.obs["predicted_annotation"]
                  .astype(str).value_counts())
    return {
        f"{a}+{b}" for (a, b), n_fam in pair_counts.items()
        if n_fam >= min_split_families
        and anc_counts.get(a, 0) >= min_anchored_per_type
        and anc_counts.get(b, 0) >= min_anchored_per_type
    }


# =============================================================================
# Analysis 1 — discriminant embedding for one pole pair
# =============================================================================

def discriminant_embedding(
    cancer: str,
    type_a: str,
    type_b: str,
    version: Optional[str] = None,
    *,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS_PER_PARENT,
    n_pca: int = DEFAULT_N_PCA,
    pca_svd: str = DEFAULT_PCA_SVD,
    fit_n: int = DEFAULT_FIT_N_ANCHORED,
    background_n: int = DEFAULT_BACKGROUND_N,
    umap_n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
    umap_min_dist: float = DEFAULT_UMAP_MIN_DIST,
    seed: int = DEFAULT_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    built: Optional[tuple[AnnData, AnnData, str]] = None,
    recompute: bool = False,
    recompute_references: bool = False,
) -> pd.DataFrame:
    """UMAP coordinates + A<->B discriminant score for one pole pair.

    PCA and UMAP are fit on a subsample of anchored singlets of the two pole
    types; the {A, B} split families (platform-segmentation parents and their daughters) are then
    projected into that fixed manifold, so parents and daughters live in the
    same coordinates as the anchored background. The discriminant is a logistic
    fit on the anchored poles in PCA space, squashed to [-1, 1] by tanh of the
    standardized decision function (negative = A-like, positive = B-like).

    `built` optionally passes a pre-built (split_adata, anchored_adata,
    reference_hash) triple so several calls can share one build.

    Returns one row per plotted point with columns:
        role            'anchored' | 'mm_parent' | 'daughter'
        umap_1, umap_2  embedding coordinates
        cell_type       predicted_annotation (anchored background points)
        discriminant    signed score in [-1, 1]; NaN for background points
        parent_cell_id  family id for split points; NaN for background
        type_a, type_b  the pole types (stamped for downstream plotting)
    """
    from umap import UMAP  # local: heavy import, only needed for this analysis

    version = _normalize_version(version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    type_a, type_b = str(type_a), str(type_b)

    if built is None:
        _, reference_hash = get_reference(
            cancer, scrna_reference=scrna_reference,
            annotation_col=annotation_col, recompute=recompute,
            recompute_references=recompute_references)
    else:
        reference_hash = built[2]

    cache = _embedding_cache_path(
        cancer, type_a, type_b, version, reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        n_pca=n_pca, fit_n=fit_n, background_n=background_n,
        umap_n_neighbors=umap_n_neighbors, umap_min_dist=umap_min_dist,
        seed=seed)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    if built is None:
        built = build_split_and_anchored(
            cancer, version,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
            annotation_col=annotation_col, scrna_reference=scrna_reference,
            recompute=recompute, recompute_references=recompute_references)
    split_adata, anchored_adata, _ = built

    poles = [type_a, type_b]
    rng = np.random.default_rng(seed)

    # ---- Anchored cells of the two pole types, lognormed ----
    anc = anchored_adata[
        anchored_adata.obs["predicted_annotation"].isin(poles)
    ].copy()
    if anc.n_obs == 0:
        raise ValueError(f"No anchored cells of types {poles} in {cancer}")
    sc.pp.normalize_total(anc, target_sum=1e4)
    sc.pp.log1p(anc)

    # PCA fit on a subsample; the projection is kept so split cells go in too.
    fit_idx = rng.choice(anc.n_obs, size=min(fit_n, anc.n_obs), replace=False)
    anc_fit = anc[fit_idx].copy()
    sc.pp.pca(anc_fit, n_comps=n_pca, svd_solver=pca_svd)
    pca_mean = np.asarray(anc_fit.X.mean(axis=0)).ravel()
    pcs = anc_fit.varm["PCs"]                        # (genes x n_pca)

    def to_pca(adata: AnnData) -> np.ndarray:
        return (_dense(adata.X) - pca_mean) @ pcs

    # UMAP fit on the same subsample; reused via .transform for everything else.
    reducer = UMAP(n_neighbors=umap_n_neighbors, min_dist=umap_min_dist,
                   random_state=seed, low_memory=False)
    reducer.fit(anc_fit.obsm["X_pca"])

    # ---- Background cloud ----
    bg_idx = rng.choice(anc.n_obs, size=min(background_n, anc.n_obs),
                        replace=False)
    anc_bg = anc[bg_idx]
    emb_anc = reducer.transform(to_pca(anc_bg))
    bg_types = anc_bg.obs["predicted_annotation"].astype(str).values

    # ---- Split families whose daughters are exactly {A, B} ----
    dau_types = _daughter_type_sets(split_adata)
    target_parents = dau_types[dau_types == frozenset(poles)].index
    sub = split_adata[
        split_adata.obs["parent_cell_id"].isin(target_parents)
    ].copy()
    if sub.n_obs == 0:
        raise ValueError(
            f"No exact {{{type_a}, {type_b}}} split families in {cancer}")
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    sub_pca = to_pca(sub)
    emb_sub = reducer.transform(sub_pca)

    # ---- A<->B discriminant, fit on the anchored PCA coords ----
    lab = anc_fit.obs["predicted_annotation"].astype(str).values
    m_a, m_b = lab == type_a, lab == type_b
    x_tr = np.vstack([anc_fit.obsm["X_pca"][m_a], anc_fit.obsm["X_pca"][m_b]])
    y_tr = np.r_[np.zeros(m_a.sum()), np.ones(m_b.sum())]  # 0 = A, 1 = B
    clf = LogisticRegression(max_iter=1000).fit(x_tr, y_tr)

    d = clf.decision_function(sub_pca)
    sub_score = np.tanh(d / (np.std(d) + 1e-9))

    bg_df = pd.DataFrame({
        "role": "anchored",
        "umap_1": emb_anc[:, 0], "umap_2": emb_anc[:, 1],
        "cell_type": bg_types,
        "discriminant": np.nan,
        "parent_cell_id": pd.NA,
    })
    sub_df = pd.DataFrame({
        "role": sub.obs["role"].astype(str).values,
        "umap_1": emb_sub[:, 0], "umap_2": emb_sub[:, 1],
        "cell_type": sub.obs["predicted_annotation"].astype(str).values,
        "discriminant": sub_score,
        "parent_cell_id": sub.obs["parent_cell_id"].astype(str).values,
    })
    out = pd.concat([bg_df, sub_df], ignore_index=True)
    out["cancer"] = cancer
    out["version"] = version
    out["type_a"] = type_a
    out["type_b"] = type_b
    out["n_fit"] = len(fit_idx)
    out["n_families"] = len(target_parents)

    _write_parquet(out, cache)
    return out


# =============================================================================
# Analysis 2 — per-family bracket statistics (real vs permutation null)
# =============================================================================

def _score_raw(x_counts, clf, pca: PCA) -> np.ndarray:
    """RAW decision_function for a count matrix, via the shared PCA basis.

    One scoring path for every cell -- real or permuted, parent or daughter --
    so counts -> CP10K -> log1p -> PCA -> logit is applied identically.
    """
    rs = np.asarray(x_counts.sum(axis=1)).ravel().astype(float)
    scl = np.where(rs > 0, 1e4 / rs, 0.0)
    x_norm = csr_matrix(
        x_counts.multiply(scl[:, None]) if issparse(x_counts)
        else x_counts * scl[:, None])
    x_norm.data = np.log1p(x_norm.data)
    return clf.decision_function(pca.transform(x_norm.toarray()))


def _csr_rows(row_idx, adata: AnnData) -> csr_matrix:
    x = adata.X[row_idx, :]
    return x.tocsr() if issparse(x) else csr_matrix(x)


def bracket_statistics(
    cancer: str,
    version: Optional[str] = None,
    *,
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS_PER_PARENT,
    min_split_families: int = DEFAULT_MIN_SPLIT_FAMILIES,
    min_anchored_per_type: int = DEFAULT_MIN_ANCHORED_PER_TYPE,
    min_fam: int = DEFAULT_MIN_FAM,
    n_perm: int = DEFAULT_N_PERM,
    n_pca: int = DEFAULT_N_PCA,
    pca_svd: str = DEFAULT_PCA_SVD,
    fit_n_anchored: int = DEFAULT_FIT_N_ANCHORED,
    seed: int = DEFAULT_SEED,
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    built: Optional[tuple[AnnData, AnnData, str]] = None,
    recompute: bool = False,
    recompute_references: bool = False,
) -> pd.DataFrame:
    """Per-family bracket indicator vs a within-family count-shuffle null.

    For every clean 1A/1B split family in an eligible pair, the platform-segmentation parent and
    both daughters are scored through one consistent counts -> lognorm -> PCA ->
    logit path onto that pair's A<->B axis. The family "brackets" if the parent
    falls strictly between its two daughters on that axis.

    The null reshuffles the two daughters' POOLED transcripts across the two
    cells while preserving each daughter's transcript count, then re-scores. It
    therefore holds the family's total expression and per-daughter depth fixed
    and isolates EBB&Flow's spatial assignment contribution.

    Returns one row per family with columns:
        cancer, version, pair, family, real_bracket, perm_bracket_frac, n_perm
    """
    version = _normalize_version(version)
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)

    if built is None:
        _, reference_hash = get_reference(
            cancer, scrna_reference=scrna_reference,
            annotation_col=annotation_col, recompute=recompute,
            recompute_references=recompute_references)
    else:
        reference_hash = built[2]

    cache = _bracket_cache_path(
        cancer, version, reference_hash=reference_hash,
        scrna_reference=scrna_reference, annotation_col=annotation_col,
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
        min_split_families=min_split_families,
        min_anchored_per_type=min_anchored_per_type, min_fam=min_fam,
        n_perm=n_perm, n_pca=n_pca, fit_n_anchored=fit_n_anchored, seed=seed)
    if os.path.isfile(cache) and not recompute:
        return pd.read_parquet(cache)

    if built is None:
        built = build_split_and_anchored(
            cancer, version,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters,
            annotation_col=annotation_col, scrna_reference=scrna_reference,
            recompute=recompute, recompute_references=recompute_references)
    split_adata, anchored_adata, _ = built

    valid_pairs = eligible_pairs(
        split_adata, anchored_adata,
        min_split_families=min_split_families,
        min_anchored_per_type=min_anchored_per_type)

    pca, anc_pca, _ = _fit_anchored_pca(
        anchored_adata, n_pca=n_pca, pca_svd=pca_svd,
        fit_n_anchored=fit_n_anchored, seed=seed)

    obs = split_adata.obs
    role_arr = obs["role"].values
    parent_arr = obs["parent_cell_id"].astype(str).values
    anc_type_arr = (anchored_adata.obs["predicted_annotation"]
                    .astype(str).values)

    # ---- Per-pair axis: logit on anchored PCA, oriented + standardized -------
    axis_cache: dict = {}

    def _axis(pair: str):
        if pair in axis_cache:
            return axis_cache[pair]
        a, b = pair.split("+")
        ia = np.where(anc_type_arr == a)[0]
        ib = np.where(anc_type_arr == b)[0]
        rng = np.random.default_rng(seed)
        cap = fit_n_anchored // 2
        ia_f = ia if len(ia) <= cap else rng.choice(ia, cap, replace=False)
        ib_f = ib if len(ib) <= cap else rng.choice(ib, cap, replace=False)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            np.vstack([anc_pca[ia_f], anc_pca[ib_f]]),
            np.r_[np.zeros(len(ia_f)), np.ones(len(ib_f))])
        # Orient (A negative, B positive) and standardize through the SAME
        # scoring path the families will use.
        d_a = _score_raw(_csr_rows(ia, anchored_adata), clf, pca)
        d_b = _score_raw(_csr_rows(ib, anchored_adata), clf, pca)
        s = -1.0 if d_a.mean() > d_b.mean() else 1.0
        d_all = np.r_[d_a, d_b] * s
        axis_cache[pair] = (clf, s, float(d_all.mean()),
                            float(d_all.std()) + 1e-9)
        return axis_cache[pair]

    def _z(x_counts, clf, s, mid, sd) -> np.ndarray:
        return (_score_raw(x_counts, clf, pca) * s - mid) / sd

    # ---- Families with exactly one A- and one B-daughter, in eligible pairs --
    d = obs.loc[role_arr == "daughter", ["parent_cell_id"]].copy()
    d["parent_cell_id"] = d["parent_cell_id"].astype(str)
    d["ptype"] = (obs.loc[role_arr == "daughter", "predicted_annotation"]
                  .astype(str).values)
    d["row"] = np.where(role_arr == "daughter")[0]

    fam_types = d.groupby("parent_cell_id")["ptype"].agg(
        lambda s: tuple(sorted(set(s))))
    fam_pair = fam_types[fam_types.map(len) == 2].map(
        lambda t: f"{t[0]}+{t[1]}")
    fam_pair = fam_pair[fam_pair.isin(valid_pairs)]

    fam_index: dict[str, list] = {}
    for fam, g in d[d["parent_cell_id"].isin(fam_pair.index)].groupby(
            "parent_cell_id"):
        a, b = fam_pair[fam].split("+")
        ra = g.loc[g["ptype"] == a, "row"].values
        rb = g.loc[g["ptype"] == b, "row"].values
        if len(ra) == 1 and len(rb) == 1:
            fam_index.setdefault(fam_pair[fam], []).append((fam, ra[0], rb[0]))
    fam_index = {p: v for p, v in fam_index.items() if len(v) >= min_fam}
    print(f"[split_discriminant] {sum(len(v) for v in fam_index.values()):,} "
          f"families across {len(fam_index)} pairs", file=sys.stderr)

    par_mask = role_arr == "mm_parent"
    par_row_by_pid = dict(zip(parent_arr[par_mask], np.where(par_mask)[0]))

    # ---- Main loop: real vs permuted bracketing ----
    rows = []
    for pair, fams in fam_index.items():
        clf, s, mid, sd = _axis(pair)
        for fam, i_a, i_b in fams:
            prow = par_row_by_pid.get(str(fam))
            x_a = _csr_rows([i_a], split_adata)
            x_b = _csr_rows([i_b], split_adata)
            z_a = _z(x_a, clf, s, mid, sd)[0]
            z_b = _z(x_b, clf, s, mid, sd)[0]
            z_p = (_z(_csr_rows([prow], split_adata), clf, s, mid, sd)[0]
                   if prow is not None else np.nan)
            real_bracket = (((z_a < z_p) and (z_b > z_p))
                            if np.isfinite(z_p) else np.nan)

            # Null: shuffle the pooled transcripts across the two daughters.
            x_fam = sparse.vstack([x_a, x_b]).tocsr()
            coo = x_fam.tocoo()
            counts = coo.data.astype(int)
            r_exp = np.repeat(coo.row, counts)
            c_exp = np.repeat(coo.col, counts)
            # Stable per-family seed (built-in hash() is randomized per process).
            rng = np.random.default_rng(seed + (zlib.crc32(str(fam).encode()) % 10_000))
            n_bracket = 0
            for _ in range(n_perm):
                r_perm = r_exp.copy()
                rng.shuffle(r_perm)
                x_perm = sparse.coo_matrix(
                    (np.ones_like(r_perm), (r_perm, c_exp)),
                    shape=x_fam.shape).tocsr()
                z0, z1 = _z(x_perm, clf, s, mid, sd)
                if np.isfinite(z_p) and (min(z0, z1) < z_p < max(z0, z1)):
                    n_bracket += 1

            rows.append(dict(pair=pair, family=str(fam),
                             real_bracket=real_bracket,
                             perm_bracket_frac=n_bracket / n_perm))

    out = pd.DataFrame(rows)
    out["real_bracket"] = out["real_bracket"].astype(float)
    out["n_perm"] = n_perm
    out.insert(0, "version", version)
    out.insert(0, "cancer", cancer)

    b = out.dropna(subset=["real_bracket"])
    print(f"[split_discriminant] {len(out):,} families "
          f"({out['pair'].nunique()} pairs); bracket "
          f"real={b['real_bracket'].mean():.1%} "
          f"perm={b['perm_bracket_frac'].mean():.1%} "
          f"(gap {b['real_bracket'].mean() - b['perm_bracket_frac'].mean():+.1%})",
          file=sys.stderr)

    _write_parquet(out, cache)
    return out


def bracket_summary(fam_stats: pd.DataFrame, *,
                    min_fam_plot: int = DEFAULT_MIN_FAM) -> pd.DataFrame:
    """Collapse per-family bracket stats to one row per pair, with Wilcoxon.

    Both one-sided tests are reported: `p_gt` for daughters being MORE extremal
    than chance (the effect of interest) and `p_lt` for the reverse, so the
    plotting layer can flag pairs where EBB&Flow does worse than the null.
    Paired across families, since each family contributes both a real and a
    permuted value.

    Returns columns: pair, n_fam, k_real, real, perm, excess, p_gt, p_lt.
    """
    from scipy.stats import wilcoxon

    recs = []
    for pair, g in fam_stats.dropna(subset=["real_bracket"]).groupby("pair"):
        if len(g) < min_fam_plot:
            continue
        try:
            p_gt = wilcoxon(g["real_bracket"], g["perm_bracket_frac"],
                            alternative="greater", zero_method="wilcox").pvalue
            p_lt = wilcoxon(g["real_bracket"], g["perm_bracket_frac"],
                            alternative="less", zero_method="wilcox").pvalue
        except ValueError:
            p_gt = p_lt = np.nan
        real = g["real_bracket"].mean()
        perm = g["perm_bracket_frac"].mean()
        recs.append(dict(pair=pair, n_fam=len(g),
                         k_real=int(g["real_bracket"].sum()), real=real,
                         perm=perm, excess=real - perm, p_gt=p_gt, p_lt=p_lt))
    return pd.DataFrame(recs).sort_values("real").reset_index(drop=True)


def _poisson_binomial_pmf(p: np.ndarray) -> np.ndarray:
    """Exact PMF of a sum of independent Bernoulli(p_i), length len(p) + 1.

    Pairwise tree of convolutions (FFT once the factors get long), so it stays
    fast at tens of thousands of families where the O(N^2) DP would not.
    """
    from scipy.signal import fftconvolve

    polys = [np.array([1.0 - pi, pi]) for pi in np.asarray(p, dtype=float)]
    if not polys:
        return np.array([1.0])
    while len(polys) > 1:
        nxt = []
        for i in range(0, len(polys) - 1, 2):
            a, b = polys[i], polys[i + 1]
            nxt.append(fftconvolve(a, b) if min(len(a), len(b)) > 64
                       else np.convolve(a, b))
        if len(polys) % 2:
            nxt.append(polys[-1])
        polys = nxt
    pmf = np.clip(polys[0], 0.0, None)
    return pmf / pmf.sum()


def bracket_pooled(fam_stats: pd.DataFrame, *,
                   min_fam_plot: int = DEFAULT_MIN_FAM) -> dict:
    """Pooled (family-weighted) bracket rate across every pair `bracket_summary`
    keeps, against a Poisson-binomial permutation null.

    Under H0 each family's real indicator is Bernoulli(p_i) with p_i its own
    `perm_bracket_frac`, so the pooled count K ~ PoissonBinomial({p_i}). The
    null therefore keeps every family's own difficulty instead of assuming one
    shared rate. Uses exactly the families drawn in the per-pair rows, so the
    pooled numbers reconcile with them.

    Same (conservative) bracket definitions as `bracket_statistics`: oriented
    real bracket vs unoriented permutation bracket.

    Returns dict: n_pairs, n_fam, k_real, real, k_perm_expected, perm,
    perm_lo, perm_hi (95% null band as fractions), excess, p_gt, p_lt.
    """
    keep = bracket_summary(fam_stats, min_fam_plot=min_fam_plot)["pair"]
    g = fam_stats.dropna(subset=["real_bracket"])
    g = g[g["pair"].isin(keep)]
    n = len(g)
    k = int(g["real_bracket"].sum())
    p = g["perm_bracket_frac"].to_numpy(dtype=float)

    pmf = _poisson_binomial_pmf(p)
    cdf = np.cumsum(pmf)
    lo_k = int(np.searchsorted(cdf, 0.025))
    hi_k = int(np.searchsorted(cdf, 0.975))
    real, perm = (k / n, float(p.mean())) if n else (np.nan, np.nan)
    return dict(n_pairs=len(keep), n_fam=n, k_real=k, real=real,
                k_perm_expected=float(p.sum()), perm=perm,
                perm_lo=lo_k / n if n else np.nan,
                perm_hi=hi_k / n if n else np.nan,
                excess=real - perm,
                p_gt=float(min(1.0, pmf[k:].sum())) if n else np.nan,
                p_lt=float(min(1.0, pmf[:k + 1].sum())) if n else np.nan)


# =============================================================================
# IO
# =============================================================================

def _write_parquet(df: pd.DataFrame, path: str) -> None:
    """Atomic parquet write (tmp-then-replace) so a killed job never leaves a
    truncated cache file for the next worker to read."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)

# =============================================================================
# Combined precompute + CLI (bracket-only)
# =============================================================================
#
# The Fig. 3 discriminant panels have two products: the per-pair UMAP
# `discriminant_embedding` (a single, hand-picked pole pair, qualitative) and
# the per-cancer `bracket_statistics` (the quantitative panel, one parquet per
# cancer that already sweeps every eligible pair internally).
#
# For the all-cancer sweep only the bracket statistics are needed -- the UMAP
# embeddings are expensive (one UMAP fit per pole pair) and feed only the
# single illustrative panel. So this driver computes brackets for every sample
# and embeddings only for the pole pairs the paper draws (FIGURE_PAIRS), so the
# figure script finds every result it reads in the cache.

# Pole pairs drawn in the Fig. 3 discriminant UMAP panel, per sample. Must match
# TYPE_A, TYPE_B in scripts/figures/figure_2/split_discriminant_figures.py.
FIGURE_PAIRS: dict[str, list[tuple[str, str]]] = {
    "cervical_atera": [("Macrophage", "Tumor")],
}


def compute_all_split_discriminant(
    cancer: str,
    version: Optional[str] = None,
    method: str = METHOD,
    *,
    # Split-family definition (must match the metrics parquet cache key).
    min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
    min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
    min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
    min_daughters: int = DEFAULT_MIN_DAUGHTERS_PER_PARENT,
    # Bracket / axis parameters.
    min_split_families: int = DEFAULT_MIN_SPLIT_FAMILIES,
    min_anchored_per_type: int = DEFAULT_MIN_ANCHORED_PER_TYPE,
    min_fam: int = DEFAULT_MIN_FAM,
    n_perm: int = DEFAULT_N_PERM,
    n_pca: int = DEFAULT_N_PCA,
    pca_svd: str = DEFAULT_PCA_SVD,
    fit_n_anchored: int = DEFAULT_FIT_N_ANCHORED,
    seed: int = DEFAULT_SEED,
    # Cell-typing.
    annotation_col: str = "harmonized_annotation",
    scrna_reference: Optional[str] = None,
    recompute: bool = False,
    recompute_references: bool = False,
) -> dict:
    """Compute (and cache) the per-family bracket statistics for one cancer,
    and the `discriminant_embedding` of any FIGURE_PAIRS pair for it.

    The split+anchored AnnData is built at most once, and only when one of
    these results is not cached yet, so this is safe to call idempotently from
    a worker.

    `method` is accepted for signature symmetry with the sibling modules'
    `compute_all_*`; this module is EBB&Flow-only and ignores anything else.
    """
    if method not in (METHOD, "EBB&Flow (cross)"):
        raise ValueError(
            f"split_discriminant is EBB&Flow-only; got method={method!r}")
    version = _normalize_version(version)
    family = dict(min_split_fraction=min_split_fraction, min_daughter_n_tx=min_daughter_n_tx,
                  min_parent_n_tx=min_parent_n_tx, min_daughters=min_daughters)
    typing = dict(annotation_col=annotation_col, scrna_reference=scrna_reference)
    bracket_kw = dict(**family, **typing, min_split_families=min_split_families,
                      min_anchored_per_type=min_anchored_per_type, min_fam=min_fam,
                      n_perm=n_perm, n_pca=n_pca, fit_n_anchored=fit_n_anchored, seed=seed)
    embedding_kw = dict(**family, **typing, n_pca=n_pca, fit_n=fit_n_anchored, seed=seed)
    pairs = FIGURE_PAIRS.get(cancer, [])

    built = None
    if recompute or not is_cached_bracket(cancer, version, **bracket_kw) or not all(
            is_cached_embedding(cancer, a, b, version, **embedding_kw) for a, b in pairs):
        built = build_split_and_anchored(cancer, version, **family, **typing, recompute=recompute,
                                         recompute_references=recompute_references)

    out = {"split_bracket_stats": bracket_statistics(
        cancer, version, **bracket_kw, pca_svd=pca_svd, built=built,
        recompute=recompute, recompute_references=recompute_references)}
    for a, b in pairs:
        out[f"split_discriminant_embedding_{a}_{b}"] = discriminant_embedding(
            cancer, a, b, version, **embedding_kw, pca_svd=pca_svd, built=built,
            recompute=recompute, recompute_references=recompute_references)
    return out
