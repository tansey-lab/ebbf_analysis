"""Per-dataset scref references: markers, wrong-genes, a seeded classifier and
pseudobulk, built once per dataset on a fixed scoring panel and cached under
<cache>/_shared/.

The single entry point for the analyses is `get_reference(cancer)`, returning
`(reference, refh)`. `refh` hashes every construction parameter and is folded
into every downstream result cache key, so results are keyed by the reference
that produced them.

  Fixed-panel scoring. The panel is the sample's full gene panel (tma.npz, i.e.
  the platform-segmentation panel) intersected with the scRNAseq reference and
  QC-filtered. Every method is scored against this one reference; genes a
  method lacks are zero-filled at score time, so per-cell denominators are
  comparable across methods.

  Unified typing. Cells are typed by the reference's own logistic-regression
  classifier (seed CLASSIFIER_RANDOM_STATE), trained on the reference cells plus
  one count-thinned copy of each, so shallow spatial cells are not pulled onto
  low-complexity attractor classes.
"""
from __future__ import annotations

import hashlib
import os
import sys
from typing import Iterable, Optional

import numpy as np
import pandas as pd

import scref

from ebbf_analysis import io
from ebbf_analysis import registry as reg
from ebbf_analysis.cache import shared_cache_dir
from ebbf_analysis.references.atlases import (
    load_scrna_adata, resolve_scrna_reference, subsample_tag)

# =============================================================================
# Per-dataset QC gene exclusions
# =============================================================================
# CCL5's custom probe on the lung-cohort panel over-reports massively (the #1 gene
# in 10/11 samples, 7-84x the panel's 99th percentile) -- a probe-specificity
# failure, not biology. The same gene on other panels is well behaved, so the
# exclusion is scoped to (gene, sample).
QC_EXCLUSION_GENES = {("CCL5", cancer) for cancer in reg.LINGHUA_CANCERS}


def _apply_qc_gene_exclusions(panel_genes: set, cancer: str) -> set:
    return set(panel_genes) - {g for (g, c) in QC_EXCLUSION_GENES if c == cancer}


# =============================================================================
# Construction defaults (all folded into refh)
# =============================================================================
DEFAULT_LFC_FLOOR = 2.0          # marker |log2FC| floor (>= 4x)
DEFAULT_SCORE_Q = 0.50           # Wilcoxon-score quantile gate
DEFAULT_MAX_MARKERS = 50         # top-N markers per type
DEFAULT_WRONG_LFC = 2.0          # "wrong for T": >= 4x higher in another type
DEFAULT_WRONG_FRAC_FLOOR = 0.25  # ...unless T itself expresses it in >= 25% of cells
CLASSIFIER_RANDOM_STATE = 0

# Count-thinning augmentation of the classifier's training set: one thinned copy
# of every reference cell at a depth drawn from this grid (straddling the ~50
# transcript analysis floor). Affects only the classifier; markers, wrong-genes
# and pseudobulk are built on the unthinned counts.
CLASSIFIER_AUGMENT = True
AUGMENT_THIN_DEPTHS = (50, 75, 100, 150)

ANNOTATION_COL = "harmonized_annotation"


def _augmentation_enabled(scrna_reference: str, cancer: Optional[str] = None) -> bool:
    return bool(CLASSIFIER_AUGMENT)


def _augment_thin_depths(scrna_reference: str, cancer: Optional[str] = None) -> tuple:
    return tuple(AUGMENT_THIN_DEPTHS) if _augmentation_enabled(scrna_reference, cancer) else ()


def _reference_params_hash(*, scrna_reference: str, cancer: str, annotation_col: str,
                           lfc_floor: float, score_quantile: float, pval_cutoff: float,
                           max_markers: int, min_markers_before_fallback: int,
                           min_scrna_cells: int, wrong_lfc_threshold: float,
                           wrong_frac_floor: float, classifier_random_state: int) -> str:
    """refh: a short stable hash of every reference-construction parameter."""
    s = (f"ref{scrna_reference}_an{annotation_col}"
         f"_lfc{lfc_floor:.3f}_sq{score_quantile:.3f}_pv{pval_cutoff:.4f}"
         f"_mm{max_markers}_mfb{min_markers_before_fallback}"
         f"_msc{min_scrna_cells}"
         f"_wlfc{wrong_lfc_threshold:.3f}_wff{wrong_frac_floor:.3f}"
         f"_seed{classifier_random_state}")
    if _augmentation_enabled(scrna_reference, cancer):
        s += "_augthin" + "-".join(str(int(d)) for d in
                                   _augment_thin_depths(scrna_reference, cancer))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


# =============================================================================
# Shared-artifact paths
# =============================================================================
def panel_fingerprint(panel_genes) -> str:
    """SHA1 of the sorted panel, 12 hex chars."""
    return hashlib.sha1("|".join(sorted(panel_genes)).encode("utf-8")).hexdigest()[:12]


def shared_artifact_path(scrna_reference: str, panel_fp: str, annotation_col: str,
                         artifact: str, params_hash: str = "", ext: str = "pkl") -> str:
    """<cache>/_shared/{artifact}_{ref}_{panel}[_{subsample}]_{annot}[_{params}].{ext}"""
    parts = [artifact, scrna_reference, panel_fp]
    tag = subsample_tag(scrna_reference)
    if tag:
        parts.append(tag)
    parts.append(annotation_col)
    if params_hash:
        parts.append(params_hash)
    return os.path.join(shared_cache_dir(create=True), "_".join(parts) + f".{ext}")


def _reference_path(scrna_reference: str, panel_fp: str, annotation_col: str,
                    params_hash: str) -> str:
    return shared_artifact_path(scrna_reference, panel_fp, annotation_col,
                                "screference", params_hash, "pkl")


# =============================================================================
# The fixed scoring panel
# =============================================================================
_PANEL_FP_MEMO: dict[tuple[str, str, str], str] = {}


def _dataset_panel(cancer: str, scrna_reference: str, annotation_col: str):
    """(scrna_adata, panel, fingerprint): the sample's gene panel intersected
    with the scRNAseq reference, QC-filtered. Loads the scRNAseq reference."""
    scrna = load_scrna_adata(cancer=cancer, scrna_reference=scrna_reference)
    spatial_genes = np.asarray(io.load_tma(cancer).genes).astype(str)
    common = np.intersect1d(scrna.var_names.values, spatial_genes)
    panel = _apply_qc_gene_exclusions(set(common), cancer)
    fp = panel_fingerprint(panel)
    _PANEL_FP_MEMO[(cancer, scrna_reference, annotation_col)] = fp
    return scrna, panel, fp


def _dataset_panel_fingerprint(cancer: str, scrna_reference: str,
                               annotation_col: str) -> str:
    key = (cancer, scrna_reference, annotation_col)
    if key not in _PANEL_FP_MEMO:
        _dataset_panel(cancer, scrna_reference, annotation_col)
    return _PANEL_FP_MEMO[key]


# Per-sample record of its panel fingerprint, so a cache hit never has to load
# the scRNAseq reference -- and never picks up another sample's reference that
# merely shares the reference id and params (breast_merfish vs breast_cosmx).
def _panel_sidecar_path(cancer: str, scrna_reference: str, annotation_col: str) -> str:
    return os.path.join(shared_cache_dir(create=True),
                        f"panelfp_{cancer}_{scrna_reference}_{annotation_col}.txt")


def _read_panel_sidecar(cancer: str, scrna_reference: str,
                        annotation_col: str) -> Optional[str]:
    try:
        with open(_panel_sidecar_path(cancer, scrna_reference, annotation_col)) as fh:
            return fh.read().strip() or None
    except FileNotFoundError:
        return None


def _write_panel_sidecar(cancer: str, scrna_reference: str, annotation_col: str,
                         fp: str) -> None:
    path = _panel_sidecar_path(cancer, scrna_reference, annotation_col)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(fp + "\n")
    os.replace(tmp, path)


_REFERENCE_MEMO: dict[str, "scref.scRNAseqReference"] = {}


# Reference pickles are named by (reference id, panel, annotation, refh) -- not by
# sample. That is right when samples sharing a reference id share one atlas, but
# SPATCH loads a different atlas per tissue under one id: two tissues with equal
# panel fingerprints would collide on one pickle. Each pickle records the atlas
# it was built from, and a hit from a different atlas is an error.
def _atlas_key(cancer: str, scrna_reference: str) -> str:
    return f"spatch:{cancer.split('_')[0]}" if scrna_reference == "spatch" else scrna_reference


def _check_atlas(path: str, cancer: str, scrna_reference: str) -> None:
    try:
        with open(path + ".atlas") as fh:
            built_from = fh.read().strip()
    except FileNotFoundError:
        return                                   # pickles from before the record existed
    if built_from != _atlas_key(cancer, scrna_reference):
        raise RuntimeError(
            f"{os.path.basename(path)} was built from atlas {built_from!r}, but {cancer} "
            f"uses {_atlas_key(cancer, scrna_reference)!r}: two samples share a panel "
            f"fingerprint under a reference id whose atlas differs between them")


def _load_reference_memoized(path: str) -> "scref.scRNAseqReference":
    if path not in _REFERENCE_MEMO:
        _REFERENCE_MEMO[path] = scref.scRNAseqReference.load(path)
    return _REFERENCE_MEMO[path]


# =============================================================================
# Count-thinning augmented classifier
# =============================================================================
def _thin_counts_csr(X, depths, rng):
    """Multinomially thin each row of a counts matrix to depths[i] (rows already
    at or below their target are copied unchanged)."""
    from scipy.sparse import csr_matrix
    X = X.tocsr()
    rows, cols, vals = [], [], []
    indptr, indices, data = X.indptr, X.indices, X.data
    for i in range(X.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        gidx = indices[s:e]
        cnt = data[s:e].astype(float)
        tot = cnt.sum()
        d = int(depths[i])
        thinned = cnt if (tot <= d or tot <= 0) else rng.multinomial(d, cnt / tot).astype(float)
        nz = thinned > 0
        rows.extend([i] * int(nz.sum()))
        cols.extend(gidx[nz].tolist())
        vals.extend(thinned[nz].tolist())
    return csr_matrix((vals, (rows, cols)), shape=X.shape, dtype=np.int64)


def _build_augmented_classifier(scrna_adata, *, gene_universe, annotation_col,
                                min_cells_per_class, classifier_random_state,
                                thin_depths, n_jobs: int = 4):
    """Fit scref's CellTypeClassifier on the panel-restricted reference counts
    plus one count-thinned copy of every cell (same label). scref normalizes
    internally, so raw thinned counts are passed."""
    from anndata import AnnData
    from scipy.sparse import csr_matrix, issparse, vstack
    from scref.classifier import CellTypeClassifier
    from scref.preprocessing import counts_in_symbol_space

    counts = counts_in_symbol_space(scrna_adata)
    universe = list(map(str, gene_universe))
    uset = set(universe)
    counts = counts[:, [g for g in counts.var_names if g in uset]].copy()
    # Lay counts out on exactly the gene_universe axis (missing genes -> 0) so the
    # thinning depth is the depth the classifier's normalization sees.
    if list(counts.var_names) != universe:
        col = {g: i for i, g in enumerate(counts.var_names)}
        Xc = counts.X.tocsr() if issparse(counts.X) else csr_matrix(counts.X)
        full = np.zeros((counts.n_obs, len(universe)), dtype=np.int64)
        for j, g in enumerate(universe):
            if g in col:
                full[:, j] = np.asarray(Xc[:, col[g]].todense()).ravel().astype(np.int64)
        Xfull = csr_matrix(full)
    else:
        Xfull = (counts.X.tocsr() if issparse(counts.X)
                 else csr_matrix(counts.X)).astype(np.int64)

    labels = counts.obs[annotation_col].astype(str).values
    n = Xfull.shape[0]
    rng = np.random.default_rng(int(classifier_random_state))
    grid = np.asarray(thin_depths)
    depths = grid[rng.integers(0, len(grid), size=n)]
    X_thin = _thin_counts_csr(Xfull, depths, rng)

    ad_aug = AnnData(X=vstack([Xfull, X_thin]).tocsr(),
                     obs=pd.DataFrame({annotation_col: np.concatenate([labels, labels])}),
                     var=pd.DataFrame(index=pd.Index(universe, name=None)))
    ad_aug.var_names = universe
    print(f"[references] augmented classifier: {n:,} full-depth + {n:,} thinned cells "
          f"(depths={tuple(int(d) for d in grid)}, seed={classifier_random_state})",
          file=sys.stderr)
    return CellTypeClassifier.fit(
        ad_aug, annotation_col=annotation_col, genes=np.asarray(universe),
        min_cells_per_class=min_cells_per_class, cv=3, n_jobs=n_jobs,
        random_state=classifier_random_state, verbose=True)


# =============================================================================
# Entry point
# =============================================================================
def get_reference(
        cancer: str,
        *,
        scrna_reference: Optional[str] = None,
        annotation_col: str = ANNOTATION_COL,
        lfc_floor: float = DEFAULT_LFC_FLOOR,
        score_quantile: float = DEFAULT_SCORE_Q,
        max_markers: int = DEFAULT_MAX_MARKERS,
        pval_cutoff: float = 0.01,
        min_markers_before_fallback: int = 5,
        min_scrna_cells: int = 50,
        wrong_lfc_threshold: float = DEFAULT_WRONG_LFC,
        wrong_frac_floor: float = DEFAULT_WRONG_FRAC_FLOOR,
        classifier_random_state: int = CLASSIFIER_RANDOM_STATE,
        recompute_references: bool = False,
        recompute: bool = False,
) -> tuple["scref.scRNAseqReference", str]:
    """Load (or build and cache) the sample's scref reference; return it with refh.

    A cache hit is only ever taken at the path built from this sample's own
    panel fingerprint (memo or sidecar), never from another sample's pickle.
    Only `recompute_references` forces a rebuild; `recompute` (an analysis'
    result-cache flag, passed through by callers) deliberately does not.
    """
    scrna_reference = resolve_scrna_reference(cancer, scrna_reference)
    params_hash = _reference_params_hash(
        scrna_reference=scrna_reference, cancer=cancer, annotation_col=annotation_col,
        lfc_floor=lfc_floor, score_quantile=score_quantile, pval_cutoff=pval_cutoff,
        max_markers=max_markers, min_markers_before_fallback=min_markers_before_fallback,
        min_scrna_cells=min_scrna_cells, wrong_lfc_threshold=wrong_lfc_threshold,
        wrong_frac_floor=wrong_frac_floor, classifier_random_state=classifier_random_state)

    key = (cancer, scrna_reference, annotation_col)
    if not recompute_references:
        known_fp = _PANEL_FP_MEMO.get(key) or _read_panel_sidecar(*key)
        if known_fp is not None:
            path = _reference_path(scrna_reference, known_fp, annotation_col, params_hash)
            if os.path.isfile(path):
                _PANEL_FP_MEMO[key] = known_fp
                _check_atlas(path, cancer, scrna_reference)
                return _load_reference_memoized(path), params_hash
        panel_fp = _dataset_panel_fingerprint(*key)
        path = _reference_path(scrna_reference, panel_fp, annotation_col, params_hash)
        if os.path.isfile(path):
            _check_atlas(path, cancer, scrna_reference)
            _write_panel_sidecar(*key, panel_fp)
            return _load_reference_memoized(path), params_hash

    scrna_adata, panel, panel_fp = _dataset_panel(*key)
    path = _reference_path(scrna_reference, panel_fp, annotation_col, params_hash)
    print(f"[references] building {scrna_reference} reference for {cancer} "
          f"(panel={len(panel)} genes, refh={params_hash})", file=sys.stderr)

    augment = _augmentation_enabled(scrna_reference, cancer)
    ref = scref.scRNAseqReference.from_anndata(
        scrna_adata,
        annotation_col=annotation_col,
        panel_genes=panel,
        lfc_floor=lfc_floor,
        score_quantile=score_quantile,
        pval_cutoff=pval_cutoff,
        max_markers=max_markers,
        min_markers_before_fallback=min_markers_before_fallback,
        min_ref_cells=min_scrna_cells,
        wrong_lfc_threshold=wrong_lfc_threshold,
        frac_expr_in_target_floor=wrong_frac_floor,
        fit_classifier=not augment,
        min_cells_per_class=min_scrna_cells,
        classifier_random_state=classifier_random_state,
        store_pseudobulk=True,
        pseudobulk_min_cells=min_scrna_cells,
        verbose=True,
    )
    if augment:
        ref._classifier = _build_augmented_classifier(
            scrna_adata, gene_universe=ref.gene_universe, annotation_col=annotation_col,
            min_cells_per_class=min_scrna_cells,
            classifier_random_state=classifier_random_state,
            thin_depths=_augment_thin_depths(scrna_reference, cancer))

    ref.save(path)
    with open(path + ".atlas", "w") as fh:
        fh.write(_atlas_key(cancer, scrna_reference) + "\n")
    _REFERENCE_MEMO[path] = ref
    _write_panel_sidecar(*key, panel_fp)
    return ref, params_hash


def build_references(cancers: Optional[Iterable[str]] = None, *,
                     annotation_col: str = ANNOTATION_COL,
                     force_rebuild: bool = False) -> dict[str, str]:
    """Build (or confirm) the cached reference for every sample, so later
    analysis jobs only ever load. Samples sharing a reference and panel (the
    lung cohort on LuCA) resolve to one pickle; the rest are cache hits.
    Returns {cancer: error message} for any sample that failed."""
    failures, rebuilt = {}, set()
    for cancer in (reg.ALL_CANCERS if cancers is None else cancers):
        try:
            force = False
            if force_rebuild:  # rebuild each distinct (reference, panel) once
                ref_id = resolve_scrna_reference(cancer, None)
                ident = (ref_id, _dataset_panel_fingerprint(cancer, ref_id, annotation_col))
                force = ident not in rebuilt
                rebuilt.add(ident)
            _, refh = get_reference(cancer, annotation_col=annotation_col,
                                    recompute_references=force)
            print(f"[references] {cancer}: ok (refh={refh})", file=sys.stderr)
        except Exception as e:
            failures[cancer] = f"{type(e).__name__}: {e}"
            print(f"[references] {cancer}: FAILED {failures[cancer]}", file=sys.stderr)
    return failures
