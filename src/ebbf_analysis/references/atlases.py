"""scRNAseq references: which one each sample uses, and how each is loaded.

A reference is a cell-type-annotated scRNAseq atlas whose `harmonized_annotation`
column uses the shared harmonized vocabulary (Tumor, Epithelial, CD4T, CD8T,
NK, B, Plasma, Macrophage, Monocyte, DC, Neutrophil, Mast, Endothelial,
Fibroblast, SMC, ...). `load_scrna_adata(cancer)` returns it with raw counts in
.X, HGNC symbols as unique var_names, and the Unknown / Tprolif classes removed.

Large public atlases go through two deterministic steps:
  1. harmonize (once, cached on disk): map the atlas' own labels onto the
     harmonized vocabulary, drop unmapped cells, promote raw counts to .X, and
     re-key genes by HGNC symbol (dropping symbol-less and ambiguous genes);
  2. subsample (per process): cap each class at 8,000 cells under seed 0.
     LuCA, breast, kidney and colon balance each class across sequencing
     platforms / chemistries so per-class depth is not confounded with platform
     mix; LuCA also drops its non-UMI Smart-seq2 cells first.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from typing import Optional

import anndata
import numpy as np
import pandas as pd
import scanpy as sc

from ebbf_analysis import registry as reg
from ebbf_analysis.references import files

# =============================================================================
# Registry
# =============================================================================
SCRNA_REF_SPATCH = "spatch"
SCRNA_REF_LUCA = "luca"
SCRNA_REF_PUBLIC_10X = "public_10x"
SCRNA_REF_PANCREAS = "pancreas"
SCRNA_REF_BREAST = "breast"
SCRNA_REF_KIDNEY = "kidney"
SCRNA_REF_COLON = "colon"

# cohort_invariant: the reference's contents (and so its markers, wrong-genes
# and classifier) are identical for every applicable sample. Only LuCA.
_REFERENCES = {
    SCRNA_REF_SPATCH: {"applicable_datasets": ("spatch", "spatch_cosmx"),
                       "cohort_invariant": False},
    SCRNA_REF_LUCA: {"applicable_datasets": ("linghua",),
                     "cohort_invariant": True},
    SCRNA_REF_PUBLIC_10X: {"applicable_datasets": ("public_10x",),
                           "cohort_invariant": False},
    SCRNA_REF_PANCREAS: {"applicable_cancers": ("pancreas_cosmx",),
                         "cohort_invariant": False},
    SCRNA_REF_BREAST: {"applicable_cancers": ("breast_cosmx", "breast_merfish"),
                       "cohort_invariant": False},
    SCRNA_REF_KIDNEY: {"applicable_cancers": ("kidney_cosmx",),
                       "cohort_invariant": False},
    SCRNA_REF_COLON: {"applicable_cancers": ("colon_merfish",),
                      "cohort_invariant": False},
}

# Per-sample defaults for the tissue-mixed datasets (public CosMx / MERFISH),
# consulted before the per-dataset default.
_CANCER_DEFAULT_REFERENCE = {
    "pancreas_cosmx": SCRNA_REF_PANCREAS,
    "breast_cosmx": SCRNA_REF_BREAST,
    "breast_merfish": SCRNA_REF_BREAST,
    "kidney_cosmx": SCRNA_REF_KIDNEY,
    "colon_merfish": SCRNA_REF_COLON,
}
_DATASET_DEFAULT_REFERENCE = {
    "spatch": SCRNA_REF_SPATCH,
    "spatch_cosmx": SCRNA_REF_SPATCH,
    "linghua": SCRNA_REF_LUCA,
    "public_10x": SCRNA_REF_PUBLIC_10X,
}


def default_scrna_reference(cancer: str) -> str:
    if cancer in _CANCER_DEFAULT_REFERENCE:
        return _CANCER_DEFAULT_REFERENCE[cancer]
    dataset = reg.cancer2dataset(cancer)
    if dataset not in _DATASET_DEFAULT_REFERENCE:
        raise ValueError(f"No default scRNAseq reference for cancer={cancer!r} "
                         f"(dataset={dataset!r})")
    return _DATASET_DEFAULT_REFERENCE[dataset]


def resolve_scrna_reference(cancer: str, scrna_reference: Optional[str]) -> str:
    """`scrna_reference` as a canonical id (None -> the sample's default),
    raising if it does not apply to `cancer`."""
    if scrna_reference is None:
        return default_scrna_reference(cancer)
    if scrna_reference not in _REFERENCES:
        raise ValueError(f"Unknown scRNAseq reference {scrna_reference!r}; "
                         f"known: {sorted(_REFERENCES)}")
    meta = _REFERENCES[scrna_reference]
    if "applicable_cancers" in meta:
        ok = cancer in meta["applicable_cancers"]
    else:
        ok = reg.cancer2dataset(cancer) in meta["applicable_datasets"]
    if not ok:
        raise ValueError(f"scRNAseq reference {scrna_reference!r} is not "
                         f"applicable to cancer={cancer!r}")
    return scrna_reference


def is_cohort_invariant_reference(scrna_reference: str) -> bool:
    if scrna_reference not in _REFERENCES:
        raise ValueError(f"Unknown scRNAseq reference {scrna_reference!r}")
    return _REFERENCES[scrna_reference]["cohort_invariant"]


# =============================================================================
# Shared helpers
# =============================================================================
SUBSAMPLE_N_PER_CLASS = 8000
SUBSAMPLE_SEED = 0


def _log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", file=sys.stderr)


def _drop_duplicate_var_names(adata: anndata.AnnData) -> anndata.AnnData:
    """Drop every copy of any gene symbol that appears more than once: with
    possibly-normalized values we cannot tell which Ensembl id a duplicated
    symbol means, so none of them are kept."""
    if adata.var_names.is_unique:
        return adata
    dup_mask = np.asarray(adata.var_names.duplicated(keep=False))
    dup_genes = sorted(set(adata.var_names[dup_mask]))
    warnings.warn(f"Dropping {int(dup_mask.sum())} rows across {len(dup_genes)} "
                  f"ambiguous gene symbols from scRNAseq adata: {dup_genes}",
                  stacklevel=2)
    return adata[:, ~dup_mask].copy()


def _allocate_equal_per_stratum(avail: dict, quota: int) -> dict:
    """Split `quota` draws across strata as equally as possible.

    `avail` maps stratum -> cells available. Strata that cannot fill their
    share pass the deficit on, evenly, to strata with headroom; no stratum
    yields more than it has. Deterministic given `avail` (insertion order).
    """
    take = {s: 0 for s in avail}
    remaining = dict(avail)
    need = min(int(quota), int(sum(avail.values())))
    active = {s for s, n in remaining.items() if n > 0}
    while need > 0 and active:
        share = need // len(active)
        if share == 0:
            # Fewer units left than strata: give them to the strata with the
            # most headroom (stable order).
            for s in sorted(active, key=lambda s: (remaining[s], s), reverse=True)[:need]:
                take[s] += 1
                remaining[s] -= 1
                need -= 1
            break
        for s in list(active):
            d = min(share, remaining[s])
            take[s] += d
            remaining[s] -= d
            need -= d
            if remaining[s] == 0:
                active.discard(s)
    return take


def _stratified_subsample(adata: anndata.AnnData, strat_key: str,
                          n_per_class: int, seed: int) -> anndata.AnnData:
    """Cap each harmonized class at `n_per_class`, drawn equally across the
    values of `strat_key` (cap + redistribute, no replacement)."""
    if strat_key not in adata.obs.columns:
        raise KeyError(f"stratify key {strat_key!r} not in obs: {list(adata.obs.columns)}")
    rng = np.random.default_rng(seed)
    cls_arr = adata.obs["harmonized_annotation"].astype(str).values
    strat_arr = adata.obs[strat_key].astype(str).values
    keep_chunks = []
    for cls in np.unique(cls_arr):
        cls_pos = np.where(cls_arr == cls)[0]
        cls_strata = strat_arr[cls_pos]
        avail = {s: int((cls_strata == s).sum()) for s in np.unique(cls_strata)}
        for s, ntake in _allocate_equal_per_stratum(avail, n_per_class).items():
            if ntake > 0:
                pool = cls_pos[cls_strata == s]
                keep_chunks.append(rng.choice(pool, size=ntake, replace=False))
    return adata[np.sort(np.concatenate(keep_chunks))].copy()


def _subsample_per_class(adata: anndata.AnnData, class_col: str,
                         n_per_class: int, seed: int) -> anndata.AnnData:
    """Uniform per-class cap, no replacement, deterministic under `seed`."""
    rng = np.random.default_rng(seed)
    cls = adata.obs[class_col].astype(str).values
    keep_chunks = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        if len(idx) > n_per_class:
            idx = rng.choice(idx, size=n_per_class, replace=False)
        keep_chunks.append(idx)
    return adata[np.sort(np.concatenate(keep_chunks))].copy()


def _require(df: pd.DataFrame, cols, where: str) -> None:
    for col in cols:
        if col not in df.columns:
            raise KeyError(f"Expected {where} column {col!r}; found {list(df.columns)}")


def _keep_primary(adata: anndata.AnnData, tag: str) -> anndata.AnnData:
    """Drop meta-atlas duplicates (is_primary_data == False), if annotated."""
    if "is_primary_data" not in adata.obs.columns:
        return adata
    prim = adata.obs["is_primary_data"].astype(bool).values
    if (~prim).any():
        _log(tag, f"dropping {int((~prim).sum()):,} of {adata.n_obs:,} "
                  f"is_primary_data=False (meta-atlas dupes)")
        return adata[prim].copy()
    return adata


def _drop_unlabeled(adata: anndata.AnnData, source_col: str, tag: str) -> anndata.AnnData:
    mask = adata.obs["harmonized_annotation"].notna().values
    if (~mask).any():
        dropped = adata.obs.loc[~mask, source_col].astype(str).value_counts().to_dict()
        _log(tag, f"dropping {int((~mask).sum()):,} cells with no harmonized label: {dropped}")
    return adata[mask].copy()


def _cellxgene_to_counts_by_symbol(adata: anndata.AnnData, keep_obs: list[str],
                                   symbol_col: str, tag: str) -> anndata.AnnData:
    """CellxGene layout -> raw counts in .X keyed by HGNC symbol: counts from
    .raw.X, var_names from var[symbol_col], symbol-less and ambiguous genes
    dropped, harmonized label mirrored into major/coarse_annotation."""
    if adata.raw is not None:
        counts = adata.raw.X
        if counts.shape[1] != adata.n_vars:
            raise ValueError(f"[{tag}] raw ({counts.shape[1]}) and main "
                             f"({adata.n_vars}) var axes differ")
    else:
        counts = adata.X
    new = anndata.AnnData(X=counts, obs=adata.obs[keep_obs].copy())
    new.var_names = adata.var[symbol_col].astype(str).values
    new.var.index.name = None
    new.obs["harmonized_annotation"] = new.obs["harmonized_annotation"].astype("category")
    new.obs["major_annotation"] = new.obs["harmonized_annotation"]
    new.obs["coarse_annotation"] = new.obs["harmonized_annotation"]

    sym = pd.Index(new.var_names.astype(str))
    valid = np.asarray((sym != "") & (sym.str.lower() != "nan"))
    if (~valid).any():
        _log(tag, f"dropping {int((~valid).sum()):,} genes with no HGNC symbol")
        new = new[:, valid].copy()
    if not new.var_names.is_unique:
        dup = np.asarray(new.var_names.duplicated(keep=False))
        _log(tag, f"dropping {int(dup.sum()):,} rows across ambiguous HGNC symbols")
        new = new[:, ~dup].copy()
    vc = new.obs["harmonized_annotation"].value_counts()
    _log(tag, f"kept {new.n_obs:,} cells across {vc.shape[0]} classes; "
              f"{new.n_vars:,} HGNC symbols")
    return new


# =============================================================================
# LuCA (the lung-cohort reference)
# =============================================================================
LUCA_CELL_TYPE_COL = "cell_type_tumor"
LUCA_COUNTS_LAYER = "count"
LUCA_GENE_SYMBOL_COL = "feature_name"
LUCA_STRATIFY_KEY = "platform"
LUCA_DROP_PLATFORMS = ("Smart-seq2",)  # read-count, not UMI: never mixed with UMI data

_LUCA_TO_HARMONIZED = {
    'B cell': 'B', 'B cell dividing': 'B',
    'Plasma cell': 'Plasma', 'Plasma cell dividing': 'Plasma',
    'T cell CD4': 'CD4T', 'T cell regulatory': 'CD4T',
    'T cell CD8 activated': 'CD8T', 'T cell CD8 effector memory': 'CD8T',
    'T cell CD8 naive': 'CD8T', 'T cell CD8 terminally exhausted': 'CD8T',
    'T cell NK-like': 'CD8T',
    'T cell CD4 dividing': 'Tprolif', 'T cell CD8 dividing': 'Tprolif',
    'NK cell': 'NK', 'NK cell dividing': 'NK',
    'Monocyte classical': 'Monocyte', 'Monocyte non-classical': 'Monocyte',
    'Macrophage': 'Macrophage', 'Macrophage alveolar': 'Macrophage',
    'Neutrophils': 'Neutrophil',
    'Mast cell': 'Mast',
    'DC mature': 'DC', 'cDC1': 'DC', 'cDC2': 'DC', 'pDC': 'DC',
    'Fibroblast adventitial': 'Fibroblast', 'Fibroblast alveolar': 'Fibroblast',
    'Fibroblast peribronchial': 'Fibroblast',
    'Smooth muscle cell': 'SMC', 'Pericyte': 'SMC',
    'Endothelial cell arterial': 'Endothelial',
    'Endothelial cell capillary': 'Endothelial',
    'Endothelial cell lymphatic': 'Endothelial',
    'Endothelial cell venous': 'Endothelial',
    'Alveolar cell type 1': 'Epithelial', 'Alveolar cell type 2': 'Epithelial',
    'Ciliated': 'Epithelial', 'Club': 'Epithelial',
    'transitional club/AT2': 'Epithelial',
    'Tumor cells LUAD': 'Tumor', 'Tumor cells LUAD EMT': 'Tumor',
    'Tumor cells LUAD MSLN': 'Tumor', 'Tumor cells LUAD NE': 'Tumor',
    'Tumor cells LUAD mitotic': 'Tumor',
}


def _harmonize_luca(adata: anndata.AnnData) -> anndata.AnnData:
    """Map cell_type_tumor onto the harmonized vocabulary (unmapped types --
    LUSC / NSCLC mixed / dividing myeloid / mesothelial -- are dropped), promote
    the raw-count layer to .X, and re-key genes by HGNC symbol. Keeps all obs
    columns (the subsample needs `platform`)."""
    tag = "harmonize luca"
    _require(adata.obs, [LUCA_CELL_TYPE_COL], "obs")
    if LUCA_COUNTS_LAYER not in adata.layers:
        raise KeyError(f"Expected layer {LUCA_COUNTS_LAYER!r}; found {list(adata.layers)}")
    adata.obs["harmonized_annotation"] = (
        adata.obs[LUCA_CELL_TYPE_COL].astype(str).map(_LUCA_TO_HARMONIZED))
    adata = _drop_unlabeled(adata, LUCA_CELL_TYPE_COL, tag)
    adata.obs["harmonized_annotation"] = adata.obs["harmonized_annotation"].astype("category")
    adata.obs["major_annotation"] = adata.obs["harmonized_annotation"]
    adata.obs["coarse_annotation"] = adata.obs["harmonized_annotation"]

    adata.X = adata.layers[LUCA_COUNTS_LAYER]
    # Delete only named layers: on anndata >= 0.13 layers.keys() also yields
    # None, the slot holding X itself.
    for k in [k for k in adata.layers.keys() if k is not None]:
        del adata.layers[k]
    if adata.X is None:
        raise RuntimeError("LuCA harmonization lost its count matrix")

    _require(adata.var, [LUCA_GENE_SYMBOL_COL], "var")
    sym = adata.var[LUCA_GENE_SYMBOL_COL].astype(str)
    valid = sym.notna() & (sym != "") & (sym.str.lower() != "nan")
    if (~valid).any():
        _log(tag, f"dropping {int((~valid).sum()):,} genes with no HGNC symbol")
    adata = adata[:, valid.values].copy()
    new_var = adata.var.copy()
    new_var.index = adata.var[LUCA_GENE_SYMBOL_COL].astype(str).values
    new_var.index.name = None
    adata.var = new_var
    if not adata.var_names.is_unique:
        dup = np.asarray(adata.var_names.duplicated(keep=False))
        _log(tag, f"dropping {int(dup.sum()):,} rows across ambiguous HGNC symbols")
        adata = adata[:, ~dup].copy()
    _log(tag, f"kept {adata.n_obs:,} cells; {adata.n_vars:,} HGNC symbols")
    return adata


def _subsample_luca(adata: anndata.AnnData) -> anndata.AnnData:
    if LUCA_STRATIFY_KEY not in adata.obs.columns:
        raise KeyError(f"LuCA has no {LUCA_STRATIFY_KEY!r} column: {list(adata.obs.columns)}")
    drop = adata.obs[LUCA_STRATIFY_KEY].astype(str).isin(set(LUCA_DROP_PLATFORMS)).values
    if drop.any():
        _log("subsample luca", f"dropping {int(drop.sum()):,} non-UMI cells from "
                               f"{tuple(LUCA_DROP_PLATFORMS)}")
        adata = adata[~drop].copy()
    return _stratified_subsample(adata, LUCA_STRATIFY_KEY,
                                 SUBSAMPLE_N_PER_CLASS, SUBSAMPLE_SEED)


# =============================================================================
# Breast atlas (breast_cosmx, breast_merfish)
# =============================================================================
BREAST_CELL_TYPE_COL = "cell_type"
BREAST_GENE_SYMBOL_COL = "feature_name"
BREAST_STRATIFY_KEY = "assay"

# None = deliberately dropped (no recoverable lineage).
BREAST_CELLTYPE_MAP = {
    'malignant cell': 'Tumor',
    'cycling T cell': 'Tprolif',
    'effector memory CD4-positive, alpha-beta T cell': 'CD4T',
    'effector memory CD8-positive, alpha-beta T cell': 'CD8T',
    'CD4-positive helper T cell': 'CD4T',
    'T follicular helper cell': 'CD4T',
    'CD4-positive, CD25-positive, CCR4-positive, alpha-beta regulatory T cell': 'CD4T',
    'CD8-positive, alpha-beta regulatory T cell': 'CD8T',
    'exhausted T cell': None,
    'naive T cell': None,
    'natural killer cell': 'NK',
    'memory B cell': 'B',
    'IgG plasma cell': 'Plasma',
    'macrophage': 'Macrophage',
    'cycling macrophage': 'Macrophage',
    'conventional dendritic cell': 'DC',
    'myeloid dendritic cell': 'DC',
    'plasmacytoid dendritic cell': 'DC',
    'mast cell': 'Mast',
    'endothelial cell': 'Endothelial',
    'vein endothelial cell': 'Endothelial',
    'endothelial cell of artery': 'Endothelial',
    'endothelial cell of vascular tree': 'Endothelial',
    'capillary endothelial cell': 'Endothelial',
    'fibroblast': 'Fibroblast',
    'myofibroblast cell': 'Fibroblast',
    'cycling stromal cell': None,
    'vascular associated smooth muscle cell': 'SMC',
    'pericyte': 'SMC',
}


def _harmonize_breast(adata: anndata.AnnData) -> anndata.AnnData:
    tag = "harmonize breast"
    _require(adata.obs, [BREAST_CELL_TYPE_COL, BREAST_STRATIFY_KEY], "obs")
    _require(adata.var, [BREAST_GENE_SYMBOL_COL], "var")
    adata = _keep_primary(adata, tag)
    adata.obs["harmonized_annotation"] = (
        adata.obs[BREAST_CELL_TYPE_COL].astype(str).map(BREAST_CELLTYPE_MAP))
    adata = _drop_unlabeled(adata, BREAST_CELL_TYPE_COL, tag)
    return _cellxgene_to_counts_by_symbol(
        adata, ["harmonized_annotation", BREAST_STRATIFY_KEY], BREAST_GENE_SYMBOL_COL, tag)


# =============================================================================
# ccRCC atlas (kidney_cosmx)
# =============================================================================
# Harmonized from the author clusters (the CellxGene cell_type column fuses
# malignant cells with TAMs), restricted to the kidney arm (blood and lymph node
# are off-domain for a kidney TMA).
KIDNEY_CELL_TYPE_COL = "author_cluster_name"
KIDNEY_GENE_SYMBOL_COL = "feature_name"
KIDNEY_TISSUE_COL = "tissue"
KIDNEY_KEEP_TISSUE = "kidney"
KIDNEY_STRATIFY_KEY = "assay"

KIDNEY_CELLTYPE_MAP = {
    'CD45- ccRCC CA9+': 'Tumor',
    'CD45- PAX8+ renal epithelium': 'Epithelial',
    'CD8A+ Exhausted': 'CD8T',
    'CD8A+ Tissue-resident': 'CD8T',
    'CD8A+ NK-like': 'CD8T',
    'CD8A+ Exhausted IEG': 'CD8T',
    'CD4+ Naive': 'CD4T',
    'CD4+ Activated IEG': 'CD4T',
    'CD4+ Treg': 'CD4T',
    'CD4+ Effector': 'CD4T',
    'CD8A+ Proliferating': 'Tprolif',
    'CD4+ Proliferating': 'Tprolif',
    'Conventional NK': 'NK',
    'NK HSP+': 'NK',
    'TAM HLAhi': 'Macrophage',
    'TAM HLAint': 'Macrophage',
    'TAM ISGint': 'Macrophage',
    'TAM ISGhi': 'Macrophage',
    'CD14+ Monocyte': 'Monocyte',
    'CD14+/CD16+ Monocyte': 'Monocyte',
    'cDC2': 'DC',
    'cDC1': 'DC',
    'pDC': 'DC',
    'Mast': 'Mast',
    'B cell': 'B',
    'CD45- Vascular Endothelium': 'Endothelial',
    'CD45- Myofibroblast': 'Fibroblast',
    'Ambiguous': None,
    'TAM/TCR (Ambiguos)': None,
    'Ambiguous/Dead': None,
    'Megakaryocyte': None,
}


def _harmonize_kidney(adata: anndata.AnnData) -> anndata.AnnData:
    tag = "harmonize kidney"
    _require(adata.obs, [KIDNEY_CELL_TYPE_COL, KIDNEY_TISSUE_COL], "obs")
    _require(adata.var, [KIDNEY_GENE_SYMBOL_COL], "var")
    keep = adata.obs[KIDNEY_TISSUE_COL].astype(str).values == KIDNEY_KEEP_TISSUE
    if (~keep).any():
        _log(tag, f"dropping {int((~keep).sum()):,} of {adata.n_obs:,} cells "
                  f"outside {KIDNEY_TISSUE_COL}=={KIDNEY_KEEP_TISSUE!r}")
    adata = adata[keep].copy()
    adata = _keep_primary(adata, tag)
    unmapped = set(adata.obs[KIDNEY_CELL_TYPE_COL].astype(str).unique()) - set(KIDNEY_CELLTYPE_MAP)
    if unmapped:
        raise ValueError(f"[{tag}] author clusters missing from KIDNEY_CELLTYPE_MAP: "
                         f"{sorted(unmapped)}")
    adata.obs["harmonized_annotation"] = (
        adata.obs[KIDNEY_CELL_TYPE_COL].astype(str).map(KIDNEY_CELLTYPE_MAP))
    adata = _drop_unlabeled(adata, KIDNEY_CELL_TYPE_COL, tag)
    return _cellxgene_to_counts_by_symbol(
        adata, ["harmonized_annotation", KIDNEY_STRATIFY_KEY], KIDNEY_GENE_SYMBOL_COL, tag)


# =============================================================================
# CRC atlas (colon_merfish)
# =============================================================================
# Base labels from ClusterMidway (separates malignant from normal epithelium);
# the four cycling-T ClusterFull clusters are then overridden to Tprolif.
COLON_MIDWAY_COL = "ClusterMidway"
COLON_PROLIF_COL = "ClusterFull"
COLON_GENE_SYMBOL_COL = "feature_name"
COLON_STRATIFY_KEY = "assay"

COLON_MIDWAY_MAP = {
    'EpiT': 'Tumor',
    'Epi': 'Epithelial',
    'TCD4': 'CD4T',
    'TCD8': 'CD8T',
    'NK': 'NK',
    'B': 'B',
    'Plasma': 'Plasma',
    'Macro': 'Macrophage',
    'Mono': 'Monocyte',
    'DC': 'DC',
    'Granulo': 'Neutrophil',
    'Mast': 'Mast',
    'Endo': 'Endothelial',
    'Fibro': 'Fibroblast',
    'SmoothMuscle': 'SMC',
    'Peri': 'SMC',
    'Tgd': None,
    'TZBTB16': None,
    'ILC': None,
    'Schwann': None,
}

COLON_PROLIF_FULL = {
    'cTNI09 (CD4+ Treg prolif)',
    'cTNI16 (CD8+ CXCL13+ prolif)',
    'cTNI19 (gd-like T prolif)',
    'cTNI21 (PLZF+ T prolif)',
}


def _harmonize_colon(adata: anndata.AnnData) -> anndata.AnnData:
    tag = "harmonize colon"
    _require(adata.obs, [COLON_MIDWAY_COL, COLON_PROLIF_COL, COLON_STRATIFY_KEY], "obs")
    _require(adata.var, [COLON_GENE_SYMBOL_COL], "var")
    adata = _keep_primary(adata, tag)
    unmapped = set(adata.obs[COLON_MIDWAY_COL].astype(str).unique()) - set(COLON_MIDWAY_MAP)
    if unmapped:
        raise ValueError(f"[{tag}] ClusterMidway groups missing from COLON_MIDWAY_MAP: "
                         f"{sorted(unmapped)}")
    missing = COLON_PROLIF_FULL - set(adata.obs[COLON_PROLIF_COL].astype(str).unique())
    if missing:
        raise ValueError(f"[{tag}] COLON_PROLIF_FULL names not in {COLON_PROLIF_COL}: "
                         f"{sorted(missing)}")
    ha = (adata.obs[COLON_MIDWAY_COL].astype(str).map(COLON_MIDWAY_MAP)
          .astype("object").to_numpy(copy=True))
    ha[adata.obs[COLON_PROLIF_COL].astype(str).isin(COLON_PROLIF_FULL).to_numpy()] = "Tprolif"
    adata.obs["harmonized_annotation"] = ha
    adata = _drop_unlabeled(adata, COLON_MIDWAY_COL, tag)
    return _cellxgene_to_counts_by_symbol(
        adata, ["harmonized_annotation", COLON_STRATIFY_KEY], COLON_GENE_SYMBOL_COL, tag)


# =============================================================================
# Pancreas snRNAseq (pancreas_cosmx): counts already in .X, symbols already
# var_names, single study -- only unlabeled cells are dropped before the cap.
# =============================================================================
PANCREAS_CELL_TYPE_COL = "cell_type_coarse"


def _load_pancreas(adata: anndata.AnnData) -> anndata.AnnData:
    _require(adata.obs, [PANCREAS_CELL_TYPE_COL], "obs")
    raw = adata.obs[PANCREAS_CELL_TYPE_COL]
    keep = raw.notna().values & (raw.astype(str).values != "nan")
    if (~keep).any():
        _log("load pancreas", f"dropping {int((~keep).sum()):,} of {adata.n_obs:,} "
                              f"cells with null {PANCREAS_CELL_TYPE_COL}")
    adata = adata[keep].copy()
    adata.obs["harmonized_annotation"] = (
        adata.obs[PANCREAS_CELL_TYPE_COL].astype(str).astype("category"))
    return _subsample_per_class(adata, "harmonized_annotation",
                                SUBSAMPLE_N_PER_CLASS, SUBSAMPLE_SEED)


# =============================================================================
# Harmonized atlases on disk
# =============================================================================
_HARMONIZERS = {
    "luca": _harmonize_luca,
    "breast": _harmonize_breast,
    "kidney": _harmonize_kidney,
    "colon": _harmonize_colon,
}


def harmonized_atlas(atlas: str, force: bool = False) -> str:
    """Path to the harmonized `atlas` h5ad: a provided copy if there is one,
    otherwise built from the raw atlas into <output>/outputs/references/."""
    if not force:
        provided = files.provided_harmonized(atlas)
        if provided is not None:
            return provided
    out = files.built_harmonized(atlas)
    if force or not os.path.isfile(out):
        raw = files.reference_file(f"{atlas}_raw")
        _log(f"harmonize {atlas}", f"building from {raw}")
        adata = _HARMONIZERS[atlas](sc.read_h5ad(raw))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + ".tmp"
        adata.write_h5ad(tmp, compression="gzip")
        os.replace(tmp, out)
        _log(f"harmonize {atlas}", f"wrote {out}")
    return out


# =============================================================================
# Loaders
# =============================================================================
# Subsampled atlases are built once per process and handed out as copies.
_SUBSAMPLED: dict[str, anndata.AnnData] = {}


def _subsampled(atlas: str) -> anndata.AnnData:
    if atlas not in _SUBSAMPLED:
        if atlas == "pancreas":
            sub = _load_pancreas(sc.read_h5ad(files.reference_file("pancreas_raw")))
        else:
            adata = sc.read_h5ad(harmonized_atlas(atlas))
            if atlas == "luca":
                sub = _subsample_luca(adata)
            else:
                key = {"breast": BREAST_STRATIFY_KEY, "kidney": KIDNEY_STRATIFY_KEY,
                       "colon": COLON_STRATIFY_KEY}[atlas]
                sub = _stratified_subsample(adata, key, SUBSAMPLE_N_PER_CLASS, SUBSAMPLE_SEED)
        _log(f"load {atlas}", f"{sub.n_obs:,} cells after the per-class cap "
                              f"({SUBSAMPLE_N_PER_CLASS:,}/class, seed {SUBSAMPLE_SEED})")
        _SUBSAMPLED[atlas] = sub
    return _SUBSAMPLED[atlas].copy()


def _load_spatch(cancer: str) -> anndata.AnnData:
    tissue = cancer.split("_")[0]
    scrna = sc.read_h5ad(files.reference_file(f"spatch_scrna_{tissue}"))
    with open(files.reference_file("spatch_harmonized_types")) as fh:
        harmonized_types = json.load(fh)
    scrna.obs["harmonized_annotation"] = scrna.obs["major_annotation"].map(harmonized_types)
    scrna.obs["major_annotation"] = scrna.obs["major_annotation"].cat.rename_categories(
        {"Epithelial": "Tumor", "Hepatocyte": "Tumor"})
    with open(files.reference_file("spatch_cell_types")) as fh:
        coarse_types = json.load(fh)
    coarse_types["Tumor"] = "Tumor"
    coarse_types["Tprolif"] = "Cycling cell"
    scrna.obs["coarse_annotation"] = scrna.obs["major_annotation"].map(coarse_types)
    return scrna


def _load_public_10x(cancer: str) -> anndata.AnnData:
    scrna = sc.read_h5ad(files.reference_file("public_10x_scrna"))
    with open(files.reference_file("public_10x_harmonized_types")) as fh:
        harmonized_types = json.load(fh)
    scrna.obs["harmonized_annotation"] = scrna.obs["cell_type"].map(harmonized_types)
    scrna.obs["major_annotation"] = scrna.obs["cell_type"]
    return scrna


_LOADERS = {
    SCRNA_REF_SPATCH: _load_spatch,
    SCRNA_REF_PUBLIC_10X: _load_public_10x,
    SCRNA_REF_LUCA: lambda cancer: _subsampled("luca"),
    SCRNA_REF_PANCREAS: lambda cancer: _subsampled("pancreas"),
    SCRNA_REF_BREAST: lambda cancer: _subsampled("breast"),
    SCRNA_REF_KIDNEY: lambda cancer: _subsampled("kidney"),
    SCRNA_REF_COLON: lambda cancer: _subsampled("colon"),
}

PROBLEMATIC_TYPES = ("Unknown", "Tprolif")


def load_scrna_adata(cancer: str, drop_problematic: bool = True,
                     scrna_reference: Optional[str] = None) -> anndata.AnnData:
    """The scRNAseq reference for `cancer` (default: the sample's own).

    Returns raw counts with `obs.harmonized_annotation` and unique HGNC
    var_names. With `drop_problematic`, Unknown (a sink class) and Tprolif
    (whose cycling signature dominates the classifier) cells are removed.
    """
    ref = resolve_scrna_reference(cancer, scrna_reference)
    scrna = _LOADERS[ref](cancer)
    if drop_problematic:
        scrna = scrna[~scrna.obs["harmonized_annotation"].isin(list(PROBLEMATIC_TYPES))].copy()
    return _drop_duplicate_var_names(scrna)


def common_genes(scrna_adata: anndata.AnnData, spatial_adata: anndata.AnnData) -> np.ndarray:
    """Genes present in both the scRNAseq reference and a spatial adata (sorted)."""
    return np.intersect1d(scrna_adata.var_names.values, spatial_adata.var_names.values)


def subsample_tag(scrna_reference: str) -> str:
    """Subsampling policy tag folded into shared-artifact filenames. Only LuCA's
    tag is non-empty (it is the only cohort-shared reference)."""
    if scrna_reference != SCRNA_REF_LUCA:
        return ""
    tag = f"sub{SUBSAMPLE_N_PER_CLASS}seed{SUBSAMPLE_SEED}strat{LUCA_STRATIFY_KEY}"
    return tag + "drop" + "-".join(sorted(LUCA_DROP_PLATFORMS))
