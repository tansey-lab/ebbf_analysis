"""Analysis cache layout.

Layout under <output>/cache (the deposit's cache/ unless another output folder is set):

    nuclear/{cancer}/
    mm_segmentation/{cancer}/
    proseg/{cancer}/
    new_segger/{cancer}/
    ebb_flow/{cancer}/{version}/
    ebb_flow_cross/{cancer}/{base_version}/from_{model_cancer}/
    scRNAseq/{cancer}/
    _shared/                      cohort-wide scRNAseq reference artifacts

Each cached quantity is a parquet named `{analysis}_{params suffix}.parquet`.
"""
from __future__ import annotations

import os
from typing import Optional

from ebbf_analysis import registry as reg
from ebbf_analysis.config import get_config

SHARED_CACHE_SUBDIR = "_shared"

_CACHE_SUBDIR = {
    reg.NUCLEAR: "nuclear",
    reg.MM_SEGMENTATION: "mm_segmentation",
    reg.PROSEG: "proseg",
    reg.SEGGER: "new_segger",
    reg.EBBF: "ebb_flow",
    reg.EBBF_CROSS: "ebb_flow_cross",
    reg.SCRNASEQ: "scRNAseq",
}


def cache_root() -> str:
    return get_config().root("cache_root")


def get_cache_folder(cancer: str, method: str, version: Optional[str] = None,
                     create: bool = False) -> str:
    """Cache folder for (cancer, method, version).

    For EBB&Flow (cross) `cancer` is the TARGET sample and `version` is
    '<base>/from_<model_cancer>', which nests naturally.
    """
    if method not in _CACHE_SUBDIR:
        raise ValueError(f"Unknown method: {method}")
    if method in reg.VERSIONED_METHODS and version is None:
        raise ValueError(f"version must be set for method = {method}")

    folder = os.path.join(cache_root(), _CACHE_SUBDIR[method], cancer)
    if method in reg.VERSIONED_METHODS:
        folder = os.path.join(folder, version)
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def params_to_suffix(params: dict) -> str:
    """Deterministic filename suffix: keys sorted, floats to three decimals
    with '.' -> 'p', everything else via str()."""
    parts = []
    for k, v in sorted(params.items()):
        if isinstance(v, float):
            parts.append(f"{k}{v:.3f}".replace(".", "p"))
        else:
            parts.append(f"{k}{v}")
    return "_".join(parts)


def cache_path(cancer: str, method: str, version: Optional[str],
               analysis: str, params: dict) -> str:
    """`{cache folder}/{analysis}_{suffix}.parquet` (version normalized first)."""
    folder = get_cache_folder(cancer, method, reg.normalize_version(method, version),
                              create=True)
    return os.path.join(folder, f"{analysis}_{params_to_suffix(params)}.parquet")


def scrna_cache_path(cancer: str, analysis: str, params: dict) -> str:
    """Cache path for per-cancer scRNAseq-reference quantities."""
    return cache_path(cancer, reg.SCRNASEQ, None, analysis, params)


def shared_cache_dir(create: bool = False) -> str:
    """Cohort-wide directory for shared scRNAseq reference artifacts."""
    folder = os.path.join(cache_root(), SHARED_CACHE_SUBDIR)
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def annotation_col_param(annotation_col: str) -> dict:
    """Cache-key fragment recording the annotation column."""
    return {"annot": annotation_col}
