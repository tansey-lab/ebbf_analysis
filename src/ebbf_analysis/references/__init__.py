"""scRNAseq references: atlases (which reference a sample uses, how it is
loaded) and build (the cached per-dataset scref reference and its refh)."""
from ebbf_analysis.references.atlases import (
    common_genes,
    default_scrna_reference,
    is_cohort_invariant_reference,
    load_scrna_adata,
    resolve_scrna_reference,
)
from ebbf_analysis.references.build import build_references, get_reference

__all__ = [
    "build_references",
    "common_genes",
    "default_scrna_reference",
    "get_reference",
    "is_cohort_invariant_reference",
    "load_scrna_adata",
    "resolve_scrna_reference",
]
