"""Where the scRNAseq reference inputs live.

Every input has a name and a location under <deposit>/references.

Harmonized atlases are derived files. If one is provided as an input (the
`*_harmonized` names) it is read as-is; otherwise it is built from the raw
atlas into <output>/outputs/references/ on first use. Inputs are never written.
"""
from __future__ import annotations

import os

from ebbf_analysis.config import get_config

# name -> path relative to <deposit>/references
REFERENCE_FILES = {
    # SPATCH scRNAseq, one per tissue, plus the label maps
    "spatch_scrna_coad": "spatch/coad/scrna.h5ad",
    "spatch_scrna_hcc": "spatch/hcc/scrna.h5ad",
    "spatch_scrna_ov": "spatch/ov/scrna.h5ad",
    "spatch_cell_types": "spatch/cell_types.json",
    "spatch_harmonized_types": "spatch/harmonized_types.json",
    # Cervical scRNAseq for the public 10x samples
    "public_10x_scrna": "public_10x/cervical_scrna.h5ad",
    "public_10x_harmonized_types": "public_10x/harmonized_types.json",
    # LuCA lung atlas (the lung-cohort reference)
    "luca_raw": "luca/c1870f1f-ca36-4d96-b03b-7dc0e96d83ee.h5ad",
    "luca_harmonized": "luca/luca_harmonized_hgnc.h5ad",
    # Pancreas snRNAseq (pancreas_cosmx)
    "pancreas_raw": "pancreas/adult_snRNA_260601_RNA_counts.h5ad",
    # Breast atlas (breast_cosmx, breast_merfish)
    "breast_raw": "breast/0fbf6fa3-8463-46ab-bda8-9703848b58db.h5ad",
    "breast_harmonized": "breast/breast_harmonized_hgnc.h5ad",
    # ccRCC atlas (kidney_cosmx)
    "kidney_raw": "kidney/6602fa5a-d663-4fe0-8dc3-90191c3a013b.h5ad",
    "kidney_harmonized": "kidney/kidney_harmonized_hgnc.h5ad",
    # CRC atlas (colon_merfish)
    "colon_raw": "colon/3d1f3641-5755-47e2-b797-10317d33fe32.h5ad",
    "colon_harmonized": "colon/colon_harmonized_hgnc.h5ad",
}


def reference_file(name: str) -> str:
    """Path of a named reference input."""
    if name not in REFERENCE_FILES:
        raise KeyError(f"Unknown reference file {name!r}")
    return os.path.join(get_config().root("reference_root"), REFERENCE_FILES[name])


def provided_harmonized(atlas: str) -> str | None:
    """A harmonized atlas supplied as an input, if one exists."""
    if get_config().reference_root is None:
        return None
    path = reference_file(f"{atlas}_harmonized")
    return path if os.path.isfile(path) else None


def built_harmonized(atlas: str) -> str:
    """Where a harmonized atlas built by this package is written."""
    return os.path.join(get_config().root("output_root"), "references",
                        os.path.basename(REFERENCE_FILES[f"{atlas}_harmonized"]))
