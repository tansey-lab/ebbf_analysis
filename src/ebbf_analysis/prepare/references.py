"""The scRNAseq references, set up in the deposit from their downloads.

    references/spatch/{coad,hcc,ov}/scrna.h5ad   SPATCH portal, as distributed
    references/spatch/{cell_types,harmonized_types}.json, public_10x/harmonized_types.json
                                                 the label maps (shipped with this package)
    references/public_10x/cervical_scrna.h5ad    built here: the 10x 9k cervical scFFPE
                                                 counts, labelled by CellConsensus
    references/<atlas>/<file>.h5ad               CELLxGENE and ESPACE atlases, as distributed

The atlases are harmonized on first use by ebbf_analysis.references.atlases; nothing here
changes their contents.
"""
from __future__ import annotations

import os
import shutil
from importlib import metadata, resources

from ebbf_analysis.prepare import PrepareError, find
from ebbf_analysis.references import files

CELLCONSENSUS_VERSION = "1.0.0"
CERVICAL_CANCER_TYPES = ["cervical_squamous_cell_carcinoma", "cervical_carcinoma"]
MAPS = {"spatch_cell_types": "spatch_cell_types.json",
        "spatch_harmonized_types": "spatch_harmonized_types.json",
        "public_10x_harmonized_types": "public_10x_harmonized_types.json"}
# Reference inputs taken as distributed: name in REFERENCE_FILES -> download subfolder.
AS_DISTRIBUTED = {"spatch_scrna_coad": "spatch/coad", "spatch_scrna_hcc": "spatch/hcc",
                  "spatch_scrna_ov": "spatch/ov", "breast_raw": "cellxgene",
                  "kidney_raw": "cellxgene", "colon_raw": "cellxgene", "luca_raw": "cellxgene",
                  "pancreas_raw": "espace"}


def _place(src: str, dst: str) -> None:
    """Hard-link `src` to `dst` when they share a filesystem, else copy it."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst + ".partial")
        os.replace(dst + ".partial", dst)


def cervical_reference(h5: str, out: str) -> str:
    """The cervical reference: raw counts of the 9k scFFPE dataset, with each cell's
    CellConsensus level-2 label (`cell_type`) and cervical SCC score (`tumor_score`).
    CellConsensus fits on a copy, since it normalizes the matrix it is given."""
    import scanpy as sc
    from cellconsensus import CellConsensus
    version = metadata.version("cellconsensus")
    if version != CELLCONSENSUS_VERSION:
        print(f"WARNING: cellconsensus {version}; the paper's labels came from "
              f"{CELLCONSENSUS_VERSION}")
    adata = sc.read_10x_h5(h5)
    cc = CellConsensus()
    cc.fit(adata.copy())
    scores = cc.predict_cancer(cancer_types=CERVICAL_CANCER_TYPES)
    adata.obs["cell_type"] = cc.predict(level=2).values
    adata.obs["tumor_score"] = scores["cervical_squamous_cell_carcinoma"].values
    os.makedirs(os.path.dirname(out), exist_ok=True)
    adata.write_h5ad(out + ".partial")
    os.replace(out + ".partial", out)
    return out


def prepare_references(downloads: str, log=print) -> list[str]:
    """Set up every reference input in the deposit; returns what could not be found."""
    missing = []
    for name, fname in MAPS.items():
        dst = files.reference_file(name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with resources.files("ebbf_analysis.references").joinpath("maps", fname).open() as fh:
            open(dst, "w").write(fh.read())
    for name, sub in AS_DISTRIBUTED.items():
        dst = files.reference_file(name)
        if os.path.isfile(dst):
            continue
        src = find(os.path.join(downloads, sub), os.path.basename(dst), required=False) \
            if os.path.isdir(os.path.join(downloads, sub)) else None
        if src is None:
            missing.append(f"{name}: {os.path.basename(dst)} under {os.path.join(downloads, sub)}")
            continue
        _place(src, dst)
        log(f"[references] {name} <- {src}")
    dst = files.reference_file("public_10x_scrna")
    if not os.path.isfile(dst):
        folder = os.path.join(downloads, "10x", "cervical_scrna")
        h5 = find(folder, "*filtered_feature_bc_matrix.h5", required=False) if os.path.isdir(folder) else None
        if h5 is None:
            missing.append(f"public_10x_scrna: the 9k cervical scFFPE matrix under {folder}")
        else:
            log(f"[references] public_10x_scrna: labelling {h5} with CellConsensus")
            cervical_reference(h5, dst)
    for m in missing:
        log(f"[references] MISSING {m}")
    return missing
