"""Stage 0: the public inputs, rebuilt from the original downloads.

Every public sample's bundle (data/<dataset>/<sample>/: spatialdata.zarr, tma_shapes.parquet,
tma.npz), the scRNAseq references and the Proseg and Segger runs can be rebuilt from the
datasets as their providers distribute them. docs/PUBLIC_DATA.md lists the downloads and
where to put them; in short, one folder per source under a downloads root:

    <downloads>/spatch/{coad,hcc,ov}/        SPATCH portal: xenium/, cosmx/, scrna.h5ad
    <downloads>/10x/cervical_xenium/          Xenium Prime 5K cervical cancer outs (unzipped)
    <downloads>/10x/cervical_atera/           Atera cervical cancer outs (unzipped)
    <downloads>/10x/cervical_scrna/           the 9k cervical scFFPE filtered matrix (.h5)
    <downloads>/bruker/{breast,kidney,pancreas}/   CosMx WTx flat files
    <downloads>/vizgen/breast/region_R1..R5/, <downloads>/vizgen/colon/   MERFISH 2.0
    <downloads>/cellxgene/, <downloads>/espace/    scRNAseq atlases

Files are found by name anywhere under a sample's folder, so the providers' own
subfolders can be kept. `ebbf-analysis prepare-sample` writes a bundle into the deposit,
`prepare-references` the references, `prepare-baselines` the Proseg and Segger run table,
and `compare-inputs` checks a rebuilt bundle against another deposit.

The lung cohort is not public; its bundles come with the deposit.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    platform: str        # xenium | cosmx_labels | cosmx | merfish
    folder: str          # under <downloads>
    box_width: float     # side of the training boxes tiled over the sample's regions (um)


SOURCES = {
    "coad": Source("xenium", "spatch/coad", 400),
    "hcc": Source("xenium", "spatch/hcc", 400),
    "ov": Source("xenium", "spatch/ov", 400),
    "coad_cosmx": Source("cosmx_labels", "spatch/coad", 196),
    "hcc_cosmx": Source("cosmx_labels", "spatch/hcc", 196),
    "ov_cosmx": Source("cosmx_labels", "spatch/ov", 196),
    "cervical_xenium": Source("xenium", "10x/cervical_xenium", 400),
    "cervical_atera": Source("xenium", "10x/cervical_atera", 400),
    "breast_cosmx": Source("cosmx", "bruker/breast", 196),
    "kidney_cosmx": Source("cosmx", "bruker/kidney", 196),
    "pancreas_cosmx": Source("cosmx", "bruker/pancreas", 196),
    "breast_merfish": Source("merfish", "vizgen/breast", 400),
    "colon_merfish": Source("merfish", "vizgen/colon", 400),
}
# The SPATCH portal holds both platforms of a tissue in one folder.
SUBFOLDER = {"xenium": "xenium", "cosmx_labels": "cosmx"}
# Bundles that also carry the sample's morphology images (qualitative panels).
MORPHOLOGY = {"cervical_atera"}


class PrepareError(RuntimeError):
    pass


def sample_folder(sample: str, downloads: str) -> str:
    src = SOURCES[sample]
    folder = os.path.join(downloads, src.folder)
    if src.folder.startswith("spatch/"):
        folder = os.path.join(folder, SUBFOLDER[src.platform])
    if not os.path.isdir(folder):
        raise PrepareError(f"{sample}: no download folder {folder} (see docs/PUBLIC_DATA.md)")
    return folder


def find(folder: str, pattern: str, kind: str = "file", required: bool = True):
    """The one file (or folder) named like `pattern` anywhere under `folder`."""
    hits = [p for p in glob.glob(os.path.join(folder, "**", pattern), recursive=True)
            if (os.path.isdir(p) if kind == "dir" else os.path.isfile(p))]
    hits = [p for p in hits if "/._" not in p and "__MACOSX" not in p]
    if len(hits) == 1:
        return hits[0]
    if not hits and not required:
        return None
    raise PrepareError(f"expected one {kind} named {pattern!r} under {folder}, found "
                       f"{len(hits)}{': ' + ', '.join(sorted(hits)[:5]) if hits else ''}")
