"""The Proseg and Segger runs on the public samples (stage 0).

`ebbf-analysis prepare-baselines` writes one row per sample with each method's input and
output; scripts/pipeline/0_baselines.sh submits the runs. Both methods run with their
defaults, in their platform's input mode:

    Proseg 3.1.0   proseg --{xenium,cosmx,merscope} <transcripts> --output-path results/proseg/<sample>/
    Segger 0.1.0   segger segment -i <folder> -o results/new_segger/<sample>/
                   (--prediction-mode cell on MERFISH 2.0)

Segger did not complete on breast_cosmx (memory), so it has no Segger run.
"""
from __future__ import annotations

import os

from ebbf_analysis import io
from ebbf_analysis import registry as reg
from ebbf_analysis.config import get_config
from ebbf_analysis.prepare import SOURCES, find, sample_folder
from ebbf_analysis.prepare.platforms import csv_to_parquet, merfish_inputs, merged_csv

PROSEG_VERSION, SEGGER_VERSION = "3.1.0", "0.1.0"
NO_SEGGER = {"breast_cosmx"}
PROSEG_MODE = {"xenium": "xenium", "cosmx": "cosmx", "cosmx_labels": "cosmx", "merfish": "merscope"}


def _linked_folder(folder: str, files: dict[str, str]) -> str:
    """A folder of symlinks with the file names Segger expects."""
    os.makedirs(folder, exist_ok=True)
    for name, target in files.items():
        link = os.path.join(folder, name)
        if os.path.islink(link):
            os.remove(link)
        os.symlink(target, link)
    return folder


def runs(downloads: str, samples=None) -> list[dict]:
    """One row per sample: proseg_mode, proseg_input, proseg_out, segger_input,
    segger_args, segger_out (segger_input "-" where Segger has no run)."""
    work = os.path.join(get_config().root("work_root"), "baselines")
    rows = []
    for sample in (samples or SOURCES):
        src = SOURCES[sample]
        folder = sample_folder(sample, downloads)
        seg_in, seg_args = "", ""
        if src.platform == "xenium":
            tx = find(folder, "transcripts.parquet")
            nuc = find(folder, "nucleus_boundaries.parquet")
            cells = find(folder, "cell_boundaries.parquet")
            if os.path.dirname(tx) == os.path.dirname(nuc) == os.path.dirname(cells):
                seg_in = os.path.dirname(tx)
            else:
                seg_in = _linked_folder(os.path.join(work, sample, "segger_input"),
                                        {"transcripts.parquet": tx, "nucleus_boundaries.parquet": nuc,
                                         "cell_boundaries.parquet": cells})
            proseg_in = tx
        elif src.platform in ("cosmx", "cosmx_labels"):
            proseg_in = find(folder, "*tx_file.csv*")
            seg_in = os.path.dirname(proseg_in)
        else:
            prep = os.path.join(get_config().root("work_root"), "prepare", sample)
            tx, cb = merfish_inputs(folder, prep)
            if tx.endswith(".parquet"):        # regions merged here
                proseg_in, parquet = merged_csv(tx), tx
            else:
                proseg_in = tx
                parquet = csv_to_parquet(tx, os.path.join(prep, "detected_transcripts.parquet"))
            seg_in = _linked_folder(os.path.join(work, sample, "segger_input"),
                                    {"detected_transcripts.parquet": parquet,
                                     "cell_boundaries.parquet": cb})
            seg_args = "--prediction-mode cell"
        if sample in NO_SEGGER:
            seg_in, seg_args = "", ""
        rows.append({"sample": sample, "proseg_mode": PROSEG_MODE[src.platform],
                     "proseg_input": proseg_in,
                     "proseg_out": io.get_results_folder(sample, reg.PROSEG),
                     # "-" for empty fields: the scripts split rows on tabs
                     "segger_input": seg_in or "-", "segger_args": seg_args or "-",
                     "segger_out": io.get_results_folder(sample, reg.SEGGER)})
    return rows
