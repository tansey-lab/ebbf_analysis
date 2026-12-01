"""Pipeline stage 5: one archive per stage of the deposit.

    ebbf-analysis package --dest /path/to/archives [--stages ...] [--dry-run]

    stage          what                                           from
    inputs         sample bundles, images, vessel curation,       the deposit
                   scRNAseq references, Proseg and Segger outputs
    models         EBB&Flow models (stage 1)                      the deposit
    outputs        EBB&Flow outputs and inference inputs (2)      the deposit
    cross_outputs  EBB&Flow cross-application outputs (2)         the deposit
    cache          computed analysis results (3)                  the output folder
    figures        figure panels, source data, tables (4)         the output folder

Each archive, <dest>/ebbf_deposit_<stage>.tar, is an uncompressed tar (the files are
already compressed) whose paths start with ebbf_deposit/, so extracting any set of
archives into one folder gives a deposit with those stages. Each holds its own manifest,
ebbf_deposit/MANIFEST/<stage>.tsv (path, bytes, sha256), and <dest>/MANIFEST.tsv lists
every archived file. Files are only read; the archives are written under temporary
names and renamed when complete.
"""
from __future__ import annotations

import hashlib
import os
import tarfile
from typing import Iterable, Optional

from ebbf_analysis import io
from ebbf_analysis import registry as reg
from ebbf_analysis.config import get_config

STAGES = ("inputs", "models", "outputs", "cross_outputs", "cache", "figures")
ROOT = "ebbf_deposit"
MODEL_FILES = ("chkpoint.pt", "config.yaml", "provenance.json")
EBBF_FILES = ("ef.h5ad", "ef.parquet")
_SKIP_SUFFIXES = (".partial", ".tmp")


class PackageError(RuntimeError):
    pass


def _files(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs
                  if not f.endswith(_SKIP_SUFFIXES) and ".partial." not in f)


def plan(stages: Optional[Iterable[str]] = None) -> dict[str, list[tuple[str, str]]]:
    """{stage: [(file, path in the archive)]}."""
    stages = list(STAGES if stages is None else stages)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise PackageError(f"unknown stages {sorted(unknown)}; choose from {list(STAGES)}")
    cfg = get_config()
    deposit = cfg.root("deposit")
    output = cfg.output or deposit

    def under(base, *parts):
        top = os.path.join(base, *parts)
        return [(p, os.path.join(ROOT, os.path.relpath(p, base))) for p in _files(top)] \
            if os.path.exists(top) else []

    out: dict[str, list[tuple[str, str]]] = {}
    for stage in stages:
        items = []
        if stage == "inputs":
            for sub in (("data",), ("raw",), ("vessel_curation",), ("references",),
                        ("results", "proseg"), ("results", "new_segger")):
                items += under(deposit, *sub)
        elif stage in ("models", "outputs"):
            names = MODEL_FILES if stage == "models" else EBBF_FILES
            for c in reg.ALL_CANCERS:
                d = io.model_dir(c)
                items += [(os.path.join(d, f), os.path.join(ROOT, os.path.relpath(
                    os.path.join(d, f), deposit))) for f in names if os.path.isfile(os.path.join(d, f))]
            if stage == "outputs":
                items += under(deposit, "release", "inputs")
        elif stage == "cross_outputs":
            cross = os.path.join(deposit, "results", "cross", reg.RELEASE)
            for model, target in reg.cross_pairs():
                d = os.path.join(cross, f"{model}__to__{target}")
                items += [(os.path.join(d, f), os.path.join(ROOT, os.path.relpath(
                    os.path.join(d, f), deposit))) for f in EBBF_FILES if os.path.isfile(os.path.join(d, f))]
        elif stage == "cache":
            items += under(output, "cache")
            items += under(output, "outputs", "adapted")
            items += under(output, "outputs", "references")
        elif stage == "figures":
            for sub in ("figures", "source_data", "tables"):
                items += under(output, "outputs", sub)
        out[stage] = items
    return out


def summarize(p: dict[str, list[tuple[str, str]]]) -> dict[str, tuple[int, int]]:
    return {stage: (len(items), sum(os.path.getsize(f) for f, _ in items))
            for stage, items in p.items()}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _check_destination(dest: str) -> None:
    cfg = get_config()
    d = os.path.realpath(dest)
    for root in {cfg.deposit, cfg.output}:
        if root and (d == os.path.realpath(root) or d.startswith(os.path.realpath(root) + os.sep)):
            raise PackageError(f"the archive folder {dest} lies inside {root}; choose one outside")


def write(p: dict[str, list[tuple[str, str]]], dest: str, checksums: bool = True,
          log=print) -> list[str]:
    """Write <dest>/ebbf_deposit_<stage>.tar per stage in the plan, and <dest>/MANIFEST.tsv."""
    _check_destination(dest)
    os.makedirs(dest, exist_ok=True)
    written, rows = [], []
    for stage, items in p.items():
        if not items:
            log(f"[package] {stage}: nothing to archive")
            continue
        lines = ["path\tbytes\tsha256"]
        for f, arc in items:
            size = os.path.getsize(f)
            digest = _sha256(f) if checksums else ""
            lines.append(f"{arc}\t{size}\t{digest}")
            rows.append(f"{stage}\t{arc}\t{size}\t{digest}")
        manifest = os.path.join(dest, f".{stage}.tsv.partial")
        with open(manifest, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        path = os.path.join(dest, f"{ROOT}_{stage}.tar")
        tmp = path + ".partial"
        with tarfile.open(tmp, "w") as tar:
            tar.add(manifest, arcname=os.path.join(ROOT, "MANIFEST", f"{stage}.tsv"))
            for f, arc in items:
                tar.add(f, arcname=arc)
        os.remove(manifest)
        os.replace(tmp, path)
        log(f"[package] {stage}: {len(items)} files -> {path}")
        written.append(path)
    # MANIFEST.tsv keeps the rows of stages archived earlier and not rewritten now
    man = os.path.join(dest, "MANIFEST.tsv")
    kept = []
    if os.path.isfile(man):
        with open(man) as fh:
            kept = [r for r in fh.read().splitlines()[1:] if r.split("\t", 1)[0] not in p]
    with open(man + ".partial", "w") as fh:
        fh.write("\n".join(["stage\tpath\tbytes\tsha256", *kept, *rows]) + "\n")
    os.replace(man + ".partial", man)
    return written
