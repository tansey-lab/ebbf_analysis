"""EBB&Flow training and inference runs (pipeline stages 1 and 2).

ebbf does the work (ebbf-train, ebbf-infer, ebbf-postprocess). This module lays out
the inputs those commands need in the deposit and lists the runs, one row per run,
for scripts/pipeline/1_train.sh and 2_infer.sh.

Training (one model per sample, on its own tma.npz):

    work/train/<sample>/train_config.yaml       configs/train.yaml + the run name
    work/train/<sample>/                        ebbf-train output while training
    results/<sample>/v7/{chkpoint.pt, config.yaml}   the trained model

Inference (each model on its own sample, and on every other sample of its cohort):

    release/inputs/<sample>/tma_infer.npz       CosMx: boxes covering every transcript
    work/cross_inputs/<model>__to__<target>/    cross runs: the target in the model's
                                                gene order
    results/<sample>/v7/ef.{h5ad,parquet}       diagonal runs
    results/cross/v7/<model>__to__<target>/ef.{h5ad,parquet}   cross runs
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from importlib import metadata
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import yaml

from ebbf_analysis import io
from ebbf_analysis import registry as reg
from ebbf_analysis.config import ConfigError, get_config, repo_root

# ebbf-infer tiles each box with patches overlapping by this much (fixed in ebbf.cli.infer).
PATCH_OVERLAP = 20.0
# CosMx inference boxes span this many patches per side.
BOX_PATCHES = 5
# Cross runs warn when the target holds less than this fraction of the model's panel.
MIN_SHARED_FRAC = 0.25
COSMX = frozenset(c for c in reg.ALL_CANCERS if reg.cancer2platform(c).startswith("cosmx"))


def _atomic_npz(path: str, data: dict) -> None:
    tmp = path[:-len(".npz")] + ".partial.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)


def _gene_points(cancer: str) -> pl.LazyFrame:
    lf = pl.scan_parquet(io.transcripts_path(cancer))
    return lf.filter(pl.col("is_gene")) if "is_gene" in lf.collect_schema().names() else lf


def _sample_npz(cancer: str) -> str:
    return os.path.join(io.sample_dir(cancer), "tma.npz")


@lru_cache(maxsize=None)
def _genes(npz: str) -> tuple:
    with np.load(npz, allow_pickle=True) as z:
        return tuple(z["genes"].astype(str))


@lru_cache(maxsize=None)
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def write_table(rows: list[dict], path: str) -> None:
    """Write a run table (TSV) for the SLURM scripts."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    print(f"{len(rows)} runs -> {path}")


# =============================================================================
# Stage 1: training
# =============================================================================
def training_config() -> dict:
    """configs/train.yaml, the training settings of every model."""
    root = repo_root()
    if root is None or not (root / "configs" / "train.yaml").is_file():
        raise ConfigError("configs/train.yaml not found: run the pipeline from an "
                          "ebbf_analysis checkout")
    with open(root / "configs" / "train.yaml") as fh:
        return yaml.safe_load(fh)


def training_runs(samples: Iterable[str]) -> list[dict]:
    """One row per sample; writes each run's training config into work/train/."""
    base = training_config()
    work = get_config().root("work_root")
    rows = []
    for c in samples:
        run_dir = os.path.join(work, "train", c)
        os.makedirs(run_dir, exist_ok=True)
        cfg = os.path.join(run_dir, "train_config.yaml")
        with open(cfg, "w") as fh:
            yaml.safe_dump({"experiment_name": c, **base}, fh, sort_keys=False)
        rows.append({"sample": c, "dataset": _sample_npz(c), "config": cfg,
                     "work_dir": run_dir, "model_dir": io.model_dir(c)})
    return rows


# =============================================================================
# Stage 2: inference inputs
# =============================================================================
def _patch_size(model: str) -> float:
    with open(os.path.join(io.model_dir(model), "config.yaml")) as fh:
        return float(yaml.safe_load(fh)["data"]["patch_size"])


def inference_dataset(cancer: str) -> str:
    """The dataset ebbf-infer runs on for `cancer` (written if needed).

    tma.npz, except on CosMx: its boxes are the training regions (FOVs shrunk by a
    margin), which leave transcripts uncovered. There it is a copy of tma.npz whose
    boxes are a lattice over every transcript. Boxes continue the patch grid across
    box edges: ebbf-infer tiles each box with patches of side P stepping S = P - overlap,
    so boxes of side K*S + overlap laid out every K*S give exactly the patches of one
    box over the whole sample. Only boxes holding transcripts are kept.
    """
    if cancer not in COSMX:
        return _sample_npz(cancer)
    out = os.path.join(get_config().root("release_root"), "inputs", cancer)
    dst = os.path.join(out, "tma_infer.npz")
    if os.path.isfile(dst):
        return dst

    step = _patch_size(cancer) - PATCH_OVERLAP
    stride, side = BOX_PATCHES * step, BOX_PATCHES * step + PATCH_OVERLAP
    lf = _gene_points(cancer)
    ext = lf.select(pl.len().alias("n"), pl.col("x").min().alias("xmin"),
                    pl.col("y").min().alias("ymin")).collect(engine="streaming").row(0, named=True)
    x0, y0 = np.floor(ext["xmin"]) - 1.0, np.floor(ext["ymin"]) - 1.0
    cells = (lf.select(((pl.col("x") - x0) // stride).cast(pl.Int32).alias("i"),
                       ((pl.col("y") - y0) // stride).cast(pl.Int32).alias("j"))
             .group_by("i", "j").agg(pl.len().alias("n")).collect(engine="streaming").sort("i", "j"))
    if int(cells["n"].sum()) != ext["n"]:
        raise RuntimeError(f"{cancer}: transcripts fall outside the inference boxes")
    i, j = cells["i"].to_numpy(), cells["j"].to_numpy()
    boxes = np.column_stack([x0 + i * stride, y0 + j * stride,
                             x0 + i * stride + side, y0 + j * stride + side]).astype(np.float64)

    with np.load(_sample_npz(cancer), allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    n_source = len(data["boxes"])
    data["boxes"] = boxes
    os.makedirs(out, exist_ok=True)
    _atomic_npz(dst, data)
    with open(os.path.join(out, "boxes.json"), "w") as fh:
        json.dump({"sample": cancer, "patch_size": step + PATCH_OVERLAP,
                   "overlap": PATCH_OVERLAP, "patches_per_box_side": BOX_PATCHES,
                   "box_side": side, "box_stride": stride, "origin": [float(x0), float(y0)],
                   "n_boxes": int(len(boxes)), "n_boxes_source": int(n_source),
                   "n_gene_transcripts": int(ext["n"])}, fh, indent=2)
    return dst


def _cross_points(model_genes: list[str], target: str) -> str:
    """The target's transcripts restricted to the model's panel (ebbf-infer cannot
    look up genes the model does not have); returns a zarr-like root to pass as
    --zarr_dir. One copy per (target, panel)."""
    h = hashlib.sha256("\n".join(sorted(model_genes)).encode()).hexdigest()[:12]
    root = os.path.join(get_config().root("work_root"), "cross_inputs", "_tx", f"{target}__{h}")
    done = os.path.join(root, "DONE")
    if os.path.isfile(done):
        return root
    out_dir = os.path.join(root, "points", "transcripts", "points.parquet")
    os.makedirs(out_dir, exist_ok=True)
    src = pads.dataset(io.transcripts_path(target), format="parquet")
    cond = pads.field("feature_name").isin(model_genes)
    if "is_gene" in src.schema.names:
        cond = cond & pads.field("is_gene")
    writer, n = None, 0
    try:
        for batch in src.scanner(filter=cond, batch_size=1_000_000).to_batches():
            if batch.num_rows:
                writer = writer or pq.ParquetWriter(os.path.join(out_dir, "part.0.parquet"),
                                                    batch.schema)
                writer.write_batch(batch)
                n += batch.num_rows
    finally:
        if writer is not None:
            writer.close()
    if not n:
        raise RuntimeError(f"{target}: no transcripts in the model's panel")
    with open(done, "w") as fh:
        json.dump({"target": target, "n_transcripts": n}, fh)
    return root


def cross_inputs(model: str, target: str) -> tuple[str, str]:
    """(dataset, zarr_dir) for applying `model` to `target`.

    Gene indices stay in the model's space: the dataset is the target's inference
    dataset with `genes` set to the model's panel (the nucleus count matrix remapped
    to that order, target-only genes dropped), so ebbf-infer looks transcripts up in
    the model's gene order and ebbf-postprocess decodes them with the model's genes.
    """
    model_genes = list(_genes(_sample_npz(model)))
    src = inference_dataset(target)
    target_genes = list(_genes(src))
    shared = set(model_genes) & set(target_genes)
    if not shared:
        raise RuntimeError(f"{model} -> {target}: no shared genes")
    if len(shared) < MIN_SHARED_FRAC * len(model_genes):
        print(f"WARNING {model} -> {target}: only {len(shared)}/{len(model_genes)} of "
              f"the model's genes are in the target")

    out = os.path.join(get_config().root("work_root"), "cross_inputs", f"{model}__to__{target}")
    dst = os.path.join(out, "tma_cross.npz")
    if not os.path.isfile(dst):
        with np.load(src, allow_pickle=True) as z:
            data = {k: z[k] for k in z.files}
        idx = {g: i for i, g in enumerate(model_genes)}
        t2m = np.array([idx.get(g, -1) for g in target_genes], dtype=np.int64)
        gi = t2m[data["nuc_countmat_gene_idx"].astype(np.int64)]
        keep = gi >= 0
        data["nuc_countmat_gene_idx"] = gi[keep]
        data["nuc_countmat_nuc_idx"] = data["nuc_countmat_nuc_idx"][keep]
        data["nuc_countmat_counts"] = data["nuc_countmat_counts"][keep]
        data["genes"] = np.asarray(model_genes, dtype=object)
        os.makedirs(out, exist_ok=True)
        _atomic_npz(dst, data)
    zarr = (_cross_points(model_genes, target) if set(target_genes) - set(model_genes)
            else os.path.join(io.sample_dir(target), "spatialdata.zarr"))
    return dst, zarr


def inference_runs(targets: Optional[Iterable[str]] = None, kind: str = "all") -> list[dict]:
    """One row per inference run on `targets`, with its inputs written."""
    targets = set(reg.ALL_CANCERS if targets is None else targets)
    pairs = []
    if kind in ("diagonal", "all"):
        pairs += [(c, c) for c in reg.ALL_CANCERS if c in targets]
    if kind in ("cross", "all"):
        pairs += [(m, t) for m, t in reg.cross_pairs() if t in targets]

    missing = sorted({m for m, _ in pairs
                      if not os.path.isfile(os.path.join(io.model_dir(m), "chkpoint.pt"))})
    if missing:
        raise FileNotFoundError(f"no trained model for {missing} (stage 1)")
    try:
        ebbf_version = metadata.version("ebbf")
    except metadata.PackageNotFoundError:
        raise RuntimeError("ebbf is not installed (pip install -e '.[gpu]')") from None

    work = get_config().root("work_root")
    rows = []
    for model, target in pairs:
        if model == target:
            name, dataset = model, inference_dataset(target)
            zarr = os.path.join(io.sample_dir(target), "spatialdata.zarr")
            run_dir = io.get_results_folder(target, reg.EBBF, reg.RELEASE)
        else:
            name = f"{model}__to__{target}"
            dataset, zarr = cross_inputs(model, target)
            run_dir = io.get_results_folder(target, reg.EBBF_CROSS, reg.cross_version(model))
        if _genes(dataset) != _genes(_sample_npz(model)):
            raise RuntimeError(f"{name}: the gene order of {dataset} is not the model's")
        weights = os.path.join(io.model_dir(model), "chkpoint.pt")
        rows.append({"name": name, "model": model, "target": target,
                     "weights": weights, "weights_sha256": _sha256(weights),
                     "config": os.path.join(io.model_dir(model), "config.yaml"),
                     "dataset": dataset, "zarr_dir": zarr,
                     "original_transcripts": io.transcripts_path(target),
                     "run_dir": run_dir, "work_dir": os.path.join(work, "infer", name),
                     "ebbf_version": ebbf_version})
    return rows
