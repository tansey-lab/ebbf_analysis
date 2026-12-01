"""The model-facing half of the nuclear-ablation analysis, on ebbf.

Everything here imports torch / ebbf lazily, so the CPU stages and the
figure scripts work without either installed (`pip install
ebbf-analysis[gpu]` adds them).
"""
from __future__ import annotations

import importlib
import os

import numpy as np


class _LazyModule:
    """Stands in for a module until an attribute is first used."""

    def __init__(self, name: str):
        self._name, self._mod = name, None

    def __getattr__(self, attr):
        if self._mod is None:
            self._mod = importlib.import_module(self._name)
        return getattr(self._mod, attr)


torch = _LazyModule("torch")
F = _LazyModule("torch.nn.functional")


def tx_patch_collate_fn(batch):
    from ebbf.data.datasets import tx_patch_collate_fn as collate
    return collate(batch)


def make_patch_dataset(tma, transcripts_path: str, config, genes):
    """ebbf's TxPatchDataset over a sample's transcripts, as the inference CLI builds it."""
    import pyarrow.dataset as ds
    from ebbf.data.datasets import TxPatchDataset
    return TxPatchDataset(
        boxes=tma.boxes, tx_dataset=ds.dataset(transcripts_path, format="parquet"),
        nuc_xy=tma.nuc_xy, genes=genes, patch_size=config.data.patch_size,
        patch_padding=config.data.patch_padding, overlap=20, max_tx=config.data.max_tx,
        shuffle=True, nuc_ellipse_mat=tma.nuc_ellipse_mat)


def retrieve_patch(dataset, xmin: float, xmax: float, ymin: float, ymax: float):
    """One patch (bounding box) of `dataset` in the model's input format, or None
    if it holds no transcripts. ebbf builds patches inside its iterator; this
    builds the patch for one given box the same way. `nuc_ctype` is all zeros
    (ebbf models ignore it)."""
    import pyarrow.dataset as ds
    import torch as _torch

    res = {"patch_center": _torch.tensor(
        [[xmin + 0.5 * dataset.patch_size, ymin + 0.5 * dataset.patch_size]],
        dtype=_torch.float32)}
    x, y = dataset.x_col, dataset.y_col
    cond = (ds.field("is_gene") & (ds.field(x) >= xmin) & (ds.field(y) >= ymin)
            & (ds.field(x) <= xmax) & (ds.field(y) <= ymax))
    table = dataset.tx_dataset.filter(cond).to_table(["transcript_id", x, y, "feature_name"])
    res["tx_xy"] = _torch.from_numpy(
        np.stack((table[x].to_numpy(), table[y].to_numpy()), axis=1)).float()
    n_tx = res["tx_xy"].shape[0]
    if n_tx == 0:
        return None
    res["tx_gene_idx"] = _torch.from_numpy(
        dataset.gene_lookup(table["feature_name"].to_numpy())).long()
    res["tx_nuc_idx"] = _torch.from_numpy(np.full((n_tx,), -1, dtype=np.int64)).long()
    res["tx_idx"] = _torch.from_numpy(table["transcript_id"].to_numpy().copy()).long()

    pad = dataset.patch_padding
    nxy = dataset.nuc_xy
    mask = ((nxy[:, 0] > (xmin - pad)) & (nxy[:, 1] > (ymin - pad))
            & (nxy[:, 0] < (xmax + pad)) & (nxy[:, 1] < (ymax + pad)))
    res["nuc_xy"] = _torch.from_numpy(nxy[mask]).float()
    res["nuc_ctype"] = _torch.zeros(int(mask.sum()), dtype=_torch.long)
    if dataset.nuc_ellipse_mat is not None:
        res["nuc_ellipse_mat"] = _torch.from_numpy(
            2 * dataset.nuc_ellipse_mat[mask] / dataset.patch_size).float()
    res["n_nuc"] = res["nuc_xy"].shape[0]

    res["tx_xy"] = 2.0 * (res["tx_xy"] - res["patch_center"]) / dataset.patch_size
    res["nuc_xy"] = 2.0 * (res["nuc_xy"] - res["patch_center"]) / dataset.patch_size
    return res


def load_flow_inference(model_dir: str, config, n_genes: int, device=None,
                        atol: float = 1e-5, rtol: float = 1e-5):
    """FlowInference for the model in `model_dir` (config.yaml + chkpoint.pt),
    loaded as ebbf's inference CLI does. The model is not switched to eval here:
    FlowInference does that itself."""
    import torch as _torch
    from ebbf.inference.infer import FlowInference
    from ebbf.model.model import instantiate_model

    config.n_genes = int(n_genes)
    model = instantiate_model(config, checkpoint_path=os.path.join(model_dir, "chkpoint.pt"))
    if device is None:
        device = _torch.device("cuda" if _torch.cuda.is_available() else "cpu")
    return FlowInference(patch_size=config.data.patch_size,
                         patch_padding=config.data.patch_padding,
                         img_resolution=config.model.img_resolution, model=model,
                         device=device, atol=atol, rtol=rtol)
