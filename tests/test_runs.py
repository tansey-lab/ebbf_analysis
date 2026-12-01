"""Stages 1-2: training configs, inference inputs and run tables."""
import os

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from conftest import write_bundle
from ebbf_analysis import io, runs
from ebbf_analysis.cli import main as cli_main


def add_countmat(cancer, genes):
    """Give a bundle's tma.npz `genes` and a nucleus count matrix over them."""
    p = os.path.join(io.sample_dir(cancer), "tma.npz")
    with np.load(p, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    data["genes"] = np.array(genes, dtype=object)
    data["nuc_countmat_nuc_idx"] = np.array([0, 0, 1])
    data["nuc_countmat_gene_idx"] = np.array([0, len(genes) - 1, 1])
    data["nuc_countmat_counts"] = np.array([3, 1, 2])
    np.savez_compressed(p, **data)


def add_model(cancer, patch_size=40):
    d = io.model_dir(cancer)
    os.makedirs(d, exist_ok=True)
    yaml.safe_dump({"data": {"patch_size": patch_size}}, open(os.path.join(d, "config.yaml"), "w"))
    open(os.path.join(d, "chkpoint.pt"), "wb").write(b"weights " + cancer.encode())


@pytest.fixture
def ebbf_installed(monkeypatch):
    monkeypatch.setattr(runs.metadata, "version", lambda name: "1.0.0")


def test_training_runs_write_one_config_per_sample(roots):
    rows = runs.training_runs(["coad", "coad_cosmx"])
    assert [r["sample"] for r in rows] == ["coad", "coad_cosmx"]
    cfg = yaml.safe_load(open(rows[0]["config"]))
    assert cfg["experiment_name"] == "coad"
    assert cfg["data"]["max_nucleus_swap_prob"] == 0.0 and cfg["train"]["use_ema"] is False
    assert rows[0]["dataset"] == os.path.join(io.sample_dir("coad"), "tma.npz")
    assert rows[0]["model_dir"] == os.path.join(roots["results"], "coad", "v7")


def test_training_config_matches_ebbf_schema():
    """Every key of configs/train.yaml is one ebbf's schema knows (ebbf-train rejects others)."""
    known = {
        "seed", "data", "model", "optim", "train", "infer",
        "data.patch_size", "data.patch_padding", "data.max_tx", "data.dataset_size",
        "data.min_nucs", "data.min_tx_factor", "data.max_tx_factor",
        "data.oversample_tx_factor", "data.max_nuc_dropout_prob",
        "data.triangle_dirichlet_scale", "data.max_cell_expansion_factor",
        "data.max_noise_prob", "data.max_noise_scale", "data.max_garbage_prob",
        "data.min_garbage_intercellular_ratio", "data.max_garbage_intercellular_ratio",
        "data.max_nucleus_swap_prob", "data.nucleus_swap_radius", "data.raster_resolution",
        "data.min_uniform_prob", "data.max_uniform_prob",
        "model.conditioned", "model.img_resolution", "model.in_channels",
        "model.model_channels", "model.out_channels", "model.num_blocks",
        "model.attn_resolutions", "model.dropout", "model.channel_mult",
        "model.channel_mult_emb", "model.channels_per_head", "model.nuc_channel_frac",
        "model.splat", "model.pred_noise",
        "optim.optimizer", "optim.lr", "optim.beta1", "optim.beta2", "optim.clip_grad",
        "optim.eps", "optim.use_scaler",
        "train.use_ema", "train.save_freq", "train.batch_size", "train.n_epochs",
        "train.grad_accum_steps", "train.time_skew", "train.wandb_enabled",
        "train.num_workers", "train.noise_scale_factor",
        "infer.atol", "infer.rtol", "infer.device"}
    cfg = runs.training_config()
    keys = set(cfg) | {f"{k}.{kk}" for k, v in cfg.items() if isinstance(v, dict) for kk in v}
    assert keys <= known, sorted(keys - known)


def test_cosmx_inference_boxes_cover_every_transcript(roots):
    add_model("coad_cosmx", patch_size=40)
    path = runs.inference_dataset("coad_cosmx")
    assert path == os.path.join(roots["tmp"], "release", "inputs", "coad_cosmx", "tma_infer.npz")
    boxes = np.load(path, allow_pickle=True)["boxes"]
    tx = pl.read_parquet(io.transcripts_path("coad_cosmx")).filter(pl.col("is_gene"))
    x, y = tx["x"].to_numpy()[:, None], tx["y"].to_numpy()[:, None]
    inside = (x >= boxes[:, 0]) & (x < boxes[:, 2]) & (y >= boxes[:, 1]) & (y < boxes[:, 3])
    assert inside.any(axis=1).all()
    side = 5 * (40 - runs.PATCH_OVERLAP) + runs.PATCH_OVERLAP
    assert np.allclose(boxes[:, 2] - boxes[:, 0], side)
    with np.load(path, allow_pickle=True) as new, \
            np.load(os.path.join(io.sample_dir("coad_cosmx"), "tma.npz"), allow_pickle=True) as old:
        assert all(np.array_equal(new[k], old[k]) for k in old.files if k != "boxes")
    assert runs.inference_dataset("coad") == os.path.join(io.sample_dir("coad"), "tma.npz")


def test_cross_inputs_use_the_model_gene_order(roots):
    write_bundle(roots["data"], "spatch", "hcc")
    add_countmat("coad", ["GC", "GA", "GX"])           # model panel; GX not in the target
    add_countmat("hcc", ["GA", "GB", "GC"])            # GB not in the model
    dataset, zarr = runs.cross_inputs("coad", "hcc")
    z = np.load(dataset, allow_pickle=True)
    assert list(z["genes"]) == ["GC", "GA", "GX"]
    # hcc counts (GA, GC) / (GB) -> model indices (1, 0); GB dropped
    assert list(z["nuc_countmat_gene_idx"]) == [1, 0] and list(z["nuc_countmat_counts"]) == [3, 1]
    pts = pl.read_parquet(os.path.join(zarr, "points/transcripts/points.parquet"))
    assert set(pts["feature_name"]) <= {"GA", "GC", "GX"} and pts["is_gene"].all()


def test_inference_run_table(roots, ebbf_installed, tmp_path):
    for c in ("coad", "hcc", "ov"):
        if c != "coad":
            write_bundle(roots["data"], "spatch", c)
        add_countmat(c, ["GA", "GB", "GC"])
        add_model(c)
    table = str(tmp_path / "runs.tsv")
    assert cli_main(["prepare-inference", "--samples", "coad", "--table", table]) == 0
    df = pd.read_csv(table, sep="\t")
    assert list(df["name"]) == ["coad", "hcc__to__coad", "ov__to__coad"]
    diag = df.iloc[0]
    assert diag["run_dir"] == os.path.join(roots["results"], "coad", "v7")
    assert diag["work_dir"] == os.path.join(roots["tmp"], "work", "infer", "coad")
    assert df.iloc[1]["run_dir"] == os.path.join(roots["results"], "cross", "v7", "hcc__to__coad")
    assert df.iloc[1]["weights"] == os.path.join(io.model_dir("hcc"), "chkpoint.pt")
    assert df["weights_sha256"].nunique() == 3 and set(df["ebbf_version"]) == {"1.0.0"}


def test_inference_needs_trained_models(roots, ebbf_installed):
    with pytest.raises(FileNotFoundError, match="no trained model"):
        runs.inference_runs(["coad"], "diagonal")
