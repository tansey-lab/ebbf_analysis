import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

import synthetic_fig3 as f3
from ebbf_analysis.cli import main as cli_main
from conftest import deposit
from ebbf_analysis.references import atlases, build

MODEL, DATA = "P17_LUAD", "P21_LUAD"


def model_config(root, patch_size=100.0, max_tx=2000):
    cfg = dict(data=dict(patch_size=patch_size, patch_padding=10.0, max_tx=max_tx),
               model=dict(img_resolution=64))
    yaml.safe_dump(cfg, open(f"{root}/results/{MODEL}/v7/config.yaml", "w"))


def fabricate_transcripts(na, root):
    """Stand-in for the GPU stage: transcripts drift to their cell's nucleus; in
    the ablated run held-out cells' transcripts regroup off-nucleus."""
    man = na.load_manifest()
    tx = pd.read_parquet(f"{root}/data/linghua/{DATA}/spatialdata.zarr/points/transcripts/points.parquet")
    z = np.load(f"{root}/data/linghua/{DATA}/tma.npz", allow_pickle=True)
    nxy = dict(zip(z["nuc_cell_id"], map(tuple, z["nuc_xy"])))
    rng = np.random.default_rng(0)
    frames = []
    for _, r in man.iterrows():
        ax, ay = nxy[r["anchor_cid"]]
        hold = set(r["holdout_cids"].split(","))
        sub = tx[(abs(tx.x - ax) <= 50) & (abs(tx.y - ay) <= 50)]
        cid = sub.cell_id.astype(str).values
        c = np.array([nxy.get(i, (np.nan, np.nan)) for i in cid])
        ok = ~np.isnan(c[:, 0])
        xf = np.where(ok, c[:, 0], sub.x) + rng.normal(0, .4, len(sub))
        yf = np.where(ok, c[:, 1], sub.y) + rng.normal(0, .4, len(sub))
        is_h = np.isin(cid, list(hold))
        noise = np.where(ok, rng.uniform(0, .2, len(sub)), rng.uniform(.6, 1, len(sub)))
        frames.append(pd.DataFrame({
            "experiment_id": np.int64(r["experiment_id"]), "anchor_cid": str(r["anchor_cid"]),
            "transcript_id": sub.transcript_id.values, "feature_name": sub.feature_name.values,
            "overlaps_nucleus": sub.overlaps_nucleus.values.astype(np.int8), "cell_id": cid,
            "is_holdout_tx": is_h, "init_x": sub.x.values, "init_y": sub.y.values,
            "x_full": xf, "y_full": yf, "noise_full": noise,
            "x_abl": xf + 3.0 * is_h, "y_abl": yf + 1.5 * is_h, "noise_abl": noise}))
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = na._path("transcripts")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pandas(pd.concat(frames, ignore_index=True),
                                        schema=na._TX_SCHEMA, preserve_index=False), path)
    na._write_meta("transcripts")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from ebbf_analysis.analyses import nuclear_ablation as na
    root = tmp_path_factory.mktemp("abl")
    atlases.SUBSAMPLE_N_PER_CLASS = 200
    atlases._SUBSAMPLED.clear(); build._PANEL_FP_MEMO.clear(); build._REFERENCE_MEMO.clear()
    r = deposit(root)
    for c, seed in ((MODEL, 5), (DATA, 9)):
        f3.make_fig3_sample(r["data"], r["results"], r["raw"], r["vessels"], cancer=c, seed=seed)
    model_config(root)
    # a small sampling plan keeps the test quick
    saved = (na.K_VALUES, na.N_PER_STRATUM_MULTI)
    na.K_VALUES, na.N_PER_STRATUM_MULTI = [1, 2], 4
    na.configure_pair(MODEL, DATA)
    na.build(artifacts=["manifest"])
    fabricate_transcripts(na, root)
    na.build(artifacts=["clusters", "ablation", "recovery"])
    yield root, na
    na.K_VALUES, na.N_PER_STRATUM_MULTI = saved


def test_cpu_pipeline_end_to_end(world):
    root, na = world
    man, abl, rec = na.load_manifest(), na.load_ablation(), na.load_recovery()
    assert set(man["k"]) == {1, 2} and len(man) > 0
    assert len(abl) and len(rec)
    assert 0 < len(rec) <= man["k"].sum()                 # at most one row per held-out cell
    status = na.cache_status().set_index("artifact")["exists"]
    assert status[["manifest", "transcripts", "clusters", "ablation", "recovery"]].all()
    assert not status["example"]
    assert os.path.dirname(na._path("recovery")) == f"{root}/out/cache/nuclear_ablation"


def test_read_side_helpers(world):
    _, na = world
    assert len(na.ablation_main()) and len(na.recovery_scored())


def test_gene_panel_mismatch_is_fatal(world, tmp_path):
    root, na = world
    z = dict(np.load(f"{root}/data/linghua/{MODEL}/tma.npz", allow_pickle=True))
    backup = f"{tmp_path}/tma.npz"
    shutil.copy(f"{root}/data/linghua/{MODEL}/tma.npz", backup)
    try:
        z["genes"] = z["genes"][::-1]
        np.savez_compressed(f"{root}/data/linghua/{MODEL}/tma.npz", **z)
        with pytest.raises(AssertionError, match="ORDER/content mismatch"):
            na.AblationCtx(need_model=False)
    finally:
        shutil.copy(backup, f"{root}/data/linghua/{MODEL}/tma.npz")


def test_cli_status(world, capsys):
    rc = cli_main(["nuclear-ablation", "--status", "--model-cancer", MODEL, "--data-cancer", DATA])
    out = capsys.readouterr().out
    assert rc == 0 and f"{MODEL} -> {DATA}" in out and "recovery" in out


def test_imports_without_torch():
    # The CPU stages and the figure scripts must not need torch or ebbf:
    # importing the modules may not load either.
    code = ("import sys\n"
            "import ebbf_analysis.analyses.nuclear_ablation\n"
            "import ebbf_analysis.analyses.nuclear_ablation_example_search\n"
            "loaded = [m for m in ('torch', 'ebbf') if m in sys.modules]\n"
            "print('loaded:', loaded)\n")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "loaded: []", res.stderr[-500:]


def test_retrieve_patch_matches_ebbf_iterator(world):
    """retrieve_patch (the bounding-box patch) must equal the patch ebbf's
    own iterator builds for the same bounds. Needs the [gpu] extra."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ebbf")
    from omegaconf import OmegaConf
    from ebbf_analysis.analyses import _gpu
    root, na = world
    tma = na._load_tma(DATA)
    cfg = OmegaConf.load(f"{root}/results/{MODEL}/v7/config.yaml")
    cfg.data.max_tx = 10 ** 7                       # one subset per patch
    ds = _gpu.make_patch_dataset(tma, f"{root}/data/linghua/{DATA}/spatialdata.zarr/points/"
                                      "transcripts/points.parquet", cfg, tma.genes)
    checked = 0
    for (b, i, j) in ds.patch_coords[:5]:
        ref = next(ds._generate_subsets_for_patch(b, i, j), None)
        xmin, xmax, ymin, ymax = ds._get_patch_bounds(b, i, j)
        mine = _gpu.retrieve_patch(ds, xmin, xmax, ymin, ymax)
        if ref is None:
            assert mine is None
            continue
        for k in ("patch_center", "tx_xy", "tx_gene_idx", "tx_nuc_idx", "tx_idx", "nuc_xy",
                  "nuc_ellipse_mat"):
            assert torch.equal(ref[k], mine[k]), k
        assert ref["n_nuc"] == mine["n_nuc"]
        checked += 1
    assert checked
