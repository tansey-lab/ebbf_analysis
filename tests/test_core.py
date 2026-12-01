import os

import numpy as np
import pytest
from conftest import write_ebbf, write_proseg, write_segger

from ebbf_analysis import adapters, cache, cells, io
from ebbf_analysis import registry as reg
from ebbf_analysis.cli import main as cli_main
from ebbf_analysis.cli import shard
from ebbf_analysis.config import ConfigError, configure


def dense(adata, cell, gene):
    return int(adata[cell, gene].X.toarray().ravel()[0])


# ---------------------------------------------------------------- adapters
def test_mm_segmentation_counts(roots):
    adapters.adapt("coad", reg.MM_SEGMENTATION)
    a = io.load_adata("coad", reg.MM_SEGMENTATION)
    assert list(a.obs_names) == ["c1", "c2", "c3"]          # every nucleus, in tma order
    assert list(a.var_names) == ["GA", "GB", "GC"]           # tma gene order
    assert (dense(a, "c1", "GA"), dense(a, "c1", "GB")) == (2, 1)   # control probe dropped
    assert (dense(a, "c2", "GC"), dense(a, "c2", "GA")) == (2, 1)
    assert a.obs["n_tx"].tolist() == [3, 3, 0]               # empty nucleus kept
    assert a.obs.loc["c2", ["x_centroid", "y_centroid"]].tolist() == [30.0, 10.0]
    assert np.allclose(a.obsm["spatial"][0], [10.0, 10.0])


def test_nuclear_keeps_only_nuclear_transcripts(roots):
    adapters.adapt("coad", reg.NUCLEAR)
    a = io.load_adata("coad", reg.NUCLEAR)
    assert a.obs["n_tx"].tolist() == [2, 1, 0]


def test_writes_only_under_output_root(roots):
    write_proseg(roots["results"], "coad_cosmx", ["1_7_c1", "1_7_c2"])
    before = sorted(str(p) for p in (roots["tmp"] / "results").rglob("*"))
    path = adapters.adapt("coad_cosmx", reg.PROSEG)
    assert path == os.path.join(roots["out"], "outputs", "adapted", "proseg", "coad_cosmx", "adata.h5ad")
    assert sorted(str(p) for p in (roots["tmp"] / "results").rglob("*")) == before
    assert cache.cache_path("coad", reg.PROSEG, None, "x", {}).startswith(roots["out"])


def test_deposit_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("EBBF_OUTPUT", raising=False)
    d = str(tmp_path)
    cfg = configure(deposit=d)
    assert cfg.data_root == f"{d}/data" and cfg.results_root == f"{d}/results"
    assert cfg.cache_root == f"{d}/cache" and cfg.output_root == f"{d}/outputs"
    cfg = configure(deposit=d, output="/elsewhere")
    assert cfg.cache_root == "/elsewhere/cache" and cfg.data_root == f"{d}/data"


def test_deposit_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("EBBF_DEPOSIT", str(tmp_path))
    monkeypatch.setenv("EBBF_OUTPUT", str(tmp_path / "o"))
    cfg = configure()
    assert cfg.results_root == f"{tmp_path}/results" and cfg.cache_root == f"{tmp_path}/o/cache"


def test_adapt_does_not_overwrite_without_recompute(roots):
    path = adapters.adapt("coad", reg.MM_SEGMENTATION)
    mtime = os.path.getmtime(path)
    adapters.adapt("coad", reg.MM_SEGMENTATION)
    assert os.path.getmtime(path) == mtime


def test_proseg_strips_cosmx_prefix(roots):
    write_proseg(roots["results"], "coad_cosmx", ["1_7_c1", "1_7_c2"])
    adapters.adapt("coad_cosmx", reg.PROSEG)
    a = io.load_adata("coad_cosmx", reg.PROSEG)
    assert list(a.obs_names) == ["c1", "c2"]
    assert a.obs["x_centroid"].tolist() == [10.0, 30.0]
    assert a.obs["n_tx"].tolist() == [3, 3]


def test_segger_cosmx_ids_keep_prefix(roots):
    write_segger(roots["results"], "coad_cosmx", ["c_1_c1", "c_1_c3"])
    adapters.adapt("coad_cosmx", reg.SEGGER)
    a = io.load_adata("coad_cosmx", reg.SEGGER)
    assert list(a.obs_names) == ["c_1_c1", "c_1_c3"]
    assert a.obs["x_centroid"].tolist() == [10.0, 50.0]


def test_cli_adapt_skips_missing_inputs(roots, capsys):
    rc = cli_main(["adapt", "--samples", "coad", "--methods",
                   reg.MM_SEGMENTATION, reg.PROSEG])
    err = capsys.readouterr().err
    assert rc == 0 and "built=1 skipped=1 failed=0" in err


def test_shard_partitions_tasks():
    tasks = list(range(10))
    parts = [shard(tasks, 3, i) for i in range(3)]
    assert sum(parts, []) == tasks and [len(p) for p in parts] == [4, 3, 3]


# ---------------------------------------------------------------- EBB&Flow
def test_load_adata_ebbf_classes(roots):
    write_ebbf(os.path.join(roots["results"], "coad", "v7"))
    full = io.load_adata("coad", reg.EBBF, "v7", restrict_to_anchored=False)
    assert full.obs[cells.CELL_CLASS_COL].tolist() == ["anchored", "denovo", "fragment"]
    anchored = io.load_adata("coad", reg.EBBF, "v7")
    assert list(anchored.obs_names) == ["c1"]


def test_ef_cell_id_read_from_ef_parquet(roots):
    write_ebbf(os.path.join(roots["results"], "coad", "v7"))
    ids = io.load_tx_lazyframe("coad", reg.EBBF, "v7").select("ef_cell_id").collect()
    assert ids["ef_cell_id"].to_list() == [
        "c1", "c1", "c1", "denovo_2", "denovo_2", "UNASSIGNED"]


# ---------------------------------------------------------------- cache / config
def test_cache_layout(roots):
    c = roots["cache"]
    assert cache.cache_path("P17_LUAD", reg.EBBF, "v7", "enr", {"b": 5, "a": 0.1}) == \
        f"{c}/ebb_flow/P17_LUAD/v7/enr_a0p100_b5.parquet"
    # single-version methods ignore stray versions
    assert cache.cache_path("coad", reg.PROSEG, "v7", "enr", {}) == \
        f"{c}/proseg/coad/enr_.parquet"
    assert cache.get_cache_folder("coad", reg.EBBF_CROSS, "v7/from_hcc") == \
        f"{c}/ebb_flow_cross/coad/v7/from_hcc"
    assert cache.scrna_cache_path("coad", "x", {"k": 1}) == f"{c}/scRNAseq/coad/x_k1.parquet"


def test_cross_results_folder(roots):
    assert io.get_results_folder("coad", reg.EBBF_CROSS, "v7/from_hcc") == \
        os.path.join(roots["results"], "cross", "v7", "hcc__to__coad")
    with pytest.raises(ValueError):
        io.get_results_folder("coad", reg.EBBF_CROSS, "v7")


def test_no_deposit_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("EBBF_DEPOSIT", raising=False)
    configure()
    with pytest.raises(ConfigError, match="no deposit"):
        io.get_results_folder("coad", reg.PROSEG)


# ---------------------------------------------------------------- registry / cells
def test_platform_partition_and_labels():
    assert reg.cancer2platform("kidney_cosmx") == reg.PLATFORM_COSMX_WTX
    assert reg.sort_cancers_by_platform(["cervical_atera", "coad_cosmx", "coad"]) == \
        ["coad", "coad_cosmx", "cervical_atera"]
    assert reg.prettify_cancer("P17_LUAD") == "P17 LUAD"
    assert reg.prettify_cancer("pancreas_cosmx") == "Pancreas"


def test_cell_classes():
    cats = ["nucleus_anchored", "denovo", "denovo", "fragment"]
    assert cells.cell_class(cats, [1, 50, 49, 3]).tolist() == [
        "anchored", "denovo", "fragment", "fragment"]
    with pytest.raises(ValueError, match="unknown EBB&Flow cell_category"):
        cells.cell_class(["original"], [10])


def test_cross_pairs_stay_within_cohorts():
    pairs = reg.cross_pairs()
    assert len(pairs) == 12 * 11 + 3 * 2 + 3 * 2 == 144
    assert all(reg.cancer2dataset(m) == reg.cancer2dataset(t) and m != t for m, t in pairs)
    assert reg.cross_version("P17_LUAD") == "v7/from_P17_LUAD"
