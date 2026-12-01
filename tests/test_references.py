import os

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import synthetic_atlases as synth
from conftest import deposit
from ebbf_analysis.references import atlases, build, files


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    synth.write_all(str(d))
    return str(d)


@pytest.fixture
def cfg(raw_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(atlases, "SUBSAMPLE_N_PER_CLASS", 60)
    atlases._SUBSAMPLED.clear()
    build._PANEL_FP_MEMO.clear()
    build._REFERENCE_MEMO.clear()
    r = deposit(tmp_path, references=raw_dir)
    return {"raw": r["refs"], "out": r["out"], "tmp": tmp_path}


def snapshot(d):
    return {os.path.join(r, f): os.path.getmtime(os.path.join(r, f))
            for r, _, fs in os.walk(d, followlinks=True) for f in fs}


# ---------------------------------------------------------------- file resolution
def test_reference_files_resolve_under_the_deposit(cfg):
    assert files.reference_file("luca_raw") == \
        f"{cfg['raw']}/luca/c1870f1f-ca36-4d96-b03b-7dc0e96d83ee.h5ad"
    assert files.reference_file("spatch_scrna_hcc") == f"{cfg['raw']}/spatch/hcc/scrna.h5ad"
    with pytest.raises(KeyError):
        files.reference_file("linghua_sn")


def test_harmonized_built_under_output_root_inputs_untouched(cfg):
    before = snapshot(cfg["raw"])
    path = atlases.harmonized_atlas("breast")
    assert path == os.path.join(cfg["out"], "outputs", "references", "breast_harmonized_hgnc.h5ad")
    assert snapshot(cfg["raw"]) == before


def test_provided_harmonized_is_read_not_rebuilt(cfg, tmp_path_factory):
    refs = str(tmp_path_factory.mktemp("refs_with_harmonized"))
    built = atlases.harmonized_atlas("breast")
    os.makedirs(f"{refs}/breast")
    os.replace(built, f"{refs}/{files.REFERENCE_FILES['breast_harmonized']}")
    r = deposit(tmp_path_factory.mktemp("dep2"), references=refs)
    assert atlases.harmonized_atlas("breast") == files.reference_file("breast_harmonized")
    assert not os.path.exists(files.built_harmonized("breast"))
    assert not os.path.exists(os.path.join(r["out"], "outputs", "references"))


# ---------------------------------------------------------------- harmonization fixes
def test_luca_harmonization_keeps_counts(cfg):
    # anndata >= 0.13 lists X's slot (None) among layers.keys(); deleting every
    # key used to drop the count matrix.
    a = ad.read_h5ad(atlases.harmonized_atlas("luca"))
    raw = ad.read_h5ad(files.reference_file("luca_raw"))
    assert a.X is not None and a.X.sum() > 0
    assert "Smart-seq2" in set(a.obs["platform"])            # dropped only at subsample
    assert set(a.obs["harmonized_annotation"]) <= set(atlases._LUCA_TO_HARMONIZED.values())
    assert a.n_obs < raw.n_obs                                # Mesothelial dropped


def test_cellxgene_symbol_cleanup_drops_blank_and_ambiguous():
    X = csr_matrix(np.arange(12, dtype=float).reshape(3, 4))
    a = ad.AnnData(X=X, obs=pd.DataFrame({"harmonized_annotation": ["T", "B", "T"],
                                          "assay": ["v2", "v2", "v3"]}, index=list("abc")),
                   var=pd.DataFrame({"feature_name": ["A", "", "C", "C"]}, index=list("wxyz")))
    out = atlases._cellxgene_to_counts_by_symbol(a, ["harmonized_annotation", "assay"],
                                                 "feature_name", "test")
    assert list(out.var_names) == ["A"]
    assert out.X.toarray()[:, 0].tolist() == [0.0, 4.0, 8.0]


# ---------------------------------------------------------------- loaders / registry
def test_load_scrna_adata_drops_problematic_and_caps(cfg):
    a = atlases.load_scrna_adata("P17_LUAD")
    assert "Tprolif" not in set(a.obs["harmonized_annotation"])
    assert a.obs["harmonized_annotation"].value_counts().max() <= 60
    assert a.var_names.is_unique
    # each call gets its own copy of the per-process subsample
    a.obs["harmonized_annotation"] = "x"
    assert "x" not in set(atlases.load_scrna_adata("P4_AAH").obs["harmonized_annotation"])


def test_reference_registry():
    assert atlases.default_scrna_reference("P21_LUAD") == "luca"
    assert atlases.default_scrna_reference("hcc_cosmx") == "spatch"
    assert atlases.default_scrna_reference("colon_merfish") == "colon"
    assert atlases.resolve_scrna_reference("breast_merfish", "breast") == "breast"
    with pytest.raises(ValueError, match="not applicable"):
        atlases.resolve_scrna_reference("coad", "luca")
    with pytest.raises(ValueError, match="Unknown"):
        atlases.resolve_scrna_reference("P4_AAH", "linghua_sn")


# ---------------------------------------------------------------- reference build
def write_tma(data_root, dataset, cancer, genes):
    d = os.path.join(data_root, dataset, cancer)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(f"{d}/tma.npz", genes=np.array(genes, dtype=object),
                        nuc_cell_id=np.array(["n"], dtype=object),
                        nuc_xy=np.zeros((1, 2)), boxes=np.zeros((1, 4)))


def test_get_reference_builds_once_and_shares_luca(cfg):
    data = str(cfg["tmp"] / "data")
    panel = synth.GENES[:50] + ["CCL5"]
    for c in ("P17_LUAD", "P4_AAH"):
        write_tma(data, "linghua", c, panel)
    ref, refh = build.get_reference("P17_LUAD")
    assert "CCL5" not in set(ref.gene_universe)               # lung-cohort QC exclusion
    shared = os.path.join(cfg["out"], "cache", "_shared")
    pickles = [f for f in os.listdir(shared) if f.startswith("screference_luca") and f.endswith(".pkl")]
    assert len(pickles) == 1 and refh in pickles[0]
    build._PANEL_FP_MEMO.clear()
    build._REFERENCE_MEMO.clear()
    ref2, refh2 = build.get_reference("P4_AAH")               # same panel -> same pickle
    assert refh2 == refh
    assert [f for f in os.listdir(shared) if f.startswith("screference_luca") and f.endswith(".pkl")] == pickles
    assert list(ref2.gene_universe) == list(ref.gene_universe)


def test_force_rebuild_rebuilds_each_shared_reference_once(monkeypatch):
    calls = []
    monkeypatch.setattr(build, "_dataset_panel_fingerprint", lambda c, r, a: "fp")
    monkeypatch.setattr(build, "get_reference",
                        lambda c, annotation_col, recompute_references: calls.append(
                            (c, recompute_references)) or (None, "h"))
    assert build.build_references(["P4_AAH", "P17_LUAD", "coad", "hcc"], force_rebuild=True) == {}
    assert calls == [("P4_AAH", True), ("P17_LUAD", False), ("coad", True), ("hcc", False)]


def test_reference_atlas_collision_is_an_error(cfg):
    # coad and hcc share the 'spatch' reference id but not an atlas; force equal
    # panels so both resolve to one pickle name.
    import shutil
    raw = cfg["raw"]
    os.makedirs(f"{raw}/spatch/hcc", exist_ok=True)
    shutil.copy(f"{raw}/spatch/coad/scrna.h5ad", f"{raw}/spatch/hcc/scrna.h5ad")
    data = str(cfg["tmp"] / "data")
    for c in ("coad", "hcc"):
        write_tma(data, "spatch", c, synth.GENES[:40])
    _, refh = build.get_reference("coad")
    build._PANEL_FP_MEMO.clear(); build._REFERENCE_MEMO.clear()
    with pytest.raises(RuntimeError, match="built from atlas 'spatch:coad'"):
        build.get_reference("hcc")
