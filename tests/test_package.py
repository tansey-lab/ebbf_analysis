"""Stage 5: archives per pipeline stage."""
import hashlib
import os
import tarfile

import pytest

from conftest import write_ebbf, write_proseg, write_segger
from ebbf_analysis import package
from ebbf_analysis import registry as reg


def digest_tree(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


@pytest.fixture
def full(roots):
    """A deposit with something in every stage (output folder inside it, at out/)."""
    res, out = roots["results"], roots["out"]
    write_proseg(res, "coad_cosmx", ["1_7_c1", "1_7_c2"])
    write_segger(res, "coad", ["c1", "c2"])
    run = os.path.join(res, "coad", reg.RELEASE)
    write_ebbf(run)
    for f in ("chkpoint.pt", "config.yaml", "provenance.json"):
        open(os.path.join(run, f), "w").write(f)
    open(os.path.join(run, "ef.parquet.partial"), "w").write("half-written")
    write_ebbf(os.path.join(res, "cross", reg.RELEASE, "coad__to__ov"))
    write_ebbf(os.path.join(res, "cross", reg.RELEASE, "coad__to__coad_cosmx"))  # not a pair
    os.makedirs(os.path.join(roots["tmp"], "release", "inputs", "coad_cosmx"))
    open(os.path.join(roots["tmp"], "release", "inputs", "coad_cosmx", "tma_infer.npz"), "w").write("b")
    for rel in ("cache/ebb_flow/coad/v7/m.parquet", "cache/_shared/ref.pkl",
                "outputs/adapted/proseg/coad/adata.h5ad", "outputs/figures/figure_1/a.pdf",
                "outputs/source_data/figure_1/a/x.parquet", "outputs/tables/s/t.csv"):
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        open(os.path.join(out, rel), "w").write(rel)
    os.makedirs(os.path.join(roots["tmp"], "work", "infer", "coad", "tx"))
    open(os.path.join(roots["tmp"], "work", "infer", "coad", "tx", "part-0000.parquet"), "w").write("x")
    return roots


def test_files_go_to_their_stage(full):
    arcs = {stage: {a for _, a in items} for stage, items in package.plan().items()}
    R = package.ROOT
    assert f"{R}/data/spatch/coad/tma.npz" in arcs["inputs"]
    assert f"{R}/results/new_segger/coad/segger_anndata.h5ad" in arcs["inputs"]
    assert any(a.startswith(f"{R}/results/proseg/coad_cosmx/") for a in arcs["inputs"])
    assert arcs["models"] == {f"{R}/results/coad/v7/{f}"
                              for f in ("chkpoint.pt", "config.yaml", "provenance.json")}
    assert arcs["outputs"] == {f"{R}/results/coad/v7/ef.h5ad", f"{R}/results/coad/v7/ef.parquet",
                            f"{R}/release/inputs/coad_cosmx/tma_infer.npz"}
    assert arcs["cross_outputs"] == {f"{R}/results/cross/v7/coad__to__ov/ef.h5ad",
                                  f"{R}/results/cross/v7/coad__to__ov/ef.parquet"}
    assert {f"{R}/cache/ebb_flow/coad/v7/m.parquet", f"{R}/cache/_shared/ref.pkl",
            f"{R}/outputs/adapted/proseg/coad/adata.h5ad"} == arcs["cache"]
    assert len(arcs["figures"]) == 3
    assert not any("work/" in a or a.endswith(".partial") for s in arcs.values() for a in s)


def test_archives_rebuild_the_deposit_and_leave_it_untouched(full, tmp_path_factory):
    before = digest_tree(full["tmp"])
    dest = str(tmp_path_factory.mktemp("archives"))
    written = package.write(package.plan(), dest, log=lambda *a: None)
    assert {os.path.basename(p) for p in written} == {f"ebbf_deposit_{s}.tar" for s in package.STAGES}
    assert digest_tree(full["tmp"]) == before

    unpacked = str(tmp_path_factory.mktemp("unpacked"))
    for p in written:
        with tarfile.open(p) as tar:
            tar.extractall(unpacked, filter="data")
    root = os.path.join(unpacked, package.ROOT)
    assert open(os.path.join(root, "cache/ebb_flow/coad/v7/m.parquet")).read() == \
        "cache/ebb_flow/coad/v7/m.parquet"
    rows = open(os.path.join(dest, "MANIFEST.tsv")).read().splitlines()[1:]
    for row in rows:
        stage, arc, size, sha = row.split("\t")
        p = os.path.join(unpacked, arc)
        assert os.path.getsize(p) == int(size)
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == sha
    assert os.path.isfile(os.path.join(root, "MANIFEST", "cache.tsv"))


def test_rewriting_one_stage_keeps_the_others_in_the_manifest(full, tmp_path_factory):
    dest = str(tmp_path_factory.mktemp("archives"))
    package.write(package.plan(), dest, checksums=False, log=lambda *a: None)
    n = len(open(os.path.join(dest, "MANIFEST.tsv")).read().splitlines())
    package.write(package.plan(["cache"]), dest, checksums=False, log=lambda *a: None)
    assert len(open(os.path.join(dest, "MANIFEST.tsv")).read().splitlines()) == n


def test_archive_folder_must_be_outside_the_deposit(full):
    with pytest.raises(package.PackageError, match="lies inside"):
        package.write(package.plan(["models"]), os.path.join(full["tmp"], "archives"))
    with pytest.raises(package.PackageError, match="unknown stages"):
        package.plan(["model"])
