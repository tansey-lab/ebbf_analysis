import glob
import os
import subprocess
import sys

import pytest

import synthetic_fig3 as f3
from ebbf_analysis.cli import main as cli_main
from conftest import deposit
from ebbf_analysis.references import atlases, build

C, V = "P17_LUAD", "v7"


def make_world(root):
    atlases._SUBSAMPLED.clear(); build._PANEL_FP_MEMO.clear(); build._REFERENCE_MEMO.clear()
    r = deposit(root)
    f3.make_fig3_sample(r["data"], r["results"], r["raw"], r["vessels"])
    return r


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from ebbf_analysis.analyses import (denovo_cell, denovo_size, denovo_umap,
                                        orphan_recovery, vessel_wall)
    atlases.SUBSAMPLE_N_PER_CLASS = 200
    r = make_world(tmp_path_factory.mktemp("fig3"))
    before = sorted(glob.glob(f"{r['results']}/**", recursive=True))
    out = dict(
        loads=denovo_cell.denovo_cell_loads(C, V),
        comparator=denovo_cell.denovo_quality_comparator_table(C, V),
        size=denovo_size.compute_all(C, V),
        orphan=orphan_recovery.orphan_recovery(cancer=C),
        umap={p: denovo_umap.run_sample(C, p) for p in denovo_umap.PROFILES},
    )
    vessel_wall.build(); vessel_wall.merge()
    out["vessel"] = {q: vessel_wall._read(q) for q in vessel_wall.QUANTITIES}
    r["results_untouched"] = sorted(glob.glob(f"{r['results']}/**", recursive=True)) == before
    return r, out


def test_denovo_outputs(world):
    _, out = world
    loads = out["loads"]
    assert {"is_anchored", "n_tx", "marker_tx"} <= set(loads.columns)
    assert loads["is_anchored"].any() and (~loads["is_anchored"]).any()
    assert set(out["comparator"]["population"]) == {"ef_anchored", "ef_denovo", "mm"} or \
        {"ef_anchored", "ef_denovo"} <= set(out["comparator"]["population"])
    assert len(out["size"])


def test_orphan_recovery_finds_planted_orphans(world):
    _, out = world
    row = out["orphan"].iloc[0]
    assert row["n_orphans"] == 400
    assert row["obs_rate"] > row["null_mean"]        # Nucleus-free cells were planted at de novo cells


def test_denovo_umap_both_profiles(world):
    _, out = world
    for profile, res in out["umap"].items():
        assert set(res["emb"]["is_anchored"]) == {True, False}
        assert (res["emb"].groupby("is_anchored").size().nunique()) == 1   # balanced draw
        assert {"All"} <= set(res["summary"]["group"])


def test_vessel_wall_quantities(world):
    _, out = world
    for q, df in out["vessel"].items():
        assert len(df), q
    assert out["vessel"]["ordering"]["vessel_id"].nunique() == 3


def test_writes_only_under_output_root(world):
    r, _ = world
    assert r["results_untouched"]
    for sub in ("ebb_flow/P17_LUAD/v7", "orphan_recovery", "vessel_wall"):
        assert glob.glob(f"{r['out']}/cache/{sub}/*")


def test_vessel_module_imports_without_config():
    code = ("import ebbf_analysis.analyses.vessel_wall as v; "
            "print(callable(v.cohort))")
    env = {k: v for k, v in os.environ.items() if k != "EBBF_DEPOSIT"}
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert res.returncode == 0 and res.stdout.strip() == "True", res.stderr[-400:]


def test_cli_denovo_umap_skips_samples_without_ebbf(world, capsys):
    rc = cli_main(["denovo-umap", "--samples", C, "P4_AAH"])
    err = capsys.readouterr().err
    assert rc == 0 and "no EBB&Flow output: ['P4_AAH']" in err and "done: 1 ok" in err
