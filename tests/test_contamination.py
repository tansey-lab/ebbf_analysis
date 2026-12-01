import os

import pandas as pd
import pytest

import synthetic_atlases as synth
import synthetic_samples as samples
from ebbf_analysis import registry as reg
from ebbf_analysis.cli import main as cli_main
from conftest import deposit
from ebbf_analysis.references import atlases, build


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    synth.write_all(str(d))
    return str(d)


@pytest.fixture
def world(raw_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(atlases, "SUBSAMPLE_N_PER_CLASS", 100)
    atlases._SUBSAMPLED.clear(); build._PANEL_FP_MEMO.clear(); build._REFERENCE_MEMO.clear()
    return deposit(tmp_path, references=raw_dir)


def frames(root):
    return {os.path.relpath(os.path.join(r, f), root): pd.read_parquet(os.path.join(r, f))
            for r, _, fs in os.walk(root) for f in fs if f.endswith(".parquet")}


def test_all_metrics_cached_under_output_root(world):
    from ebbf_analysis.analyses import contamination as ca
    samples.make_sample(world["data"], world["results"], "coad", "spatch")
    before = sorted(os.listdir(world["results"]))
    res = ca.compute_all_metrics("coad", reg.EBBF, "v7", include_scrna=True)
    assert set(res) == set(ca.ALL_METRICS) and all(len(df) for df in res.values())
    files = frames(os.path.join(world["out"], "cache"))
    assert sum(f.startswith("ebb_flow/coad/v7/") for f in files) == 5
    assert sum(f.startswith("scRNAseq/coad/") for f in files) == 4
    assert sorted(os.listdir(world["results"])) == before
    assert set(ca.contamination_enrichment("coad", reg.EBBF, "v7")["method"]) == {reg.EBBF}
    with_ref = ca.contamination_enrichment("coad", reg.EBBF, "v7", include_scrna=True)
    assert set(with_ref["method"]) == {reg.EBBF, reg.SCRNASEQ}


def test_fov_margin_and_nan_centroids_on_cosmx(world):
    from ebbf_analysis.analyses import contamination as ca
    samples.make_sample(world["data"], world["results"], "coad_cosmx", "spatch_cosmx",
                        cosmx=True, nan_centroids=25)
    samples.make_sample(world["data"], world["results"], "coad", "spatch")
    cos = ca.contamination_enrichment("coad_cosmx", reg.MM_SEGMENTATION, include_scrna=False)
    xen = ca.contamination_enrichment("coad", reg.MM_SEGMENTATION, include_scrna=False)
    assert cos["n_cells"].sum() < xen["n_cells"].sum()          # interior only
    bleed = ca.bleed_df("coad_cosmx", reg.MM_SEGMENTATION)
    assert len(bleed) and bleed["distance"].notna().all()       # NaN cells dropped


def test_bleed_attribution_mechanisms(world):
    from ebbf_analysis.analyses import bleed_attribution as ba
    samples.make_sample(world["data"], world["results"], "coad", "spatch")
    curve, pctl = ba.dataset_summaries("coad")
    assert set(curve["mechanism"]) == set(ba.MECH_ORDER)
    assert (curve.groupby("mechanism")["cum_frac"].apply(lambda s: s.is_monotonic_increasing)).all()
    assert list(pctl["percentile"]) == ba.PERCENTILES and pctl["n_assigned"].iloc[0] > 0
    assert os.listdir(os.path.join(world["out"], "cache", "bleed_attribution"))


def test_cli_contamination_logs_missing_methods(world, capsys):
    samples.make_sample(world["data"], world["results"], "coad", "spatch")
    rc = cli_main(["contamination", "--samples", "coad", "--task-source", "benchmark",
                   "--skip-null"])
    err = capsys.readouterr().err
    # Platform segmentation and EBB&Flow exist; Proseg and Segger outputs were never provided.
    assert rc == 1 and "done: 2 ok, 2 failed" in err


def test_task_lists():
    from ebbf_analysis.analyses import contamination as ca
    assert len(ca.benchmark_tasks()) == 4 * len(reg.ALL_CANCERS)
    assert ("coad", "v7", reg.EBBF) in ca.benchmark_tasks()
    assert len(ca.cross_tasks()) == 144
    assert ("P4_AAH", "v7/from_P17_LUAD", reg.EBBF_CROSS) in ca.cross_tasks()
    assert ca.tasks("both") == ca.benchmark_tasks() + ca.cross_tasks()
