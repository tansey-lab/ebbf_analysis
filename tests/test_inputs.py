import os

from conftest import write_ebbf, write_proseg, write_segger
from ebbf_analysis import inputs
from ebbf_analysis.cli import main as cli_main


def test_check_reports_present_and_missing(roots, capsys):
    write_proseg(roots["results"], "coad", ["c1", "c2"])
    write_segger(roots["results"], "coad", ["c1", "c2"])
    write_ebbf(os.path.join(roots["results"], "coad", "v7"))
    df = inputs.check(["coad"]).set_index("path")
    bundle = df[df["group"] == "sample bundle (all stages)"]
    assert len(bundle) == 5 and bundle["exists"].all()
    assert df[df["group"] == "Proseg and Segger outputs (Fig 1)"]["exists"].all()
    assert df[df["group"].str.startswith("EBB&Flow outputs")]["exists"].all()
    assert not df[df["group"].str.startswith("EBB&Flow models")]["exists"].any()
    # cross-application runs for coad (spatch cohort: from hcc, from ov) were never written
    cross = df[df["group"].str.startswith("EBB&Flow cross")]
    assert len(cross) == 4 and not cross["exists"].any()
    refs = df[df["group"] == "scRNAseq references"]
    assert len(refs) and refs.index.str.startswith(roots["refs"]).all()

    rc = cli_main(["check-inputs", "--samples", "coad"])
    out = capsys.readouterr().out
    assert rc == 1 and "ok  sample bundle (all stages): 5/5 present" in out
    assert "MISSING EBB&Flow cross-application outputs" in out
