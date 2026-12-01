import ast
import glob
import os

import pandas as pd
import pytest

import synthetic_atlases as synth
import synthetic_splits as ss
from ebbf_analysis import registry as reg
from ebbf_analysis.cli import main as cli_main
from conftest import deposit
from ebbf_analysis.references import atlases, build

KW = dict(cancer="coad", method=reg.EBBF, version="v7")


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    synth.write_all(str(d))
    return str(d)


def make_world(tmp_path, raw_dir):
    atlases._SUBSAMPLED.clear(); build._PANEL_FP_MEMO.clear(); build._REFERENCE_MEMO.clear()
    roots = deposit(tmp_path, references=raw_dir)
    built = ss.make_split_sample(roots["data"], side=28, split_frac=0.45)
    ss.write_ebbf_run(roots["results"], built)
    return roots


def results(out):
    return {os.path.basename(p): pd.read_parquet(p)
            for p in glob.glob(f"{out}/cache/ebb_flow/coad/v7/*.parquet")}


@pytest.fixture(scope="module")
def world(tmp_path_factory, raw_dir):
    from ebbf_analysis.analyses import split_cell, split_discriminant, split_embedding, split_neighborhood
    atlases.SUBSAMPLE_N_PER_CLASS = 100
    roots = make_world(tmp_path_factory.mktemp("w"), raw_dir)
    split_cell.compute_all_split_metrics(**KW)
    split_discriminant.compute_all_split_discriminant(**KW)
    split_embedding.compute_all_split_embedding(**KW)
    for ts in split_neighborhood._TYPING_SOURCES:
        split_neighborhood.compute_all_split_neighborhood(**KW, typing_source=ts)
    return roots, results(roots["out"])


def test_all_split_analyses_cache_under_output_root(world):
    roots, res = world
    prefixes = {n.split("_annot")[0].split("_min_d")[0] for n in res}
    assert {"split_cell_families", "split_cell_metrics", "split_cell_geometry",
            "split_bracket_stats", "split_nbhd_pairs", "split_nbhd_enrichment"} <= prefixes
    assert all(len(df) for df in res.values())
    assert not glob.glob(f"{roots['results']}/**/*split*", recursive=True)
    fam = next(df for n, df in res.items() if n.startswith("split_cell_families"))
    assert fam.groupby("parent_cell_id").size().min() >= 2          # >= 2 daughters


def test_no_builtin_hash_seeding():
    # hash() of str is randomized per process; seeding from it is irreproducible.
    root = os.path.join(os.path.dirname(__file__), "..", "src", "ebbf_analysis")
    offenders = []
    for path in glob.glob(f"{root}/**/*.py", recursive=True):
        for node in ast.walk(ast.parse(open(path).read())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "hash":
                offenders.append(f"{os.path.relpath(path, root)}:{node.lineno}")
    assert not offenders, offenders


def test_cli_split_cells_skips_samples_without_ebbf(tmp_path, raw_dir, capsys):
    make_world(tmp_path, raw_dir)
    rc = cli_main(["split-cells", "--samples", "coad", "hcc"])
    err = capsys.readouterr().err
    assert rc == 0 and "no EBB&Flow output: ['hcc']" in err and "done: 1 ok" in err


def test_precompute_caches_the_figure_pair_embedding(world, monkeypatch):
    from ebbf_analysis.analyses import split_discriminant as sd
    pair = ("Macrophage", "Tumor")
    monkeypatch.setitem(sd.FIGURE_PAIRS, KW["cancer"], [pair])
    assert not sd.is_cached_embedding(KW["cancer"], *pair, KW["version"])
    out = sd.compute_all_split_discriminant(**KW)
    assert len(out[f"split_discriminant_embedding_{pair[0]}_{pair[1]}"])
    assert sd.is_cached_embedding(KW["cancer"], *pair, KW["version"])   # what the figure script probes
    # warm: nothing is rebuilt (the figure script never needs the inputs)
    monkeypatch.setattr(sd, "build_split_and_anchored",
                        lambda *a, **k: pytest.fail("rebuilt on a warm cache"))
    sd.compute_all_split_discriminant(**KW)
