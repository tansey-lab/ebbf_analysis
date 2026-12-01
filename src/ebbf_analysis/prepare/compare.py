"""Check a rebuilt sample bundle against the same sample in another deposit.

    ebbf-analysis compare-inputs <sample> --against /path/to/other/deposit

Compares, part by part: the transcripts (rows, columns, and an order-free fingerprint of
every column both share), the nucleus and cell polygons (ids in order, and geometry), the
regions (tma_shapes.parquet) and every array of tma.npz both share. Prints one line per
check and returns the number of checks that differ.
"""
from __future__ import annotations

import os

import geopandas as gpd
import numpy as np
import polars as pl
import shapely

from ebbf_analysis import io
from ebbf_analysis.config import configure, get_config

TMA_KEYS = ("genes", "nuc_cell_id", "nuc_xy", "nuc_ellipse_mat", "boxes", "nuc_total_tx_counts",
            "nuc_cell_counts", "nuc_countmat_nuc_idx", "nuc_countmat_gene_idx",
            "nuc_countmat_counts", "cell_triangle_num")


class _Report:
    def __init__(self, log):
        self.log, self.n_diff = log, 0

    def check(self, name: str, same: bool, detail: str = ""):
        self.n_diff += not same
        self.log(f"  {'same' if same else 'DIFF'}  {name}{'  ' + detail if detail else ''}")


def _paths(sample: str, deposit: str) -> dict:
    cfg = get_config()
    configure(deposit=deposit, output=cfg.output)
    try:
        d = io.sample_dir(sample)
        return {"dir": d, "points": io.transcripts_path(sample),
                "nuclei": io.boundaries_path(sample, True), "cells": io.boundaries_path(sample, False),
                "regions": os.path.join(d, "tma_shapes.parquet"), "tma": os.path.join(d, "tma.npz")}
    finally:
        configure(deposit=cfg.deposit, output=cfg.output)


def _fingerprint(path: str, columns: list[str]) -> dict:
    lf = pl.scan_parquet(path)
    return (lf.select([pl.len().alias("rows")] +
                      [pl.col(c).cast(pl.String).hash(seed=0).sum().alias(c) for c in columns])
            .collect(engine="streaming").row(0, named=True))


def _compare_points(a: str, b: str, r: _Report):
    sa, sb = pl.scan_parquet(a).collect_schema(), pl.scan_parquet(b).collect_schema()
    r.check("transcript columns", list(sa.names()) == list(sb.names()),
            f"{list(sa.names())} vs {list(sb.names())}")
    shared = [c for c in sa.names() if c in sb.names()]
    r.check("transcript types", all(sa[c] == sb[c] for c in shared),
            ", ".join(f"{c}: {sa[c]} vs {sb[c]}" for c in shared if sa[c] != sb[c]))
    fa, fb = _fingerprint(a, shared), _fingerprint(b, shared)
    r.check("transcript rows", fa["rows"] == fb["rows"], f"{fa['rows']:,} vs {fb['rows']:,}")
    for c in shared:
        r.check(f"transcripts.{c} (all values)", fa[c] == fb[c])
    ext = [pl.scan_parquet(p).select(pl.col("x").min().alias("x0"), pl.col("y").min().alias("y0"),
                                     pl.col("x").max().alias("x1"), pl.col("y").max().alias("y1"))
           .collect(engine="streaming").row(0) for p in (a, b)]
    r.log(f"        transcript extent {np.round(ext[0], 1).tolist()} vs {np.round(ext[1], 1).tolist()}")


def _compare_polygons(name: str, a: str, b: str, r: _Report):
    ga, gb = gpd.read_parquet(a), gpd.read_parquet(b)
    r.check(f"{name} count", len(ga) == len(gb), f"{len(ga):,} vs {len(gb):,}")
    same_ids = len(ga) == len(gb) and (ga.index.astype(str) == gb.index.astype(str)).all()
    r.check(f"{name} ids, in order", same_ids,
            "" if same_ids else f"{len(set(ga.index.astype(str)) ^ set(gb.index.astype(str))):,} differ")
    if same_ids:
        equal = shapely.equals_exact(ga.geometry.values, gb.geometry.values, tolerance=1e-4)
        r.check(f"{name} geometry", bool(equal.all()), f"{(~equal).sum():,} differ")
    r.log(f"        {name} extent {np.round(ga.total_bounds, 1).tolist()} vs {np.round(gb.total_bounds, 1).tolist()}")


def _compare_regions(a: str, b: str, r: _Report):
    ra, rb = gpd.read_parquet(a), gpd.read_parquet(b)
    same_n = len(ra) == len(rb)
    r.check("regions count", same_n, f"{len(ra)} vs {len(rb)}")
    if same_n:
        diff = np.abs(ra.geometry.bounds.values - rb.geometry.bounds.values).max()
        r.check("regions bounds", diff < 1e-3, f"max difference {diff:.3f} um")
    r.log(f"        first region {np.round(ra.geometry.iloc[0].bounds, 1).tolist()} vs "
          f"{np.round(rb.geometry.iloc[0].bounds, 1).tolist()}")


def _compare_tma(a: str, b: str, r: _Report):
    with np.load(a, allow_pickle=True) as za, np.load(b, allow_pickle=True) as zb:
        for k in TMA_KEYS:
            if k not in za.files or k not in zb.files:
                where = [name for name, z in (("this deposit", za), ("the other", zb)) if k not in z.files]
                r.check(f"tma.npz {k}", False, "missing in " + " and ".join(where))
                continue
            x, y = za[k], zb[k]
            if x.shape != y.shape:
                r.check(f"tma.npz {k}", False, f"shape {x.shape} vs {y.shape}")
            elif x.dtype.kind in "fc":
                d = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
                r.check(f"tma.npz {k}", d < 1e-4, f"max difference {d:.3g}")
            else:
                r.check(f"tma.npz {k}", bool((x.astype(str) == y.astype(str)).all()))


def compare(sample: str, against: str, log=print) -> int:
    """Compare `sample` in the configured deposit with the same sample in `against`."""
    a, b = _paths(sample, get_config().root("deposit")), _paths(sample, against)
    r = _Report(log)
    log(f"[compare] {sample}: {a['dir']}\n           against {b['dir']}")
    steps = [("transcripts", lambda: _compare_points(a["points"], b["points"], r)),
             ("nuclei", lambda: _compare_polygons("nuclei", a["nuclei"], b["nuclei"], r)),
             ("cells", lambda: _compare_polygons("cells", a["cells"], b["cells"], r)),
             ("regions", lambda: _compare_regions(a["regions"], b["regions"], r)),
             ("tma.npz", lambda: _compare_tma(a["tma"], b["tma"], r))]
    for name, step in steps:
        try:
            step()
        except Exception as e:      # a missing or unreadable part is itself a difference
            r.check(name, False, f"{type(e).__name__}: {e}")
    log(f"[compare] {sample}: {'identical' if not r.n_diff else f'{r.n_diff} difference(s)'}")
    return r.n_diff
