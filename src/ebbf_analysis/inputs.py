"""Every file the pipeline reads from the deposit, and a check that it exists.

`requirements()` enumerates the files together with what needs them; `check()`
reports which are present. `ebbf-analysis check-inputs` prints the result.
docs/DATA.md describes the same layout.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd

from ebbf_analysis import io
from ebbf_analysis import registry as reg
from ebbf_analysis.config import ConfigError, get_config


@dataclass(frozen=True)
class Requirement:
    group: str          # what needs it (shown in the report)
    path: str           # absolute path ("" if its root is not configured)
    kind: str = "file"  # "file" | "dir"
    note: str = ""

    def exists(self) -> bool:
        if not self.path:
            return False
        return os.path.isdir(self.path) if self.kind == "dir" else os.path.isfile(self.path)


def _p(fn, *args) -> str:
    try:
        return fn(*args)
    except ConfigError:
        return ""


def _sample_bundle(cancer: str) -> list[Requirement]:
    g = "sample bundle (all stages)"
    return [Requirement(g, _p(io.transcripts_path, cancer)),
            Requirement(g, _p(io.boundaries_path, cancer, True)),
            Requirement(g, _p(io.boundaries_path, cancer, False)),
            Requirement(g, _p(lambda c: os.path.join(io.sample_dir(c), "tma.npz"), cancer)),
            Requirement(g, _p(lambda c: os.path.join(io.sample_dir(c), "tma_shapes.parquet"), cancer))]


def _ebbf_run(cancer: str, method: str, version: str, group: str) -> list[Requirement]:
    def path(i):
        return _p(lambda: io.ebbf_output_paths(cancer, method, version)[i])
    return [Requirement(group, path(0)), Requirement(group, path(1))]


def _baselines(cancer: str) -> list[Requirement]:
    from ebbf_analysis.adapters import PROSEG_OUTPUT, SEGGER_OUTPUT
    g = "Proseg and Segger outputs (Fig 1)"
    return [Requirement(g, _p(lambda: os.path.join(io.get_results_folder(cancer, reg.PROSEG),
                                                   PROSEG_OUTPUT)), "dir"),
            Requirement(g, _p(lambda: os.path.join(io.get_results_folder(cancer, reg.SEGGER),
                                                   SEGGER_OUTPUT)))]


def _references() -> list[Requirement]:
    from ebbf_analysis.references import files
    out = []
    for name in files.REFERENCE_FILES:
        atlas = name.rsplit("_", 1)[0]
        if name.endswith("_harmonized"):
            continue                          # optional: built from the raw atlas if absent
        note = ""
        if name.endswith("_raw") and atlas in ("luca", "breast", "kidney", "colon"):
            if _p(files.provided_harmonized, atlas):
                continue                      # a provided harmonized atlas replaces the raw file
            note = f"or provide {atlas}_harmonized"
        out.append(Requirement("scRNAseq references", _p(files.reference_file, name), note=note))
    return out


def _linghua_images() -> list[Requirement]:
    out = [Requirement("aSMA image (vessel wall, Fig 3)",
                       _p(io.morphology_path, c, 3)) for c in _vessel_samples()]
    smc = "P17_AIS"
    out += [Requirement("SMC patch script (Fig 3)", _p(io.morphology_path, smc, ch))
            for ch in range(4)]
    out.append(Requirement("SMC patch script (Fig 3)", _p(io.he_path, smc)))
    raw = get_config().raw_root
    mapping = os.path.join(raw, "linghua", "raw", "mapping.json") if raw else ""
    out.append(Requirement("axial gallery script (Fig 3)", mapping))
    if mapping and os.path.isfile(mapping):
        folder = json.load(open(mapping)).get(reg.LINGHUA_CANCER2RAW_FOLDER["P17_LUAD"])
        if folder:
            out.append(Requirement("axial gallery script (Fig 3)",
                                   os.path.join(raw, "linghua", "raw", folder, "morphology.ome.tif")))
    return out


def _vessel_samples() -> list[str]:
    d = get_config().vessel_curation_dir
    if not d or not os.path.isdir(d):
        return []
    return sorted(os.path.basename(f)[:-len("_vessels.parquet")]
                  for f in glob.glob(os.path.join(d, "*_vessels.parquet")))


def requirements(samples: Optional[Iterable[str]] = None) -> list[Requirement]:
    """All inputs, for `samples` (default: every sample)."""
    samples = list(reg.ALL_CANCERS if samples is None else samples)
    req = []
    for c in samples:
        req += _sample_bundle(c)
        req += _baselines(c)
    req += [Requirement("EBB&Flow models (stage 1; inference, nuclear ablation)",
                        _p(lambda: os.path.join(io.model_dir(c), f)))
            for c in samples for f in ("config.yaml", "chkpoint.pt")]
    for c in samples:
        req += _ebbf_run(c, reg.EBBF, reg.RELEASE, "EBB&Flow outputs (stage 2; all figures)")
    req += [r for m, c in reg.cross_pairs() if c in samples
            for r in _ebbf_run(c, reg.EBBF_CROSS, reg.cross_version(m),
                               "EBB&Flow cross-application outputs (stage 2; Fig 1, supp)")]
    if "cervical_atera" in samples:
        req.append(Requirement("morphology_focus (Fig 2 examples)",
                               _p(io.morphology_focus_dir, "cervical_atera"), "dir"))
    req += _references()
    vd = get_config().vessel_curation_dir or ""
    curated = _vessel_samples()
    req += [Requirement("vessel curation (Fig 3)", os.path.join(vd, f"{c}_{k}.parquet") if vd else "")
            for c in curated for k in ("vessels", "lumens")]
    if not curated:
        req.append(Requirement("vessel curation (Fig 3)",
                               os.path.join(vd, "<sample>_vessels.parquet") if vd else "",
                               note="no curated samples found"))
    req += _linghua_images()
    return req


def size_of(path: str) -> int:
    """Bytes in a file, or in everything under a directory (0 if absent)."""
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for d, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(d, f)) for f in files
                     if not os.path.islink(os.path.join(d, f)))
    return total


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def check(samples: Optional[Iterable[str]] = None, sizes: bool = False) -> pd.DataFrame:
    rows = []
    for r in requirements(samples):
        ok = r.exists()
        rows.append(dict(group=r.group, path=r.path or "<root not configured>", kind=r.kind,
                         note=r.note, exists=ok,
                         bytes=(size_of(r.path) if (sizes and ok) else None)))
    return pd.DataFrame(rows).drop_duplicates("path")


def report(df: pd.DataFrame, max_missing: int = 10) -> str:
    lines = []
    for group, g in df.groupby("group", sort=False):
        n_ok, n = int(g["exists"].sum()), len(g)
        size = (f", {human(g['bytes'].fillna(0).sum())}" if g["bytes"].notna().any() else "")
        lines.append(f"{'ok ' if n_ok == n else 'MISSING'} {group}: {n_ok}/{n} present{size}")
        for _, r in g[~g["exists"]].head(max_missing).iterrows():
            lines.append(f"      missing: {r['path']}" + (f"  ({r['note']})" if r["note"] else ""))
        if (~g["exists"]).sum() > max_missing:
            lines.append(f"      ... and {int((~g['exists']).sum()) - max_missing} more")
    return "\n".join(lines)
