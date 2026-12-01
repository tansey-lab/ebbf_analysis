"""Where the deposit is, and where this package writes.

Everything is read from one deposit folder, which has a fixed layout:

    <deposit>/
        data/<dataset>/<sample>/          preprocessed sample bundles (spatialdata.zarr,
                                          tma.npz, tma_shapes.parquet)
        raw/                              morphology and H&E images (lung cohort)
        vessel_curation/                  curated vessels and lumens
        references/                       scRNAseq atlases
        results/proseg/, results/new_segger/
                                          Proseg and Segger outputs
        results/<sample>/v7/              EBB&Flow model (stage 1) and outputs (stage 2)
        results/cross/v7/                 EBB&Flow cross-application outputs (stage 2)
        release/inputs/                   EBB&Flow inference inputs (stage 2)
        work/                             scratch space for training and inference

The analyses (stage 3) write their results to <output>/cache/ and the figure scripts
(stage 4) write to <output>/outputs/. The output folder is the deposit itself unless
another is given, so the computed results are deposited alongside the data.

Set the deposit with $EBBF_DEPOSIT (or `ebbf-analysis --deposit`), and an output
folder elsewhere with $EBBF_OUTPUT (or `--output`). `configure()` does the same
from Python.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ENV_DEPOSIT = "EBBF_DEPOSIT"
ENV_OUTPUT = "EBBF_OUTPUT"


class ConfigError(RuntimeError):
    pass


def repo_root() -> Optional[Path]:
    """The ebbf_analysis checkout this package runs from (the directory holding
    its pyproject.toml), or None for a non-editable install."""
    for parent in Path(__file__).resolve().parents:
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file() and 'name = "ebbf-analysis"' in pyproject.read_text():
            return parent
    return None


@dataclass(frozen=True)
class Config:
    deposit: Optional[str] = None
    output: Optional[str] = None

    def _under_deposit(self, *parts: str) -> Optional[str]:
        return os.path.join(self.deposit, *parts) if self.deposit else None

    def _under_output(self, *parts: str) -> Optional[str]:
        base = self.output or self.deposit
        return os.path.join(base, *parts) if base else None

    @property
    def data_root(self):
        return self._under_deposit("data")

    @property
    def results_root(self):
        return self._under_deposit("results")

    @property
    def raw_root(self):
        return self._under_deposit("raw")

    @property
    def reference_root(self):
        return self._under_deposit("references")

    @property
    def vessel_curation_dir(self):
        return self._under_deposit("vessel_curation")

    @property
    def release_root(self):
        return self._under_deposit("release")

    @property
    def work_root(self):
        return self._under_deposit("work")

    @property
    def cache_root(self):
        return self._under_output("cache")

    @property
    def output_root(self):
        return self._under_output("outputs")

    def root(self, name: str) -> str:
        """Return a location, failing loudly (with how to set it) when no deposit is set."""
        value = getattr(self, name)
        if value is None:
            raise ConfigError(f"no deposit is configured (needed for {name}). Set "
                              f"${ENV_DEPOSIT}, pass --deposit, or call "
                              f"ebbf_analysis.config.configure(deposit=...).")
        return value


def _path(p: Optional[str]) -> Optional[str]:
    return os.path.abspath(os.path.expanduser(os.path.expandvars(p))) if p else None


_CONFIG: Optional[Config] = None


def get_config() -> Config:
    """The active configuration (from the environment on first use)."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = Config(_path(os.environ.get(ENV_DEPOSIT)), _path(os.environ.get(ENV_OUTPUT)))
    return _CONFIG


def configure(deposit: Optional[str] = None, output: Optional[str] = None) -> Config:
    """Replace the active configuration. Arguments left out fall back to
    $EBBF_DEPOSIT and $EBBF_OUTPUT."""
    global _CONFIG
    _CONFIG = Config(_path(deposit or os.environ.get(ENV_DEPOSIT)),
                     _path(output or os.environ.get(ENV_OUTPUT)))
    return _CONFIG
