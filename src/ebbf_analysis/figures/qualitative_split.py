"""
Qualitative per-split renderer for EBB&Flow daughter cells.

Companion to `analyses.split_cell`: that module produces the quantitative
metrics (entropy, enrichment, marker_frac) and the family table; this module
visualizes a single split in image + transcript space (Fig. 3j-m) to show
*why* a split is justified (or, when used as a failure-mode survey, where
EBB&Flow is overcalling).

Per-split layout — 2-panel figure:

    [ composite stain image ]  [ Tx by predicted type ]  | metric strip

The stain panel composites DAPI + any requested channels into a single RGB
merge with fixed per-stain colors. The metric strip summarizes per-cell
contamination / marker enrichment / C:M ratio.

Entry points
------------
    SplitContext(cancer, version, ...)
        Heavyweight loader: families table, metrics parquet, polygon GDFs,
        image handles, scref marker gene sets. Reuse across many
        parent_cell_ids in a batch.

    render_single_example(ctx, example, ...) -> matplotlib.Figure
        Render one split as a 2-panel figure.

    render_single_examples(ctx, examples, output_dir, ...)
        Batch entry point: render each `SinglePanelExample` as its own
        figure and save to disk. One file per example.

Coordinate convention
---------------------
Xenium transcript coords are in microns with origin at top-left, y
increasing downward. Image pixel coords match (no flip). Conversion is a
single scalar `pixel_size_um` (typically 0.2125 µm/px for Xenium 5K).
Polygon coords from `nucleus_boundaries/shapes.parquet` and
`cell_boundaries/shapes.parquet` are in the same micron frame.

This module is read-only — it does not write any cache files (except the
daughter_ef_map parquet, which is a pure data-join artifact keyed by the
split-family definition). All metric / geometry caches are produced by
`analyses.split_cell`; this module is purely a visualization layer over them.
"""

from __future__ import annotations

import os
import re
import functools
from dataclasses import dataclass
from typing import Optional, Iterable, Sequence

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
import tifffile

# pyvips is the primary path for image cropping — it does lazy region reads
# on tiled OME-TIFFs without materializing the full slide. tifffile is the
# fallback for environments where pyvips isn't installed.
try:
    import pyvips
    _HAVE_PYVIPS = True
except ImportError:
    _HAVE_PYVIPS = False
import geopandas as gpd

from ebbf_analysis.figures.output import attach_data
from ebbf_analysis.io import (load_tx_lazyframe)
from ebbf_analysis.analyses.split_cell import (split_cell_entropy, _nucleus_shapes_path, _cell_boundary_shapes_path, DEFAULT_MIN_SPLIT_FRACTION, DEFAULT_MIN_DAUGHTER_N_TX, DEFAULT_MIN_PARENT_N_TX, DEFAULT_MIN_DAUGHTERS, _cache_path as _split_cache_path, _geometry_params as _split_geometry_params)


# =============================================================================
# Image-channel discovery
# =============================================================================
# Default Xenium 5K morphology_focus layout: 4 single-channel OME-TIFFs named
# `chNNNN_<stain>.ome.tif`. Channel order is determined by the leading
# NNNN integer; the stain label is the suffix after the underscore.

_CH_FILENAME_RE = re.compile(r"^ch(\d{4})_(.+)\.ome\.tif$", re.IGNORECASE)


@dataclass(frozen=True)
class ImageChannel:
    """One morphology-focus channel for a Xenium dataset."""
    index: int            # 0,1,2,3 from filename
    label: str            # human-friendly label (e.g. "DAPI", "ATP1A1 / CD45 / E-Cadherin")
    path: str             # absolute path to the OME-TIFF
    raw_stain: str        # original stain string from filename, lowercased

    @staticmethod
    def _prettify(raw_stain: str) -> str:
        """Convert filename stain string to a publication-friendly label.

        Filename conventions (Xenium 5K):
          dapi                          -> 'DAPI'
          atp1a1_cd45_e-cadherin        -> 'ATP1A1 / CD45 / E-Cadherin'
          18s                           -> '18S rRNA'
          alphasma_vimentin             -> 'αSMA / Vimentin'
        """
        s = raw_stain.lower()
        if s == 'dapi':
            return 'DAPI'
        if s == '18s':
            return '18S rRNA'
        # General path: split on underscore, prettify each token, join with ' / '
        tokens = s.split('_')
        pretty = []
        for tok in tokens:
            tok = tok.replace('-', '-')  # keep hyphens (e-cadherin)
            if tok == 'alphasma':
                pretty.append('αSMA')
            elif tok == 'cd45':
                pretty.append('CD45')
            elif tok == 'atp1a1':
                pretty.append('ATP1A1')
            elif tok == 'e-cadherin':
                pretty.append('E-Cadherin')
            elif tok == 'vimentin':
                pretty.append('Vimentin')
            else:
                pretty.append(tok.capitalize())
        return ' / '.join(pretty)


def discover_morphology_channels(morphology_dir: str) -> list[ImageChannel]:
    """Scan a Xenium morphology_focus directory for chNNNN_*.ome.tif files
    and return them in numeric order.
    """
    morphology_dir = os.fspath(morphology_dir)
    if not os.path.isdir(morphology_dir):
        raise FileNotFoundError(
            f"morphology_focus directory not found: {morphology_dir}")
    found = []
    for fname in os.listdir(morphology_dir):
        m = _CH_FILENAME_RE.match(fname)
        if not m:
            continue
        idx = int(m.group(1))
        raw = m.group(2)
        found.append(ImageChannel(
            index=idx,
            raw_stain=raw,
            label=ImageChannel._prettify(raw),
            path=os.path.join(morphology_dir, fname),
        ))
    if not found:
        raise FileNotFoundError(
            f"No chNNNN_*.ome.tif files in {morphology_dir}")
    found.sort(key=lambda c: c.index)
    return found


# =============================================================================
# Image cropping
# =============================================================================
# OME-TIFFs from the Xenium pipeline at morphology_focus level are typically
# tiled and uncompressed at level 0. We read only the crop bbox (in pixels)
# using tifffile's memmap path; this avoids materializing the full ~30k x 30k
# uint16 array per channel.

def _read_image_crop(path: str,
                     xpx_lo: int, xpx_hi: int,
                     ypx_lo: int, ypx_hi: int) -> np.ndarray:
    """Read a (ypx_lo:ypx_hi, xpx_lo:xpx_hi) crop from a single-channel OME-TIFF.

    Primary path: pyvips (libvips). Uses `pyvips.Image.new_from_file(...,
    access='sequential')` followed by `.crop(...)` and `.write_to_memory()`.
    libvips reads tiled OME-TIFFs lazily — only the tiles overlapping the
    crop are decoded — so this is fast and memory-cheap regardless of
    slide size. Essential for batch rendering across many splits.

    Fallback path: tifffile. We try `tifffile.memmap` first (zero-copy
    slice on uncompressed tiled level 0); if that fails we full-load
    page 0 and slice. The fallback is slow on big slides and warns loudly.

    Coordinates are in pixels in (image_x, image_y) order. The returned
    array is (H, W) with the standard image convention (row=y, col=x).
    The crop bbox is clipped to the image extent (negative or out-of-bounds
    indices are clamped, and a smaller crop is returned).
    """
    if _HAVE_PYVIPS:
        return _read_image_crop_pyvips(path, xpx_lo, xpx_hi, ypx_lo, ypx_hi)
    return _read_image_crop_tifffile(path, xpx_lo, xpx_hi, ypx_lo, ypx_hi)


def _read_image_crop_pyvips(path: str,
                             xpx_lo: int, xpx_hi: int,
                             ypx_lo: int, ypx_hi: int) -> np.ndarray:
    """pyvips region read. Decodes only the tiles overlapping the crop."""
    # access='random' lets vips seek; for one-shot crops 'sequential' is
    # actually faster on tiled inputs but disallows out-of-order reads,
    # which we don't need here. 'random' is the safe default for batch use
    # where the same Image may not be re-opened per crop (we open per
    # crop, so either works; 'random' avoids surprises if callers reuse).
    image = pyvips.Image.new_from_file(path, access='random')
    W, H = image.width, image.height
    # Clamp to image extent.
    x0 = max(0, int(xpx_lo)); x1 = min(W, int(xpx_hi))
    y0 = max(0, int(ypx_lo)); y1 = min(H, int(ypx_hi))
    if x1 <= x0 or y1 <= y0:
        # Crop is entirely outside the image; return a zero array of the
        # requested shape so the caller's plotting code doesn't blow up.
        return np.zeros((max(ypx_hi - ypx_lo, 1),
                          max(xpx_hi - xpx_lo, 1)), dtype=np.uint16)
    region = image.crop(x0, y0, x1 - x0, y1 - y0)
    # Single-channel uint16 → numpy view via memoryview.
    buf = region.write_to_memory()
    # Resolve dtype from the vips format string. Xenium morphology is uint16
    # but we handle uint8 / float32 defensively.
    fmt_to_np = {
        'uchar':  np.uint8,
        'ushort': np.uint16,
        'short':  np.int16,
        'uint':   np.uint32,
        'int':    np.int32,
        'float':  np.float32,
        'double': np.float64,
    }
    np_dtype = fmt_to_np.get(region.format, np.uint16)
    arr = np.frombuffer(buf, dtype=np_dtype)
    bands = region.bands  # typically 1 for single-channel OME
    arr = arr.reshape(region.height, region.width, bands)
    if bands == 1:
        arr = arr[..., 0]
    elif bands > 1:
        # Multi-band single-channel-file shouldn't happen for Xenium
        # morphology_focus, but if it does, take the first band.
        arr = arr[..., 0]
    # If the requested crop was partially out of bounds, pad with zeros so
    # the returned shape matches the caller's expectation.
    out_h = ypx_hi - ypx_lo
    out_w = xpx_hi - xpx_lo
    if arr.shape == (out_h, out_w):
        return arr
    out = np.zeros((out_h, out_w), dtype=arr.dtype)
    dst_y0 = y0 - ypx_lo
    dst_x0 = x0 - xpx_lo
    out[dst_y0:dst_y0 + arr.shape[0],
        dst_x0:dst_x0 + arr.shape[1]] = arr
    return out


def _read_image_crop_tifffile(path: str,
                                xpx_lo: int, xpx_hi: int,
                                ypx_lo: int, ypx_hi: int) -> np.ndarray:
    """tifffile fallback. Used only when pyvips isn't installed.

    Tries `tifffile.memmap` first (zero-copy slice on uncompressed tiled
    level-0 pages); falls back to a full imread + slice for compressed or
    pyramidal layouts that don't memmap cleanly. The fallback prints a
    one-time warning per path so batch rendering doesn't silently grind.
    """
    try:
        mm = tifffile.memmap(path, mode='r')
        if mm.ndim == 2:
            return np.asarray(mm[ypx_lo:ypx_hi, xpx_lo:xpx_hi]).copy()
        if mm.ndim == 3:
            # Pyramidal OME: first axis is pyramid level if small.
            if mm.shape[0] < 10 and mm.shape[1] > 1000:
                return np.asarray(mm[0, ypx_lo:ypx_hi, xpx_lo:xpx_hi]).copy()
            if mm.shape[-1] < 10:
                return np.asarray(mm[ypx_lo:ypx_hi, xpx_lo:xpx_hi, 0]).copy()
    except (ValueError, MemoryError):
        pass

    print(f"[qualitative_split_renderer] memmap unsupported for {path}; "
          f"falling back to full imread (slow). Install pyvips for fast "
          f"region reads.")
    with tifffile.TiffFile(path) as tf:
        arr = tf.pages[0].asarray()
    if arr.ndim == 3:
        if arr.shape[0] < 10 and arr.shape[1] > 1000:
            arr = arr[0]
        elif arr.shape[-1] < 10:
            arr = arr[..., 0]
    return arr[ypx_lo:ypx_hi, xpx_lo:xpx_hi]


def _percentile_clip(img: np.ndarray,
                     lo_pct: float = 1.0,
                     hi_pct: float = 99.5) -> np.ndarray:
    """Percentile-clip a 2D image to [0, 1] for display.

    NaN-safe (Xenium morphology images shouldn't have NaNs, but be defensive).
    Empty/uniform crops return a zero array rather than NaN.
    """
    img = np.asarray(img, dtype=np.float32)
    if img.size == 0:
        return img
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return np.zeros_like(img)
    lo, hi = np.percentile(finite, [lo_pct, hi_pct])
    if hi <= lo:
        return np.zeros_like(img)
    out = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    return out


# =============================================================================
# daughter_ef_map disk cache
# =============================================================================
# The {parent_cell_id: [ef_cell_id, ...]} map is the single genuinely
# expensive thing SplitContext.build computes: it joins the full EBB&Flow
# and platform-segmentation transcript tables on transcript_id, groups, and collects (see
# _build_daughter_ef_map_uncached below). On a lung-cohort sample that
# is tens of millions of rows joined and aggregated, so it is cached rather
# than redone on every build, process, or SLURM task.
#
# The map is fully determined by (cancer, version, method) plus the
# split-family definition (the four split thresholds), because `families`
# is itself derived deterministically from the metrics parquet, which is
# keyed by exactly those thresholds. So we persist it with the SAME cache
# key family the geometry parquet uses (`_split_geometry_params`), via the
# SAME `_cache_path` helper. The artifact lands in the per-(cancer,
# version) cache folder next to split_cell_metrics / split_cell_geometry.
#
# On-disk format: a tidy parquet with columns
#   parent_cell_id : str
#   daughter_idx   : int    (0..N-1, position in the alphabetically
#                            sorted ef_cell_id list — matches families'
#                            daughter_id)
#   ef_cell_id     : str
# Parents with zero recovered edges are still written (as a single row
# with daughter_idx == -1 and ef_cell_id == "") so a cache hit faithfully
# round-trips the empty-list entries _build_daughter_ef_map_uncached
# would have produced, rather than silently dropping them and looking
# like a cache miss for those parents.

_DAUGHTER_EF_MAP_ANALYSIS = 'split_cell_daughter_ef_map'


def _daughter_ef_map_cache_path(cancer: str,
                                 method: str,
                                 version: Optional[str],
                                 min_split_fraction: float,
                                 min_daughter_n_tx: int,
                                 min_parent_n_tx: int,
                                 min_daughters: int) -> str:
    """Cache path for the daughter_ef_map parquet.

    Reuses analyses.split_cell's `_cache_path` + the geometry-style param
    dict so the key is provably consistent with the metrics/geometry
    parquets this map is derived from. The marker/classifier params do NOT
    enter the key: the edge join is purely transcript_id ∩ over the two
    lazyframes and depends only on the split-family definition.
    """
    params = _split_geometry_params(
        min_split_fraction=min_split_fraction,
        min_daughter_n_tx=min_daughter_n_tx,
        min_parent_n_tx=min_parent_n_tx,
        min_daughters=min_daughters,
    )
    return _split_cache_path(
        cancer, method, version, _DAUGHTER_EF_MAP_ANALYSIS, params)


def _daughter_ef_map_to_frame(ef_map: dict) -> pd.DataFrame:
    """Flatten {parent: [ef_cell_id, ...]} to the tidy on-disk schema.

    Empty-list parents are preserved as a sentinel row (daughter_idx -1,
    ef_cell_id "") so the round trip is lossless.
    """
    rows = []
    for parent_cell_id, ef_ids in ef_map.items():
        if not ef_ids:
            rows.append((str(parent_cell_id), -1, ''))
            continue
        for idx, ef_id in enumerate(ef_ids):
            rows.append((str(parent_cell_id), int(idx), str(ef_id)))
    return pd.DataFrame(
        rows, columns=['parent_cell_id', 'daughter_idx', 'ef_cell_id'])


def _daughter_ef_map_from_frame(df: pd.DataFrame) -> dict:
    """Inverse of _daughter_ef_map_to_frame. Rebuilds the parent->list map,
    dropping sentinel rows back to empty lists and sorting by daughter_idx
    so list position matches the families table's daughter_id."""
    out: dict[str, list[str]] = {}
    for parent_cell_id, sub in df.groupby('parent_cell_id', sort=False):
        real = sub[sub['daughter_idx'] >= 0].sort_values('daughter_idx')
        out[str(parent_cell_id)] = real['ef_cell_id'].astype(str).tolist()
    return out


# =============================================================================
# SplitContext: shared resources across a batch of renders
# =============================================================================
# Loading the families table and parquet metrics for a whole cancer is fast.
# Loading the polygon GDFs is fast. Discovering image channels is trivial.
# The transcript lazyframe is what we slice per-parent via spatial filter.
# We keep everything here so the renderer is stateless on per-call args.
#
# Two caching layers keep build() cheap:
#   - daughter_ef_map is persisted to a parquet (see above) so the
#     expensive transcript join runs once per (cancer, version, split
#     params) and every later build — even in a fresh process — is a
#     small parquet read.
#   - whole SplitContext objects are memoized in-process on the build
#     args (see SplitContext.build / _build_split_context_cached), so
#     re-running a notebook cell with identical args is instant. Call
#     SplitContext.clear_cache() after regenerating any upstream parquet.

# =============================================================================
# Per-cell-type marker gene sets
# =============================================================================
# The marker-tx overlay in `render_single_example` colors each in-family
# transcript by whether its gene is a marker of the daughter's predicted cell
# type (corroborating) or of some other type (contaminating). To do that the
# renderer needs the per-type marker GENE SETS — not just the marker_tx COUNT
# the metrics parquet carries.
#
# We obtain those sets from the scref reference — the same `get_reference`
# call the analyses.contamination and analyses.split_cell modules use — so the
# overlay's markers are byte-identical to the markers behind the metric strip's
# `marker_tx`. On a cache hit (the normal path after a contamination or split
# run) this is a pickle read; no `rank_genes_groups` work is repeated.
#
# The whole load is best-effort: the renderer is a visualization layer and
# must not hard-fail if the contamination module / scRNAseq reference / scanpy
# is unavailable in the current environment. On any failure we warn once and
# return {} so the renderer simply draws no marker overlay.
#
# If you ran the split metrics with non-default marker params, pass the SAME
# values via SplitContext.build(marker_kwargs=...) so the reference cache key
# matches.


def _load_marker_genes(cancer: str,
                        marker_kwargs: Optional[dict] = None) -> dict:
    """Build the {cell_type: set(gene_name)} marker map for one cancer.

    Loads the scref reference (via `get_reference`) and extracts its per-type
    marker gene sets — the same artifact the contamination / split_cell
    metrics use. On a cache hit (the normal path after a metrics run) this
    is a pickle read.

    Parameters
    ----------
    cancer
        Dataset identifier.
    marker_kwargs
        Optional overrides for the reference-construction parameters.
        Recognised keys — `lfc_floor`, `score_quantile`, `max_markers`,
        `pval_cutoff`, `min_markers_before_fallback`, `min_scrna_cells`,
        `annotation_col`, `scrna_reference`, `wrong_lfc_threshold`.
        Unset keys take `get_reference`'s own defaults (which match the
        contamination / analyses.split_cell defaults). Pass the exact values
        you used for `compute_all_split_metrics` if you overrode any, so the
        reference cache key matches.

    Returns
    -------
    dict
        {cell_type: set(gene_name)}. Empty dict on ANY failure (missing
        module, missing reference, scanpy unavailable); a single warning is
        printed and the renderer degrades to no overlay.
    """
    overrides = dict(marker_kwargs) if marker_kwargs else {}
    try:
        from ebbf_analysis.references import (get_reference)
        from ebbf_analysis.references import (resolve_scrna_reference)

        scrna_reference = resolve_scrna_reference(
            cancer, overrides.pop('scrna_reference', None))
        annotation_col = overrides.pop('annotation_col',
                                        'harmonized_annotation')

        reference, _ = get_reference(
            cancer,
            scrna_reference=scrna_reference,
            annotation_col=annotation_col,
            **overrides)

        return {str(ct): set(map(str, genes))
                for ct, genes in reference.markers.genes.items()}
    except Exception as exc:  # noqa: BLE001 — best-effort by design
        print(f"[qualitative_split_renderer] {cancer}: could not build "
              f"marker gene sets ({type(exc).__name__}: {exc}); "
              f"marker-tx overlay will be disabled. Pass "
              f"build_marker_genes=False to silence this.")
        return {}


@dataclass
class SplitContext:
    """Bundle of resources reused across many renders for one (cancer, version).

    Construction is heavy (polygon read + metrics parquet read); per-render
    work is just a spatial slice of the lazyframe and per-channel crops of
    the four OME-TIFFs.
    """
    cancer: str
    method: str
    version: Optional[str]
    pixel_size_um: float
    channels: list[ImageChannel]
    tx_lf: pl.LazyFrame
    families: pd.DataFrame                  # output of _split_families
    metrics: pd.DataFrame                   # output of split_cell_entropy
    nucleus_gdf: gpd.GeoDataFrame
    cell_boundary_gdf: Optional[gpd.GeoDataFrame]
    celltype_palette: dict                  # {celltype: hex_color}, stable across renders
    daughter_ef_map: dict                   # {parent_cell_id: [ef_cell_id, ...]} alphabetically sorted; index = daughter_id
    marker_genes: dict                      # {cell_type: set(gene_name)} — per-type marker sets from analyses.contamination._build_markers; {} if unavailable

    @classmethod
    def build(cls,
              cancer: str,
              version: str,
              morphology_dir: str,
              pixel_size_um: float = 0.2125,
              method: str = 'EBB&Flow',
              channel_order: Optional[Sequence[int]] = None,
              min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
              min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
              min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
              min_daughters: int = DEFAULT_MIN_DAUGHTERS,
              build_marker_genes: bool = True,
              marker_kwargs: Optional[dict] = None,
              use_cache: bool = True) -> 'SplitContext':
        """Construct a ready-to-render context.

        Construction has two costs: a handful of parquet/polygon reads
        (fast) and the daughter_ef_map transcript join (slow). The join is
        persisted to a parquet — the first build for a given (cancer,
        version, split params) pays it, later builds read it back — and
        whole SplitContext objects are memoized in-process on the build
        args, so repeated calls with identical args (e.g. re-running a
        notebook cell) return instantly.

        Parameters
        ----------
        morphology_dir
            Directory containing chNNNN_*.ome.tif files. The four channels
            are auto-discovered.
        pixel_size_um
            µm per image pixel. Xenium 5K morphology_focus uses 0.2125.
            Read this from the dataset's experiment.xenium if unsure.
        channel_order
            Optional reorder/subset of channel indices. None = use filename
            order (ch0000, ch0001, ch0002, ch0003).
        use_cache
            When True (default), use both the in-process SplitContext memo
            and the on-disk daughter_ef_map cache. Set False to force a
            full rebuild — e.g. after regenerating an upstream parquet
            without bumping any param. `clear_cache()` is the other way to
            invalidate the in-process memo.

        Notes
        -----
        The in-process memo is keyed on the build args. `channel_order` is
        normalized to a tuple for hashing; everything else is already
        hashable. If you regenerate the metrics parquet or the daughter_ef_map
        parquet on disk, call `SplitContext.clear_cache()` so stale
        in-memory contexts are dropped.
        """
        if not use_cache:
            return cls._build_uncached(
                cancer=cancer, version=version,
                morphology_dir=morphology_dir, pixel_size_um=pixel_size_um,
                method=method, channel_order=channel_order,
                min_split_fraction=min_split_fraction,
                min_daughter_n_tx=min_daughter_n_tx,
                min_parent_n_tx=min_parent_n_tx,
                min_daughters=min_daughters,
                build_marker_genes=build_marker_genes,
                marker_kwargs=marker_kwargs,
                use_disk_cache=False)
        # channel_order (a list) isn't hashable — normalize to a tuple for
        # the memo key. None stays None. marker_kwargs (a dict) likewise —
        # normalize to a sorted tuple of items so the lru_cache key is
        # hashable; _build_memoized rebuilds the dict from it.
        ch_key = tuple(channel_order) if channel_order is not None else None
        mk_key = (tuple(sorted(marker_kwargs.items()))
                  if marker_kwargs is not None else None)
        return cls._build_memoized(
            cancer=cancer, version=version, morphology_dir=morphology_dir,
            pixel_size_um=pixel_size_um, method=method, channel_order=ch_key,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx,
            min_daughters=min_daughters,
            build_marker_genes=build_marker_genes,
            marker_kwargs=mk_key)

    # In-process memo of whole SplitContext objects, keyed on the build
    # args. A SplitContext is light (image handles, a lazyframe, two GDFs,
    # two small DataFrames, three dicts) so holding a few is cheap; maxsize
    # caps it defensively for long batch jobs that touch many cancers.
    @classmethod
    @functools.lru_cache(maxsize=16)
    def _build_memoized(cls,
                         cancer: str,
                         version: str,
                         morphology_dir: str,
                         pixel_size_um: float,
                         method: str,
                         channel_order: Optional[tuple],
                         min_split_fraction: float,
                         min_daughter_n_tx: int,
                         min_parent_n_tx: int,
                         min_daughters: int,
                         build_marker_genes: bool,
                         marker_kwargs: Optional[tuple]) -> 'SplitContext':
        return cls._build_uncached(
            cancer=cancer, version=version, morphology_dir=morphology_dir,
            pixel_size_um=pixel_size_um, method=method,
            channel_order=list(channel_order) if channel_order is not None
            else None,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx,
            min_daughters=min_daughters,
            build_marker_genes=build_marker_genes,
            marker_kwargs=dict(marker_kwargs) if marker_kwargs is not None
            else None,
            use_disk_cache=True)

    @classmethod
    def clear_cache(cls) -> None:
        """Drop all in-process memoized SplitContext objects.

        Call this after regenerating any upstream parquet (metrics,
        geometry, or the daughter_ef_map cache) within a live session, so
        the next build() reflects the new artifacts. Does NOT touch the
        on-disk daughter_ef_map cache — delete that parquet (or pass
        use_cache=False / use_disk_cache=False) to invalidate it.
        """
        cls._build_memoized.cache_clear()

    @classmethod
    def _build_uncached(cls,
                         cancer: str,
                         version: str,
                         morphology_dir: str,
                         pixel_size_um: float = 0.2125,
                         method: str = 'EBB&Flow',
                         channel_order: Optional[Sequence[int]] = None,
                         min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
                         min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
                         min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
                         min_daughters: int = DEFAULT_MIN_DAUGHTERS,
                         build_marker_genes: bool = True,
                         marker_kwargs: Optional[dict] = None,
                         use_disk_cache: bool = True) -> 'SplitContext':
        """Actual construction. `build` wraps this with an in-process memo;
        call this directly only to bypass that memo deliberately.

        `use_disk_cache` controls the daughter_ef_map parquet: True reads
        it when present and writes it on a miss; False forces the join and
        skips both read and write.
        """
        # ---- Images ----
        channels = discover_morphology_channels(morphology_dir)
        if channel_order is not None:
            by_idx = {c.index: c for c in channels}
            missing = [i for i in channel_order if i not in by_idx]
            if missing:
                raise ValueError(
                    f"channel_order references missing indices {missing}; "
                    f"available: {sorted(by_idx)}")
            channels = [by_idx[i] for i in channel_order]


        # ---- Polygons ----
        nuc_path = _nucleus_shapes_path(cancer)
        if not os.path.isfile(nuc_path):
            raise FileNotFoundError(
                f"Nucleus shapes not found at {nuc_path}")
        nuc_gdf = gpd.read_parquet(nuc_path)
        nuc_gdf.index = nuc_gdf.index.astype(str)

        cell_path = _cell_boundary_shapes_path(cancer)
        if os.path.isfile(cell_path):
            cell_gdf = gpd.read_parquet(cell_path)
            cell_gdf.index = cell_gdf.index.astype(str)
        else:
            cell_gdf = None
            print(f"[qualitative_split_renderer] {cancer}: no cell_boundaries "
                  f"shapes at {cell_path}; cell-boundary outline will be omitted.")

        # ---- Metrics + families ----
        # Metrics parquet (entropy + enrichment + ratio per cell per variant).
        metrics = split_cell_entropy(
            cancer=cancer, version=version,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx,
            min_daughters=min_daughters,
            recompute=False,
        )

        # Families table needs a fresh flow_adata.obs + tx lazyframe to rebuild
        # (we re-derive instead of loading another parquet, so the family
        # schema in memory matches the one in the metrics parquet exactly).
        # _split_families wants flow_adata; load just obs by leaning on
        # analyses.split_cell internals if needed. The simpler path: derive
        # families from the metrics parquet's `daughter` variant rows, which
        # carry per-daughter family annotations (split_fraction, is_anchored,
        # has_anchored_sibling) once analyses.split_cell has been run with a
        # module version that writes them.
        fam_cols = ['parent_cell_id', 'daughter_id', 'n_tx',
                    'predicted_annotation']
        # Newer metrics parquets carry these extra split annotations on the
        # daughter rows; older ones don't, in which case we'll just be
        # missing the `is_anchored` / `has_anchored_sibling` columns at the
        # renderer level (the renderer degrades to "all daughters look the
        # same; metric strip still works").
        for extra in ('split_fraction', 'is_anchored', 'has_anchored_sibling',
                      'cell_category', 'n_tx_edge', 'n_tx_parent'):
            if extra in metrics.columns:
                fam_cols.append(extra)
        dau = metrics[metrics['variant'] == 'daughter'][fam_cols].copy()
        # Add the spatial cell_id of the daughter — this is needed to map
        # transcripts to daughters via the lazyframe's ef_cell_id column.
        # The metrics parquet stores the spatial id in the row index encoded
        # as f"{parent}__daughter__{daughter_id}", but analyses.split_cell
        # writes it explicitly when daughter_id was generated. The safest
        # path is to recompute from the tx lazyframe.
        # We defer the spatial-id mapping until per-render time, where we
        # can resolve it locally per parent (much cheaper than building the
        # global map up front).
        families = dau.sort_values(['parent_cell_id', 'daughter_id']).reset_index(drop=True)

        # Transcript lazyframe — single handle; per-render we filter
        # spatially and collect a small subset. Lazyframe must carry
        # x_initial, y_initial (MEASURED tx positions — what we plot for
        # the qualitative dive), feature_name, cell_id (EBB&Flow-INTERNAL
        # id, NOT platform-segmentation parent — see the platform-segmentation join in _split_families), ef_cell_id
        # (EBB&Flow daughter), and is_noise. We deliberately do NOT use x/y
        # (the flowed, post-assignment positions) — see the docstring on
        # _slice_transcripts.
        tx_lf = load_tx_lazyframe(cancer=cancer, method=method, version=version)

        # ---- Parent -> [daughter ef_cell_id] map ----
        # The families/metrics parquet stores daughter_id (0..N-1 within a
        # parent) but DROPS the daughter's spatial ef_cell_id (see
        # _make_daughter_adata, which calls reset_index(drop=True) before
        # the metrics parquet is written). We need that map to color
        # transcripts in the renderer.
        #
        # Reconstruct it once at context-build time using the same edge-
        # construction as _split_families: join EBB&Flow tx to platform-segmentation tx on
        # transcript_id, group by (platform-segmentation cell_id, ef_cell_id), then for each
        # parent in the families table take the top-N edges by count
        # (where N = number of daughters that parent has in the families
        # table). Sort the resulting ef_cell_ids alphabetically — that's
        # the same ordering _split_families uses (sort_values(['parent_cell_id',
        # 'cell_id'])) — so the
        # daughter_id we assign here matches the metrics parquet's
        # daughter_id row-for-row.
        #
        # Why "top-N by edge count" is safe: the metrics parquet's families
        # passed (split_fraction >= min_split_fraction) AND (daughter_n_tx
        # >= min_daughter_n_tx). Both filters preferentially keep
        # high-tx-count daughters, so the admitted daughters are the
        # top-N by edge count for that parent. (For pathological cases
        # where this might not hold — e.g. a sibling with very high
        # split_fraction but daughter_n_tx just below threshold — we
        # warn from _slice_transcripts on mismatched counts.)
        daughter_ef_map = cls._build_daughter_ef_map(
            cancer=cancer, version=version, method=method,
            tx_lf=tx_lf, families=families,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx,
            min_daughters=min_daughters,
            use_disk_cache=use_disk_cache,
        )

        # ---- Stable celltype palette across the batch ----
        # Union of predicted_annotation values appearing in the daughter and
        # mm_parent variants — those are the only variants this renderer
        # displays. Sorted assignment guarantees that two SplitContexts
        # built on the same metrics parquet get identical palettes.
        ct_pool = metrics.loc[
            metrics['variant'].isin(['daughter', 'mm_parent']),
            'predicted_annotation'
        ].dropna().unique().tolist()
        celltype_palette = build_celltype_palette(ct_pool)

        # ---- Per-cell-type marker gene sets ----
        # {cell_type: set(gene_name)} from analyses.contamination._build_markers
        # — the SAME marker construction the contamination metric uses, so the
        # marker-tx overlay in render_single_example visualizes exactly the
        # genes behind the metric strip's marker_tx count. Empty dict when
        # disabled or unavailable; the renderer then draws no marker overlay.
        if build_marker_genes:
            marker_genes = _load_marker_genes(
                cancer=cancer, marker_kwargs=marker_kwargs)
        else:
            marker_genes = {}

        return cls(
            cancer=cancer, method=method, version=version,
            pixel_size_um=pixel_size_um,
            channels=channels,
            tx_lf=tx_lf,
            families=families,
            metrics=metrics,
            nucleus_gdf=nuc_gdf,
            cell_boundary_gdf=cell_gdf,
            celltype_palette=celltype_palette,
            daughter_ef_map=daughter_ef_map,
            marker_genes=marker_genes,
        )

    @classmethod
    def _build_daughter_ef_map(cls,
                                cancer: str,
                                version: Optional[str],
                                method: str,
                                tx_lf: pl.LazyFrame,
                                families: pd.DataFrame,
                                min_split_fraction: float = DEFAULT_MIN_SPLIT_FRACTION,
                                min_daughter_n_tx: int = DEFAULT_MIN_DAUGHTER_N_TX,
                                min_parent_n_tx: int = DEFAULT_MIN_PARENT_N_TX,
                                min_daughters: int = DEFAULT_MIN_DAUGHTERS,
                                use_disk_cache: bool = True) -> dict:
        """Cache-aware wrapper around `_build_daughter_ef_map_uncached`.

        The uncached path joins the full EBB&Flow and platform-segmentation transcript tables
        on transcript_id — the single most expensive thing in build(). The
        result is fully determined by (cancer, version, method) and the
        split-family definition, so we persist it to a parquet keyed by
        exactly those values (see `_daughter_ef_map_cache_path`).

        On a cache hit this is a sub-second parquet read instead of a
        tens-of-millions-of-rows join. `use_disk_cache=False` forces the
        join and skips both the read and the write.
        """
        if families.empty:
            return {}

        if not use_disk_cache:
            return cls._build_daughter_ef_map_uncached(
                cancer=cancer, version=version, method=method,
                tx_lf=tx_lf, families=families)

        cache = _daughter_ef_map_cache_path(
            cancer=cancer, method=method, version=version,
            min_split_fraction=min_split_fraction,
            min_daughter_n_tx=min_daughter_n_tx,
            min_parent_n_tx=min_parent_n_tx,
            min_daughters=min_daughters,
        )

        if os.path.isfile(cache):
            try:
                df = pd.read_parquet(cache)
                ef_map = _daughter_ef_map_from_frame(df)
            except Exception as exc:
                # A corrupt/truncated parquet (interrupted write, schema
                # drift) shouldn't be fatal — fall through to a rebuild.
                print(f"[qualitative_split_renderer] {cancer}: daughter_ef_map "
                      f"cache at {cache} unreadable ({type(exc).__name__}: "
                      f"{exc}); rebuilding.")
            else:
                # Guard against a stale cache from a different families
                # table: if the metrics parquet was regenerated with the
                # same split params but a different result, the parent set
                # can drift. A subset check catches the common drift cheaply
                # without re-running the join.
                want = set(families['parent_cell_id'].astype(str).unique())
                have = set(ef_map)
                if want <= have:
                    return {p: ef_map.get(p, []) for p in want}
                print(f"[qualitative_split_renderer] {cancer}: daughter_ef_map "
                      f"cache is missing {len(want - have)} parent(s) present "
                      f"in the current families table; rebuilding.")

        ef_map = cls._build_daughter_ef_map_uncached(
            cancer=cancer, version=version, method=method,
            tx_lf=tx_lf, families=families)

        # Persist for the next build. An interrupted write would leave a
        # partial file; write to a temp path and atomically rename so a
        # concurrent reader never sees a half-written parquet.
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            tmp = f"{cache}.tmp.{os.getpid()}"
            _daughter_ef_map_to_frame(ef_map).to_parquet(tmp, index=False)
            os.replace(tmp, cache)
        except Exception as exc:
            print(f"[qualitative_split_renderer] {cancer}: could not write "
                  f"daughter_ef_map cache to {cache} ({type(exc).__name__}: "
                  f"{exc}); continuing without persisting.")
        return ef_map

    @classmethod
    def _build_daughter_ef_map_uncached(cls,
                                         cancer: str,
                                         version: Optional[str],
                                         method: str,
                                         tx_lf: pl.LazyFrame,
                                         families: pd.DataFrame) -> dict:
        """Recover the {parent_cell_id: [ef_cell_id, ...]} mapping that the
        metrics parquet drops during `_make_daughter_adata.reset_index(drop=True)`.

        This is the canonical source of truth for "which EBB&Flow cell is
        daughter i of platform-segmentation parent P?". The list is alphabetically sorted by
        ef_cell_id so that index i corresponds to the families table's
        daughter_id == i (matches _split_families' sort_values(['parent_cell_id',
        'cell_id']) + groupby.cumcount()).

        Implementation mirrors the edge-construction in _split_families:
        load the platform-segmentation tx lazyframe, join on transcript_id, group by
        (platform-segmentation cell_id, ef_cell_id), and per parent take the top-N edges by
        count where N = number of daughters in the families table. We do
        not re-apply the split_fraction / min_daughter_n_tx thresholds
        here — those were already applied to produce the families table;
        we just need to find the same ef_cell_ids in the lazyframe.

        This is the expensive path: the transcript-id join is over the
        full EBB&Flow and platform segmentation tables. `_build_daughter_ef_map` wraps it with
        an on-disk parquet cache; prefer that entry point.

        Returns
        -------
        {parent_cell_id: list[ef_cell_id]} where len(list) equals the number
        of daughters in `families` for that parent and the list is sorted
        alphabetically. Parents missing from the lazyframe (shouldn't
        happen) get an empty list and a warning.
        """
        if families.empty:
            return {}

        # Set of parents we care about (everything else gets filtered out
        # of the global join early to keep the polars work small).
        parents = pl.Series(
            'parent_cell_id', families['parent_cell_id'].astype(str).unique().tolist()
        )

        # EBB&Flow side: transcript_id + ef_cell_id. We drop EBB&Flow's
        # internal cell_id (it's not platform segmentation) and rely on the platform-segmentation lazyframe join
        # for the real parent identity.
        ef_side = (
            tx_lf
            .filter(pl.col('ef_cell_id').is_not_null() & (pl.col('ef_cell_id') != ''))
            .select(['transcript_id', 'ef_cell_id'])
        )

        # Platform-segmentation side: transcript_id + cell_id (the platform-segmentation cell_id). load_tx_lazyframe
        # with method='MM Segmentation' returns a lazyframe whose cell_id
        # column is the platform-segmentation cell assignment (per _split_families' usage at
        # line 263-265 of analyses.split_cell).
        mm_side = (
            load_tx_lazyframe(cancer=cancer, method='MM Segmentation', version=None)
            .filter(pl.col('cell_id').is_not_null() & (pl.col('cell_id') != ''))
            .select(['transcript_id', pl.col('cell_id').alias('parent_cell_id')])
        )

        edges = (
            ef_side.join(mm_side, on='transcript_id', how='inner')
            .filter(pl.col('parent_cell_id').is_in(parents))
            .group_by(['parent_cell_id', 'ef_cell_id'])
            .agg(pl.len().alias('n_tx_edge'))
            .collect()
            .to_pandas()
        )
        edges['parent_cell_id'] = edges['parent_cell_id'].astype(str)
        edges['ef_cell_id'] = edges['ef_cell_id'].astype(str)

        # Per-parent: take top-N edges by count, sort alphabetically.
        n_per_parent = (
            families.groupby('parent_cell_id', sort=False)
                    .size().to_dict()
        )
        out: dict[str, list[str]] = {}
        missing_parents = []
        for parent_cell_id, n_daughters in n_per_parent.items():
            sub = edges[edges['parent_cell_id'] == parent_cell_id]
            if sub.empty:
                out[parent_cell_id] = []
                missing_parents.append(parent_cell_id)
                continue
            top = (
                sub.sort_values('n_tx_edge', ascending=False)
                   .head(int(n_daughters))['ef_cell_id']
                   .tolist()
            )
            out[parent_cell_id] = sorted(top)
            if len(top) != int(n_daughters):
                print(f"[qualitative_split_renderer] {cancer}/{parent_cell_id}: "
                      f"family table expects {n_daughters} daughters but only "
                      f"{len(top)} ef_cell_id edges found in the lazyframe. "
                      f"Daughter coloring for this parent may be incomplete.")

        if missing_parents:
            print(f"[qualitative_split_renderer] {cancer}: "
                  f"{len(missing_parents)} parents have no MM-joined edges in "
                  f"the lazyframe (transcripts may have been noise-filtered or "
                  f"the MM lazyframe is incomplete). Examples: "
                  f"{missing_parents[:3]}")

        return out


# =============================================================================
# Per-render helpers
# =============================================================================

def _parent_crop_bbox_um(ctx: SplitContext,
                          parent_cell_id: str,
                          pad_frac: float = 0.20,
                          min_pad_um: float = 10.0,
                          fixed_window_um: Optional[float] = None
                          ) -> tuple[float, float, float, float]:
    """Compute the µm-space (xmin, ymin, xmax, ymax) crop for a parent cell.

    Prefers the platform-segmentation cell-boundary polygon's bbox; falls back to the nucleus
    bbox if cell_boundaries shapes are missing.

    Two sizing modes:

    * ``fixed_window_um is None`` (default) — per-cell sizing: the crop
      is the parent polygon's bbox padded by ``max(pad_frac * size,
      min_pad_um)`` on each side. The crop size therefore varies cell to
      cell, since cells differ in size.

    * ``fixed_window_um`` set — every crop is a SQUARE window of exactly
      ``fixed_window_um`` µm on a side, centred on the parent polygon's
      bounding-box centre. ``pad_frac`` / ``min_pad_um`` are ignored. This
      makes every crop box identical in µm extent (and, after the
      pixel-grid snap in ``_um_to_px_bbox``, identical in pixels), so a
      batch of figures renders at one uniform size with one uniform text
      size and one uniform micron scale — required when the figures are
      tiled into a multi-panel manuscript figure. The window MUST be large
      enough to contain the largest parent among the batch; a parent wider
      than the window is clipped.

    The bounding-box centre (not the polygon centroid) is used so an
    irregular cell stays framed — the centroid of a lopsided shape can sit
    off to one side and clip the far edge.

    Raises if the parent has neither polygon (shouldn't happen for platform-segmentation
    parents that were admitted as split families).
    """
    bbox = None
    if ctx.cell_boundary_gdf is not None and parent_cell_id in ctx.cell_boundary_gdf.index:
        geom = ctx.cell_boundary_gdf.geometry.loc[parent_cell_id]
        bbox = geom.bounds  # (minx, miny, maxx, maxy)
    elif parent_cell_id in ctx.nucleus_gdf.index:
        geom = ctx.nucleus_gdf.geometry.loc[parent_cell_id]
        bbox = geom.bounds
    if bbox is None:
        raise ValueError(
            f"No MM polygon found for parent_cell_id={parent_cell_id!r}; "
            f"cannot define crop bbox.")
    xmin, ymin, xmax, ymax = bbox

    if fixed_window_um is not None:
        # Fixed square window centred on the parent bbox centre. Every crop
        # is exactly fixed_window_um on a side regardless of cell size.
        if fixed_window_um <= 0:
            raise ValueError(
                f"fixed_window_um must be positive, got {fixed_window_um!r}.")
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        w = xmax - xmin
        h = ymax - ymin
        if max(w, h) > fixed_window_um:
            print(f"[qualitative_split_renderer] {parent_cell_id}: parent "
                  f"bbox is {w:.1f}x{h:.1f} µm but fixed_window_um="
                  f"{fixed_window_um:.1f}; the cell will be clipped. "
                  f"Increase fixed_window_um to >= {max(w, h):.0f}.")
        half = 0.5 * fixed_window_um
        return (cx - half, cy - half, cx + half, cy + half)

    w, h = xmax - xmin, ymax - ymin
    pad_x = max(pad_frac * w, min_pad_um)
    pad_y = max(pad_frac * h, min_pad_um)
    return (xmin - pad_x, ymin - pad_y, xmax + pad_x, ymax + pad_y)


def _um_to_px_bbox(bbox_um: tuple[float, float, float, float],
                    pixel_size_um: float,
                    snap_size: bool = False) -> tuple[int, int, int, int]:
    """Convert a µm-space bbox to integer pixel indices (xpx_lo, ypx_lo,
    xpx_hi, ypx_hi). Inclusive of low edge, exclusive of high edge.

    With ``snap_size=False`` (default) the low edge is floored and the high
    edge ceiled independently — two windows of identical µm extent can then
    land on pixel sizes differing by a pixel, depending on sub-pixel edge
    position. Harmless for a single figure.

    With ``snap_size=True`` the pixel SIZE is made deterministic: the low
    corner is floored to the grid, and the width/height are a fixed integer
    pixel count derived by ROUNDING the µm extent — so every bbox of the
    same µm size yields a pixel-IDENTICAL crop, not merely a same-µm one.
    Pass this for fixed-window batches so all crops are pixel-exact equal.
    """
    xmin, ymin, xmax, ymax = bbox_um
    xpx_lo = int(np.floor(xmin / pixel_size_um))
    ypx_lo = int(np.floor(ymin / pixel_size_um))
    if snap_size:
        # Deterministic pixel size: round the µm extent to a fixed pixel
        # count. Two windows of equal µm size -> identical (w, h) in px.
        w_px = int(np.round((xmax - xmin) / pixel_size_um))
        h_px = int(np.round((ymax - ymin) / pixel_size_um))
        return xpx_lo, ypx_lo, xpx_lo + w_px, ypx_lo + h_px
    xpx_hi = int(np.ceil(xmax / pixel_size_um))
    ypx_hi = int(np.ceil(ymax / pixel_size_um))
    return xpx_lo, ypx_lo, xpx_hi, ypx_hi


def _slice_transcripts(ctx: SplitContext,
                        parent_cell_id: str,
                        bbox_um: tuple[float, float, float, float],
                        exclude_noise: bool = True) -> pd.DataFrame:
    """Materialize the transcripts in `bbox_um`, annotated with whether
    each tx belongs to a daughter of this parent.

    We read `x_initial`/`y_initial` (the MEASURED transcript positions from
    the Xenium output) rather than `x`/`y` (which are EBB&Flow's flowed,
    post-assignment positions). For a qualitative dive against the raw
    image evidence, we must show where the molecules actually were — using
    the flowed positions would smear each tx toward its assigned cell's
    centroid and make the splits look better than reality. The returned
    DataFrame's `x`/`y` columns hold the measured positions.

    Returns a DataFrame with columns: x, y, feature_name, cell_id,
    ef_cell_id, daughter_id (NaN if tx doesn't belong to a daughter of
    THIS parent), in_family (bool).
    """
    xmin, ymin, xmax, ymax = bbox_um
    lf = ctx.tx_lf
    if exclude_noise:
        lf = lf.filter(~pl.col("is_noise"))
    # Spatial filter on measured positions, then bring to pandas. The
    # filter uses x_initial/y_initial so transcripts are included based on
    # where they were measured — a tx measured inside the crop but flowed
    # outside (or vice versa) will be included iff its measured position
    # falls in the bbox.
    tx = (
        lf.filter(
            (pl.col("x_initial") >= xmin) & (pl.col("x_initial") < xmax)
            & (pl.col("y_initial") >= ymin) & (pl.col("y_initial") < ymax)
        )
        .select([
            pl.col("x_initial").alias("x"),
            pl.col("y_initial").alias("y"),
            "feature_name", "cell_id", "ef_cell_id",
        ])
        .collect()
        .to_pandas()
    )
    # Identify which transcripts belong to a daughter of THIS parent.
    #
    # The families table doesn't carry the daughter's spatial ef_cell_id
    # (it's dropped during _make_daughter_adata.reset_index(drop=True)),
    # so we rely on `ctx.daughter_ef_map`, which is built once at context-
    # construction time via the canonical platform-segmentation join recipe from
    # _split_families. This map gives us, for every parent in the family
    # table, the alphabetically-sorted list of EBB&Flow daughter ef_cell_ids
    # — index i in that list IS daughter_id i in the families/metrics
    # parquet (same ordering: sort by ef_cell_id, then cumcount within parent).
    #
    # CRITICAL: ctx.tx_lf.cell_id is EBB&Flow's INTERNAL cell id, NOT the
    # platform-segmentation cell_id (see SplitContext._build_daughter_ef_map and the
    # corresponding comment in analyses.split_cell._split_families). So
    # filtering `tx.cell_id == parent_cell_id` would compare across namespaces
    # (EBB&Flow internal id vs. platform-segmentation id), almost always return
    # False, and silently drop most daughter transcripts from the colored
    # scatter.
    fam = ctx.families[ctx.families['parent_cell_id'] == parent_cell_id]
    if fam.empty:
        # Parent isn't in the family table — render an empty-daughter view.
        tx['daughter_id'] = np.nan
        tx['in_family'] = False
        return tx

    daughter_ef_ids = ctx.daughter_ef_map.get(str(parent_cell_id), [])
    n_daughters_expected = len(fam)
    if len(daughter_ef_ids) != n_daughters_expected:
        print(f"[qualitative_split_renderer] {ctx.cancer}/{parent_cell_id}: "
              f"families table expects {n_daughters_expected} daughters but "
              f"daughter_ef_map has {len(daughter_ef_ids)} entries. "
              f"Daughter coloring may be incomplete.")
    ef_to_daughter = {ef: i for i, ef in enumerate(daughter_ef_ids)}
    tx['daughter_id'] = tx['ef_cell_id'].astype(str).map(ef_to_daughter)
    # in_family is purely a function of ef_cell_id membership in the
    # daughter set — NOT of platform-segmentation cell_id. A daughter of parent P legitimately
    # contains transcripts whose original platform-segmentation cell_id is a neighbor of P
    # (those are the "wrong_tx" / contamination transcripts whose rate the
    # metric strip reports). Including only in_parent transcripts here
    # would produce daughter counts in the figure that disagree with the
    # metric-strip n_tx.
    tx['in_family'] = tx['daughter_id'].notna()
    return tx


# =============================================================================
# Drawing
# =============================================================================

# Daughter palette: high-saturation qualitative palette for ≤8 daughters.
# Most split families are 2- or 3-way, so 8 is plenty of headroom.
_DAUGHTER_PALETTE = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
    '#9467bd', '#8c564b', '#e377c2', '#17becf',
]

# Paul Tol "muted" qualitative palette — colorblind-safe, high contrast on
# dark backgrounds. Project standard for cell-type coloring across the
# manuscript figures.
_TOL_MUTED = [
    '#CC6677', '#332288', '#DDCC77', '#117733',
    '#88CCEE', '#882255', '#44AA99', '#999933',
    '#AA4499', '#DDDDDD',
]


# =============================================================================
# Stain channel colors  (single-panel composite)
# =============================================================================
# `render_single_example` shows one image panel that COMPOSITES every stain
# channel an example requests, instead of laying them out as separate
# grayscale panels. Each stain is tinted a FIXED color and the tints are
# blended additively (the standard immunofluorescence "merge" view). The
# stain->color map is global: a stain renders the same color in every figure
# of the batch, so the merge panel reads consistently across the manuscript.
#
# Keys are ImageChannel.label strings as emitted by ImageChannel._prettify
# (DAPI, '18S rRNA', 'αSMA / Vimentin', 'ATP1A1 / CD45 / E-Cadherin', ...).
# DAPI is the structural reference and is always blue. The remaining stains
# get high-contrast, mutually-distinct hues that sit well on a dark merge.
# A stain not listed here falls back to `_STAIN_COLOR_FALLBACK` (cycled by
# discovery order) — add it here to lock its color across the batch.
_STAIN_COLOR = {
    'DAPI':                          '#1f6feb',  # blue   — nuclei (reference)
    '18S rRNA':                      '#d62728',  # red    — cytoplasmic mass
    'αSMA / Vimentin':               '#2ca02c',  # green  — mesenchymal
    'ATP1A1 / CD45 / E-Cadherin':    '#ff7f0e',  # orange — membrane / immune
}

# Hues for stains absent from `_STAIN_COLOR`, cycled in channel-discovery
# order so an un-mapped stain still gets a stable (per-context) color.
_STAIN_COLOR_FALLBACK = ['#e377c2', '#17becf', '#bcbd22', '#9467bd']


def stain_color(label: str, fallback_index: int = 0) -> str:
    """Fixed display color for a stain channel `label`.

    Looks `label` up in `_STAIN_COLOR`; on a miss, returns a fallback hue
    chosen by `fallback_index` (pass the channel's discovery index so the
    fallback is at least stable within a context). Add the stain to
    `_STAIN_COLOR` to lock its color across the whole batch.
    """
    if label in _STAIN_COLOR:
        return _STAIN_COLOR[label]
    return _STAIN_COLOR_FALLBACK[fallback_index % len(_STAIN_COLOR_FALLBACK)]


# --- Per-channel display gamma -----------------------------------------------
# A faint stain reads dimmer once it is tinted than it did as grayscale,
# because a colored pixel carries less perceptual luminance than a gray pixel
# of the same intensity value (luminance weights ~0.21 R / 0.72 G / 0.07 B).
# The effect is worst for BLUE: a faint DAPI nucleus, which was mid-gray and
# plainly visible in a grayscale panel, becomes a dim blue once tinted.
#
# The fix is a per-channel display gamma applied to the clipped intensity
# BEFORE tinting: `intensity ** gamma`. With gamma < 1 this lifts faint
# signal disproportionately while leaving already-bright pixels near 1.0
# (so strong nuclei do not blow out). It is monotonic — it never reorders
# intensities, only reshapes the display curve — which keeps it defensible
# as a pure display correction.
#
# DAPI is lifted by default (0.6 — a moderate lift); 18S / αSMA default to
# 1.0 (no change) since red and green do not suffer the blue luminance
# deficit. Tune a specific channel by editing this map (locks it across the
# batch), or pass `gamma=` / `gamma_overrides=` to `render_single_example`
# for a per-figure or per-crop override without editing the module.
_STAIN_GAMMA = {
    'DAPI': 0.6,
}

# Gamma for any channel absent from `_STAIN_GAMMA` — identity (no lift).
_STAIN_GAMMA_DEFAULT = 1.0


def stain_gamma(label: str) -> float:
    """Fixed display gamma for a stain channel `label`.

    Returns the per-channel value from `_STAIN_GAMMA`, or
    `_STAIN_GAMMA_DEFAULT` (1.0, identity) for an unlisted channel. Values
    below 1.0 brighten faint signal; 1.0 leaves the channel unchanged.
    """
    return _STAIN_GAMMA.get(label, _STAIN_GAMMA_DEFAULT)


def _hex_to_rgb01(hex_color: str) -> np.ndarray:
    """'#rrggbb' -> float32 array([r, g, b]) in [0, 1]."""
    return np.asarray(mpl.colors.to_rgb(hex_color), dtype=np.float32)


def _composite_channels(channels: Sequence['ImageChannel'],
                         xpx_lo: int, xpx_hi: int,
                         ypx_lo: int, ypx_hi: int,
                         colors: Sequence[str],
                         gammas: Optional[Sequence[float]] = None) -> np.ndarray:
    """Read each channel's crop, tint it, and additively blend to one RGB image.

    Each channel is percentile-clipped to [0, 1] independently (same
    `_percentile_clip` the grayscale panels use), optionally gamma-corrected
    for display, multiplied into its assigned RGB color, and summed. The sum
    is clipped to [0, 1].

    Additive blending is the convention for fluorescence merges: where two
    stains overlap their colors add (e.g. blue DAPI + red 18S -> magenta),
    which is exactly the "is the daughter on real cellular material"
    read the merge is meant to support.

    Display gamma
    -------------
    Each channel's clipped intensity is raised to `gamma` before tinting.
    `gamma < 1` brightens faint signal disproportionately (so a faint blue
    DAPI nucleus stays visible after tinting) while leaving bright pixels
    near 1.0; `gamma == 1` is the identity. It is applied AFTER the
    percentile clip, so it reshapes only the display curve — monotonic, and
    purely a display correction.

    Parameters
    ----------
    channels
        ImageChannel objects to composite, in draw order.
    xpx_lo, xpx_hi, ypx_lo, ypx_hi
        Pixel-space crop bbox (shared across channels).
    colors
        One hex color per channel, same length/order as `channels`.
    gammas
        Optional per-channel display gamma, same length/order as `channels`.
        None -> every channel uses gamma 1.0 (no correction).

    Returns
    -------
    np.ndarray
        (H, W, 3) float32 RGB image in [0, 1].
    """
    if gammas is None:
        gammas = [1.0] * len(channels)
    out_h = max(ypx_hi - ypx_lo, 1)
    out_w = max(xpx_hi - xpx_lo, 1)
    rgb = np.zeros((out_h, out_w, 3), dtype=np.float32)
    for ch, hex_color, gamma in zip(channels, colors, gammas):
        img = _read_image_crop(ch.path, xpx_lo, xpx_hi, ypx_lo, ypx_hi)
        intensity = _percentile_clip(img)            # (H, W) in [0, 1]
        if intensity.shape != (out_h, out_w):
            # Defensive: a clipped/partial crop — pad to the common shape.
            padded = np.zeros((out_h, out_w), dtype=np.float32)
            padded[:intensity.shape[0], :intensity.shape[1]] = intensity
            intensity = padded
        # Display gamma: brighten faint signal before tinting. Guard the
        # degenerate gamma <= 0 (would divide-by-zero / invert) by treating
        # it as identity.
        if gamma is not None and gamma > 0 and gamma != 1.0:
            intensity = np.power(intensity, gamma, dtype=np.float32)
        rgb += intensity[..., None] * _hex_to_rgb01(hex_color)[None, None, :]
    return np.clip(rgb, 0.0, 1.0)


def build_celltype_palette(celltypes: Iterable[str],
                            palette: Sequence[str] = _TOL_MUTED) -> dict:
    """Assign a stable color to each cell type.

    Assignment is deterministic (alphabetical order over the input set),
    so calling this with the same set of cell types always returns the
    same {celltype: color} mapping. Colors cycle if there are more types
    than entries in `palette`.

    Use this once per SplitContext over the union of cell types appearing
    in the metrics parquet's `daughter` and `mm_parent` variants; pass the
    resulting dict to `render_single_example` via `ctx.celltype_palette` so colors
    are consistent across every figure in a batch.
    """
    ordered = sorted(set(c for c in celltypes if c is not None and c == c))
    return {ct: palette[i % len(palette)] for i, ct in enumerate(ordered)}

# Style for the platform-segmentation nucleus and cell-boundary outlines of the PARENT, drawn on
# every panel. Thicker, fully-opaque white — this is the focal cell.
_NUC_OUTLINE_KW = dict(edgecolor='white', linewidth=0.7,
                        linestyle='-', facecolor='none', zorder=5)
_CELL_OUTLINE_KW = dict(edgecolor='white', linewidth=0.7,
                         linestyle=(0, (3, 2)), facecolor='none', zorder=5)

# Style for NEIGHBORING platform-segmentation polygons in the crop (i.e. every platform-segmentation nucleus / cell
# boundary other than the parent that intersects the crop bbox). Thinner and
# dimmer so the parent remains visually dominant, but bright enough that the
# reader can see whether a daughter is grabbing tx from an adjacent platform-segmentation cell
# (boundary mis-call) vs. from cytoplasm/dapi signal that has no platform-segmentation polygon
# at all (true segmentation miss). Same solid/dashed convention as the parent
# so the legend transfers without explanation.
_NEIGHBOR_NUC_OUTLINE_KW = dict(edgecolor='white', linewidth=0.4, alpha=0.55,
                                 linestyle='-', facecolor='none', zorder=4)
_NEIGHBOR_CELL_OUTLINE_KW = dict(edgecolor='white', linewidth=0.4, alpha=0.55,
                                  linestyle=(0, (3, 2)), facecolor='none',
                                  zorder=4)


def _plot_polygon(ax, polygon, transform_xy, **kwargs):
    """Plot a shapely polygon (or MultiPolygon) on `ax`.

    `transform_xy(x, y) -> (x', y')` is a function mapping µm to whatever
    coordinate system the axes are in (pixel for image panels, µm for
    scatter panels).
    """
    if polygon is None or polygon.is_empty:
        return
    plot_kw = dict(
        color=kwargs.get('edgecolor', 'white'),
        linewidth=kwargs.get('linewidth', 0.7),
        linestyle=kwargs.get('linestyle', '-'),
        alpha=kwargs.get('alpha', 1.0),
        zorder=kwargs.get('zorder', 5),
    )
    geoms = [polygon] if polygon.geom_type == 'Polygon' else list(polygon.geoms)
    for geom in geoms:
        x, y = geom.exterior.coords.xy
        x = np.asarray(x); y = np.asarray(y)
        xt, yt = transform_xy(x, y)
        ax.plot(xt, yt, **plot_kw)
        # Holes
        for interior in geom.interiors:
            ix, iy = interior.coords.xy
            ix = np.asarray(ix); iy = np.asarray(iy)
            ixt, iyt = transform_xy(ix, iy)
            ax.plot(ixt, iyt, **plot_kw)


def _overlay_parent_polygons(ax, ctx, parent_cell_id, transform_xy):
    """Draw the platform-segmentation nucleus (solid) and cell-boundary (dashed) of the parent."""
    if parent_cell_id in ctx.nucleus_gdf.index:
        _plot_polygon(ax, ctx.nucleus_gdf.geometry.loc[parent_cell_id],
                       transform_xy, **_NUC_OUTLINE_KW)
    if ctx.cell_boundary_gdf is not None and parent_cell_id in ctx.cell_boundary_gdf.index:
        _plot_polygon(ax, ctx.cell_boundary_gdf.geometry.loc[parent_cell_id],
                       transform_xy, **_CELL_OUTLINE_KW)


def _overlay_neighbor_polygons(ax, ctx, parent_cell_id, bbox_um, transform_xy,
                                max_neighbors: int = 200):
    """Draw faint platform-segmentation nucleus + cell-boundary outlines for every cell other
    than the parent whose polygon intersects the crop bbox.

    This is the visual hook for asking "is the daughter taking tx from a
    NEIGHBORING platform-segmentation cell (boundary error) or from CYTOPLASM that has no platform-segmentation
    polygon at all (true segmentation miss)?". A daughter overlapping a
    faint neighbor outline → platform segmentation mis-drew the boundary; a daughter sitting
    in DAPI/membrane signal with NO outline anywhere near it → platform-segmentation missed
    a cell.

    Parameters
    ----------
    bbox_um
        (xmin, ymin, xmax, ymax) in µm — the µm-space crop bbox.
    transform_xy
        µm-to-axes coordinate transform (px for image panels, identity for
        tx panels).
    max_neighbors
        Safety cap. Dense crops (e.g. tumor-rich regions with hundreds of
        small nuclei) can otherwise add hundreds of plot calls per panel.
        If exceeded, drops to the first `max_neighbors` by index order and
        warns once.
    """
    xmin, ymin, xmax, ymax = bbox_um

    # Cell-boundary outlines (dashed). Drawn first so nuclei sit on top.
    # GeoPandas .cx[] does a bounding-box intersection; the spatial index
    # is built lazily on first use and reused thereafter.
    if ctx.cell_boundary_gdf is not None:
        cells_in_crop = ctx.cell_boundary_gdf.cx[xmin:xmax, ymin:ymax]
        cells_in_crop = cells_in_crop[cells_in_crop.index != parent_cell_id]
        if len(cells_in_crop) > max_neighbors:
            print(f"[qualitative_split_renderer] {ctx.cancer}/{parent_cell_id}: "
                  f"{len(cells_in_crop)} neighbor cell polygons in crop; "
                  f"clipping to first {max_neighbors}.")
            cells_in_crop = cells_in_crop.iloc[:max_neighbors]
        for geom in cells_in_crop.geometry:
            _plot_polygon(ax, geom, transform_xy, **_NEIGHBOR_CELL_OUTLINE_KW)

    # Nucleus outlines (solid).
    nuclei_in_crop = ctx.nucleus_gdf.cx[xmin:xmax, ymin:ymax]
    nuclei_in_crop = nuclei_in_crop[nuclei_in_crop.index != parent_cell_id]
    if len(nuclei_in_crop) > max_neighbors:
        nuclei_in_crop = nuclei_in_crop.iloc[:max_neighbors]
    for geom in nuclei_in_crop.geometry:
        _plot_polygon(ax, geom, transform_xy, **_NEIGHBOR_NUC_OUTLINE_KW)


# =============================================================================
# Public renderer
# =============================================================================


def _add_scale_bar_px(ax, length_um, pixel_size_um, crop_h_px, crop_w_px):
    """Draw a horizontal scale bar of `length_um` on an image axis whose
    coordinate system is local pixels (0..crop_w_px).
    """
    length_px = length_um / pixel_size_um
    # Bottom-left corner with a 6% margin.
    x0 = 0.05 * crop_w_px
    y0 = 0.92 * crop_h_px
    ax.plot([x0, x0 + length_px], [y0, y0],
             color='white', lw=1.6, solid_capstyle='butt', zorder=10)
    ax.text(x0 + length_px / 2, y0 - 0.02 * crop_h_px,
             f"{length_um:.0f} µm",
             ha='center', va='bottom', color='white', fontsize=6, zorder=10)


def _plot_tx_by_celltype(ax, tx, daughter_celltypes, bbox_um,
                          tx_pointsize, context_tx_color, context_tx_alpha,
                          celltype_palette=None):
    """Scatter transcripts colored by predicted cell type of the daughter
    they belong to. Context transcripts (out of family) in neutral color.

    Draws an inline legend in the upper-right corner mapping each celltype
    present in this family to its color — necessary because, unlike the
    daughter panel where d0/d1/d2 are self-explanatory, here the reader
    needs to know which color means Tumor vs CD4T.
    """
    if celltype_palette is None:
        # Fallback for direct calls (not from render_single_example, which passes
        # ctx.celltype_palette). Builds a palette from just the types in
        # this family — NOT batch-stable, so don't rely on it across
        # multiple renders.
        types = sorted(set(daughter_celltypes.values()))
        celltype_palette = {t: _TOL_MUTED[i % len(_TOL_MUTED)]
                             for i, t in enumerate(types)}

    ctx_mask = ~tx['in_family'].fillna(False).astype(bool)
    fam_mask = tx['in_family'].fillna(False).astype(bool)
    if ctx_mask.any():
        ax.scatter(tx.loc[ctx_mask, 'x'], tx.loc[ctx_mask, 'y'],
                    s=tx_pointsize * 0.6,
                    c=context_tx_color, alpha=context_tx_alpha,
                    linewidths=0, zorder=2)
    # Color by daughter's predicted celltype. Track the order in which
    # types appeared so the legend reads top-down by first appearance.
    types_in_legend = []
    for did in sorted(daughter_celltypes.keys()):
        ct = daughter_celltypes[did]
        color = celltype_palette.get(ct, '#888888')
        m = fam_mask & (tx['daughter_id'] == did)
        if not m.any():
            continue
        ax.scatter(tx.loc[m, 'x'], tx.loc[m, 'y'],
                    s=tx_pointsize, c=[color], alpha=0.95,
                    linewidths=0, zorder=3)
        if ct not in types_in_legend:
            types_in_legend.append(ct)

    # Inline legend, top-right. White text with the color square as a
    # leading filled marker. Background of the panel is dark, so we use
    # white text and a thin black outline on the colored squares.
    if types_in_legend:
        legend_handles = [
            mpatches.Patch(facecolor=celltype_palette[ct],
                            edgecolor='white', linewidth=0.4, label=ct)
            for ct in types_in_legend
        ]
        leg = ax.legend(handles=legend_handles,
                         loc='upper right',
                         fontsize=6.5, frameon=True, framealpha=0.85,
                         facecolor='black', edgecolor='white',
                         labelcolor='white',
                         handlelength=1.0, handleheight=1.0,
                         borderpad=0.3, labelspacing=0.25,
                         borderaxespad=0.3)
        # Make sure legend draws above polygons + scatter.
        leg.set_zorder(10)


def _fmt_marker_frac(row):
    """Derived marker_tx / total_tx, formatted to 3 decimal places."""
    if len(row) == 0:
        return '—'
    if 'marker_tx' not in row.columns or 'total_tx' not in row.columns:
        return '—'
    m = row['marker_tx'].iloc[0]
    t = row['total_tx'].iloc[0]
    if pd.isna(m) or pd.isna(t) or t == 0:
        return '—'
    return f"{m / t:.3f}"


# =============================================================================
# Batch driver
# =============================================================================


# Canonical DAPI label as emitted by ImageChannel._prettify. Override via
# render_single_example(dapi_label=...) only if your context relabels it.
_DAPI_LABEL = 'DAPI'

# Typography. All sizes are defined here, so each takes a one-line change.
_COMPACT_TITLE_FS   = 7.0   # channel / tx panel titles
_COMPACT_ROWLBL_FS  = 8.5   # left-margin row label
_COMPACT_NOTE_FS    = 6.0   # left-margin note under the label
_COMPACT_METRIC_FS  = 6.0   # metric strip body
_COMPACT_MHDR_FS    = 6.0   # metric strip header

# Red used for the "look here" arrow — BOUNDARY_COLOR, the project's
# attention hue (consistent with the missing-nuclei figures).
_COMPACT_ARROW_COLOR = '#c62828'

# Marker-transcript overlay on the composite stain panel.
#
# Each in-family marker transcript is colored by WHICH CELL TYPE it is a
# marker for, using the SAME `celltype_palette` as the "Tx by predicted type"
# panel — so a Tumor-marker dot on the stain panel is the exact same color as
# the Tumor-assigned tx in the right panel, and the two panels read together.
# Only markers of the family's own cell types (parent type + daughter types)
# are drawn; a marker of an unrelated type is omitted to keep the panel
# on-message.
#
# Because the marker colors come from the cell-type palette, they CAN collide
# with the blue/red/green stain hues underneath. To stay legible on any
# background — bright DAPI especially — every marker dot is drawn with a
# bright outer halo ring and a dark inner edge (a "cased" marker): the halo
# separates the dot from dark stain, the dark edge separates it from bright
# stain. This is what makes the dots visible where a plain colored point
# would wash out.
_MARKER_TX_HALO_COLOR  = '#ffffff'   # bright outer ring (drawn under the dot)
_MARKER_TX_EDGE_COLOR  = '#000000'   # dark inner edge on the dot itself
_MARKER_TX_SIZE_MULT   = 3.6         # dot size = tx_pointsize * this
_MARKER_TX_HALO_MULT   = 6.6         # halo size = tx_pointsize * this


def _resolve_compact_channels(ctx: SplitContext,
                               channel_labels: Sequence[str],
                               dapi_label: str = _DAPI_LABEL) -> list:
    """Resolve a list of channel labels to ImageChannel objects, DAPI first.

    DAPI is always the first returned channel. Remaining channels follow
    the order in `channel_labels`. A redundant DAPI request is ignored
    rather than duplicated. Unknown labels raise with the available set so
    a typo in the figure script fails loudly instead of silently
    dropping a panel.
    """
    by_label = {c.label: c for c in ctx.channels}
    if dapi_label not in by_label:
        raise KeyError(
            f"DAPI channel {dapi_label!r} not found in ctx.channels "
            f"(have: {sorted(by_label)}). Pass dapi_label= to override.")
    chosen = [by_label[dapi_label]]
    for lbl in channel_labels:
        if lbl == dapi_label:
            continue
        if lbl not in by_label:
            raise KeyError(
                f"Channel {lbl!r} not found in ctx.channels "
                f"(have: {sorted(by_label)}).")
        chosen.append(by_label[lbl])
    return chosen


def _compact_metric_lines(ctx: SplitContext, parent_cell_id: str,
                           fam: pd.DataFrame) -> list:
    """Build the per-cell metric rows for the compact strip.

    Returns a list of dicts (platform-segmentation parent first, then daughters in
    daughter_id order). Each dict carries the display tag, a marker spec
    (kind + color, color-keyed to the tx-by-daughter panel), and the five
    metric strings. It
    reads the same `ctx.metrics` columns through the same formatters.
    """
    mm_row = ctx.metrics[
        (ctx.metrics['variant'] == 'mm_parent')
        & (ctx.metrics['parent_cell_id'] == parent_cell_id)
    ]

    def _fmt(row, col, prec=2):
        if len(row) == 0 or col not in row.columns:
            return '—'
        v = row[col].iloc[0]
        if pd.isna(v):
            return '—'
        return f"{v:.{prec}f}"

    def _ann(row):
        if len(row) == 0 or 'predicted_annotation' not in row.columns:
            return '?'
        v = row['predicted_annotation'].iloc[0]
        return str(v) if not pd.isna(v) else '?'

    def _row_metrics(row):
        return {
            'n_tx':          _fmt(row, 'n_tx', prec=0),
            'contam_enrich': _fmt(row, 'enrichment', prec=3),
            'marker_enrich': _fmt_marker_frac(row),
            'contam_to_mkr': _fmt(row, 'ratio', prec=3),
            'uncertainty':   _fmt(row, 'entropy', prec=2),
        }

    lines = []
    lines.append({
        'marker_kind': 'parent', 'marker_color': None,
        'label': f"Platform segmentation original ({_ann(mm_row)})",
        **_row_metrics(mm_row),
    })
    for _, drow in fam.iterrows():
        did = int(drow['daughter_id'])
        color = _DAUGHTER_PALETTE[did % len(_DAUGHTER_PALETTE)]
        d_metric_row = ctx.metrics[
            (ctx.metrics['variant'] == 'daughter')
            & (ctx.metrics['parent_cell_id'] == parent_cell_id)
            & (ctx.metrics.get('daughter_id',
                               pd.Series([-1] * len(ctx.metrics))) == did)
        ]
        lines.append({
            'marker_kind': 'daughter', 'marker_color': color,
            'label': f"EBB&Flow split {did} ({_ann(d_metric_row)})",
            **_row_metrics(d_metric_row),
        })
    return lines


# =============================================================================
# Graphical metric panel  (per-metric raw-value bar panels)
# =============================================================================
# `_draw_compact_metric_strip` above renders the per-cell metrics as a text
# table. `_draw_compact_metric_barplot` is the graphical alternative: three
# small bar panels, one per metric (contamination enrichment, marker
# enrichment, C:M ratio). Each panel draws one bar per family cell — the platform-segmentation
# parent plus every daughter — showing that cell's RAW metric value. No
# normalization is applied.
#
# Why three panels instead of one grouped axis: the three metrics improve
# in DIFFERENT directions (marker enrichment is better LARGE; contamination
# enrichment and the C:M ratio are better SMALL) and span different scales,
# so on a single shared axis the tallest bar dominates regardless of which
# way "good" points. Giving each metric its own sub-axis removes that —
# every metric auto-scales on its own, with a small ▲/▼ "better" hint under
# the panel marking which direction is the improvement.
#
# The parent bar is gray; each daughter bar is colored by its ASSIGNED cell
# type (the same `celltype_palette` as the "Tx by predicted type" panel), so
# the bar panels read together with the transcript panel. A shared legend
# names parent and daughters by cell type — "Parent (Fibroblast)",
# "Daughter (Tumor)", etc.

# Bar-plot typography / layout. Kept near the other _COMPACT_* constants.
_COMPACT_BAR_TITLE_FS = 7.5    # axis title
_COMPACT_BAR_TICK_FS  = 6.5    # x tick (metric group) labels
_COMPACT_BAR_LBL_FS   = 5.6    # per-bar value annotations
_COMPACT_BAR_LEG_FS   = 6.2    # legend
_COMPACT_BAR_PARENT_COLOR = '#9e9e9e'   # gray parent bar (neutral, no win/lose)


def _compact_metric_values(ctx: SplitContext, parent_cell_id: str,
                            fam: pd.DataFrame) -> list:
    """Build per-cell NUMERIC metric rows for the graphical metric panel.

    The text strip (`_compact_metric_lines`) returns pre-formatted strings;
    this returns the raw floats the bar plot needs. Reads the SAME
    `ctx.metrics` columns through the SAME definitions, so the bar plot and
    the text strip are numerically identical — only the presentation differs.

    Returns a list of dicts (platform-segmentation parent first, then daughters in
    daughter_id order). Each dict carries:
        kind            'parent' | 'daughter'
        cell_type       predicted_annotation (str) or '?'
        contam_enrich   enrichment            (wrong_tx / total_tx)
        marker_enrich   marker_tx / total_tx  (derived)
        contam_to_mkr   ratio                 (wrong_tx / marker_tx)
    Any metric that is missing / NaN comes back as np.nan.
    """
    mm_row = ctx.metrics[
        (ctx.metrics['variant'] == 'mm_parent')
        & (ctx.metrics['parent_cell_id'] == parent_cell_id)
    ]

    def _val(row, col):
        if len(row) == 0 or col not in row.columns:
            return np.nan
        v = row[col].iloc[0]
        return float(v) if not pd.isna(v) else np.nan

    def _marker_enrich(row):
        if len(row) == 0:
            return np.nan
        if 'marker_tx' not in row.columns or 'total_tx' not in row.columns:
            return np.nan
        m = row['marker_tx'].iloc[0]
        t = row['total_tx'].iloc[0]
        if pd.isna(m) or pd.isna(t) or t == 0:
            return np.nan
        return float(m) / float(t)

    def _ann(row):
        if len(row) == 0 or 'predicted_annotation' not in row.columns:
            return '?'
        v = row['predicted_annotation'].iloc[0]
        return str(v) if not pd.isna(v) else '?'

    def _row(row):
        return {
            'contam_enrich': _val(row, 'enrichment'),
            'marker_enrich': _marker_enrich(row),
            'contam_to_mkr': _val(row, 'ratio'),
        }

    rows = []
    rows.append({'kind': 'parent', 'cell_type': _ann(mm_row), **_row(mm_row)})
    for _, drow in fam.iterrows():
        did = int(drow['daughter_id'])
        d_metric_row = ctx.metrics[
            (ctx.metrics['variant'] == 'daughter')
            & (ctx.metrics['parent_cell_id'] == parent_cell_id)
            & (ctx.metrics.get('daughter_id',
                               pd.Series([-1] * len(ctx.metrics))) == did)
        ]
        rows.append({'kind': 'daughter', 'daughter_id': did,
                     'cell_type': _ann(d_metric_row), **_row(d_metric_row)})
    return rows


def _draw_compact_metric_barplot(fig, rect, metric_rows: list,
                                  celltype_palette: dict,
                                  log_y: bool = False):
    """Render the family metrics as three small raw-value bar panels.

    The three core metrics live on different scales AND improve in
    different directions (marker enrichment is better LARGE; contamination
    enrichment and the C:M ratio are better SMALL), so a single shared
    axis is misleading — the largest bar visually dominates regardless of
    which way "good" points. Each metric therefore gets its OWN small
    sub-axis inside `rect`:

        [ Contam. enrich. ]  [ Marker enrich. ]  [ C:M ratio ]

    Every bar is the metric's RAW value for that cell (platform-segmentation parent +
    daughters) — no parent normalization. Each panel auto-scales to its
    own metric, so a metric with large absolute values does not crush the
    others. A small ▲/▼ hint under each panel says which direction is
    better, since with raw values the bars carry no built-in reference.

    Parent bar: gray. Daughter bars: colored by assigned cell type via
    `celltype_palette`. A shared legend is drawn below the three panels.

    Parameters
    ----------
    fig
        The Figure to draw the sub-axes into.
    rect
        `(left, bottom, width, height)` in figure fraction — the region the
        whole metric block (three panels + legend) must fit inside.
    metric_rows
        Output of `_compact_metric_values` — parent first, then daughters.
    celltype_palette
        `{cell_type: hex}` — pass `ctx.celltype_palette`.
    log_y
        If False (default), each sub-panel's y-axis is linear. Set True
        for log-scaled sub-axes (useful if a single metric spans a wide
        range across the family).

    Returns
    -------
    list[matplotlib.Axes]
        The three metric sub-axes (left to right).
    """
    # Three core metrics. (key, short label, "better when ...").
    metrics = [
        ('contam_enrich', 'Contam.', 'lower'),
        ('marker_enrich', 'Marker', 'higher'),
        ('contam_to_mkr', 'C:M ratio', 'lower'),
    ]

    if not metric_rows:
        ax = fig.add_axes(rect)
        ax.axis('off')
        return [ax]

    cells = metric_rows  # parent + daughters, in order
    n_cells = len(cells)

    # --- Per-cell color + legend label ------------------------------------
    bar_colors = []
    legend_handles = []
    for cell in cells:
        ct = cell.get('cell_type', '?')
        if cell['kind'] == 'parent':
            color = _COMPACT_BAR_PARENT_COLOR
            leg_label = f'Platform segmentation original ({ct})'
        else:
            color = celltype_palette.get(ct, '#888888')
            leg_label = f'EBB&Flow split ({ct})'
        bar_colors.append(color)
        legend_handles.append(
            mpatches.Patch(facecolor=color, edgecolor='black',
                           linewidth=0.4, label=leg_label))

    # --- Sub-axis geometry inside `rect` ----------------------------------
    r_left, r_bottom, r_width, r_height = rect
    n_panels = len(metrics)
    # Reserve a clear band at the bottom of `rect` for the shared legend,
    # well below the panels' two-line x-labels so they never collide.
    legend_frac = 0.40
    panels_bottom = r_bottom + legend_frac * r_height
    panels_height = (1.0 - legend_frac) * r_height
    # Gap between sub-panels. Each panel's y-tick labels render OUTSIDE its
    # left spine, into the gap; at a tight gap they reach the previous
    # panel's bars. This must leave clearance for the widest tick label.
    gap = 0.20 * r_width                       # gap between sub-panels
    panel_w = (r_width - gap * (n_panels - 1)) / n_panels

    axes = []
    for mi, (key, mlabel, better) in enumerate(metrics):
        ax = fig.add_axes([
            r_left + mi * (panel_w + gap),
            panels_bottom, panel_w, panels_height,
        ])
        axes.append(ax)

        # ---- Raw per-cell values for THIS metric -------------------------
        vals = np.array(
            [np.nan if pd.isna(cell.get(key, np.nan))
             else float(cell.get(key)) for cell in cells],
            dtype=float)

        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dddddd', linewidth=0.6, zorder=0,
                which='major')

        finite = vals[np.isfinite(vals)]

        # ---- y-limits + bar baseline ------------------------------------
        if log_y:
            ax.set_yscale('log')
            pos = finite[finite > 0]
            lo = float(np.min(pos)) if pos.size else 0.1
            hi = float(np.max(finite)) if finite.size else 1.0
            y_lo = 10 ** np.floor(np.log10(max(lo, 1e-12)))
            y_hi = 10 ** np.ceil(np.log10(max(hi, y_lo * 10)) + 0.45)
            bar_bottom = y_lo
        else:
            bar_bottom = 0.0
            hi = float(np.max(finite)) if finite.size else 1.0
            y_lo, y_hi = 0.0, max(hi, 1e-9) * 1.40

        # ---- Bars --------------------------------------------------------
        xs = np.arange(n_cells)
        plot_h = np.where(np.isnan(vals), bar_bottom, vals)
        if log_y:
            plot_h = np.where(plot_h <= 0, bar_bottom, plot_h)
        ax.bar(xs, plot_h, width=0.74, bottom=bar_bottom,
               color=bar_colors, edgecolor='black', linewidth=0.4,
               zorder=3)

        # Per-bar value annotation.
        for x, v in zip(xs, vals):
            if pd.isna(v):
                lbl_y = (bar_bottom * 1.6 if log_y else 0.02 * max(hi, 1.0))
                ax.text(x, lbl_y, '—', ha='center', va='bottom',
                        fontsize=_COMPACT_BAR_LBL_FS, color='#999999',
                        rotation=90, zorder=4)
            else:
                lbl_y = (max(v, bar_bottom) * 1.18 if log_y
                         else v + 0.012 * y_hi)
                av = abs(v)
                txt = (f'{v:.2g}' if (av != 0 and (av < 0.1 or av >= 100))
                       else f'{v:.2f}')
                ax.text(x, lbl_y, txt, ha='center', va='bottom',
                        fontsize=_COMPACT_BAR_LBL_FS, rotation=90,
                        zorder=4)

        # ---- Cosmetics ---------------------------------------------------
        ax.set_xticks([])
        ax.set_xlim(-0.7, n_cells - 0.3)
        ax.set_ylim(y_lo, y_hi)
        # Per-panel x label: metric name on the first line, a small ▲/▼
        # "better" hint on the second so it fits the narrow panel width.
        better_arrow = '▲ better' if better == 'higher' else '▼ better'
        ax.set_xlabel(f'{mlabel}\n({better_arrow})',
                      fontsize=_COMPACT_BAR_TICK_FS, labelpad=2,
                      linespacing=1.1)
        # Cap the number of y-ticks — three narrow panels cannot afford a
        # dense tick stack, and adjacent panels' labels would collide.
        if log_y:
            ax.yaxis.set_major_locator(
                mpl.ticker.LogLocator(base=10.0, numticks=5))
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        else:
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.tick_params(axis='y', labelsize=_COMPACT_BAR_TICK_FS - 1.0,
                       length=2, pad=1.5)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_linewidth(0.6)

    # --- Shared legend in the reserved bottom band ------------------------
    # The legend axis occupies only the LOWER part of the reserved band,
    # leaving the upper part as clearance for the panels' two-line x-labels.
    leg_h = legend_frac * r_height * 0.62
    leg_ax = fig.add_axes([r_left, r_bottom, r_width, leg_h])
    leg_ax.axis('off')
    leg_ax.legend(handles=legend_handles, loc='center', ncol=1,
                  fontsize=_COMPACT_BAR_LEG_FS, frameon=False,
                  handlelength=1.1, handleheight=1.0,
                  borderaxespad=0.0, labelspacing=0.32,
                  handletextpad=0.5)

    return axes


def _draw_compact_metric_strip(ax, metric_lines: list):
    """Render the per-cell metric block for one compact row.

    `ax` is a dedicated axis at the right edge of the row, the same height
    as the image panels. Layout: a bold header row, then one line per cell
    (platform-segmentation parent + daughters). Each line leads with a small marker square
    color-keyed to the tx-by-daughter panel (hollow dashed = platform-segmentation parent,
    filled = daughter).

    Column x-positions are in axes fraction; numeric columns are
    right-justified. Tuned for a strip ~2.6 in wide carrying 5 numeric
    columns at 6 pt.
    """
    ax.axis('off')
    n = len(metric_lines)
    if n == 0:
        return

    # --- Layout model -----------------------------------------------------
    # Cell labels ("Platform segmentation original (Fibroblast)") are too long to share a line
    # with five numeric columns inside a ~2.7in strip, so each cell gets
    # TWO text lines: a label line (marker square + cell label) and, just
    # below it, the five right-justified numeric values under a single
    # shared bold column-header row at the top of the strip.
    #
    #   # tx   Contam.   Marker   C:M    Uncert.   <- shared header (bold)
    #   ■ platform-segmentation parent (Fibroblast)
    #          1800     0.040    0.001   73.0  0.71
    #   ■ d0 (Tumor)
    #          1200     0.003    0.037    0.07 0.00
    #
    # Numeric columns are right-justified to fixed x-fractions chosen so
    # the widest plausible value (e.g. "73.000") clears its neighbour.
    num_cols = {                         # key            : (x, header)
        'n_tx':          (0.36, '# tx'),
        'contam_enrich': (0.55, 'Contam.'),
        'marker_enrich': (0.72, 'Marker'),
        'contam_to_mkr': (0.85, 'C:M'),
        'uncertainty':   (1.00, 'Uncert.'),
    }
    marker_x = 0.0
    label_x = 0.055

    # Shared column header at the very top.
    header_y = 0.985
    for key, (x, htext) in num_cols.items():
        ax.text(x, header_y, htext, fontsize=_COMPACT_MHDR_FS,
                fontweight='bold', ha='right', va='top',
                transform=ax.transAxes)

    # Each cell occupies a label line + a value line, tightly paired. The
    # cell band runs [bot, top]; within a cell the label is just above
    # centre and the value just below, separated by label_gap so the two
    # lines read as one unit and don't drift into adjacent cells.
    top, bot = 0.88, 0.05
    cell_h = (top - bot) / n
    label_gap = min(0.22 * cell_h, 0.055)   # half-separation, capped

    # Force a draw so the axis has a window extent for square sizing.
    ax.figure.canvas.draw()
    bbox = ax.get_window_extent()
    sq_pt = 6.0
    sq_dx = sq_pt / max(bbox.width, 1)
    sq_dy = sq_pt / max(bbox.height, 1)

    for i, line in enumerate(metric_lines):
        cell_mid = top - (i + 0.5) * cell_h
        label_y = cell_mid + label_gap
        value_y = cell_mid - label_gap

        # Marker square, vertically centred on the label line.
        if line['marker_kind'] == 'daughter':
            ax.add_patch(mpatches.Rectangle(
                (marker_x, label_y - sq_dy / 2), sq_dx, sq_dy,
                facecolor=line['marker_color'], edgecolor='black',
                linewidth=0.4, transform=ax.transAxes, clip_on=False))
        else:  # Platform-segmentation parent — hollow, dashed edge (matches polygon style)
            ax.add_patch(mpatches.Rectangle(
                (marker_x, label_y - sq_dy / 2), sq_dx, sq_dy,
                facecolor='white', edgecolor='black', linewidth=0.7,
                linestyle=(0, (1.5, 1.0)),
                transform=ax.transAxes, clip_on=False))

        # Cell label line.
        ax.text(label_x, label_y, line['label'],
                fontsize=_COMPACT_METRIC_FS, fontweight='bold',
                ha='left', va='center', transform=ax.transAxes)

        # Numeric value line.
        for key, (x, _htext) in num_cols.items():
            ax.text(x, value_y, line[key], fontsize=_COMPACT_METRIC_FS,
                    ha='right', va='center', transform=ax.transAxes,
                    family='monospace')


def _draw_compact_arrow(ax, arrow_um, transform_xy):
    """Draw a short red arrow pointing at `arrow_um` on an image axis.

    The arrow tail sits up-and-left of the target so it does not occlude
    the feature. `transform_xy` maps µm to the axis coordinate system
    (local pixels for image panels).
    """
    if arrow_um is None:
        return
    tx_, ty_ = transform_xy(np.asarray([arrow_um[0]]),
                            np.asarray([arrow_um[1]]))
    tx_, ty_ = float(tx_[0]), float(ty_[0])
    # Tail offset: 14% of the axis width, up-left. xlim/ylim already set.
    x0, x1 = ax.get_xlim()
    span = abs(x1 - x0)
    dx = 0.14 * span
    ax.annotate('', xy=(tx_, ty_),
                xytext=(tx_ - dx, ty_ - dx),
                arrowprops=dict(arrowstyle='-|>', color=_COMPACT_ARROW_COLOR,
                                linewidth=1.6, mutation_scale=11),
                zorder=11, annotation_clip=False)


# =============================================================================
# Single-example 2-panel renderer
# =============================================================================
# `render_single_example` renders one split as a 2-panel figure:
#
#   * ONE figure per example — each example is saved on its own.
#   * The stain channels are COMPOSITED into a single RGB image panel (fixed
#     per-stain colors, blended).
#   * No "Tx by daughter" panel — these examples are about splits that
#     produce DIFFERENT cell types, so the by-predicted-type panel shows
#     the split on its own.
#
# Net layout per figure — exactly TWO panels plus the metric strip:
#
#     [ composite stain image ]  [ Tx by predicted type ]  | metric strip
#
# Geometry, transcript slicing, overlays, the cell-type palette and the
# metric strip are shared infrastructure (see helpers above).


@dataclass
class SinglePanelExample:
    """One split example rendered as its own 2-panel figure.

    The stain channels listed in `channels` are COMPOSITED into a single
    image panel (each stain a fixed color, blended) rather than laid out as
    separate grayscale panels.

    Parameters
    ----------
    parent_cell_id
        platform-segmentation cell id of the split family. Must be present in
        `ctx.families` / `ctx.metrics`.
    channels
        Ordered list of stain channel *labels* (matching `ImageChannel.label`,
        e.g. 'αSMA / Vimentin') to composite into the image panel. DAPI is
        always included automatically as the structural reference; do not
        list it. An empty list -> DAPI only. Each stain is tinted its fixed
        `_STAIN_COLOR` hue, so the merge reads consistently across figures.
    row_label
        Optional short caption (e.g. panel letter 'a'). Defaults to the
        parent id. Used in the figure title and as the saved filename stem.
    note
        Optional one-line annotation drawn under the title
        (e.g. 'Fibroblast -> Tumor + Macrophage').
    arrow_um
        Optional (x, y) in MICRON coordinates marking the feature of
        interest with a short red arrow on the image panel. None -> no arrow.
    """
    parent_cell_id: str
    channels: list = None
    row_label: Optional[str] = None
    note: Optional[str] = None
    arrow_um: Optional[tuple] = None

    def __post_init__(self):
        if self.channels is None:
            self.channels = []

    def display_label(self) -> str:
        return self.row_label if self.row_label is not None else self.parent_cell_id


def _composite_panel_label(channels: Sequence['ImageChannel']) -> str:
    """Title for the composite image panel: 'DAPI' or 'DAPI + 18S rRNA + ...'."""
    return ' + '.join(c.label for c in channels)


def render_single_example(ctx: SplitContext,
                           example: SinglePanelExample,
                           pad_frac: float = 0.20,
                           min_pad_um: float = 10.0,
                           tx_pointsize: float = 2.0,
                           context_tx_color: str = '#cccccc',
                           context_tx_alpha: float = 0.35,
                           celltype_palette: Optional[dict] = None,
                           panel_size_in: float = 1.9,
                           metric_strip_in: float = 3.4,
                           show_neighbor_polygons: bool = True,
                           max_neighbor_polygons: int = 200,
                           dapi_label: str = _DAPI_LABEL,
                           show_titles: bool = True,
                           gamma: Optional[float] = None,
                           gamma_overrides: Optional[dict] = None,
                           show_marker_tx: bool = True,
                           marker_stain_dim: float = 0.5,
                           metric_view: str = 'barplot',
                           metric_bar_log: bool = False,
                           show_label: bool = False,
                           fixed_window_um: Optional[float] = None,
                           return_axes: bool = False):
    """Render ONE split example as a standalone 2-panel figure.

    Layout — two panels plus a right-edge metric strip:

        [ composite stain image ]  [ Tx by predicted type ]  | metric strip

    The image panel composites every stain `example.channels` requests
    (plus DAPI) into a single RGB merge with fixed per-stain colors. There
    is no "Tx by daughter" panel — for splits that produce different cell
    types the by-predicted-type panel is the whole point.

    Geometry, transcript slicing, overlays, palette and metric strip are
    all shared with `SplitContext` and the drawing helpers.

    Parameters
    ----------
    example
        The `SinglePanelExample` to render.
    panel_size_in
        Width (inches) of each square-ish panel. Default 1.9 (matches
        the default; for a tiled manuscript figure,
        `fixed_window_um` makes the crop and panel size uniform.
    metric_strip_in
        Width (inches) of the per-figure metric strip at the right edge.
    show_titles
        Draw panel-column titles ('DAPI + ...', 'Tx by predicted type').
    dapi_label
        Channel label treated as DAPI (always composited first).
    gamma
        Optional display gamma applied uniformly to EVERY composited
        channel, overriding the per-channel `_STAIN_GAMMA` defaults. Values
        below 1.0 brighten faint signal (so a faint blue DAPI nucleus stays
        visible after tinting); 1.0 is the identity. None -> use each
        channel's `_STAIN_GAMMA` value (DAPI lifted, others identity).
        Use this to tune the whole merge on one crop.
    gamma_overrides
        Optional `{channel_label: gamma}` dict overriding the gamma of
        named channels only; channels not listed keep their `_STAIN_GAMMA`
        default (or the uniform `gamma`, if also given). Use this to tune a
        single stain without touching the module.
    show_marker_tx
        If True (default), scatter the in-family marker transcripts onto
        the composite stain panel, each colored by WHICH cell type it is a
        marker for — using the same `celltype_palette` as the "Tx by
        predicted type" panel, so the two panels read together. Only
        markers of the family's own cell types (the platform-segmentation parent's type plus
        the daughters' types) are drawn. Each dot is "cased" with a bright
        halo and a dark edge so it stays visible over bright DAPI / stain.
        This lands the molecular evidence directly on the morphology/stain
        evidence — the strongest visual case for why the split was called.
        Requires `ctx.marker_genes` to be populated (it is, when
        `SplitContext.build` ran with `build_marker_genes=True`); if it is
        empty, no overlay is drawn regardless of this flag.

        NOTE ON SCOPE: the marker sets inherit whatever reference built
        them. They are clean for scRNAseq-referenced datasets, but on the
        snRNAseq-referenced LUAD cohort the marker sets are known to be
        distorted (pan-T inflation, neutrophil dropout). Do NOT reuse this
        overlay on a LUAD-cohort figure without re-checking the marker
        sets, or the figure visually inherits that confound.
    marker_stain_dim
        When the marker overlay is drawn, the composite stain image is
        multiplied by this factor (default 0.5) so the marker dots read as
        the foreground and the stain recedes to context. Lower = dimmer
        stain, crisper dots; 1.0 disables the dimming entirely. Has no
        effect when `show_marker_tx` is False or `ctx.marker_genes` is empty.
    metric_view
        How the right-edge metric panel is rendered:
          'barplot' (default) — three small bar panels, one per metric
            (contamination enrichment, marker enrichment, C:M ratio). Each
            panel shows the RAW metric value for every family cell (platform-segmentation
            parent + daughters); no normalization. Each metric has its OWN
            sub-axis and auto-scales independently, because the three
            improve in different directions (marker enrichment better
            large; the other two better small) and span different scales —
            a shared axis would let the largest bar dominate. A small ▲/▼
            hint under each panel marks the better direction. The parent
            bar is gray; daughter bars are colored by assigned cell type
            (same `celltype_palette` as the tx panel).
          'strip' — a text table (`_draw_compact_metric_strip`):
            one line per cell with the five formatted metric columns.
    metric_bar_log
        Only used when `metric_view='barplot'`. If False (default), each
        metric sub-panel's y-axis is linear. Set True for log-scaled
        sub-axes, useful if a single metric spans a wide range across the
        family.
    show_label
        If True, draw the example's `display_label()` (panel letter) and
        its `note` in a band above the panels. Default False — for a
        manuscript figure the panel letter and caption are usually added
        by the figure-assembly step, not baked into each sub-panel.
    fixed_window_um
        If set, every crop is a SQUARE window of exactly this many µm on a
        side, centred on the parent bounding-box centre — instead of the
        default per-cell padded bbox (which varies in size cell to cell).
        With a fixed window the crop is identical in µm extent and, via the
        pixel-grid snap, pixel-identical too: `panel_h_in` becomes constant
        and the figure renders at one uniform size, with one uniform text
        size and one uniform micron scale. Use this for a batch of examples
        destined for a tiled multi-panel manuscript figure. The window must
        be large enough to contain the largest parent in the batch (a
        wider parent is clipped and a warning is printed). None (default)
        keeps per-cell crop sizing.

    Returns
    -------
    fig : matplotlib.Figure
        If `return_axes`, returns `(fig, axes_dict, tx_df)` where
        `axes_dict` keys are 'image', 'tx_celltype', 'metrics'. The
        `tx_df` carries a `marker_for` column (the cell type each marker
        transcript marks, or None) when the marker overlay ran.
    """
    if celltype_palette is None:
        celltype_palette = ctx.celltype_palette

    pid = str(example.parent_cell_id)

    # ---- Resolve the channels to composite (DAPI first) -----------------
    chans = _resolve_compact_channels(ctx, example.channels,
                                      dapi_label=dapi_label)
    # Fixed display color per channel; index = channel discovery index so an
    # un-mapped stain still gets a stable fallback hue.
    chan_colors = [stain_color(c.label, fallback_index=c.index)
                   for c in chans]
    # Per-channel display gamma. Precedence, lowest to highest:
    #   1. `_STAIN_GAMMA[label]` default (DAPI lifted, others 1.0)
    #   2. uniform `gamma=` argument, if given (applies to all channels)
    #   3. `gamma_overrides[label]`, if given (per-channel, wins)
    gamma_overrides = gamma_overrides or {}
    chan_gammas = []
    for c in chans:
        g = stain_gamma(c.label) if gamma is None else gamma
        if c.label in gamma_overrides:
            g = gamma_overrides[c.label]
        chan_gammas.append(g)

    # ---- Crop geometry --------------------------------------------------
    # With fixed_window_um the crop is a fixed square window (identical µm
    # extent across the batch); snap_size makes the pixel size deterministic
    # too, so every fixed-window figure is pixel-exact identical in size.
    bbox_um = _parent_crop_bbox_um(ctx, pid, pad_frac=pad_frac,
                                   min_pad_um=min_pad_um,
                                   fixed_window_um=fixed_window_um)
    xmin, ymin, xmax, ymax = bbox_um
    xpx_lo, ypx_lo, xpx_hi, ypx_hi = _um_to_px_bbox(
        bbox_um, ctx.pixel_size_um,
        snap_size=(fixed_window_um is not None))

    # ---- Transcripts + family -------------------------------------------
    tx = _slice_transcripts(ctx, pid, bbox_um)
    fam = ctx.families[ctx.families['parent_cell_id'] == pid].copy()
    fam = fam.sort_values('daughter_id').reset_index(drop=True)
    daughter_celltypes = dict(zip(fam['daughter_id'].astype(int),
                                  fam['predicted_annotation']))

    # Cell types whose markers the stain-panel overlay may draw: the platform-segmentation
    # parent's predicted type plus every daughter's predicted type. The
    # parent type is listed FIRST so a marker still carrying the parent's
    # (mis-segmented) identity is colored by it; daughter types follow in
    # daughter_id order. Duplicates collapsed, order preserved.
    _mm_row = ctx.metrics[
        (ctx.metrics['variant'] == 'mm_parent')
        & (ctx.metrics['parent_cell_id'] == pid)
    ]
    _parent_type = (str(_mm_row['predicted_annotation'].iloc[0])
                    if len(_mm_row)
                    and not pd.isna(_mm_row['predicted_annotation'].iloc[0])
                    else None)
    family_types = list(dict.fromkeys(
        ([_parent_type] if _parent_type else [])
        + [str(ct) for ct in daughter_celltypes.values()
           if ct is not None and ct == ct]
    ))

    # ---- Figure size ----------------------------------------------------
    # Two panels + metric strip. Panel height follows the crop aspect so
    # the image is never distorted.
    crop_w_um = xmax - xmin
    crop_h_um = ymax - ymin
    panel_h_in = panel_size_in * (crop_h_um / crop_w_um)

    title_band_in = 0.26 if show_titles else 0.04
    # The label band (panel letter + note) is only reserved when show_label
    # is on; for a manuscript figure the letter/caption are added by the
    # assembly step, so by default no vertical space is reserved for them.
    show_note = bool(show_label and example.note)
    label_band_in = (0.20 if show_label else 0.0)
    note_band_in = (0.20 if show_note else 0.0)
    top_band_in = label_band_in + note_band_in
    n_panel_cols = 2  # composite image + tx-by-celltype

    fig_w = panel_size_in * n_panel_cols + metric_strip_in + 0.30
    fig_h = title_band_in + top_band_in + panel_h_in + 0.20
    fig = plt.figure(figsize=(fig_w, fig_h))

    # GridSpec: one panel row of [image | tx | metric strip].
    width_ratios = [1.0, 1.0, metric_strip_in / panel_size_in]
    gs = fig.add_gridspec(
        nrows=1, ncols=3,
        width_ratios=width_ratios, wspace=0.05,
        left=0.012,
        right=1 - 0.012,
        top=1 - (title_band_in + top_band_in) / fig_h,
        bottom=0.10 / fig_h,
    )

    axes_dict: dict[str, plt.Axes] = {}

    # µm -> local-pixel transform for overlays on the image panel.
    def _um_to_px(x_um, y_um):
        return (np.asarray(x_um) / ctx.pixel_size_um - xpx_lo,
                np.asarray(y_um) / ctx.pixel_size_um - ypx_lo)

    def _overlay(ax, transform_xy):
        if show_neighbor_polygons:
            _overlay_neighbor_polygons(ax, ctx, pid, bbox_um, transform_xy,
                                       max_neighbors=max_neighbor_polygons)
        _overlay_parent_polygons(ax, ctx, pid, transform_xy)

    # ---- Panel 1: composite stain image ---------------------------------
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.set_xticks([]); ax_img.set_yticks([])
    for sp in ax_img.spines.values():
        sp.set_visible(False)
    rgb = _composite_channels(chans, xpx_lo, xpx_hi, ypx_lo, ypx_hi,
                              chan_colors, gammas=chan_gammas)
    # When the marker-tx overlay is drawn, dim the composite so the marker
    # dots read as the foreground layer. The stain stays visible as
    # morphological context but steps back — without this, marker dots wash
    # out over bright DAPI / stain regions (a plain colored dot, even haloed,
    # is hard to see on full-intensity blue). marker_stain_dim=1.0 disables.
    _will_draw_markers = bool(show_marker_tx and ctx.marker_genes)
    if _will_draw_markers and marker_stain_dim != 1.0:
        rgb = np.clip(rgb * float(marker_stain_dim), 0.0, 1.0)
    ax_img.imshow(rgb, origin='upper',
                  extent=(0, xpx_hi - xpx_lo, ypx_hi - ypx_lo, 0),
                  interpolation='nearest', aspect='equal')
    ax_img.set_xlim(0, xpx_hi - xpx_lo)
    ax_img.set_ylim(ypx_hi - ypx_lo, 0)
    ax_img.set_aspect('equal', adjustable='box')
    _overlay(ax_img, _um_to_px)
    _add_scale_bar_px(ax_img, length_um=10.0,
                      pixel_size_um=ctx.pixel_size_um,
                      crop_h_px=ypx_hi - ypx_lo,
                      crop_w_px=xpx_hi - xpx_lo)
    _draw_compact_arrow(ax_img, example.arrow_um, _um_to_px)
    if show_titles:
        ax_img.set_title(_composite_panel_label(chans),
                         fontsize=_COMPACT_TITLE_FS, pad=2)
    # Per-stain color key, lower-left of the merge panel — tells the reader
    # which color is which stain (the merge is meaningless without it).
    stain_key = None
    if len(chans) > 1:
        stain_key = _draw_stain_color_key(ax_img, chans, chan_colors)

    # ---- Marker-transcript overlay on the stain panel -------------------
    # Lands the molecular evidence directly on the morphology + stain
    # evidence: each in-family marker transcript is colored by WHICH cell
    # type it is a marker for (parent + daughter types), using the same
    # palette as the "Tx by predicted type" panel. Drawn after the polygons
    # / scale bar / arrow so the dots sit on top.
    marker_counts: dict = {}
    if _will_draw_markers:
        marker_counts = _plot_marker_tx(
            ax_img, tx, daughter_celltypes, ctx.marker_genes,
            celltype_palette=celltype_palette,
            family_types=family_types,
            tx_pointsize=tx_pointsize,
            transform_xy=_um_to_px,   # stain panel axes are in pixels
            add_legend=True, stain_key_artist=stain_key)
    elif show_marker_tx and not ctx.marker_genes:
        print(f"[qualitative_split_renderer] {ctx.cancer}/{pid}: "
              f"show_marker_tx=True but ctx.marker_genes is empty — "
              f"no marker overlay drawn. Rebuild the SplitContext with "
              f"build_marker_genes=True (and check that warning) to enable it.")
    axes_dict['image'] = ax_img

    # ---- Panel 2: transcripts by predicted cell type --------------------
    ax_tx = fig.add_subplot(gs[0, 1])
    ax_tx.set_xticks([]); ax_tx.set_yticks([])
    for sp in ax_tx.spines.values():
        sp.set_visible(False)
    _plot_tx_by_celltype(ax_tx, tx, daughter_celltypes,
                         bbox_um=bbox_um,
                         tx_pointsize=tx_pointsize,
                         context_tx_color=context_tx_color,
                         context_tx_alpha=context_tx_alpha,
                         celltype_palette=celltype_palette)
    _overlay(ax_tx, lambda x, y: (np.asarray(x), np.asarray(y)))
    ax_tx.set_xlim(xmin, xmax); ax_tx.set_ylim(ymax, ymin)
    ax_tx.set_aspect('equal', adjustable='box')
    ax_tx.set_facecolor('#111111')
    if show_titles:
        ax_tx.set_title('Tx by predicted type',
                        fontsize=_COMPACT_TITLE_FS, pad=2)
    axes_dict['tx_celltype'] = ax_tx

    # ---- Metric panel ---------------------------------------------------
    # Either a normalized grouped bar plot (default) or a text
    # strip. The bar plot lays out its own three sub-axes + legend inside
    # the gridspec cell's rectangle, so it is handed the cell rect rather
    # than a single pre-made axis.
    if metric_view == 'barplot':
        gs_cell = gs[0, 2].get_position(fig)
        # Rectangle (figure fraction) the metric block must fit inside.
        # Generous left inset for the y-label + tick labels of the first
        # sub-panel; top pulled down clear of the panel-title band.
        rect_left = gs_cell.x0 + 0.13 * gs_cell.width
        rect_right = gs_cell.x1 - 0.03 * gs_cell.width
        rect_bottom = gs_cell.y0 + 0.04 * gs_cell.height
        rect_top = gs_cell.y1 - 0.10 * gs_cell.height
        metric_rect = (rect_left, rect_bottom,
                       rect_right - rect_left, rect_top - rect_bottom)
        metric_rows = _compact_metric_values(ctx, pid, fam)
        attach_data(fig, pd.DataFrame(metric_rows).assign(parent_cell_id=pid).rename(columns={
            'contam_enrich': 'contamination_enrichment', 'marker_enrich': 'marker_enrichment',
            'contam_to_mkr': 'contamination_to_marker_ratio'}), 'metrics')
        metric_axes = _draw_compact_metric_barplot(
            fig, metric_rect, metric_rows,
            celltype_palette=celltype_palette, log_y=metric_bar_log)
        # axes_dict['metrics'] keeps the leftmost sub-axis for callers that
        # want a handle; the full list is under 'metrics_all'.
        ax_metric = metric_axes[0]
        axes_dict['metrics_all'] = metric_axes
    else:
        ax_metric = fig.add_subplot(gs[0, 2])
        metric_lines = _compact_metric_lines(ctx, pid, fam)
        _draw_compact_metric_strip(ax_metric, metric_lines)
    axes_dict['metrics'] = ax_metric

    # ---- Title + note in the top band -----------------------------------
    # Optional: panel letter + caption. Off by default (manuscript assembly
    # adds the letter); reserved vertical space is gated on `show_label`.
    if show_label:
        label_y = 1 - 0.04
        fig.text(0.012, label_y, example.display_label(),
                 ha='left', va='top',
                 fontsize=_COMPACT_ROWLBL_FS, fontweight='bold')
        if show_note:
            fig.text(0.012, label_y - (label_band_in - 0.02) / fig_h,
                     example.note, ha='left', va='top',
                     fontsize=_COMPACT_NOTE_FS, color='#444444',
                     style='italic')

    if return_axes:
        # Hand back the transcript frame annotated with marker_for (the
        # cell type each marker tx marks) so callers can inspect it
        # without re-classifying.
        tx_out = (_classify_marker_tx(tx, daughter_celltypes,
                                      ctx.marker_genes,
                                      family_types=family_types)
                  if (show_marker_tx and ctx.marker_genes) else tx)
        return fig, axes_dict, tx_out
    return fig


def _draw_stain_color_key(ax, channels: Sequence['ImageChannel'],
                          colors: Sequence[str]):
    """Small per-stain color key in the lower-left of a composite image panel.

    One line per channel: a filled color square + the stain label, in the
    channel's fixed color. White text outline keeps it legible over the
    (dark) merge. Matches the inline-legend style of `_plot_tx_by_celltype`.
    """
    handles = [
        mpatches.Patch(facecolor=hex_color, edgecolor='white',
                       linewidth=0.4, label=ch.label)
        for ch, hex_color in zip(channels, colors)
    ]
    leg = ax.legend(handles=handles, loc='lower right',
                    fontsize=6.0, frameon=True, framealpha=0.80,
                    facecolor='black', edgecolor='white',
                    labelcolor='white',
                    handlelength=1.0, handleheight=1.0,
                    borderpad=0.3, labelspacing=0.22,
                    borderaxespad=0.3)
    leg.set_zorder(12)
    # The stain key is registered as the axes' legend artist; a later
    # ax.legend() call would REPLACE it. The marker-tx key (added by
    # _plot_marker_tx) is therefore drawn as a manually-added artist so
    # both keys coexist. Return the artist so callers can re-add it if
    # they construct another legend.
    return leg


def _classify_marker_tx(tx: pd.DataFrame,
                         daughter_celltypes: dict,
                         marker_genes: dict,
                         family_types: Optional[Sequence[str]] = None
                         ) -> pd.DataFrame:
    """Annotate in-family transcripts with the cell type they are a marker for.

    For each transcript that belongs to a daughter (``in_family``), test its
    ``feature_name`` against the marker sets of the family's cell types and
    record which type it marks in a new ``marker_for`` column.

    `family_types` restricts the candidate types — pass the union of the
    parent type and the daughter types. A transcript whose gene is not a
    marker of any type in that set gets ``marker_for = None`` and is not
    drawn. When a gene marks more than one of the family types, the tie is
    broken in favour of the transcript's OWN daughter's predicted type if
    that is among the matches (the most informative read — "a Tumor marker
    sitting in the Tumor daughter"); otherwise the first match in
    `family_types` order is used.

    Parameters
    ----------
    family_types
        Candidate cell types (parent + daughters). None -> use the daughter
        types only.

    Returns
    -------
    pd.DataFrame
        A copy of `tx` with an added object-dtype ``marker_for`` column
        (cell-type name or None). Non-in-family rows are always None.
    """
    out = tx.copy()
    out['marker_for'] = pd.Series([None] * len(out), index=out.index,
                                  dtype=object)
    if not marker_genes:
        return out

    if family_types is None:
        family_types = list(dict.fromkeys(daughter_celltypes.values()))
    # Keep only types that actually have a marker set; preserve order.
    cand_types = [ct for ct in family_types
                  if marker_genes.get(str(ct))]
    if not cand_types:
        return out

    fam_mask = out['in_family'].fillna(False).astype(bool)
    for did, own_ct in daughter_celltypes.items():
        m = fam_mask & (out['daughter_id'] == did)
        if not m.any():
            continue
        genes = out.loc[m, 'feature_name'].astype(str)
        # Resolve each gene to a single family type. Own-type takes
        # precedence when it matches; otherwise first match in family order.
        ordered = ([str(own_ct)] if str(own_ct) in cand_types else []) + \
                  [ct for ct in cand_types if ct != str(own_ct)]
        assigned = pd.Series([None] * len(genes), index=genes.index,
                             dtype=object)
        for ct in ordered:
            gene_set = marker_genes.get(str(ct), set())
            hit = genes.isin(gene_set) & assigned.isna()
            assigned[hit] = str(ct)
        out.loc[m, 'marker_for'] = assigned.to_numpy()
    return out


def _plot_marker_tx(ax, tx, daughter_celltypes, marker_genes,
                    celltype_palette, family_types,
                    tx_pointsize, transform_xy=None,
                    add_legend=True, stain_key_artist=None):
    """Scatter in-family marker transcripts on the composite stain panel,
    colored by which cell type each transcript is a marker for.

    Colors come from `celltype_palette` — the SAME palette as the "Tx by
    predicted type" panel — so the two panels are directly cross-readable.
    Only markers of `family_types` (parent + daughter types) are drawn.

    Each dot is "cased": a bright halo ring is drawn first, the colored dot
    (with a dark edge) on top. The halo lifts the dot off dark stain; the
    dark edge lifts it off bright stain. This is what keeps the markers
    visible over bright DAPI, where a plain colored dot washes out.

    Parameters
    ----------
    celltype_palette
        `{cell_type: hex}` — pass `ctx.celltype_palette`.
    family_types
        Cell types whose markers are drawn (parent + daughters).
    transform_xy
        Callable `(x_um, y_um) -> (x_axis, y_axis)` mapping micron transcript
        coordinates into the axes' coordinate system. The composite stain
        panel's axes are in PIXELS, so this MUST be the µm->px transform
        (the same one used for the polygon overlay); without it the markers
        land in the wrong place. None -> identity (markers already in axis
        coords, e.g. a µm-space panel).
    stain_key_artist
        Legend artist from `_draw_stain_color_key`, re-added so it survives
        this function's `ax.legend()` call.

    Returns
    -------
    dict
        Count of drawn marker tx per cell type, e.g. {'Tumor': 61, ...}.
    """
    counts: dict = {}
    if not marker_genes:
        return counts

    annotated = _classify_marker_tx(tx, daughter_celltypes, marker_genes,
                                    family_types=family_types)
    drawn = annotated[annotated['marker_for'].notna()]
    if len(drawn) == 0:
        return counts

    halo_s = tx_pointsize * _MARKER_TX_HALO_MULT
    dot_s = tx_pointsize * _MARKER_TX_SIZE_MULT

    if transform_xy is None:
        transform_xy = lambda x, y: (np.asarray(x), np.asarray(y))

    # Map all drawn transcripts to axis coordinates once.
    px_all, py_all = transform_xy(drawn['x'].to_numpy(),
                                  drawn['y'].to_numpy())
    drawn = drawn.assign(_ax=px_all, _ay=py_all)

    # Halo pass first (all types), under every colored dot — a single
    # scatter of bright rings so dots read on dark stain.
    ax.scatter(drawn['_ax'], drawn['_ay'], s=halo_s,
               c=_MARKER_TX_HALO_COLOR, linewidths=0,
               alpha=0.9, zorder=8)
    # Colored dots, one scatter per cell type so the legend is per-type.
    # Draw in family-type order for deterministic layering.
    types_present = [ct for ct in family_types
                     if (drawn['marker_for'] == ct).any()]
    for ct in types_present:
        sub = drawn[drawn['marker_for'] == ct]
        counts[ct] = len(sub)
        ax.scatter(sub['_ax'], sub['_ay'], s=dot_s,
                   c=[celltype_palette.get(ct, '#888888')],
                   edgecolors=_MARKER_TX_EDGE_COLOR, linewidths=0.5,
                   alpha=0.97, zorder=9)

    if add_legend and types_present:
        handles = [
            mpatches.Patch(facecolor=celltype_palette.get(ct, '#888888'),
                           edgecolor=_MARKER_TX_EDGE_COLOR, linewidth=0.5,
                           label=f'{ct} marker')
            for ct in types_present
        ]
        leg = ax.legend(handles=handles, loc='upper left',
                        fontsize=6.0, frameon=True, framealpha=0.80,
                        facecolor='black', edgecolor='white',
                        labelcolor='white',
                        handlelength=1.0, handleheight=1.0,
                        borderpad=0.3, labelspacing=0.22,
                        borderaxespad=0.3)
        leg.set_zorder(12)
        # ax.legend() replaced any existing legend artist (the stain key);
        # re-add the stain key as a manual artist so both show.
        if stain_key_artist is not None:
            ax.add_artist(stain_key_artist)

    return counts


def render_single_examples(ctx: SplitContext,
                            examples: Sequence[SinglePanelExample],
                            output_dir: str,
                            fname_prefix: str = 'split_example',
                            dpi_png: int = 200,
                            save_pdf: bool = True,
                            save_png: bool = True,
                            return_figs: bool = False,
                            **render_kwargs):
    """Render each `SinglePanelExample` as its OWN 2-panel figure and save it.

    This produces one file per example. Each file is named
    `{fname_prefix}_{label}.{ext}` where `label` is the example's
    `display_label()` (slugified) — so panel letters 'a', 'b', ... yield
    `split_example_a.pdf`, `split_example_b.pdf`, ....

    Per-example failures are logged and skipped so a long batch does not
    abort on a single bad parent.

    Parameters
    ----------
    output_dir
        Directory to write into; created if missing.
    save_pdf, save_png
        Which formats to write. PDF for the manuscript, PNG for quick view.
    return_figs
        If True, also return the list of (example, fig) pairs (caller is
        then responsible for `plt.close`). If False (default), figures are
        closed after saving.
    **render_kwargs
        Forwarded verbatim to `render_single_example`. Pass
        `fixed_window_um=` here to render every example on an identical
        crop window — see the note on uniform sizing below.

    Uniform output size
    -------------------
    When `render_kwargs` contains `fixed_window_um`, every figure uses an
    identical crop window, so `render_single_example` produces an identical
    `figsize` for all of them. In that case the figures are saved WITHOUT
    `bbox_inches='tight'` — tight-bbox re-crops each figure to its drawn
    content, and the metric-strip legend / scale-bar text have slightly
    different extents per panel, which would re-introduce size variation
    even though the crop is fixed. Saving at the declared `figsize` instead
    yields byte-for-byte identical page dimensions (and hence identical
    text size) across the batch — required for tiling into a multi-panel
    manuscript figure. Without `fixed_window_um` a tight-bbox save
    is kept.

    Returns
    -------
    saved : list[str]
        Filepaths written. If `return_figs`, returns `(saved, figs)`.
    """
    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Fixed-window mode -> save at the declared figsize (no tight bbox), so
    # every page is exactly the same size. See the docstring note above.
    _uniform = render_kwargs.get('fixed_window_um') is not None
    _bbox = None if _uniform else 'tight'

    def _slug(s: str) -> str:
        # Filename-safe: keep alnum/-/_, collapse the rest to '_'.
        return re.sub(r'[^A-Za-z0-9_-]+', '_', str(s)).strip('_') or 'example'

    saved = []
    figs = []
    for ex in examples:
        try:
            fig = render_single_example(ctx, ex, **render_kwargs)
        except Exception as exc:
            print(f"[qualitative_split_renderer] FAILED "
                  f"{ex.parent_cell_id}: {type(exc).__name__}: {exc}")
            continue
        stem = os.path.join(output_dir,
                            f"{fname_prefix}_{_slug(ex.display_label())}")
        if save_pdf:
            path = f"{stem}.pdf"
            fig.savefig(path, bbox_inches=_bbox, dpi=300)
            saved.append(path)
        if save_png:
            path = f"{stem}.png"
            fig.savefig(path, bbox_inches=_bbox, dpi=dpi_png,
                        facecolor='white')
            saved.append(path)
        if return_figs:
            figs.append((ex, fig))
        else:
            plt.close(fig)

    if return_figs:
        return saved, figs
    return saved
