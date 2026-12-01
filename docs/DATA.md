# The deposit

Every file the pipeline reads or writes lives in one deposit folder (`$EBBF_DEPOSIT`)
with the layout below. To see what is present and what is missing:

```bash
ebbf-analysis --deposit /path/to/ebbf_deposit check-inputs
```

```
<deposit>/
    data/              preprocessed sample bundles                      inputs
    raw/               images (lung cohort)                             inputs
    vessel_curation/   curated vessels                                  inputs
    references/        scRNAseq references                              inputs
    results/proseg/, results/new_segger/   Proseg and Segger outputs    inputs
    results/<sample>/v7/                    EBB&Flow model; outputs     stages 1; 2
    results/cross/v7/                       cross-application outputs   stage 2
    release/inputs/                         CosMx inference boxes       stage 2
    cache/                                  analysis results            stage 3
    outputs/                                adapted baselines; figures  stages 3; 4
    work/                                   scratch (not deposited)     stages 1-2
```

Samples ("cancers" in the code) and their cohorts are listed in
`src/ebbf_analysis/registry.py`: SPATCH Xenium (coad, hcc, ov), SPATCH CosMx
(coad_cosmx, hcc_cosmx, ov_cosmx), the lung cohort (12 samples,
P4_AAH ... P24_LUAD), public 10x (cervical_atera, cervical_xenium), public CosMx
(breast_cosmx, kidney_cosmx, pancreas_cosmx) and public MERFISH (breast_merfish,
colon_merfish).

## `data/`: preprocessed sample bundles (produced by ebbf preprocessing)

```
<deposit>/data/<dataset>/<sample>/
    spatialdata.zarr/points/transcripts/points.parquet     transcripts: transcript_id, cell_id,
                                                           feature_name, x, y, is_gene,
                                                           overlaps_nucleus
    spatialdata.zarr/shapes/nucleus_boundaries/shapes.parquet
    spatialdata.zarr/shapes/cell_boundaries/shapes.parquet  (also 10x nucleus-free cells:
                                                           cell polygons without a nucleus)
    spatialdata.zarr/.zattrs ...                           pixel size (vessel wall; falls back
                                                           to 0.2125 um/px)
    tma.npz                                                genes, nuc_cell_id, nuc_xy,
                                                           nuc_ellipse_mat, boxes
    tma_shapes.parquet                                     FOV boxes (CosMx FOV-edge filter)
<deposit>/data/public_10x/cervical_atera/morphology_focus/    chNNNN_<stain>.ome.tif (Fig. 3 split examples)
```

`<dataset>` is the cohort directory name (`spatch`, `spatch_cosmx`, `linghua`,
`public_10x`, `public_cosmx`, `public_merfish`).

## `results/`: method outputs

```
<deposit>/results/
    <sample>/v7/config.yaml, chkpoint.pt     the EBB&Flow model trained on the sample (stage 1)
    <sample>/v7/ef.h5ad, ef.parquet          EBB&Flow on the sample (stage 2)
    cross/v7/<model>__to__<target>/ef.h5ad, ef.parquet
                                             EBB&Flow applied across samples within a cohort
                                             (lung cohort, SPATCH, SPATCH CosMx; stage 2)
    proseg/<sample>/proseg-output.zarr       Proseg (input)
    new_segger/<sample>/segger_anndata.h5ad  Segger (input)
```

Platform segmentation and the nucleus-only baseline are derived from the sample bundle
by `ebbf-analysis adapt`, which also converts the Proseg and Segger outputs into
`outputs/adapted/`. `ef.parquet` carries `ef_cell_id`, `cell_id`, `is_noise` and
`x_initial` / `y_initial`; `ef.h5ad` labels each cell `nucleus_anchored`, `denovo` or
`fragment` (all written by ebbf).

For CosMx samples, inference runs on `release/inputs/<sample>/tma_infer.npz`, a copy of
the sample's `tma.npz` whose boxes cover every transcript (with `boxes.json`
describing them); other samples use `tma.npz` itself.

## `references/`: scRNAseq references

| name | path under `references/` | used for |
|---|---|---|
| spatch_scrna_{coad,hcc,ov} | spatch/<tissue>/scrna.h5ad | SPATCH Xenium + CosMx |
| spatch_cell_types, spatch_harmonized_types | spatch/cell_types.json, spatch/harmonized_types.json | label maps |
| public_10x_scrna, public_10x_harmonized_types | public_10x/cervical_scrna.h5ad, .../harmonized_types.json | cervical samples |
| luca_raw | luca/c1870f1f-ca36-4d96-b03b-7dc0e96d83ee.h5ad | lung cohort (LuCA lung atlas, CellxGene) |
| pancreas_raw | pancreas/adult_snRNA_260601_RNA_counts.h5ad | pancreas_cosmx |
| breast_raw | breast/0fbf6fa3-8463-46ab-bda8-9703848b58db.h5ad | breast_cosmx, breast_merfish (CellxGene) |
| kidney_raw | kidney/6602fa5a-d663-4fe0-8dc3-90191c3a013b.h5ad | kidney_cosmx (CellxGene) |
| colon_raw | colon/3d1f3641-5755-47e2-b797-10317d33fe32.h5ad | colon_merfish (CellxGene) |

For LuCA, breast, kidney and colon, a harmonized atlas (`<atlas>_harmonized`,
e.g. `luca/luca_harmonized_hgnc.h5ad`) can be supplied instead of the raw file;
otherwise it is built from the raw file into `outputs/references/` on
first use. Supplying the harmonized atlases used for the paper reproduces the
cached references (and their `refh` keys) exactly.

## `raw/`: images (lung cohort)

```
<deposit>/raw/linghua/j.ccell.2025.10.004/<sample folder>/morphology_stains/
    morphology_focus_000{0..3}.ome.tif       channel 3 (aSMA) for the vessel wall (curated
                                             samples); channels 0-3 for the SMC patch (P17_AIS)
<deposit>/raw/linghua/j.ccell.2025.10.004/<sample folder>/HE/aligned_HE_rgb.ome.tif
                                             H&E (SMC patch script, P17_AIS)
<deposit>/raw/linghua/raw/mapping.json, <folder>/morphology.ome.tif
                                             raw z-stacks (axial gallery script, P17_LUAD)
```

Sample folders are listed in `registry.LINGHUA_CANCER2RAW_FOLDER`.

## `vessel_curation/`: curated vessels (patch_curator output)

```
<deposit>/vessel_curation/<sample>_vessels.parquet, <sample>_lumens.parquet
```

Every lung-cohort sample with both files is part of the vessel-wall analysis (Fig. 4).

## `cache/` and `outputs/`: what the pipeline computes

```
<deposit>/cache/               every analysis result (parquet, keyed by its parameters)
<deposit>/outputs/adapted/     baseline outputs in canonical form (ebbf-analysis adapt)
<deposit>/outputs/references/  harmonized scRNAseq atlases, if built from raw downloads
<deposit>/outputs/figures/     the figure panels, one folder per figure
<deposit>/outputs/source_data/ each panel's data
<deposit>/outputs/tables/      summary tables written by the figure scripts
```

These go to another folder instead when `EBBF_OUTPUT` (or `--output`) is set.
