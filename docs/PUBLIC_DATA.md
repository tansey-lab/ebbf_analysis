# Rebuilding the inputs from public data

Thirteen of the 25 samples, their scRNAseq references and the Proseg and Segger runs on
them can be rebuilt from the datasets as their providers distribute them. This is
stage 0 of the pipeline: it writes the same files the deposit's inputs archive holds,
after which stages 1-4 (README.md) run unchanged. The twelve samples of the lung
cohort are not public; their inputs come only with the deposit.

```bash
uv pip install -e ".[gpu,prepare]"
export EBBF_DEPOSIT=/path/to/new_deposit      # where the rebuilt inputs go
export EBBF_DOWNLOADS=/path/to/downloads      # laid out as below

ebbf-analysis prepare-references
ebbf-analysis prepare-sample coad hcc ov coad_cosmx hcc_cosmx ov_cosmx cervical_xenium \
    cervical_atera breast_cosmx kidney_cosmx pancreas_cosmx breast_merfish colon_merfish
scripts/pipeline/0_baselines.sh               # Proseg and Segger, on SLURM

# optional: check the rebuilt inputs against the released deposit
ebbf-analysis compare-inputs coad kidney_cosmx --against /path/to/released_deposit
```

`prepare-sample` reads the downloads and writes each sample's bundle
(`data/<dataset>/<sample>/`); the CosMx samples need about 256 GB of memory. Run it on a
cluster node, one sample per job if you like: samples are independent.

## Downloads

Put each download in its own folder under `$EBBF_DOWNLOADS`. Files are found by name
anywhere inside a sample's folder, so unzipped archives can keep the providers' own
subfolders.

| folder | sample(s) | source | files used |
|---|---|---|---|
| `spatch/{coad,hcc,ov}/xenium/` | coad, hcc, ov | [SPATCH](https://spatch.pku-genomics.org/#/download), Xenium 5K | `transcripts.parquet`, `nucleus_boundaries.parquet`, `cell_boundaries.parquet` |
| `spatch/{coad,hcc,ov}/cosmx/` | coad_cosmx, hcc_cosmx, ov_cosmx | SPATCH, CosMx 6K | `*_tx_file.csv`, `*fov_positions_file.csv`, `CellLabels/`, `CompartmentLabels/` |
| `spatch/{coad,hcc,ov}/` | (references) | SPATCH, scRNA-seq | `scrna.h5ad` |
| `10x/cervical_xenium/` | cervical_xenium | 10x Genomics, [Xenium Prime FFPE Human Cervical Cancer](https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-cervical-cancer), output bundle | as for SPATCH Xenium |
| `10x/cervical_atera/` | cervical_atera | 10x Genomics, [Atera WTA FFPE Human Cervical Cancer](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-cervical-cancer), output bundle | as above, plus `morphology_focus/` |
| `10x/cervical_scrna/` | (reference) | the 9k cervical cancer scFFPE dataset distributed with the Xenium Prime cervical dataset | `*_count_filtered_feature_bc_matrix.h5` |
| `bruker/{breast,kidney,pancreas}/` | breast_cosmx, kidney_cosmx, pancreas_cosmx | [Bruker Spatial Biology, CosMx WTx FFPE datasets](https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/) | `S0_tx_file.csv.gz` (Segger reads the whole folder) |
| `vizgen/breast/region_R1/` ... `region_R5/` | breast_merfish | [Vizgen MERFISH 2.0 data release](https://info.vizgen.com/merfish-2.0-data-release-form), breast cancer TMA | each region's `*_detected_transcripts.*`, `*_cell_boundaries.parquet` |
| `vizgen/colon/` | colon_merfish | Vizgen MERFISH 2.0 data release, colorectal cancer | `*_detected_transcripts.csv.gz`, `*_cell_boundaries.parquet` |
| `cellxgene/` | (references) | CELLxGENE Discover, see below | `<dataset version id>.h5ad` |
| `espace/` | (reference) | ESPACE human pancreas atlas, adult snRNA-seq counts (Mereu et al. 2026) | `adult_snRNA_260601_RNA_counts.h5ad` |

### scRNAseq atlases

The CELLxGENE atlases are the dataset versions the paper used; download them by version id:

```bash
# breast cancer atlas (Chen et al.), ccRCC atlas (Krishna et al.),
# colorectal cancer atlas (Pelka et al.), LuCA extended atlas (lung samples only)
cd $EBBF_DOWNLOADS/cellxgene
for id in 0fbf6fa3-8463-46ab-bda8-9703848b58db 6602fa5a-d663-4fe0-8dc3-90191c3a013b \
          3d1f3641-5755-47e2-b797-10317d33fe32 c1870f1f-ca36-4d96-b03b-7dc0e96d83ee; do
    curl -O https://datasets.cellxgene.cziscience.com/$id.h5ad
done
```

CELLxGENE re-versions datasets over time. Another version of an atlas gives a reference
with a different hash (`refh`), so its cached results are computed afresh rather than
reused from the deposit.

## What the commands do

**`prepare-sample`** converts each platform to the bundle layout the pipeline reads
(`docs/DATA.md`), the same way for every sample of a platform
(`src/ebbf_analysis/prepare/platforms.py`):

- *Xenium 5K and Atera.* The platform's transcripts, nuclei and cells. One region: the
  nuclei's extent padded by 50 µm.
- *CosMx 6K (SPATCH).* Nuclei and cells from the platform's label masks
  (`CellLabels`, `CompartmentLabels`), placed with the FOV positions; cell ids are
  `<fov>_<cell>`. Coordinates at 0.12028 µm per pixel. One region per FOV, shrunk by 60 µm.
- *CosMx WTx.* Nuclei and cells as the convex hulls of each cell's nuclear and of all its
  transcripts. Nuclei under 2 µm², or with half their area inside a neighbouring cell,
  are dropped. One region per FOV (its transcripts' extent), shrunk by 60 µm.
- *MERFISH 2.0.* Cell boundaries from z-plane 3; nuclei approximated by those polygons
  scaled by 0.5 about their centroids. A TMA imaged as several regions is first
  combined in region order. One region: the transcripts' extent padded by 10 µm.

Control probes are flagged (`is_gene`), not dropped. `tma.npz` is then built by ebbf,
tiling each region with training boxes (196 µm on CosMx, 400 µm elsewhere).

**`prepare-references`** places the atlases and SPATCH scRNA-seq as downloaded,
installs the label maps shipped with this package, and builds the cervical reference:
the 9k scFFPE raw counts with each cell's CellConsensus (1.0.0) level-2 label and
cervical squamous cell carcinoma score.

**`0_baselines.sh`** runs Proseg 3.1.0 and Segger 0.1.0 with their defaults, in each
platform's input mode (`--prediction-mode cell` for Segger on MERFISH 2.0). Segger does
not complete on breast_cosmx (memory), so that sample has no Segger results.

**`compare-inputs`** checks rebuilt bundles against the same samples in another deposit:
transcripts (rows, columns, every value), nucleus and cell polygons, regions and the
`tma.npz` arrays. Each check prints `same` or `DIFF`.
