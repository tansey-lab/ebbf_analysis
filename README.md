# ebbf_analysis

The pipeline behind the EBB&Flow paper. Pointed at the data deposit, it

1. trains one EBB&Flow model per sample and deposits it,
2. runs every model on its own sample and across its cohort, and deposits the outputs,
3. runs the analyses on the EBB&Flow, Proseg, Segger and platform segmentation
   outputs and caches their results in the deposit,
4. builds the figure panels, source-data workbooks and tables from that cache, and
5. packages the deposit into one archive per stage.

EBB&Flow itself (training, inference, post-processing) is the
[`ebbf`](https://github.com/tansey-lab/ebbf) package; stages 1 and 2 drive it.

## Terms

The code and file names use a few names that differ from the paper's:

| in the code | in the paper |
|---|---|
| `MM Segmentation`, `mm` | platform segmentation (the vendor's own cell segmentation) |
| `linghua` | the 12-sample lung adenocarcinoma progression cohort ("the lung cohort" below) |
| cancer | sample (one dataset) |
| `nucleus_anchored`, anchored | nucleus-anchored EBB&Flow cell |
| `denovo` | de novo EBB&Flow cell (no nucleus anchor, at least 50 transcripts) |
| parent / daughter | a platform-segmentation cell that EBB&Flow splits / the resulting split cells |
| orphan | nucleus-free cell (a 10x cell polygon with no nucleus polygon) |
| `v7` | the release tag of the EBB&Flow models and everything computed from them |

## Install

```bash
uv pip install -e ".[images]"           # analyses and figures (pulls scref from GitHub)
uv pip install -e ".[images,gpu]"       # + ebbf and torch: stages 1-2, nuclear ablation
uv pip install -e ".[gpu,prepare]"      # + stage 0, rebuilding the public inputs
uv pip install -e ".[dev]" && pytest    # tests on synthetic data (about two minutes)
```

## The deposit

Everything is read from, and written to, one deposit folder:

```bash
export EBBF_DEPOSIT=/path/to/ebbf_deposit
ebbf-analysis check-inputs               # what is present / missing
```

The deposit is distributed as one archive per stage; extracting any of them into
one folder gives a deposit with those stages.

| archive | contents | made by |
|---|---|---|
| `ebbf_deposit_inputs.tar` | sample bundles, images, vessel curation, scRNAseq references, Proseg and Segger outputs | (inputs) |
| `ebbf_deposit_models.tar` | the EBB&Flow models, one per sample | stage 1 |
| `ebbf_deposit_outputs.tar` | EBB&Flow outputs, and the CosMx inference boxes | stage 2 |
| `ebbf_deposit_cross_outputs.tar` | EBB&Flow cross-application outputs | stage 2 |
| `ebbf_deposit_cache.tar` | every computed analysis result | stage 3 |
| `ebbf_deposit_figures.tar` | figure panels, source data, tables | stage 4 |

With the cache, the figures (stage 4) can be made straight away. From the inputs
alone, stages 1-4 regenerate everything. The inputs of the 13 public samples can
themselves be rebuilt from the providers' downloads (`docs/PUBLIC_DATA.md`). `docs/DATA.md` describes the layout.

Stages 3 and 4 write into the deposit (`cache/`, `outputs/`) unless an output folder
is given with `EBBF_OUTPUT` (or `ebbf-analysis --output`), e.g. to recompute
results without touching the deposited ones. Nothing the stages read is modified.

## Running the pipeline

The scripts in `scripts/pipeline/` run each stage on SLURM (stage 0, rebuilding the public
inputs, is described in `docs/PUBLIC_DATA.md`). Set `EBBF_DEPOSIT`, and
`EBBF_ENV_SETUP` to the command that activates your environment in a job; each
script's header lists its options (sample subsets, sbatch options, resources).

| stage | script | what it does |
|---|---|---|
| 0 | `0_baselines.sh` | Proseg and Segger on the public samples, after `prepare-sample` and `prepare-references` rebuild their inputs from the original downloads (`docs/PUBLIC_DATA.md`) |
| 1 | `1_train.sh` | `ebbf-train` per sample with `configs/train.yaml`; deposits `chkpoint.pt` and `config.yaml` |
| 2 | `2_infer.sh` | `ebbf-infer` + `ebbf-postprocess` for 25 diagonal and 144 cross runs; deposits `ef.parquet` and `ef.h5ad` |
| 3 | `3_analyze.sh` | every analysis below, with its dependencies (`SKIP_GPU=1` leaves out the nuclear ablation) |
| 4 | `4_figures.sh` | runs the figure scripts in `scripts/figures/` |
| 5 | `5_package.sh <dest>` | writes the archives above and `MANIFEST.tsv` (path, size, sha256) |

Every stage skips work already done: a sample with a model is not retrained, a run
with an `ef.h5ad` is not rerun, a cached result is not recomputed. Rerunning a stage
picks up where it left off; deleting an output (or `--recompute`) redoes it.

### Stages 1-2: EBB&Flow

Each sample's model is trained on its own `tma.npz` with `configs/train.yaml` (the
settings of every model in the paper) and is kept in `results/<sample>/v7/`. Each
model is then applied to its own sample (`results/<sample>/v7/`, the "diagonal" run)
and to every other sample of its cohort (`results/cross/v7/<model>__to__<target>/`).
The cohorts with cross runs are SPATCH Xenium, SPATCH CosMx and the lung cohort. On CosMx, inference covers every
transcript rather than only the training FOVs (`release/inputs/<sample>/`); a cross
run reads the target in the model's gene order. `ebbf-analysis prepare-training` and
`prepare-inference` write these inputs and the run tables the scripts submit from.
Scratch space is `<deposit>/work/`.

`v7` tags the released models and everything computed from them; it appears in the
result and cache paths.

### Stage 3: the analyses

Each analysis is an `ebbf-analysis` command that computes and caches its results;
any command can be sharded with `--n-workers N --worker-id I`
(`scripts/pipeline/ebbf.sbatch` runs one as a SLURM array).

| command | needs | for |
|---|---|---|
| `adapt`, `references` | inputs | everything |
| `contamination` | adapt, references | Fig. 2, Supp. Fig. 5 |
| `bleed-attribution` | adapt, references | Supp. Fig. 4 |
| `split-cells` | adapt, references | Fig. 3 |
| `split-discriminant`, `split-embedding`, `split-neighborhood` | split-cells | Fig. 3, Supp. Figs. 6-7 |
| `denovo`, then `denovo-size` | adapt, references | Fig. 4, Supp. Figs. 10-13 |
| `orphan-recovery` (nucleus-free cells), `denovo-umap` | adapt, references | Fig. 4, Supp. Fig. 14 |
| `vessel-wall --build`, then `--merge` | split-cells | Fig. 4 |
| `nuclear-ablation --build [--all-pairs]` (GPU) | adapt, references | Fig. 4, Supp. Figs. 8-9 |
| `nuclear-ablation-example-search --search` (GPU), then `--rank` | adapt, references | Fig. 4, more-examples supplement |

### Stage 4: the figures

The scripts under `scripts/figures/` (`figure_1`, `figure_2`, `figure_3`,
`supplementary`) read the cache and write PDF panels into
`outputs/figures/<figure folder>/`, with each panel's data under
`outputs/source_data/`. The folders `figure_1`, `figure_2` and `figure_3` hold the
panels of the paper's Figs. 2, 3 and 4; `PAPER_LABELS` in
`src/ebbf_analysis/figures/output.py` gives every folder's figure number and every
panel's letter.

```bash
scripts/pipeline/4_figures.sh                     # every script, one process each
scripts/pipeline/4_figures.sh figure_3 bleed      # those whose path contains any of these
python scripts/figures/figure_3/denovo_umap_linghua.py   # or any one directly
```

The scripts are in percent format (`# %%` cells), so they can also be stepped through
in VS Code or Jupyter, where the figures are shown inline. The folder of each panel is
set in one place, `src/ebbf_analysis/figures/output.py`; a panel not listed there is
drawn but not written. The assembled figures were laid out from these panels by hand.

## Reproducibility notes

- Results are cached under keys built from their parameters and from the scRNAseq
  reference's construction parameters (`refh`), so a changed parameter is never served a
  stale result. The keys do not hash the reference data: after replacing a reference
  file, move that sample's cached results (and the reference's files in
  `cache/_shared/`) out of the cache so they are recomputed.
- Analyses distinguish nucleus-anchored EBB&Flow cells from the rest; de novo cells
  are those with at least 50 transcripts.
- GPU inference is not bit-reproducible, so retrained models and rerun inference
  match the deposited ones in distribution rather than bit for bit. Inference parts
  depend on how the boxes are split across workers; `2_infer.sh` uses 20 workers per
  run, as for the deposited outputs. The supplementary ablation examples are pinned
  by seed cell rather than by their rank in the example search.

## Layout

```
src/ebbf_analysis/
    config.py               the deposit and the output folder
    registry.py             samples, cohorts, methods, the release tag, cross pairs
    cells.py, io.py, cache.py, fov.py, inputs.py
    prepare/                stage 0: public inputs and baseline runs from the downloads
    runs.py                 stages 1-2: training configs, inference inputs, run tables
    adapters.py             baseline outputs -> canonical AnnData
    references/             scRNAseq atlases and the cached scref references
    analyses/               stage 3: one module per analysis
    figures/                figure output (layout + save) and figure-side renderers
    package.py              stage 5: the archives
    cli.py                  the ebbf-analysis command
configs/train.yaml          training settings of every model
scripts/pipeline/           the stage scripts (SLURM)
scripts/figures/            the figure scripts (run_all.py runs them)
```
