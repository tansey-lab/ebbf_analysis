#!/bin/bash
# Stage 2: EBB&Flow inference and post-processing for every run, outputs deposited.
#
#   export EBBF_DEPOSIT=/path/to/deposit
#   export EBBF_ENV_SETUP="source ~/miniconda3/bin/activate ebbf_analysis"   # optional
#   scripts/pipeline/2_infer.sh                     # every run without outputs
#   KIND=diagonal scripts/pipeline/2_infer.sh       # each model on its own sample only
#   ONLY="coad hcc" scripts/pipeline/2_infer.sh     # runs whose target is coad or hcc
#
# Runs: each model on its own sample (diagonal; outputs in results/<sample>/v7/) and on
# every other sample of its cohort (cross; results/cross/v7/<model>__to__<target>/).
# `ebbf-analysis prepare-inference` writes their inputs and the run table. Per run, a GPU
# array job (ebbf-infer, one worker per task, parts in <deposit>/work/infer/<run>/tx/)
# and a dependent CPU job (ebbf-postprocess -> ef.parquet, ef.h5ad). The parts are
# removed once ef.h5ad is written (KEEP_PARTS=1 keeps them).
#
# Runs with an ef.h5ad are skipped, as are runs whose jobs are still queued or running,
# so rerunning this submits only what is left. Inference parts already in tx/ are reused
# only if they came from the same weights, dataset, worker count and ebbf version
# (recorded in run.txt), since each worker's patches depend on how the boxes are split.
# Needs the [gpu] extra.
set -euo pipefail

# ---- options (environment overrides) ----------------------------------------
: "${EBBF_DEPOSIT:?set EBBF_DEPOSIT to the deposit folder}"
: "${ONLY:=}"                          # target samples (space-separated); empty = all
: "${KIND:=all}"                       # diagonal | cross | all
: "${N_INFER_WORKERS:=20}"             # inference workers per run (20 for the paper's runs)
: "${GPU_OPTS:=--gres=gpu:1}"          # extra sbatch options for inference
: "${CPU_OPTS:=}"                      # extra sbatch options for post-processing
: "${INFER_RESOURCES:=--cpus-per-task=8 --mem=64G --time=12:00:00}"
: "${PP_RESOURCES:=--cpus-per-task=32 --mem=256G --time=24:00:00}"
: "${KEEP_PARTS:=}"
: "${EBBF_ENV_SETUP:=}"
# ------------------------------------------------------------------------------
export EBBF_DEPOSIT
WORK="$EBBF_DEPOSIT/work/infer"
TABLE="$WORK/runs.tsv"
mkdir -p "$WORK/jobs" logs
# shellcheck disable=SC2086
ebbf-analysis prepare-inference --kind "$KIND" ${ONLY:+--samples $ONLY} --table "$TABLE"

col() { head -1 "$TABLE" | tr '\t' '\n' | grep -nx "$1" | cut -d: -f1; }
C_NAME=$(col name); C_WEIGHTS=$(col weights); C_SHA=$(col weights_sha256)
C_CFG=$(col config); C_DATASET=$(col dataset); C_ZARR=$(col zarr_dir)
C_OTX=$(col original_transcripts); C_RUN=$(col run_dir); C_WORK=$(col work_dir)
C_EBBF=$(col ebbf_version)

record() {  # what the inference parts of run row f depend on
    printf 'weights_sha256=%s\ndataset=%s\nn_infer_workers=%s\nebbf_version=%s\n' \
        "${f[C_SHA-1]}" "${f[C_DATASET-1]}" "$N_INFER_WORKERS" "${f[C_EBBF-1]}"
}

n_submitted=0
while IFS=$'\t' read -r -a f; do
    name=${f[C_NAME-1]}; run=${f[C_RUN-1]}; work=${f[C_WORK-1]}
    if [ -f "$run/ef.h5ad" ]; then echo "skip $name: $run/ef.h5ad exists"; continue; fi
    if [ -f "$work/slurm_jobs.txt" ] && command -v squeue >/dev/null &&
       [ -n "$(squeue -h -j "$(tr ' ' ',' < "$work/slurm_jobs.txt")" 2>/dev/null)" ]; then
        echo "skip $name: jobs $(cat "$work/slurm_jobs.txt") still queued or running"; continue
    fi
    if [ -f "$work/run.txt" ] && ! diff -q <(record) "$work/run.txt" >/dev/null; then
        echo "$name: $work/tx was made with other inputs; starting over"; rm -rf "$work"
    fi
    mkdir -p "$work/tx"; record > "$work/run.txt"
    infer="$WORK/jobs/${name}_infer.sh"; pp="$WORK/jobs/${name}_postprocess.sh"

    cat > "$infer" <<JOB
#!/bin/bash
#SBATCH --job-name=ebbf-infer-$name
#SBATCH --array=0-$((N_INFER_WORKERS - 1))
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
${EBBF_ENV_SETUP}
ebbf-infer \\
    --config ${f[C_CFG-1]} \\
    --weights ${f[C_WEIGHTS-1]} \\
    --zarr_dir ${f[C_ZARR-1]} \\
    --dataset ${f[C_DATASET-1]} \\
    --input_format spatialdata \\
    --n_workers $N_INFER_WORKERS \\
    --worker_id "\$SLURM_ARRAY_TASK_ID" \\
    --output_dir $work/tx
JOB

    cat > "$pp" <<JOB
#!/bin/bash
#SBATCH --job-name=ebbf-postprocess-$name
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
${EBBF_ENV_SETUP}
n=\$(find $work/tx -maxdepth 1 -name 'part-*.parquet' | wc -l)
[ "\$n" -eq $N_INFER_WORKERS ] || { echo "expected $N_INFER_WORKERS inference parts, found \$n" >&2; exit 1; }
export MALLOC_ARENA_MAX=2
mkdir -p $run
ebbf-postprocess full $work/tx/part-*.parquet \\
    --dataset ${f[C_DATASET-1]} \\
    --original_transcripts ${f[C_OTX-1]} \\
    --output $run/ef.parquet \\
    --anndata_output $run/ef.h5ad \\
    --work_dir $work/postprocess
rm -rf $work/postprocess
[ -n "$KEEP_PARTS" ] || rm -rf $work/tx
JOB

    # shellcheck disable=SC2086
    jid=$(sbatch --parsable $GPU_OPTS $INFER_RESOURCES "$infer")
    # shellcheck disable=SC2086
    pid=$(sbatch --parsable $CPU_OPTS $PP_RESOURCES --dependency=afterok:"$jid" "$pp")
    echo "$jid $pid" > "$work/slurm_jobs.txt"
    echo "$name: inference $jid -> post-processing $pid"
    n_submitted=$((n_submitted + 1))
done < <(tail -n +2 "$TABLE")
echo "submitted $n_submitted run(s); job scripts in $WORK/jobs/, logs in ./logs/"
