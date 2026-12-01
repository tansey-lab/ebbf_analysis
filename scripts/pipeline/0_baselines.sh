#!/bin/bash
# Stage 0: Proseg and Segger on every public sample, outputs deposited in
# results/proseg/<sample>/ and results/new_segger/<sample>/.
#
#   export EBBF_DEPOSIT=/path/to/deposit EBBF_DOWNLOADS=/path/to/downloads
#   export PROSEG_ENV_SETUP="conda activate proseg"     # Proseg 3.1.0
#   export SEGGER_ENV_SETUP="conda activate segger"     # Segger 0.1.0
#   scripts/pipeline/0_baselines.sh                     # every run without outputs
#   ONLY="coad kidney_cosmx" scripts/pipeline/0_baselines.sh
#
# `ebbf-analysis prepare-baselines` finds each method's input in the downloads and writes
# the run table; both methods run with their defaults in their platform's input mode
# (see src/ebbf_analysis/prepare/baselines.py). Runs with outputs are skipped. When Segger's
# segmentation stops before writing segger_anndata.h5ad, the job predicts from its last
# checkpoint (`segger debug predict-only`).
set -euo pipefail

# ---- options (environment overrides) ----------------------------------------
: "${EBBF_DEPOSIT:?set EBBF_DEPOSIT to the deposit folder}"
: "${EBBF_DOWNLOADS:?set EBBF_DOWNLOADS to the downloads folder}"
: "${ONLY:=}"
: "${CPU_OPTS:=}"
: "${GPU_OPTS:=--gres=gpu:1}"
: "${PROSEG_RESOURCES:=--cpus-per-task=16 --mem=512G --time=12:00:00}"
: "${SEGGER_RESOURCES:=--cpus-per-task=16 --mem=512G --time=2-00:00:00}"
: "${PROSEG_ENV_SETUP:=}"
: "${SEGGER_ENV_SETUP:=}"
# ------------------------------------------------------------------------------
export EBBF_DEPOSIT EBBF_DOWNLOADS
WORK="$EBBF_DEPOSIT/work/baselines"
TABLE="$WORK/runs.tsv"
mkdir -p "$WORK/jobs" logs
# shellcheck disable=SC2086
ebbf-analysis prepare-baselines ${ONLY:+--samples $ONLY} --table "$TABLE"

col() { head -1 "$TABLE" | tr '\t' '\n' | grep -nx "$1" | cut -d: -f1; }
C_SAMPLE=$(col sample); C_MODE=$(col proseg_mode); C_PIN=$(col proseg_input)
C_POUT=$(col proseg_out); C_SIN=$(col segger_input); C_SARGS=$(col segger_args)
C_SOUT=$(col segger_out)

n=0
while IFS=$'\t' read -r -a f; do
    sample=${f[C_SAMPLE-1]}
    pout=${f[C_POUT-1]}; sin=${f[C_SIN-1]}; sout=${f[C_SOUT-1]}
    sargs=${f[C_SARGS-1]}; [ "$sargs" = "-" ] && sargs=""
    if [ -d "$pout/proseg-output.zarr" ]; then
        echo "skip proseg $sample: $pout/proseg-output.zarr exists"
    else
        job="$WORK/jobs/proseg_${sample}.sh"
        cat > "$job" <<JOB
#!/bin/bash
#SBATCH --job-name=proseg-$sample
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
${PROSEG_ENV_SETUP}
mkdir -p "$pout"
proseg --${f[C_MODE-1]} "${f[C_PIN-1]}" --output-path "$pout"
JOB
        # shellcheck disable=SC2086
        echo "proseg $sample: job $(sbatch --parsable $CPU_OPTS $PROSEG_RESOURCES "$job")"
        n=$((n + 1))
    fi
    if [ "$sin" = "-" ]; then
        echo "no segger run for $sample"
    elif [ -f "$sout/segger_anndata.h5ad" ]; then
        echo "skip segger $sample: $sout/segger_anndata.h5ad exists"
    else
        job="$WORK/jobs/segger_${sample}.sh"
        cat > "$job" <<JOB
#!/bin/bash
#SBATCH --job-name=segger-$sample
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
${SEGGER_ENV_SETUP}
rm -rf "$sout" && mkdir -p "$sout"
segger segment -i "$sin" -o "$sout" $sargs
if [ ! -f "$sout/segger_anndata.h5ad" ]; then
    ckpt=\$(ls -t "$sout"/lightning_logs/version_*/checkpoints/*.ckpt 2>/dev/null | head -1)
    [ -n "\$ckpt" ] || { echo "segger produced no checkpoint" >&2; exit 1; }
    segger debug predict-only --path-checkpoint "\$ckpt" --path-outputs "$sout"
fi
[ -f "$sout/segger_anndata.h5ad" ]
JOB
        # shellcheck disable=SC2086
        echo "segger $sample: job $(sbatch --parsable $GPU_OPTS $SEGGER_RESOURCES "$job")"
        n=$((n + 1))
    fi
done < <(tail -n +2 "$TABLE")
echo "submitted $n job(s); job scripts in $WORK/jobs/, logs in ./logs/"
