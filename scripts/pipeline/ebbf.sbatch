#!/bin/bash
# Run one `ebbf-analysis` command on SLURM, sharded across the job array:
#   sbatch --array=0-15 scripts/pipeline/ebbf.sbatch contamination --task-source both
# Without --array it runs as a single worker. Set EBBF_DEPOSIT (and EBBF_OUTPUT to write
# somewhere other than the deposit); set EBBF_ENV_SETUP to the command that activates
# your environment, e.g.
#   export EBBF_ENV_SETUP="source ~/miniconda3/bin/activate ebbf_analysis"
#SBATCH --job-name=ebbf
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
: "${EBBF_DEPOSIT:?set EBBF_DEPOSIT to the deposit folder}"
if [ -n "${EBBF_ENV_SETUP:-}" ]; then eval "$EBBF_ENV_SETUP"; fi

N=${SLURM_ARRAY_TASK_COUNT:-1}
I=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
echo "[ebbf.sbatch] ebbf-analysis $* (worker $I of $N)"
exec ebbf-analysis "$@" --n-workers "$N" --worker-id "$I"
