#!/bin/bash
# Stage 1: train one EBB&Flow model per sample (ebbf-train) and deposit it.
#
#   export EBBF_DEPOSIT=/path/to/deposit
#   export EBBF_ENV_SETUP="source ~/miniconda3/bin/activate ebbf_analysis"   # optional
#   scripts/pipeline/1_train.sh                    # every sample without a model
#   ONLY="P17_LUAD coad" scripts/pipeline/1_train.sh
#
# Each sample trains with configs/train.yaml on its own tma.npz, in
# <deposit>/work/train/<sample>/. When training finishes, the job copies chkpoint.pt and
# config.yaml to the sample's model folder, <deposit>/results/<sample>/v7/, and writes
# provenance.json there. Samples that already have a model there are skipped, so a
# deposited model is never overwritten. A job that stops early (time limit, preemption)
# resumes from its last epoch when this script is run again. Needs the [gpu] extra.
set -euo pipefail

# ---- options (environment overrides) ----------------------------------------
: "${EBBF_DEPOSIT:?set EBBF_DEPOSIT to the deposit folder}"
: "${ONLY:=}"                         # samples to train (space-separated); empty = all
: "${GPU_OPTS:=--gres=gpu:1}"          # extra sbatch options (partition, account, ...)
: "${TRAIN_RESOURCES:=--cpus-per-task=8 --mem=64G --time=5-00:00:00}"
: "${EBBF_ENV_SETUP:=}"
# ------------------------------------------------------------------------------
export EBBF_DEPOSIT
WORK="$EBBF_DEPOSIT/work/train"
TABLE="$WORK/runs.tsv"
mkdir -p "$WORK/jobs" logs
# shellcheck disable=SC2086
ebbf-analysis prepare-training ${ONLY:+--samples $ONLY} --table "$TABLE"

col() { head -1 "$TABLE" | tr '\t' '\n' | grep -nx "$1" | cut -d: -f1; }
C_SAMPLE=$(col sample); C_DATASET=$(col dataset); C_CONFIG=$(col config)
C_WORK=$(col work_dir); C_MODEL=$(col model_dir)

n_submitted=0
while IFS=$'\t' read -r -a f; do
    sample=${f[C_SAMPLE-1]}; work=${f[C_WORK-1]}; model=${f[C_MODEL-1]}
    if [ -f "$model/chkpoint.pt" ]; then echo "skip $sample: $model/chkpoint.pt exists"; continue; fi
    if [ -f "$work/slurm_job.txt" ] && command -v squeue >/dev/null &&
       [ -n "$(squeue -h -j "$(cat "$work/slurm_job.txt")" 2>/dev/null)" ]; then
        echo "skip $sample: job $(cat "$work/slurm_job.txt") still queued or running"; continue
    fi
    job="$WORK/jobs/train_${sample}.sh"
    cat > "$job" <<JOB
#!/bin/bash
#SBATCH --job-name=ebbf-train-$sample
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
${EBBF_ENV_SETUP}
resume=()
[ -f "$work/chkpoint.pt" ] && resume=(--resume_from "$work/chkpoint.pt")
ebbf-train --config "${f[C_CONFIG-1]}" --dataset "${f[C_DATASET-1]}" --output_dir "$work" "\${resume[@]}"

# deposit the model (copies under temporary names, renamed when complete)
mkdir -p "$model"
for name in config.yaml chkpoint.pt; do
    cp "$work/\$name" "$model/\$name.partial" && mv "$model/\$name.partial" "$model/\$name"
done
python - <<PY
import datetime, hashlib, json
from importlib import metadata
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"sample": "$sample", "dataset": "${f[C_DATASET-1]}", "dataset_sha256": sha("${f[C_DATASET-1]}"),
           "training_config": "${f[C_CONFIG-1]}", "ebbf_version": metadata.version("ebbf"),
           "weights_sha256": sha("$model/chkpoint.pt"),
           "trained": datetime.datetime.now().isoformat(timespec="minutes")},
          open("$model/provenance.json", "w"), indent=2)
PY
JOB
    # shellcheck disable=SC2086
    jid=$(sbatch --parsable $GPU_OPTS $TRAIN_RESOURCES "$job")
    echo "$jid" > "$work/slurm_job.txt"
    echo "$sample: training job $jid"
    n_submitted=$((n_submitted + 1))
done < <(tail -n +2 "$TABLE")
echo "submitted $n_submitted training job(s); job scripts in $WORK/jobs/, logs in ./logs/"
