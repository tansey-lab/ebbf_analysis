#!/bin/bash
# Stage 3: every analysis, on SLURM, with the right dependencies. Results are cached
# under <output>/cache (the deposit's cache/ unless EBBF_OUTPUT is set); a result
# already in the cache is not recomputed.
#
#   export EBBF_DEPOSIT=/path/to/deposit
#   export EBBF_ENV_SETUP="source ~/miniconda3/bin/activate ebbf_analysis"   # optional
#   scripts/pipeline/3_analyze.sh               # everything
#   SKIP_GPU=1 scripts/pipeline/3_analyze.sh    # everything except the nuclear ablation
#   TASK_SOURCE=benchmark scripts/pipeline/3_analyze.sh   # Fig. 2 contamination without
#                                       # the cross grid (benchmark | cross | both)
#
# Array sizes are workers per stage; CPU_OPTS / GPU_OPTS are extra sbatch options
# (partition, account, ...), e.g.
#   export CPU_OPTS="--partition=<cpu partition>" GPU_OPTS="--partition=<gpu partition> --gres=gpu:1"
# Logs go to ./logs.
set -euo pipefail
shopt -s inherit_errexit     # a failed sbatch inside $(...) stops the script
HERE=$(cd "$(dirname "$0")" && pwd)
: "${EBBF_DEPOSIT:?set EBBF_DEPOSIT to the deposit folder}"
export EBBF_DEPOSIT EBBF_ENV_SETUP="${EBBF_ENV_SETUP:-}"
CPU_OPTS=${CPU_OPTS:-}
GPU_OPTS=${GPU_OPTS:---gres=gpu:1}
TASK_SOURCE=${TASK_SOURCE:-both}
mkdir -p logs

# Check the sbatch options before submitting anything (sbatch --test-only submits nothing).
check() {
    # shellcheck disable=SC2086
    sbatch --test-only $1 "$HERE/ebbf.sbatch" check-inputs >/dev/null 2>"logs/.sbatch_check" || {
        echo "sbatch rejects the $2 options '$1':" >&2; cat logs/.sbatch_check >&2
        echo "set $2 (see the top of this script)" >&2; exit 1; }
}
check "$CPU_OPTS" CPU_OPTS
[ -n "${SKIP_GPU:-}" ] || check "$GPU_OPTS" GPU_OPTS

# submit <name> <n workers> <dependency job ids (space separated) or ""> <sbatch opts> -- <ebbf-analysis args>
submit() {
    local name=$1 n=$2 deps=$3 opts=$4; shift 5
    local args=(--parsable --job-name="ebbf-$name" --export=ALL)
    [ "$n" -gt 1 ] && args+=(--array=0-$((n - 1)))
    [ -n "$deps" ] && args+=(--dependency=afterok:$(echo $deps | tr ' ' ':'))
    # shellcheck disable=SC2086
    local id; id=$(sbatch "${args[@]}" $opts "$HERE/ebbf.sbatch" "$@")
    echo "submitted $name ($n workers) as $id${deps:+ after $deps}" >&2
    echo "$id"
}

# 1. inputs into canonical form; scRNAseq references (built once, serially, so
#    analysis workers only ever load them)
ADAPT=$(submit adapt 8 "" "$CPU_OPTS" -- adapt)
REFS=$(submit references 1 "" "$CPU_OPTS" -- references)
BASE="$ADAPT $REFS"

# 2. Fig. 2
submit contamination 32 "$BASE" "$CPU_OPTS" -- contamination --task-source "$TASK_SOURCE" >/dev/null
submit bleed-attribution 4 "$BASE" "$CPU_OPTS" -- bleed-attribution >/dev/null

# 3. Fig. 3 (the other split analyses reuse split-cells' families)
SPLIT=$(submit split-cells 8 "$BASE" "$CPU_OPTS" -- split-cells)
for s in split-discriminant split-embedding split-neighborhood; do
    submit "$s" 8 "$SPLIT" "$CPU_OPTS" -- "$s" >/dev/null
done

# 4. Fig. 4
DENOVO=$(submit denovo 6 "$BASE" "$CPU_OPTS" -- denovo)
submit denovo-size 8 "$DENOVO" "$CPU_OPTS" -- denovo-size >/dev/null
submit orphan-recovery 6 "" "$CPU_OPTS" -- orphan-recovery >/dev/null
submit denovo-umap 6 "$BASE" "$CPU_OPTS" -- denovo-umap >/dev/null
VBUILD=$(submit vessel-wall-build 6 "$BASE $SPLIT" "$CPU_OPTS" -- vessel-wall --build)
submit vessel-wall-merge 1 "$VBUILD" "$CPU_OPTS" -- vessel-wall --merge >/dev/null

# 5. Supplement: nuclear ablation (GPU for the inference stages)
if [ -z "${SKIP_GPU:-}" ]; then
    submit ablation-pairs 16 "$BASE" "$GPU_OPTS" -- nuclear-ablation --build --all-pairs >/dev/null
    submit ablation-headline 1 "$BASE" "$GPU_OPTS" -- nuclear-ablation --build >/dev/null
    SEARCH=$(submit example-search 16 "$BASE" "$GPU_OPTS" -- nuclear-ablation-example-search --search)
    submit example-rank 1 "$SEARCH" "$CPU_OPTS" -- nuclear-ablation-example-search --rank >/dev/null
fi
