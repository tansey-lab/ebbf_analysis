#!/bin/bash
# Stage 5: one archive per pipeline stage, ready for deposit.
#
#   export EBBF_DEPOSIT=/path/to/deposit
#   scripts/pipeline/5_package.sh /path/to/archives               # every stage
#   scripts/pipeline/5_package.sh /path/to/archives cache figures # only these
#   DRY_RUN=1 scripts/pipeline/5_package.sh /path/to/archives     # sizes only
#
# Writes ebbf_deposit_<stage>.tar for inputs, models, outputs, cross_outputs, cache and
# figures, and MANIFEST.tsv (stage, path, bytes, sha256). The archive folder must lie
# outside the deposit. Nothing in the deposit is changed. See src/ebbf_analysis/package.py.
set -euo pipefail
: "${EBBF_DEPOSIT:?set EBBF_DEPOSIT to the deposit folder}"
DEST=${1:?usage: 5_package.sh <archive folder> [stage ...]}; shift
export EBBF_DEPOSIT
exec ebbf-analysis package --dest "$DEST" ${1:+--stages "$@"} ${DRY_RUN:+--dry-run}
