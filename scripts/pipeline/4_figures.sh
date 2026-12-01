#!/bin/bash
# Stage 4: the figure panels, source-data workbooks and tables, from the analysis cache.
#
#   export EBBF_DEPOSIT=/path/to/deposit
#   scripts/pipeline/4_figures.sh                     # every figure script
#   scripts/pipeline/4_figures.sh figure_3 bleed      # scripts whose path contains any of these
#
# Writes <output>/outputs/{figures,source_data,tables}/ (the deposit's outputs/ unless
# EBBF_OUTPUT is set). Runs locally; every script only reads the cache, except the few
# that also draw on images or EBB&Flow outputs in the deposit.
set -euo pipefail
: "${EBBF_DEPOSIT:?set EBBF_DEPOSIT to the deposit folder}"
export EBBF_DEPOSIT
exec python "$(cd "$(dirname "$0")/.." && pwd)/figures/run_all.py" "$@"
