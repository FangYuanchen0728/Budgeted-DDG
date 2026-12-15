#!/usr/bin/env bash
# Reproduce the four-point Stage-II diffusion query budget frontier (Table VI):
#   rho in {1.0, 0.75, 0.5, 0.25} with residual subspace projection (gamma=0.15).
#
# Usage:
#   bash scripts/train_budget_frontier.sh PACS /path/to/datasets 3
#   bash scripts/train_budget_frontier.sh OfficeHome /path/to/datasets 1

set -euo pipefail

DATASET="${1:-PACS}"
DATA_DIR="${2:-./data}"
TEST_ENV="${3:-3}"

for RHO in 1.0 0.75 0.5 0.25; do
  echo "=== Running Budgeted DDG: ${DATASET} TE=${TEST_ENV} rho=${RHO} gamma=0.15 ==="
  BUDGET="$RHO" GAMMA=0.15 bash scripts/train_clip.sh "$DATASET" "$DATA_DIR" "$TEST_ENV"
done
