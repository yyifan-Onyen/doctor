#!/usr/bin/env bash
# Usage: DRSI_MODEL=1.7b|4b bash drsi/grounded/run.sh
# Optional: DRSI_ROUNDS (default 4), DRSI_SEEDS (default 6221,1731,9083), DRSI_RUN (default grounded-qwen3-<size>).
# A pilot with fewer rounds or seeds must use its own DRSI_RUN.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DRSI_TASK=grounded
export VLLM_USE_V2_MODEL_RUNNER=0
source drsi/env.sh
"$DRSI_PY" -m drsi.grounded.study all
