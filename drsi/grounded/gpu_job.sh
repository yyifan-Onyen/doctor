#!/usr/bin/env bash
# Run one grounded-study module with explicit device assignment.
# Usage: DRSI_MODEL=1.7b|4b DRSI_GPUS=4,5,6,7 DRSI_DOCTOR_GPU=4 DRSI_READER_GPU=4 DRSI_TRAIN_GPUS=5 \
#        bash drsi/grounded/gpu_job.sh <module> <args...>     (e.g. study all, grpo fit, react dev)
# Doctor and reader may share one device; their vLLM memory shares default to 0.25 and 0.35.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DRSI_TASK=grounded VLLM_USE_V2_MODEL_RUNNER=0
export DRSI_DOCTOR_FRACTION=${DRSI_DOCTOR_FRACTION:-.25} DRSI_READER_FRACTION=${DRSI_READER_FRACTION:-.35}
source drsi/env.sh
exec "$DRSI_PY" -m "drsi.grounded.$1" "${@:2}"
