#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
# The doctor project's runtime env (environment.yml): its libstdc++, nvcc for FlashInfer JIT.
runtime="$DRSI_ENV"
export LD_PRELOAD="$runtime/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export CUDA_HOME="$runtime" PATH="$runtime/bin:$PATH"
if [[ "${DRSI_WORKER_MODULE:-}" == drsi.grounded.worker ]]; then
  # This vLLM release needs the original model runner to apply LoRA to menu logits.
  export VLLM_USE_V2_MODEL_RUNNER=0
fi
exec "$runtime/bin/python" -m "${DRSI_WORKER_MODULE:-drsi.worker}" "$@"
