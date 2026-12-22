#!/usr/bin/env bash
set -euo pipefail
umask 077
export DRSI_ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$DRSI_ROOT")" == /raid ]]
# The doctor is original Qwen3 with thinking disabled; choose the size for each run.
case "${DRSI_MODEL:-}" in
  1.7b) export DRSI_QWEN="$DRSI_ROOT/models/Qwen3-1.7B-70d244cc" DRSI_MODEL_TAG=1p7b ;;
  4b) export DRSI_QWEN="$DRSI_ROOT/models/Qwen3-4B-1cfa9a72" DRSI_MODEL_TAG=4b ;;
  *) echo "Set DRSI_MODEL to 1.7b or 4b" >&2; return 2 2>/dev/null || exit 2 ;;
esac
export DRSI_MODEL
export DRSI_RUN="${DRSI_RUN:-${DRSI_TASK:-interview}-qwen3-$DRSI_MODEL_TAG}"
[[ "$DRSI_RUN" =~ ^[a-zA-Z0-9_-]{1,32}$ ]]
export DRSI_DIR="$DRSI_ROOT/runs/$DRSI_RUN"
export TMPDIR="$DRSI_ROOT/tmp" TMP="$DRSI_ROOT/tmp" TEMP="$DRSI_ROOT/tmp"
mkdir -p "$DRSI_DIR" "$TMPDIR/$DRSI_RUN"
export HF_HOME="$DRSI_ROOT/cache/hf" HF_DATASETS_CACHE="$DRSI_ROOT/cache/datasets"
export XDG_CACHE_HOME="$DRSI_ROOT/cache" TIKTOKEN_ENCODINGS_BASE="$DRSI_ROOT/cache/harmony"
export CUDA_CACHE_PATH="$DRSI_ROOT/cache/cuda" TRITON_CACHE_DIR="$DRSI_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$DRSI_ROOT/cache/inductor" TORCH_EXTENSIONS_DIR="$DRSI_ROOT/cache/extensions"
export VLLM_CACHE_ROOT="$DRSI_ROOT/cache/vllm" VLLM_CONFIG_ROOT="$DRSI_ROOT/cache/vllm-config"
export FLASHINFER_WORKSPACE_BASE="$DRSI_ROOT/cache/flashinfer" MPLCONFIGDIR="$DRSI_ROOT/cache/mpl"
export NUMBA_CACHE_DIR="$DRSI_ROOT/cache/numba" HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WANDB_DISABLED=true
# Frozen reader (decoder of the doctor's English reply, blind evaluation, reference doctor). r5 (2026-12-02):
# Qwen3-14B with thinking disabled; r4 and earlier used gpt-oss-20b-6cee5e81, which this variable can still name.
export DRSI_READER_MODEL="${DRSI_READER_MODEL:-$DRSI_ROOT/models/Qwen3-14B-40c06982}"
# The project's two conda environments, built from environment.yml (runtime: vLLM servers, TRL GRPO,
# controllers) and environment-sft.yml (LlamaFactory LoRA SFT); see docs/environment.md.
export DRSI_ENV="$DRSI_ROOT/envs/doctor-rsi" DRSI_SFT_ENV="$DRSI_ROOT/envs/doctor-rsi-sft"
export DRSI_PY="$DRSI_ENV/bin/python" DRSI_TRAIN="$DRSI_SFT_ENV/bin/python"
# Physical GPUs this job may use (comma-separated); set per job, e.g. DRSI_GPUS=4,5,6,7.
export DRSI_GPUS="${DRSI_GPUS:-0,1,2,3}"
[[ "$DRSI_GPUS" =~ ^[0-7](,[0-7])*$ ]]
