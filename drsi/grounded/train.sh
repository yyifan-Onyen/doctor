#!/usr/bin/env bash
# LoRA SFT on one device for one round: train.sh OUT PARENT|base POOL GPU SEED
# Effective batch 256 = microbatch 4 x gradient accumulation 64 on one GPU, one pass, 5 updates per 1,280.
# The job runs on the first device among GPU and DRSI_TRAIN_POOL (all within DRSI_GPUS) with at least
# DRSI_TRAIN_MIN_FREE MiB free; a per-device lock spaces out starts so each job sees the previous one's
# memory. Other users' processes may share the device. A CUDA out-of-memory failure is retried.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
out=$1 parent=$2 pool=$3 gpu=$4 seed=$5
need=${DRSI_TRAIN_MIN_FREE:-28000}
cands="$gpu ${DRSI_TRAIN_POOL:-}"
cands=${cands//,/ }
for g in $cands; do [[ ",$DRSI_GPUS," == *",$g,"* ]] || { echo "GPU $g is not in DRSI_GPUS"; exit 2; }; done
export PYTHONPATH="$PWD/third_party/LlamaFactory/src:$PWD"
export PATH="$(dirname "$DRSI_TRAIN"):$PATH" FORCE_TORCHRUN=0
extra=()
if [[ "$parent" != base ]]; then extra=(--adapter_name_or_path "$parent" --create_new_adapter false); fi
"$DRSI_TRAIN" -m drsi.grounded.data "$out" "$pool"
locks="$DRSI_ROOT/tmp/train-locks"
mkdir -p "$locks"
for attempt in 1 2 3 4 5 6; do
  chosen=""
  while [[ -z "$chosen" ]]; do
    for g in $cands; do
      exec 9>"$locks/gpu$g.lock"
      if flock -n 9; then
        free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( free >= need )); then chosen=$g; break; fi
        flock -u 9
      fi
      exec 9>&-
    done
    [[ -n "$chosen" ]] || sleep 20
  done
  echo "TRAIN-DEVICE $chosen attempt $attempt free $free MiB"
  CUDA_VISIBLE_DEVICES="$chosen" "$DRSI_TRAIN" -m llamafactory.cli train \
    --model_name_or_path "$DRSI_QWEN" "${extra[@]}" --stage sft --do_train true \
    --template qwen3 --enable_thinking false --finetuning_type lora --lora_target all --lora_rank 16 --lora_alpha 32 \
    --dataset doctor_interviews --dataset_dir "$out" --tokenized_path "$out/tokens" --cutoff_len 2048 \
    --output_dir "$out/adapter" --overwrite_output_dir true --per_device_train_batch_size 4 --gradient_accumulation_steps 64 \
    --learning_rate 0.0002 --lr_scheduler_type constant --num_train_epochs 1 --warmup_ratio 0 \
    --bf16 true --flash_attn sdpa --report_to none --logging_steps 1 --save_strategy no \
    --gradient_checkpointing true --dataloader_num_workers 0 --seed "$seed" --data_seed "$seed" \
    --plot_loss false --disable_tqdm true > "$out/attempt$attempt.log" 2>&1 9>&- &
  job=$!
  sleep 90 || true
  flock -u 9; exec 9>&-
  if wait "$job"; then cat "$out/attempt$attempt.log"; exit 0; fi
  cat "$out/attempt$attempt.log"
  grep -qiE "out of memory|CUDA error" "$out/attempt$attempt.log" || exit 1
  echo "CUDA memory failure on GPU $chosen; retrying"
  sleep 60
done
exit 1
