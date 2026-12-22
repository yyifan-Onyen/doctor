#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
out=$1
parent=$2
budget=$3
shift 3
gpu=${DRSI_TRAIN_GPU:-2}
[[ ",$DRSI_GPUS," == *",$gpu,"* ]]
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 20000 )) || { echo "Training needs 20 GiB free on GPU $gpu"; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$PWD/third_party/LlamaFactory/src:$PWD"
export PATH="$(dirname "$DRSI_TRAIN"):$PATH" USE_V1=0 FORCE_TORCHRUN=0
extra=()
if [[ "$parent" != base ]]; then extra=(--adapter_name_or_path "$parent" --create_new_adapter false); fi
"$DRSI_TRAIN" -m drsi.sft_data "$out" "$@" --budget "$budget"
"$DRSI_TRAIN" -m llamafactory.cli train \
  --model_name_or_path "$DRSI_QWEN" "${extra[@]}" --stage sft --do_train true \
  --template qwen3 --enable_thinking false --finetuning_type lora --lora_target all --lora_rank 16 --lora_alpha 32 \
  --dataset doctor_interviews --dataset_dir "$out" --tokenized_path "$out/tokenized" --cutoff_len 3072 --train_on_prompt false --mask_history false \
  --output_dir "$out/adapter" --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
  --learning_rate 0.0002 --lr_scheduler_type constant --num_train_epochs 4 --warmup_ratio 0 \
  --bf16 true --flash_attn sdpa --report_to none --logging_steps 2 --save_strategy no \
  --gradient_checkpointing true --dataloader_num_workers 0 --seed 6221 --data_seed 6221 \
  --plot_loss false --disable_tqdm true
