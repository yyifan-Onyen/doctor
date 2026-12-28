#!/usr/bin/env bash
# Run only from the doctor project. No GPU is touched in prepare mode.
set -euo pipefail
umask 077
b=$1 trial=$2 arm=$3 board=$4 stage=$5
[[ "$b" == 4 || "$b" == 8 ]]
[[ "$trial" == 27 || "$trial" == 37 || "$trial" == 47 ]]
case "$arm" in linked|copied|omitted) ;; *) exit 2 ;;esac
case "$stage" in prepare|train|finish) ;; *) exit 2 ;;esac
case "$board" in [4567]) ;; *) exit 2;; esac
source revisit/device.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board" VLLM_USE_V2_MODEL_RUNNER=0
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
if [[ "$stage" == prepare ]]; then export CUDA_VISIBLE_DEVICES=""; fi
name="one-$b-$arm-$trial"
export DRSI_RUN="$name" DRSI_DIR="$R/runs/sharc-branches/one-row/fit/logs/$name"
mkdir -p "$DRSI_DIR"
target="$R/checkpoints/sharc-branches/one-row/$name"
micro=11
if [[ "$b" == 8 ]]; then micro=3;fi
if [[ "$stage" == train && -f "$DRSI_DIR/done.json" ]];then stage=finish;fi
if [[ "$stage" == train ]]; then
    echo "$$" > "$DRSI_DIR/launch-$(date -u +%s).pid"
    "$PY" -m drsi.sole_fit start "$b" "$trial" "$arm" "$micro"
fi
if [[ "$stage" != finish ]]; then
    folder=$("$PY" -m drsi.sole_fit index "$b" "$trial" "$arm" "$micro")
    [[ "$folder" == "$R/runs/sharc-branches/one-row/fit/inputs/"* ]]
    (
      export PATH="$DRSI_SFT_ENV/bin:/usr/local/bin:/usr/bin:/bin" PYTHONPATH="$PWD/third_party/LlamaFactory/src:$PWD"
      export LD_PRELOAD="$DRSI_ENV/lib/libstdc++.so.6" CUDA_HOME="$DRSI_ENV"
      export FORCE_TORCHRUN=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      for file in "$DRSI_TRAIN" "$LD_PRELOAD" "$CUDA_HOME"; do
        path=$(readlink -f "$file")
        [[ ( "$path/" == "$DRSI_SFT_ENV/"* || "$path/" == "$DRSI_ENV/"* ) && -e "$path" ]]
        echo "$path"
      done
      if [[ "$stage" == prepare ]];then
        "$DRSI_TRAIN" -u -m drsi.sole_fit prepare "$b" "$trial" "$arm" "$micro"
        exit 0
      fi
      "$DRSI_TRAIN" -m llamafactory.cli train \
        --model_name_or_path "$DRSI_QWEN" --stage sft --do_train true \
        --template qwen3 --enable_thinking false --finetuning_type lora --lora_target all \
        --lora_rank 16 --lora_alpha 32 --lora_dropout 0 \
        --dataset conversational_decisions --dataset_dir "$folder" --tokenized_path "$folder/tokens" \
        --cutoff_len 768 --output_dir "$target" --per_device_train_batch_size "$micro" \
        --gradient_accumulation_steps $((33/micro)) --max_steps 101 \
        --learning_rate 6e-5 --lr_scheduler_type constant_with_warmup --warmup_steps 4 \
        --bf16 true --flash_attn sdpa --report_to none --logging_steps 1 --save_strategy steps \
        --save_steps 50 --gradient_checkpointing false --dataloader_num_workers 0 --group_by_length true \
        --seed "$trial" --data_seed "$trial" --plot_loss false --disable_tqdm true
    )
fi
if [[ "$stage" != prepare ]];then
    "$PY" -m drsi.sole_fit finish "$b" "$trial" "$arm" "$micro"
fi

