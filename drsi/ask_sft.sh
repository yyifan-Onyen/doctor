#!/usr/bin/env bash
# Separate wording model. The public decision fits and their files do not change.
set -euo pipefail
umask 077
b=$1 board=$2 stage=$3
case "$b-$board" in [48]-[4567]) ;; *) exit 2 ;; esac
case "$stage" in prepare|train|finish) ;; *) exit 2 ;; esac
source revisit/device.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board" HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ "$stage" == prepare ]];then export CUDA_VISIBLE_DEVICES=""; fi
name="wording-$b-27"
root="$R/runs/sharc-branches/wording"
[[ $(findmnt -n -o TARGET -T "$R") == /raid && $(realpath "$R") == "$R" ]]
export DRSI_RUN="$name" DRSI_DIR="$root/fit/$name"
folder="$root/dataset/$name"
target="$R/checkpoints/sharc-branches/$name"
micro=10
if [[ "$b" == 8 ]];then micro=5;fi
if [[ "$stage" == train && -f "$DRSI_DIR/done.json" ]];then stage=finish;fi
if [[ "$stage" == train ]];then
    mkdir -p "$DRSI_DIR"
    echo "$$" > "$DRSI_DIR/launch-$(date -u +%s).pid"
    "$PY" -u -m drsi.ask_sft begin "$b"
fi
if [[ "$stage" != finish ]];then
    (
      export PATH="$DRSI_SFT_ENV/bin:/usr/local/bin:/usr/bin:/bin" PYTHONPATH="$PWD/third_party/LlamaFactory/src:$PWD"
      export LD_PRELOAD="$DRSI_ENV/lib/libstdc++.so.6" CUDA_HOME="$DRSI_ENV"
      export FORCE_TORCHRUN=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      for file in "$DRSI_TRAIN" "$LD_PRELOAD" "$CUDA_HOME";do
        path=$(readlink -f "$file")
        [[ ( "$path/" == "$DRSI_SFT_ENV/"* || "$path/" == "$DRSI_ENV/"* ) && -e "$path" ]]
        echo "$path"
      done
      if [[ "$stage" == prepare ]];then
          "$DRSI_TRAIN" -u -m drsi.ask_sft prepare "$b"
          exit 0
      fi
      "$DRSI_TRAIN" -m llamafactory.cli train \
        --model_name_or_path "$DRSI_QWEN" --stage sft --do_train true \
        --template qwen3 --enable_thinking false --finetuning_type lora --lora_target all \
        --lora_rank 16 --lora_alpha 32 --lora_dropout 0 \
        --dataset conditional_question --dataset_dir "$folder" --tokenized_path "$folder/tokens" \
        --cutoff_len 768 --output_dir "$target" --per_device_train_batch_size "$micro" \
        --gradient_accumulation_steps $((60/micro)) --max_steps 70 \
        --learning_rate 6e-5 --lr_scheduler_type constant_with_warmup --warmup_steps 4 \
        --bf16 true --flash_attn sdpa --report_to none --logging_steps 1 --save_strategy steps \
        --save_steps 35 --gradient_checkpointing false --dataloader_num_workers 0 --group_by_length true \
        --seed 27 --data_seed 27 --plot_loss false --disable_tqdm true
     )
fi
if [[ "$stage" != prepare ]];then
    "$PY" -u -m drsi.ask_sft finish "$b"
fi
