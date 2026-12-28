#!/usr/bin/env bash
# Balance the supervision comparison at the original 32-update checkpoint.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
t=$2
action=$3
[[ "$t" == 27 || "$t" == 37 || "$t" == 47 ]]
[[ "$action" == 'prepare' || "$action" == 'train' ]]
name="coverage32-$b-$t"
export DRSI_RUN="scope27-$name" DRSI_DIR="$R/runs/scope27/coverage32/$name"
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$DRSI_DIR"
target="$R/checkpoints/scope27/$name"
if [[ "$b" == 4 ]];then micro=8;else micro=4;fi
if [[ "$action" == 'train' ]];then
    if [[ -f "$DRSI_DIR/done.json" ]];then echo "Previously complete $name";exit 0;fi
    [[ -s "$DRSI_DIR/collection.json" && ! -e "$target" ]]
    free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ "$free" -ge 42000 ]] || { echo "Insufficient free memory $free"; exit 2; }
    "$PY" -u -m drsi.coverage32 start "$b" "$t"
    echo $$ > "$DRSI_DIR/run.pid"
fi
(
    export PATH="$DRSI_SFT_ENV/bin:/usr/local/bin:/usr/bin:/bin"
    export PYTHONPATH="$PWD/third_party/LlamaFactory/src:$PWD"
    export LD_PRELOAD="$DRSI_ENV/lib/libstdc++.so.6" CUDA_HOME="$DRSI_ENV"
    export FORCE_TORCHRUN=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    for file in "$DRSI_TRAIN" "$LD_PRELOAD" "$CUDA_HOME";do
        path=$(readlink -f "$file")
        [[ ( "$path/" == "$DRSI_SFT_ENV/"* || "$path/" == "$DRSI_ENV/"* ) && -e "$path" ]]
        echo "$path"
    done
    if [[ "$action" == 'prepare' ]];then
        CUDA_VISIBLE_DEVICES="" "$DRSI_TRAIN" -u -m drsi.coverage32 prepare "$b" "$t"
        exit 0
    fi
    "$DRSI_TRAIN" -m llamafactory.cli train \
        --model_name_or_path "$DRSI_QWEN" --stage sft --do_train true \
        --template qwen3 --enable_thinking false --finetuning_type lora --lora_target all \
        --lora_rank 16 --lora_alpha 32 --lora_dropout 0 \
        --dataset doctor_interviews --dataset_dir "$DRSI_DIR" --tokenized_path "$DRSI_DIR/tokens" \
        --cutoff_len 768 --output_dir "$target" --per_device_train_batch_size "$micro" \
        --gradient_accumulation_steps $((256/micro)) --max_steps 32 \
        --learning_rate 3e-5 --lr_scheduler_type constant_with_warmup --warmup_steps 5 \
        --bf16 true --flash_attn sdpa --report_to none --logging_steps 1 --save_strategy steps \
        --save_steps 32 --gradient_checkpointing false --dataloader_num_workers 0 \
        --seed "$t" --data_seed "$t" --plot_loss false --disable_tqdm true
)
if [[ "$action" == 'train' ]];then "$PY" -u -m drsi.coverage32 finalize "$b" "$t";fi
