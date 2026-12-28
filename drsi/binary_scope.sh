#!/usr/bin/env bash
# From the doctor root. Arguments SIZE METHOD SEED 128 {target|fused} MICRO LR.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
method=$2
trial=$3
steps=$4
tag=$5
micro=$6
lr=$7
name="$method-$b-$trial"
if [[ -n $tag ]]; then name="$name-$tag"; fi
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
export DRSI_RUN="scope27-$name" DRSI_DIR="$R/runs/scope27/adaptation/$name"
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$DRSI_DIR"
if [[ -f "$DRSI_DIR/done.json" ]]; then echo "Already complete $name"; exit 0; fi
echo $$ > "$DRSI_DIR/driver.pid"
args=("$b" "$trial" --steps "$steps" --tag "$tag" --micro "$micro" --lr "$lr")
if [[ "$method" == grpo ]]; then
    exec "$PY" -m drsi.binary_scope grpo "${args[@]}" "${@:8}"
fi
[[ "$method" == sft ]]
(
    export PATH="$DRSI_SFT_ENV/bin:/usr/local/bin:/usr/bin:/bin" PYTHONPATH="$PWD/third_party/LlamaFactory/src:$PWD"
    export LD_PRELOAD="$DRSI_ENV/lib/libstdc++.so.6" CUDA_HOME="$DRSI_ENV"
    export FORCE_TORCHRUN=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    for file in "$DRSI_TRAIN" "$LD_PRELOAD" "$CUDA_HOME"; do
        path=$(readlink -f "$file")
        [[ ( "$path/" == "$DRSI_SFT_ENV/"* || "$path/" == "$DRSI_ENV/"* ) && -e "$path" ]]
        echo "$path"
    done
    "$DRSI_TRAIN" -m drsi.binary_scope sft "${args[@]}"
    target="$R/checkpoints/scope27/$name"
    "$DRSI_TRAIN" -m llamafactory.cli train \
        --model_name_or_path "$DRSI_QWEN" --stage sft --do_train true \
        --template qwen3 --enable_thinking false --finetuning_type lora --lora_target all \
        --lora_rank 16 --lora_alpha 32 --lora_dropout 0 \
        --dataset doctor_interviews --dataset_dir "$DRSI_DIR" --tokenized_path "$DRSI_DIR/tokens" \
        --cutoff_len 768 --output_dir "$target" --per_device_train_batch_size "$micro" \
        --gradient_accumulation_steps $((256/micro)) --max_steps "$steps" \
        --learning_rate "$lr" --lr_scheduler_type constant_with_warmup --warmup_steps "$(( steps<6 ? steps-1 : 5 ))" \
        --bf16 true --flash_attn sdpa --report_to none --logging_steps 1 --save_strategy steps \
        --save_steps 32 --gradient_checkpointing false --dataloader_num_workers 0 \
        --seed "$trial" --data_seed "$trial" --plot_loss false --disable_tqdm true
)
"$PY" -m drsi.binary_scope sftdone "${args[@]}"
