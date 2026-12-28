#!/usr/bin/env bash
# Versioned binary SFT. Reuse the same upstream command and fixed hyperparameters.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
trial=$2
tag=$3
stage=$4
[[ "$trial" == 27 || "$trial" == 37 || "$trial" == 47 ]]
[[ "$tag" == fused || "$tag" == target ]]
[[ "$stage" == train || "$stage" == prepare || "$stage" == finalize ]]
name="sft-$b-$trial-$tag"
steps=128
micro=$((128/b))
lr=3e-5
export DRSI_RUN="scope27-sft-v2-$b-$trial-$tag" DRSI_DIR="$R/runs/scope27/binary-sft-v2/$name"
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
target="$R/checkpoints/scope27/binary-sft-v2/$name"
mkdir -p "$DRSI_DIR"
if [[ "$stage" == train && -s "$DRSI_DIR/done.json" ]];then stage=finalize;fi
if [[ "$stage" == train ]];then
    echo $$ > "$DRSI_DIR/v2-driver.pid"
    "$PY" -m drsi.binary_sft_v2 start "$b" "$trial" "$tag"
fi
if [[ "$stage" != finalize ]];then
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
        CUDA_VISIBLE_DEVICES="" "$DRSI_TRAIN" -u -m drsi.binary_sft_v2 prepare "$b" "$trial" "$tag"
        exit 0
    fi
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
fi
if [[ "$stage" != prepare ]];then
    "$PY" -m drsi.binary_sft_v2 finalize "$b" "$trial" "$tag"
fi
