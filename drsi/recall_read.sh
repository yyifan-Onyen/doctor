#!/usr/bin/env bash
# A bounded supplementary study. All stages use only project-local assets.
set -euo pipefail
umask 077
size=$1
shift
case "$size" in 4|8) ;; *) exit 2 ;; esac
source revisit/device.sh "$size"
export HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0 TOKENIZERS_PARALLELISM=false
export DRSI_GPUS="$CUDA_VISIBLE_DEVICES"
[[ $(findmnt -n -o TARGET -T "$R") == /raid && -w "$R" && $(realpath "$R") == "$R" ]]
if [[ $# -eq 0 ]];then
    if [[ "$size" == 4 ]];then
        set -- author mistral oss120 assign predict
    else
        set -- predict
    fi
fi
for stage in "$@";do
    echo "$(date -u) Memory scope $stage on $CUDA_VISIBLE_DEVICES pid $$"
    "$PY" -u -m drsi.recall_read "$stage" "$size"
done
echo "$(date -u) complete"
