#!/usr/bin/env bash
# A finite group of official LlamaFactory runs. Seeds and arms explicitly named.
set -euo pipefail
umask 077
size="$1" board="$2" trial="$3"
shift 3
[[ "$size" == 4 || "$size" == 8 ]]
case "$board" in [4567]) ;; *) exit 2 ;; esac
case "$trial" in 27|37|47) ;; *) exit 2 ;; esac
if [[ $# == 0 ]];then set -- direct coupled separate shuffled; fi
for arm in "$@";do
  case "$arm" in direct|separate|coupled|shuffled) ;; *) exit 2 ;; esac
done
source revisit/device.sh "$size"
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board" HF_HUB_OFFLINE=1
folder="$R/runs/sharc-branches/logs"
mkdir -p "$folder"
echo "$(date -u) $size $board $trial $* pid $$"
[[ $(findmnt -n -o TARGET -T "$R") == /raid && -w "$R" && $(realpath "$R") == "$R" ]]
for arm in "$@";do
    f="$folder/fit-$size-$trial-$arm-$(date -u +%s)-$$.log"
    test ! -e "$f"
    echo "$(date -u) training $arm $f"
    if ! bash drsi/sharc_sft.sh "$size" "$trial" "$arm" "$board" train > "$f" 2>&1;then
        tail -c900 "$f"
        echo "$(date -u) inspect $f"
        exit 1
    fi
    tail -n1 "$f"
done
echo "$(date -u) reading dev $*"
bash drsi/sharc_eval.sh "$size" "$board" dev --arms "$@" --seeds "$trial" --views ordinary
echo "$(date -u) done"
