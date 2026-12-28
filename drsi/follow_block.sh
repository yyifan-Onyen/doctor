#!/usr/bin/env bash
# A named subset of this pilot's fixed 2 x 3 x 3 schedule.
set -euo pipefail
umask 077
b=$1 board=$2 part=$3
shift 3
case "$b-$board-$part" in [48]-[4567]-dev|[48]-[4567]-test) ;; *) exit 2 ;; esac
if [[ $# == 0 ]]; then set -- 27 37 47;fi
source revisit/device.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" DRSI_GPUS="$board" HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
[[ $(findmnt -n -o TARGET -T "$R") == /raid && -w "$R" && $(realpath "$R") == "$R" ]]
dest="$R/runs/sharc-branches/continuation/logs"
mkdir -p "$dest"
echo "$(date -u) continuation $b on $board $part pid $$ trials $*"
"$PY" -m revisit.follow_plan verify
for t in "$@";do
  case "$t" in 27|37|47) ;; *) exit 2 ;; esac
done
if [[ $part == dev ]];then
  for t in "$@";do
    for arm in observed relinked;do
      f="$dest/fit-$b-$t-$arm-$(date -u +%s)-$$.log"
      test ! -e "$f"
      echo "$(date -u) $b $t $arm $f"
      if ! bash drsi/follow_sft.sh "$b" "$t" "$arm" "$board" train > "$f" 2>&1;then
         tail -c810 "$f"
         echo "Inspect $f"
         exit 1
      fi
      tail -n1 "$f"
    done
  done
fi
"$PY" -u -m drsi.follow_eval "$b" "$board" "$part" "$@"
echo "$(date -u) done"
