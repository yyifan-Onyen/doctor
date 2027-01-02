#!/usr/bin/env bash
# One training run on one card, detached:  bash scripts/train.sh GPU NAME --reward REWARD [--size 4b|8b] [--steps N] [--bypass] [--rollout SHARE] [--resume]
#   the SFT baseline:  bash scripts/train.sh GPU NAME --sft [--size 4b|8b] [--steps N]
#   stop it with  bash scripts/train.sh stop NAME   (only the recorded pid and its group are touched)
# REWARD is one of train/reward.py: break-or-feed, rubric, or one of the two ablations, no-minus and same-links. The judge (scripts/serve.sh up oss20b) has to run already; JUDGES="oss20b,oss20b@2" in front shares the plans between two servers. Logs, plans and checkpoints go to the RAID.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
if [[ $1 == stop ]]; then
  run=$ROOT/runs/train/$2 pid=$(cat "$ROOT/runs/train/$2/pid")
  grep -qz "$2" "/proc/$pid/cmdline" || { echo "pid $pid is not $2" >&2; exit 1; }
  kill -- -"$pid"; sleep 10
  private=$(cat "$run/tmp"); [[ $private != "$ROOT"/tmp/run-?????? ]] || rm -rf "$private"
  echo "stopped $2 ($pid)"; exit 0
fi
gpu=$1 name=$2; shift 2
[[ ",2,3,4,5,6,7," == *",$gpu,"* ]] || { echo "GPU $gpu is not allowed" >&2; exit 2; }
run=$ROOT/runs/train/$name; mkdir -p "$run"
[[ ! -f $run/pid ]] || ! kill -0 "$(cat "$run/pid")" 2>/dev/null || { echo "$name already running" >&2; exit 1; }
env=$ROOT/envs/doctor-verl module=train.grpo
[[ " $* " != *" --sft "* ]] || module=train.sft
export HF_HOME=$ROOT/cache/hf XDG_CACHE_HOME=$ROOT/cache HF_DATASETS_CACHE=$ROOT/cache/datasets HF_HUB_OFFLINE=1
export CUDA_CACHE_PATH=$ROOT/cache/cuda TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
export VLLM_CACHE_ROOT=$ROOT/cache/vllm VLLM_CONFIG_ROOT=$ROOT/cache/vllm-config FLASHINFER_WORKSPACE_BASE=$ROOT/cache/flashinfer
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTORCH_ALLOC_CONF=expandable_segments:True
export TRAIN_SERVERS=${JUDGES:-oss20b}
export PYTHONPATH=$PWD PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export LD_PRELOAD=$env/lib/libstdc++.so.6 CUDA_HOME=$env PATH=$env/bin:/usr/local/bin:/usr/bin:/bin MASTER_PORT=$((20000 + $$ % 20000))
# Ray and verl keep sockets under /tmp; each run gets a /tmp of its own (taken over from virtual_patient/scripts/patient.sh).
private=$(mktemp -d "$ROOT/tmp/run-XXXXXX")
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp
echo "$private" >"$run/tmp"
setsid nohup bash -c 'private=$0; unshare --user --map-current-user --keep-caps --mount bash -c '"'"'mount --bind "$0" /tmp && exec "$@"'"'"' "$private" "$@"; rm -rf "$private"' \
  "$private" "$env/bin/python" -m $module "$name" "$@" >>"$run/log" 2>&1 </dev/null &
echo $! >"$run/pid"
echo "started $name pid $! GPU $gpu log $run/log"
