#!/usr/bin/env bash
# Launch the Qwen3 study jobs on physical GPUs 4-7 as detached background jobs (GOAL 4).
# Servers (serve.py) own the vLLM workers; every controller is a client and can be restarted alone.
#   srv-1p7b  GPU4  doctor 1.7B (0.15) + reader 20B (0.28)
#   srv-4b    GPU6  doctor 4B   (0.20) + reader 20B (0.28)
#   srv-4b2   GPU5  doctor 4B   (0.20) + reader 20B (0.28), for the 4B selection ablations
# LoRA training jobs pick any of GPUs 4-7 with >= 28 GB free (train.sh); GRPO learners (TRL, grpo.py) are pinned
# and write new runs grpo-trl-qwen3-*; runs/grpo-qwen3-* hold the archived custom learner's results.
# Usage: bash drsi/grounded/launch_qwen3.sh <job> | stop <job> | status
# Jobs run detached (setsid) with logs in $L/<job>.log; no tmux windows are opened.
set -euo pipefail
cd "$(dirname "$0")/../.."
L=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/tmp/drsi-logs
G="DRSI_GPUS=4,5,6,7 DRSI_TRAIN_POOL=5,7,4,6"
J=drsi/grounded/gpu_job.sh
run() {
  # Detached job (no tmux window): own session, log file, and a pid file holding the session leader.
  if [[ -f "$L/$1.pid" ]] && kill -0 "$(cat "$L/$1.pid")" 2>/dev/null; then echo "$1 already running"; return 1; fi
  setsid nohup bash -c "$2" >> "$L/$1.log" 2>&1 < /dev/null &
  echo $! > "$L/$1.pid"
  echo "started $1 (session $!)"
}
stop() { [[ -f "$L/$1.pid" ]] && kill -TERM -- "-$(cat "$L/$1.pid")" 2>/dev/null; rm -f "$L/$1.pid"; }
case "$1" in
  stop) stop "$2" ;;
  status) for f in "$L"/*.pid; do [[ -e "$f" ]] || continue; j=$(basename "$f" .pid); if kill -0 "$(cat "$f")" 2>/dev/null; then echo "running $j"; else echo "exited  $j"; fi; done ;;
  srv-1p7b) run srv-1p7b "$G DRSI_MODEL=1.7b DRSI_RUN=srv-1p7b DRSI_DOCTOR_GPU=4 DRSI_READER_GPU=4 DRSI_DOCTOR_FRACTION=.15 DRSI_READER_FRACTION=.28 bash $J serve" ;;
  srv-4b) run srv-4b "$G DRSI_MODEL=4b DRSI_RUN=srv-4b DRSI_DOCTOR_GPU=6 DRSI_READER_GPU=6 DRSI_DOCTOR_FRACTION=.2 DRSI_READER_FRACTION=.28 bash $J serve" ;;
  srv-4b2) run srv-4b2 "$G DRSI_MODEL=4b DRSI_RUN=srv-4b2 DRSI_DOCTOR_GPU=5 DRSI_READER_GPU=5 DRSI_DOCTOR_FRACTION=.2 DRSI_READER_FRACTION=.28 bash $J serve" ;;
  srv-1p7b2) run srv-1p7b2 "$G DRSI_MODEL=1.7b DRSI_RUN=srv-1p7b2 DRSI_DOCTOR_GPU=7 DRSI_DOCTOR_FRACTION=.12 DRSI_SOCKET_RUN_READER=srv-4b bash $J serve" ;;
  srv-1p7b3) run srv-1p7b3 "$G DRSI_MODEL=1.7b DRSI_RUN=srv-1p7b3 DRSI_DOCTOR_GPU=${GPU:-5} DRSI_READER_GPU=${GPU:-5} DRSI_DOCTOR_FRACTION=.15 DRSI_READER_FRACTION=.28 bash $J serve" ;;
  prefetch-1p7b) run prefetch-1p7b "$G DRSI_MODEL=1.7b DRSI_SOCKET_RUN_DOCTOR=srv-1p7b2 DRSI_SOCKET_RUN_READER=srv-4b bash $J prefetch" ;;
  prefetch-1p7b-a) run prefetch-1p7b-a "$G DRSI_MODEL=1.7b DRSI_PREFETCH_PART=0/2 DRSI_SOCKET_RUN_DOCTOR=srv-1p7b2 DRSI_SOCKET_RUN_READER=srv-4b bash $J prefetch" ;;
  prefetch-1p7b-b) run prefetch-1p7b-b "$G DRSI_MODEL=1.7b DRSI_PREFETCH_PART=1/2 DRSI_SOCKET_RUN=srv-1p7b3 bash $J prefetch" ;;
  prefetch-4b) run prefetch-4b "$G DRSI_MODEL=4b DRSI_SOCKET_RUN=srv-4b2 bash $J prefetch" ;;
  decision-4b) run decision-4b "$G DRSI_MODEL=4b DRSI_SOCKET_RUN_DOCTOR=srv-4b2 DRSI_SOCKET_RUN_READER=srv-4b2 DRSI_TRAIN_GPUS=5,7 bash $J decision all" ;;
  stress-1p7b|stress-4b) size=${1#stress-}; srv=${SRV:-srv-$size}; m=${size/p/.}; methods="raw prompt react"; for s in 6221 1731 9083; do methods+=" s$s-on-r8 s$s-static-r8 s$s-once s$s-grpo"; [[ $size == 4b ]] && methods+=" s$s-decision-r8"; done
    run "$1" "$G DRSI_MODEL=$m DRSI_SOCKET_RUN_DOCTOR=$srv DRSI_SOCKET_RUN_READER=$srv bash $J stress $methods" ;;
  legacy-4b) run legacy-4b "$G DRSI_MODEL=4b DRSI_RUN=legacy-qwen3-4b DRSI_DOCTOR_GPU=${GPU:-5} DRSI_READER_GPU=${GPU:-5} DRSI_DOCTOR_FRACTION=.2 DRSI_READER_FRACTION=.28 bash $J legacy" ;;
  legacy-1p7b) run legacy-1p7b "$G DRSI_MODEL=1.7b DRSI_RUN=legacy-qwen3-1p7b DRSI_DOCTOR_GPU=${GPU:-5} DRSI_READER_GPU=${GPU:-5} DRSI_DOCTOR_FRACTION=.15 DRSI_READER_FRACTION=.28 bash $J legacy" ;;
  evalhelper-1p7b) run evalhelper-1p7b "$G DRSI_MODEL=1.7b DRSI_SOCKET_RUN=srv-1p7b3 bash $J evalhelper ${SPLITS:-dev test}" ;;
  main-1p7b) run main-1p7b "$G DRSI_MODEL=1.7b DRSI_SOCKET_RUN=srv-1p7b DRSI_TRAIN_GPUS=4,5,7 bash $J variant all" ;;
  main-4b) run main-4b "$G DRSI_MODEL=4b DRSI_SOCKET_RUN=srv-4b DRSI_TRAIN_GPUS=6,5,7 bash $J variant all" ;;
  grpo-1p7b) run grpo-1p7b "$G DRSI_MODEL=1.7b DRSI_RUN=grpo-trl-qwen3-1p7b DRSI_SOCKET_RUN=srv-1p7b DRSI_RSI_RUN=grounded-qwen3-1p7b DRSI_GRPO_CONFIGS=192 DRSI_GRPO_LR=2e-4 DRSI_GRPO_GPU=4 DRSI_GRPO_MICRO=8 bash $J grpo all" ;;
  grpo-4b) run grpo-4b "$G DRSI_MODEL=4b DRSI_RUN=grpo-trl-qwen3-4b DRSI_SOCKET_RUN=srv-4b DRSI_RSI_RUN=grounded-qwen3-4b DRSI_GRPO_LR=2e-4 DRSI_GRPO_GPU=7 DRSI_GRPO_MICRO=8 bash $J grpo all" ;;
  react-1p7b) run react-1p7b "$G DRSI_MODEL=1.7b DRSI_SOCKET_RUN=srv-1p7b bash -c 'bash $J react dev && bash $J react test'" ;;
  react-4b) run react-4b "$G DRSI_MODEL=4b DRSI_SOCKET_RUN=srv-4b bash -c 'bash $J react dev && bash $J react test'" ;;
  random|nofilter|plain) run "abl-$1" "$G DRSI_MODEL=4b DRSI_VARIANT=$1 DRSI_RUN=grounded-qwen3-4b-$1 DRSI_SOCKET_RUN=srv-4b2 DRSI_TRAIN_GPUS=5,7 bash $J variant all" ;;
  *) echo "unknown job $1"; exit 2 ;;
esac
