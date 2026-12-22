#!/usr/bin/env bash
# Jobs of the 2026-12-02 DoctorRSI study r5 (4 rounds x 10 updates, settings.py; frozen reader Qwen3-14B with thinking
# disabled, replacing the gpt-oss-20b of r4) on physical GPUs 1, 4, 5, 6,
# shared with other users' jobs and the patient project. Detached background jobs (setsid, no tmux windows);
# logs and pid files in $L. Servers (serve.py) hold the vLLM workers; every controller is a client.
#   srv-1p7b  GPU4  doctor 1.7B (0.15) + reader Qwen3-14B (0.50)
#   srv-4b    GPU1  doctor 4B   (0.20) + reader Qwen3-14B (0.50)
#   srv-4b2   GPU${GPU:-6}  doctor 4B (0.20) + reader Qwen3-14B (0.50), for the 4B selection ablations
# LoRA training (train.sh) runs on the first device of DRSI_TRAIN_POOL (default GPUs 5, 6) with >= MIN_FREE MiB free
# (default 28,000: one job beside a patient judge) and retries out-of-memory failures; patient SFT uses GPUs 1, 4.
# Run names: grounded-r5-<size>, grpo-r5-<size>, grounded-r5-4b-<variant>, legacy-r5-<size>.
# Usage: bash drsi/grounded/jobs.sh <job> | stop <job> | status
set -euo pipefail
cd "$(dirname "$0")/../.."
L=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/tmp/drsi-logs-r5
mkdir -p "$L"
G="DRSI_GPUS=1,4,5,6 DRSI_TRAIN_POOL=${POOL:-5,6} DRSI_TRAIN_MIN_FREE=${MIN_FREE:-28000}"
J=drsi/grounded/gpu_job.sh
run() {
  if [[ -f "$L/$1.pid" ]] && kill -0 "$(cat "$L/$1.pid")" 2>/dev/null; then echo "$1 already running"; return 1; fi
  setsid nohup bash -c "$2" >> "$L/$1.log" 2>&1 < /dev/null &
  echo $! > "$L/$1.pid"
  echo "started $1 (session $!)"
}
stop() { [[ -f "$L/$1.pid" ]] && kill -TERM -- "-$(cat "$L/$1.pid")" 2>/dev/null; rm -f "$L/$1.pid"; }
seeds="6221 1731 9083"
case "$1" in
  stop) stop "$2" ;;
  status) for f in "$L"/*.pid; do [[ -e "$f" ]] || continue; j=$(basename "$f" .pid); if kill -0 "$(cat "$f")" 2>/dev/null; then echo "running $j"; else echo "exited  $j"; fi; done ;;
  srv-1p7b) run srv-1p7b "$G DRSI_MODEL=1.7b DRSI_RUN=srv-r5-1p7b DRSI_DOCTOR_GPU=${GPU:-4} DRSI_READER_GPU=${GPU:-4} DRSI_DOCTOR_FRACTION=.15 DRSI_READER_FRACTION=${READER_FRACTION:-.50} bash $J serve" ;;
  srv-4b) run srv-4b "$G DRSI_MODEL=4b DRSI_RUN=srv-r5-4b DRSI_DOCTOR_GPU=${GPU:-1} DRSI_READER_GPU=${GPU:-1} DRSI_DOCTOR_FRACTION=.20 DRSI_READER_FRACTION=${READER_FRACTION:-.50} bash $J serve" ;;
  srv-4b2) run srv-4b2 "$G DRSI_MODEL=4b DRSI_RUN=srv-r5-4b2 DRSI_DOCTOR_GPU=${GPU:-6} DRSI_READER_GPU=${GPU:-6} DRSI_DOCTOR_FRACTION=.20 DRSI_READER_FRACTION=${READER_FRACTION:-.50} bash $J serve" ;;
  main-1p7b) run main-1p7b "$G DRSI_MODEL=1.7b DRSI_RUN=grounded-r5-1p7b DRSI_SOCKET_RUN=srv-r5-1p7b DRSI_TRAIN_GPUS=${TRAIN:-5,6,5} bash $J variant all" ;;
  main-4b) run main-4b "$G DRSI_MODEL=4b DRSI_RUN=grounded-r5-4b DRSI_SOCKET_RUN=srv-r5-4b DRSI_TRAIN_GPUS=${TRAIN:-6,5,6} bash $J variant all" ;;
  react-1p7b|react-4b) size=${1#react-}; m=${size/p/.}
    run "$1" "$G DRSI_MODEL=$m DRSI_RUN=grounded-r5-$size DRSI_SOCKET_RUN=srv-r5-$size bash -c 'bash $J react dev && bash $J react test'" ;;
  grpo-1p7b) run grpo-1p7b "$G DRSI_MODEL=1.7b DRSI_RUN=grpo-r5-1p7b DRSI_SOCKET_RUN=srv-r5-1p7b DRSI_RSI_RUN=grounded-r5-1p7b ${CONFIGS:+DRSI_GRPO_CONFIGS=$CONFIGS} DRSI_GRPO_LR=2e-4 DRSI_GRPO_GPU=${GRPO_GPU:-4} DRSI_GRPO_MICRO=8 bash $J grpo all" ;;
  grpo-4b) run grpo-4b "$G DRSI_MODEL=4b DRSI_RUN=grpo-r5-4b DRSI_SOCKET_RUN=srv-r5-4b DRSI_RSI_RUN=grounded-r5-4b ${CONFIGS:+DRSI_GRPO_CONFIGS=$CONFIGS} DRSI_GRPO_LR=2e-4 DRSI_GRPO_GPU=${GRPO_GPU:-1} DRSI_GRPO_MICRO=8 bash $J grpo all" ;;
  random|nofilter|plain) run "abl-$1" "$G DRSI_MODEL=4b DRSI_VARIANT=$1 DRSI_RUN=grounded-r5-4b-$1 DRSI_SOCKET_RUN=${SRV:-srv-r5-4b2} DRSI_TRAIN_GPUS=${TRAIN:-5,6} bash $J variant all" ;;
  decision-4b) run decision-4b "$G DRSI_MODEL=4b DRSI_RUN=grounded-r5-4b DRSI_SOCKET_RUN=${SRV:-srv-r5-4b} DRSI_TRAIN_GPUS=${TRAIN:-5,6} bash $J decision all" ;;
  stress-1p7b|stress-4b) size=${1#stress-}; m=${size/p/.}; methods="raw prompt react"
    for s in $seeds; do methods+=" s$s-on-r4 s$s-static-r4 s$s-once s$s-grpo"; [[ $size == 4b ]] && methods+=" s$s-decision-r4"; done
    run "$1" "$G DRSI_MODEL=$m DRSI_RUN=grounded-r5-$size DRSI_GRPO_RUN=grpo-r5-$size DRSI_SOCKET_RUN=${SRV:-srv-r5-$size} bash $J stress $methods" ;;
  legacy-1p7b|legacy-4b) size=${1#legacy-}; m=${size/p/.}
    run "$1" "$G DRSI_MODEL=$m DRSI_RUN=legacy-r5-$size DRSI_MAIN_RUN=grounded-r5-$size DRSI_GRPO_RUN=grpo-r5-$size DRSI_DOCTOR_GPU=${GPU:-4} DRSI_READER_GPU=${GPU:-4} DRSI_DOCTOR_FRACTION=.20 DRSI_READER_FRACTION=${READER_FRACTION:-.50} bash $J legacy" ;;
  *) echo "unknown job $1"; exit 2 ;;
esac
