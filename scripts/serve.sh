#!/usr/bin/env bash
# Start / stop / list the local vLLM servers of the milestone-harness study (setsid + nohup, no tmux window).
#
#   bash scripts/serve.sh up NAME        start server NAME from configs/stack.tsv (frozen) or configs/stack-supervise.tsv; GPU=6 UTIL=0.25 in front override its card and memory share;
#                                        LORA="RUN1 RUN2" also serves these training runs (checkpoints/train/RUN/adapter) as NAME:RUN1 and NAME:RUN2;
#                                        OFFLOAD=160 also keeps up to 160 GiB of cached prompts in host memory (long courses, many at a time)
#   bash scripts/serve.sh down NAME      stop it (only the recorded pid is touched)
#   bash scripts/serve.sh keep NAME      start it again whenever its recorded pid is gone (same settings in front as for up); ends after `down`
#   bash scripts/serve.sh ls             show recorded servers and whether they answer
#
# Only physical GPUs 4-7 may be used, and only after agreeing with virtual_patient, which shares them. Servers listen on 127.0.0.1, load no
# generation_config defaults (--generation-config vllm): every sampling parameter comes from the client.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
LOGDIR=$ROOT/runs/servers
mkdir -p "$LOGDIR"
ALLOWED=",4,5,6,7,"

row() { awk -F'\t' -v n="$1" '$1==n' configs/stack.tsv configs/stack-supervise.tsv; }

case "${1:-}" in
  up)
    name=$2; IFS=$'\t' read -r _ model gpu port util maxlen extra < <(row "$name")
    [[ -n "${model:-}" ]] || { echo "unknown server $name" >&2; exit 2; }
    gpu=${GPU:-$gpu}; util=${UTIL:-$util}
    [[ "$ALLOWED" == *",$gpu,"* ]] || { echo "GPU $gpu not allowed" >&2; exit 2; }
    if [[ -f $LOGDIR/$name.pid ]] && kill -0 "$(cat "$LOGDIR/$name.pid")" 2>/dev/null; then echo "$name already running"; exit 0; fi
    if ss -ltnH "( sport = :$port )" | grep -q .; then echo "port $port busy" >&2; exit 1; fi
    IFS=', ' read -r total free < <(nvidia-smi --id="$gpu" --query-gpu=memory.total,memory.free --format=csv,noheader,nounits)
    want=$(awk -v t="$total" -v u="$util" 'BEGIN{printf "%d", t*u+2048}')
    ((want < free)) || { echo "GPU $gpu has $free MiB free, need $want" >&2; exit 3; }
    runtime=$ROOT/envs/doctor-rsi
    export HF_HOME=$ROOT/cache/hf XDG_CACHE_HOME=$ROOT/cache TMPDIR=$ROOT/tmp
    export CUDA_CACHE_PATH=$ROOT/cache/cuda TRITON_CACHE_DIR=$ROOT/cache/triton TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
    export VLLM_CACHE_ROOT=$ROOT/cache/vllm VLLM_CONFIG_ROOT=$ROOT/cache/vllm-config FLASHINFER_WORKSPACE_BASE=$ROOT/cache/flashinfer
    export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu VLLM_WORKER_MULTIPROC_METHOD=spawn
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export LD_PRELOAD=$runtime/lib/libstdc++.so.6 CUDA_HOME=$runtime PATH=$runtime/bin:$PATH
    loras=(); for run in ${LORA:-}; do [[ -f $ROOT/checkpoints/train/$run/adapter/adapter_model.safetensors ]] || { echo "no adapter of $run" >&2; exit 2; }; loras+=("$name:$run=$ROOT/checkpoints/train/$run/adapter"); done
    ((${#loras[@]} == 0)) || loras=(--enable-lora --max-lora-rank 16 --max-loras "${#loras[@]}" --lora-modules "${loras[@]}")
    # shellcheck disable=SC2086
    setsid nohup "$runtime/bin/python" -m vllm.entrypoints.cli.main serve "$ROOT/models/$model" \
      --host 127.0.0.1 --port "$port" --served-model-name "$name" \
      --gpu-memory-utilization "$util" --max-model-len "$maxlen" --enable-prefix-caching \
      --generation-config vllm --disable-uvicorn-access-log ${OFFLOAD:+--kv-offloading-size "$OFFLOAD"} $extra "${loras[@]}" \
      >"$LOGDIR/$name.log" 2>&1 </dev/null &
    echo $! >"$LOGDIR/$name.pid"
    echo "started $name pid $! GPU $gpu port $port log $LOGDIR/$name.log" ;;
  keep)
    name=$2
    while [[ -f $LOGDIR/$name.pid ]]; do
      if ! kill -0 "$(cat "$LOGDIR/$name.pid")" 2>/dev/null; then
        cp "$LOGDIR/$name.log" "$LOGDIR/$name.crash-$(date +%m%d-%H%M).log"; echo "$(date +%F\ %T) $name was gone"; bash scripts/serve.sh up "$name" || true
      fi
      sleep 20
    done ;;
  down)
    name=$2; pid=$(cat "$LOGDIR/$name.pid")
    kill -- -"$pid" 2>/dev/null || kill "$pid"; rm -f "$LOGDIR/$name.pid"; echo "stopped $name ($pid)" ;;
  ls)
    while IFS=$'\t' read -r name _ _ port _; do
      [[ "$name" == name ]] && continue
      st=down; [[ -f $LOGDIR/$name.pid ]] && kill -0 "$(cat "$LOGDIR/$name.pid")" 2>/dev/null && st=loading
      curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && st=ready
      printf '%-12s :%s %s\n' "$name" "$port" "$st"
    done < <(cat configs/stack.tsv configs/stack-supervise.tsv) ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac
