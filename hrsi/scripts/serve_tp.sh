#!/usr/bin/env bash
# hrsi copy of hbench/scripts/serve.sh for tensor parallelism over several GPUs (GPUS = comma list, TP = their count);
# same checks per GPU, same log, pid and registry files. Launch one standalone vLLM server (setsid + nohup; no tmux window).
#
#   bash hrsi/scripts/serve_tp.sh NAME MODEL_DIR PORT GPUS UTIL [MAX_MODEL_LEN] [-- extra vllm serve args]
#   e.g. bash hrsi/scripts/serve_tp.sh hrsi-qwen3-32b $RAID/models/Qwen3-32B-9216db57 18815 0,4 0.34 32768 -- --quantization fp8
#
# NAME is the served model name clients use. The server listens on 127.0.0.1 only, runs from the doctor
# project's conda env doctor-rsi (vLLM 0.22.1), uses only physical GPU GPU (PCI bus order), and loads no
# generation_config.json defaults (--generation-config vllm): every sampling parameter comes from the client
# config. Before starting, the script refuses if a GPU is not in HBENCH_ALLOWED_GPUS (default 0,1; only GPUs 0-1 are ever accepted: coordinator GPU split 2026-12-02), the
# port is busy, or UTIL x total memory + HBENCH_RESERVE_MIB (non-budget overhead, default 1536) would exceed
# the GPU's free memory minus HBENCH_MARGIN_MIB (default 6144 = 6 GiB). Log, pid and a registry line go to
# <RAID>/tmp/hbench-logs/. Stop with hbench/scripts/stop.sh NAME (only the recorded pid is touched).
set -euo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$ROOT")" == /raid ]]
if (($# < 5)); then sed -n 2,14p "$0"; exit 2; fi
name=$1 model=$2 port=$3 gpu=$4 util=$5
shift 5
maxlen=32768
if (($# > 0)) && [[ "$1" != -- ]]; then maxlen=$1; shift; fi
[[ "${1:-}" == -- ]] && shift
[[ "$name" =~ ^[a-z0-9][a-z0-9._-]{0,40}$ ]] || { echo "bad name $name" >&2; exit 2; }
[[ "$port" =~ ^[0-9]{4,5}$ && "$gpu" =~ ^[01](,[01])*$ && "$util" =~ ^0\.[0-9]+$ && "$maxlen" =~ ^[0-9]+$ ]] || { echo "bad args" >&2; exit 2; }
IFS=, read -ra gpus <<<"$gpu"
tp=${#gpus[@]}
[[ -f "$model/config.json" ]] || { echo "no config.json in $model" >&2; exit 2; }
allowed=${HBENCH_ALLOWED_GPUS:-0,1}   # coordinator 2026-12-02: doctor project GPUs 0-1 only
for g in "${gpus[@]}"; do [[ ",$allowed," == *",$g,"* ]] || { echo "GPU $g not in allowed list $allowed" >&2; exit 2; }; done

LOGDIR=$ROOT/tmp/hbench-logs
mkdir -p "$LOGDIR"
if [[ -f "$LOGDIR/$name.pid" ]] && kill -0 "$(cat "$LOGDIR/$name.pid")" 2>/dev/null; then
  echo "server $name already running (pid $(cat "$LOGDIR/$name.pid"))" >&2; exit 1
fi
if ss -ltnH "( sport = :$port )" | grep -q .; then echo "port $port is busy" >&2; exit 1; fi

# Memory check against what is free right now on every GPU (other users' jobs share these GPUs).
margin=${HBENCH_MARGIN_MIB:-6144} reserve=${HBENCH_RESERVE_MIB:-1536}
for g in "${gpus[@]}"; do
  IFS=', ' read -r total free < <(nvidia-smi --id="$g" --query-gpu=memory.total,memory.free --format=csv,noheader,nounits)
  want=$(awk -v t="$total" -v u="$util" 'BEGIN { w = t * u; printf "%d\n", (w == int(w)) ? w : int(w) + 1 }')
  limit=$((free - margin))
  echo "GPU $g: total ${total} MiB, free ${free} MiB; budget ${want} MiB + reserve ${reserve} MiB vs limit ${limit} MiB"
  if ((want + reserve > limit)); then
    echo "refusing: not enough free memory on GPU $g; retry later" >&2
    exit 3
  fi
done

runtime=$ROOT/envs/doctor-rsi
export HF_HOME=$ROOT/cache/hf HF_DATASETS_CACHE=$ROOT/cache/datasets XDG_CACHE_HOME=$ROOT/cache
export TMPDIR=$ROOT/tmp TMP=$ROOT/tmp TEMP=$ROOT/tmp
export CUDA_CACHE_PATH=$ROOT/cache/cuda TRITON_CACHE_DIR=$ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor TORCH_EXTENSIONS_DIR=$ROOT/cache/extensions
export VLLM_CACHE_ROOT=$ROOT/cache/vllm VLLM_CONFIG_ROOT=$ROOT/cache/vllm-config
export FLASHINFER_WORKSPACE_BASE=$ROOT/cache/flashinfer NUMBA_CACHE_DIR=$ROOT/cache/numba MPLCONFIGDIR=$ROOT/cache/mpl
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# The project's runtime env supplies libstdc++ and nvcc (FlashInfer JIT), as in drsi/worker.sh.
export LD_PRELOAD=$runtime/lib/libstdc++.so.6 CUDA_HOME=$runtime PATH=$runtime/bin:$PATH
for p in "$runtime/bin/python" "$LD_PRELOAD" "$CUDA_HOME"; do
  [[ "$(readlink -f "$p")" == "$runtime"/* || "$(readlink -f "$p")" == "$runtime" ]] || { echo "$p resolves outside $runtime" >&2; exit 2; }
done

log=$LOGDIR/$name.log
setsid nohup "$runtime/bin/python" -m vllm.entrypoints.cli.main serve "$model" \
  --host 127.0.0.1 --port "$port" --served-model-name "$name" \
  --gpu-memory-utilization "$util" --max-model-len "$maxlen" \
  --generation-config vllm --dtype bfloat16 --disable-uvicorn-access-log --tensor-parallel-size "$tp" "$@" \
  >"$log" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$LOGDIR/$name.pid"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$name" "$model" "$port" "$gpu" "$pid" "$util" "$maxlen" >>"$LOGDIR/servers.tsv"
echo "started $name: pid $pid (session leader), GPUs $gpu (TP $tp), port $port, util $util, log $log"
