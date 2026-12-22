#!/usr/bin/env bash
# Launch one standalone vLLM server for the harness-RSI ablations (<RAID>/runs/hrsi/phase4_abl.sh) on GPUs 2-7 only
# (user rule 2026-12-03 10:40: GPUs 0-7 allowed, do not fill them; GPUs 0-1 stay with the doctor's test / RQ2 phases,
# so this script refuses them). Copy of hrsi/scripts/serve_tp.sh with that GPU rule, a utilization cap and an alias:
#
#   bash hrsi/scripts/serve_abl.sh NAME ALIAS MODEL_DIR PORT GPUS UTIL [MAX_MODEL_LEN] [-- extra vllm serve args]
#   e.g. bash hrsi/scripts/serve_abl.sh abl-qwen3-8b-g2 hrsi-qwen3-8b $RAID/models/Qwen3-8B-b968826d 18831 2 0.55
#
# The server answers to both NAME (pid file, log and hbench/scripts/stop.sh NAME) and ALIAS (the model name clients
# request, e.g. hrsi-qwen3-8b). GPUS = comma list, tensor parallel over all of them. UTIL must be <= ABL_MAX_UTIL
# (default 0.55; the launcher passes 0.93 only for gpt-oss-120b, which needs it as in phase3.sh). Refuses if a GPU is not in
# 2-7, the port is busy, or UTIL x total memory + HBENCH_RESERVE_MIB (default 1536) exceeds a GPU's free memory minus
# HBENCH_MARGIN_MIB (default 6144). Listens on 127.0.0.1 only, env doctor-rsi (vLLM 0.22.1), no generation_config
# defaults (--generation-config vllm). Log, pid and a registry line go to <RAID>/tmp/hbench-logs/ (as serve.sh).
set -euo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$ROOT")" == /raid ]]
if (($# < 6)); then sed -n 2,16p "$0"; exit 2; fi
name=$1 alias=$2 model=$3 port=$4 gpu=$5 util=$6
shift 6
maxlen=32768
if (($# > 0)) && [[ "$1" != -- ]]; then maxlen=$1; shift; fi
[[ "${1:-}" == -- ]] && shift
[[ "$name" =~ ^[a-z0-9][a-z0-9._-]{0,40}$ && "$alias" =~ ^[a-z0-9][a-z0-9._-]{0,40}$ && "$name" != "$alias" ]] || { echo "bad name/alias" >&2; exit 2; }
[[ "$port" =~ ^[0-9]{4,5}$ && "$gpu" =~ ^[2-7](,[2-7])*$ && "$util" =~ ^0\.[0-9]+$ && "$maxlen" =~ ^[0-9]+$ ]] || {
  echo "bad args (GPUs must be in 2-7)" >&2; exit 2; }
awk -v u="$util" -v m="${ABL_MAX_UTIL:-0.55}" 'BEGIN { exit !(u <= m) }' || { echo "util $util above the cap ${ABL_MAX_UTIL:-0.55}" >&2; exit 2; }
IFS=, read -ra gpus <<<"$gpu"
tp=${#gpus[@]}
[[ -f "$model/config.json" ]] || { echo "no config.json in $model" >&2; exit 2; }

LOGDIR=$ROOT/tmp/hbench-logs
mkdir -p "$LOGDIR"
if [[ -f "$LOGDIR/$name.pid" ]] && kill -0 "$(cat "$LOGDIR/$name.pid")" 2>/dev/null; then
  echo "server $name already running (pid $(cat "$LOGDIR/$name.pid"))" >&2; exit 1
fi
if ss -ltnH "( sport = :$port )" | grep -q .; then echo "port $port is busy" >&2; exit 1; fi

margin=${HBENCH_MARGIN_MIB:-6144} reserve=${HBENCH_RESERVE_MIB:-1536}
for g in "${gpus[@]}"; do
  IFS=', ' read -r total free < <(nvidia-smi --id="$g" --query-gpu=memory.total,memory.free --format=csv,noheader,nounits)
  want=$(awk -v t="$total" -v u="$util" 'BEGIN { w = t * u; printf "%d\n", (w == int(w)) ? w : int(w) + 1 }')
  limit=$((free - margin))
  echo "GPU $g: total ${total} MiB, free ${free} MiB; budget ${want} MiB + reserve ${reserve} MiB vs limit ${limit} MiB"
  if ((want + reserve > limit)); then echo "refusing: not enough free memory on GPU $g; retry later" >&2; exit 3; fi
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
unset OPENAI_API_KEY HBENCH_ALLOW_REMOTE
export LD_PRELOAD=$runtime/lib/libstdc++.so.6 CUDA_HOME=$runtime PATH=$runtime/bin:$PATH
for p in "$runtime/bin/python" "$LD_PRELOAD" "$CUDA_HOME"; do
  [[ "$(readlink -f "$p")" == "$runtime"/* || "$(readlink -f "$p")" == "$runtime" ]] || { echo "$p resolves outside $runtime" >&2; exit 2; }
done

log=$LOGDIR/$name.log
setsid nohup "$runtime/bin/python" -m vllm.entrypoints.cli.main serve "$model" \
  --host 127.0.0.1 --port "$port" --served-model-name "$name" "$alias" \
  --gpu-memory-utilization "$util" --max-model-len "$maxlen" \
  --generation-config vllm --dtype bfloat16 --disable-uvicorn-access-log --tensor-parallel-size "$tp" "$@" \
  >"$log" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$LOGDIR/$name.pid"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$name" "$model" "$port" "$gpu" "$pid" "$util" "$maxlen" >>"$LOGDIR/servers.tsv"
echo "started $name (alias $alias): pid $pid (session leader), GPUs $gpu (TP $tp), port $port, util $util, log $log"
