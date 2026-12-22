#!/usr/bin/env bash
# List hbench vLLM servers recorded by serve.sh: name, port, GPU, pid, alive, health, GPU memory of the
# server's session (API server + engine core), and the GPU's free memory.
#   bash hbench/scripts/status.sh
set -uo pipefail
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
reg=$ROOT/tmp/hbench-logs/servers.tsv
[[ -f "$reg" ]] || { echo "no registry $reg"; exit 0; }
apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
printf '%-14s %-6s %-4s %-9s %-6s %-7s %-10s %-9s %s\n' NAME PORT GPU PID ALIVE HEALTH GPU_MiB FREE_MiB MODEL
# Latest registry line per name.
awk -F'\t' '{last[$2]=$0} END {for (n in last) print last[n]}' "$reg" | sort -t$'\t' -k4,4n |
while IFS=$'\t' read -r started name model port gpu pid util maxlen; do
  alive=no; health=-; mem=0
  if kill -0 "$pid" 2>/dev/null; then
    alive=yes
    health=$(curl -s -o /dev/null -m 3 -w '%{http_code}' "http://127.0.0.1:$port/health" || true)
    for p in $(ps -o pid= -s "$pid" 2>/dev/null); do
      m=$(awk -F', ' -v p="$p" '$1==p {print $2}' <<<"$apps"); mem=$((mem + ${m:-0}))
    done
  fi
  free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  printf '%-14s %-6s %-4s %-9s %-6s %-7s %-10s %-9s %s\n' "$name" "$port" "$gpu" "$pid" "$alive" "$health" "$mem" "$free" "$(basename "$model")"
done
