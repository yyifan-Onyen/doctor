#!/usr/bin/env bash
# Play and then judge one block for both backbones. Both parts resume where they stopped.
#   bash scripts/round.sh RUN DISORDER SPLIT SEEDS SYSTEMS_4B SYSTEMS_8B [ACTIVE]     ("-" skips a backbone)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python
OUT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/mgate/$1
mkdir -p "$OUT"
for b in 4b 8b; do
  sys=$5; [[ $b == 8b ]] && sys=$6
  [[ $sys == - ]] || $PY -m mgate.play --run "$1" --pool qwen$b --disorder "$2" --split "$3" --seeds "$4" --systems "$sys" --active "${7:-64}" &
done
wait
mapfile -t files < <(ls "$OUT"/"$2"-"$3"-*.jsonl | grep -v '\.judge-')
$PY -m mgate.judge "${files[@]}"
date '+%H:%M finished'
