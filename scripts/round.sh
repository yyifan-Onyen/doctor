#!/usr/bin/env bash
# Play and/or judge one block for both backbones. Both parts resume where they stopped.
#   [PART=play|judge|both] bash scripts/round.sh RUN DISORDER SPLIT SEEDS SYSTEMS_4B SYSTEMS_8B [ACTIVE]     ("-" skips a backbone)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python
OUT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/mgate/$1
PART=${PART:-both}
mkdir -p "$OUT"
files=()
for b in 4b 8b; do
  sys=$5; [[ $b == 8b ]] && sys=$6
  [[ $sys == - ]] && continue
  for s in ${sys//,/ }; do for k in ${4//,/ }; do files+=("$OUT/$2-$3-qwen$b-$s-s$k.jsonl"); done; done
  [[ $PART == judge ]] || $PY -m mgate.play --run "$1" --pool qwen$b --disorder "$2" --split "$3" --seeds "$4" --systems "$sys" --active "${7:-64}" &
done
wait
[[ $PART == play ]] || $PY -m mgate.judge --judge "${JUDGE:-oss}" ${N:+--n $N} "${files[@]}"
date "+%H:%M $PART finished"
