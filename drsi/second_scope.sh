#!/usr/bin/env bash
# Complete the development comparisons. Each step gets a new log.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
root="$R/runs/scope27"
echo $$ > "$OUT/second-scope-$b.pid"
prior=$(cat "$OUT/prepare-$b.pid")
while [[ -e /proc/$prior ]]; do sleep 4; done
[[ -s "$root/entry.json" ]] || { echo "Missing entrance audit"; exit 2; }
function doctor_development {
    local name=$1
    shift
    local log="$root/logs/$b-$name-$(date -u +%s).log"
    echo "$(date -u) $name $* $log"
    if bash drsi/scope.sh "$b" "$@" > "$log" 2>&1; then
        echo "$(date -u) finished $name"
    else
        echo "$(date -u) NEEDS REVIEW $name"
    fi
}
doctor_development extra probe margins
for alg in gepa ace experience;do
    doctor_development "$alg" baselines "$alg"
done
doctor_development deliberate probe notes thinking
"$PY" -u -m revisit.measure "$b" > "$root/logs/$b-dev-scores-$(date -u +%s).log"
echo "$(date -u) completed"
