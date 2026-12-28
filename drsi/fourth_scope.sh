#!/usr/bin/env bash
# Finite final development tranche. This entry does not grant access to test.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
root="$R/runs/scope27"
echo $$ > "$OUT/fourth-scope-$b.pid"
previous=$(cat "$OUT/third-scope-$b.pid")
while [[ -d /proc/$previous ]];do sleep 3;done
[[ -s "$root/entry.json" && -s "$root/ppo-check/c-4.json" && -s "$root/ppo-check/c-8.json" ]]
function doctor_last_controls {
    local label=$1
    shift
    local file="$root/logs/$b-$label-$(date -u +%s).log"
    echo "$(date -u) $label $* $file"
    if "$@" > "$file" 2>&1;then
        echo "$(date -u) finished $label"
    else
        echo "$(date -u) NEEDS REVIEW $label"
    fi
}
doctor_last_controls transfer bash drsi/scope.sh "$b" probe transfer
for trial in 27 37 47;do
    doctor_last_controls ppo-"$trial" bash drsi/ppo_batch.sh "$b" "$trial"
done
doctor_last_controls ppo-assess "$PY" -u -m drsi.ppo_assess "$b"
doctor_last_controls full-analysis "$PY" -u -m revisit.measure "$b"
echo "$(date -u) completed"
