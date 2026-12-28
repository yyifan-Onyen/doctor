#!/usr/bin/env bash
# From the doctor root. A finite schedule of checks and first experiments.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
root="$R/runs/scope27"
mkdir -p "$root/logs"
echo $$ > "$OUT/prepare-$b.pid"
for stage in "warmup-$b" assembly; do
    prior=$(cat "$OUT/$stage.pid")
    while [[ -e /proc/$prior ]]; do sleep 2; done
done
[[ -s "$root/entry.json" ]] || { echo "No shortcut clearance"; exit 2; }
stamp=$(date -u +%s)
function doctor_check {
    local tag="$1"
    shift
    local log="$root/logs/$b-$tag-$stamp.log"
    echo "$(date -u) $tag $* $log"
    if ! bash "$@" > "$log" 2>&1; then
        echo "$(date -u) INCOMPLETE $tag"
        return 1
    fi
    echo "$(date -u) completed $tag"
}
doctor_check prepare drsi/scope.sh "$b" prepare
if [[ "$b" == 4 ]]; then m=8; else m=4; fi
for variant in grpo sft; do
    doctor_check "$variant-smoke" drsi/last_question.sh "$b" "$variant" 27 3 smoke "$m" 3e-5 || true
done
for seed in 27 37 47; do
    for variant in grpo sft; do
        [[ -e "$root/adaptation/$variant-$b-27-smoke/done.json" ]] || continue
        doctor_check "$variant-$seed" drsi/last_question.sh "$b" "$variant" "$seed" 128 "" "$m" 3e-5 || true
    done
    if [[ -s "$root/adaptation/grpo-$b-$seed/done.json" && -s "$root/adaptation/sft-$b-$seed/done.json" ]]; then
        doctor_check "dev-$seed" drsi/scope.sh "$b" dev "grpo-$b-$seed" "sft-$b-$seed" || true
    fi
done
echo "$(date -u) end"
