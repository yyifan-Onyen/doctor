#!/usr/bin/env bash
# Finite development block. No generation on the held-out set is permitted here.
set -euo pipefail
source revisit/device.sh "$1"
b=$1
root="$R/runs/scope27"
echo $$ > "$OUT/third-scope-$b.pid"
prior=$(cat "$OUT/second-scope-$b.pid")
while [[ -e /proc/$prior ]];do sleep 3;done
[[ -s "$root/entry.json" ]] || { echo "No shortcut clearance";exit 2; }
export VLLM_USE_V2_MODEL_RUNNER=0
function doctor_investigate {
    local name=$1
    shift
    local log="$root/logs/$b-$name-$(date -u +%s).log"
    echo "$(date -u) $name $* $log"
    if "$@" > "$log" 2>&1;then
        echo "$(date -u) finished $name"
    else
        echo "$(date -u) NEEDS REVIEW $name"
    fi
}
doctor_investigate linked bash drsi/scope.sh "$b" probe orbit robust open
if [[ "$b" == 4 ]];then width=16;reader=oss120;else width=8;reader=mistral;fi
for t in 27 37 47;do
    for arm in fused target;do
        for variant in grpo sft;do
            n=$width
            if [[ "$arm" == fused || "$variant" == sft ]];then n=$((width*2));fi
            doctor_investigate "$variant-$arm-$t" bash drsi/binary_scope.sh "$b" "$variant" "$t" 128 "$arm" "$n" 3e-5
        done
    done
    doctor_investigate "result-$t" bash drsi/scope.sh "$b" probe duel
done
doctor_investigate comparisons "$PY" -u -m revisit.measure "$b"
doctor_investigate combinations "$PY" -u -c "from revisit.orbit import report; report($b, 'dev')"
jobs=(calibration source)
if [[ -f "$root/columns/4/dev/final-cue-0.jsonl" && -f "$root/columns/8/dev/final-cue-0.jsonl" ]];then
    jobs+=(review)
fi
doctor_investigate "review-$reader" "$PY" -u -m drsi.interview_panel "$reader" dev "${jobs[@]}"
echo "$(date -u) completed"
