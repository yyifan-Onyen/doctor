#!/usr/bin/env bash
# A single closed evaluation, under the original size-specific registry.
set -euo pipefail
b=$1
source revisit/device.sh "$b"
[[ "$b" == 4 || "$b" == 8 ]]
test "$(findmnt -n -o TARGET -T "$R")" = /raid
df -h "$R"
# Check the two development stages that immediately precede the lock
# when invoked from the current fourth-scope run. Earlier transfer jobs
# can be replaced by the corrected collector during ppo-assess.
if [[ -s "$OUT/fourth-scope-$b.log" ]]; then
    for name in ppo-assess full-analysis;do
        grep -q "finished $name$" "$OUT/fourth-scope-$b.log" || {
            echo "Review pending development job $name"
            exit 1
        }
    done
fi
echo "$(date -u) lock $b pid $$"
CUDA_VISIBLE_DEVICES="" "$PY" -u -m revisit.seal lock "$b"
echo "$(date -u) sealed $b"
exec bash drsi/scope.sh "$b" sealed

