#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
export HF_HUB_OFFLINE=1
echo $$ > "$OUT/read-links-$1.pid"
echo "$(date -u) $*"
exec "$PY" -u -m revisit.link_keys run "$1"
