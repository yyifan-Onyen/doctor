#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh "$1"
exec "$PY" -u -m drsi.sft_recovery "$@"
