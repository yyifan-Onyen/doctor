#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source drsi/env.sh
exec "$DRSI_PY" -m drsi.launch
