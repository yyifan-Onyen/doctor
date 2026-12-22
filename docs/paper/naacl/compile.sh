#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$PAPER_DIR"
exec tectonic -X compile --keep-logs "$@" Doctor_RSI.tex
