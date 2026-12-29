#!/usr/bin/env bash
# Build figures and the paper. Usage: ./compile.sh [--figures]
#   --figures  also rebuild the two diagrams from figures/src/
set -euo pipefail
cd "$(dirname "$0")"
T="${TECTONIC:-$HOME/.local/bin/tectonic}"
PY="${PYTHON:-/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python}"
"$PY" -B scripts/make_course_appendix.py
if [[ "${1:-}" == "--figures" ]]; then
  for f in teaser method; do (cd figures/src && "$T" -X compile --outdir .. "$f.tex"); done
fi
"$T" -X compile MGate.tex 2>&1 | grep -E "error|undefined|Overfull|Writing" || true
