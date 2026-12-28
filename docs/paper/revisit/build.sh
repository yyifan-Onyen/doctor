#!/usr/bin/env bash
set -euo pipefail
source revisit/device.sh 4
export CUDA_VISIBLE_DEVICES=""
target="$OUT/typeset"
mkdir -p "$target"
cd docs/paper/revisit
tectonic -X compile --only-cached --keep-logs --outdir "$target" paper.tex
cp "$target/paper.pdf" LastQuestion.pdf
pdfinfo LastQuestion.pdf | grep -E 'Pages|Page size'
