#!/usr/bin/env bash
# Run the RQ2 analysis CLI (python -m hrsi.rq2) with the doctor project's runtime env (doctor-rsi), local endpoints only:
#   bash hrsi/rq2/rq2.sh status | asi | read | jbeh | style | jobs f|h | analyze | export-validation | selftest
# Temporary files go to <RAID>/runs/hrsi/rq2/tmp; OPENAI_API_KEY is unset (runs/hbench/NO_API is honoured by the CLI).
set -euo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$ROOT")" == /raid ]]
cd "$(dirname "$0")/../.."
unset OPENAI_API_KEY HBENCH_ALLOW_REMOTE
mkdir -p "$ROOT/runs/hrsi/rq2/tmp"
export TMPDIR=$ROOT/runs/hrsi/rq2/tmp TMP=$ROOT/runs/hrsi/rq2/tmp TEMP=$ROOT/runs/hrsi/rq2/tmp
export XDG_CACHE_HOME=$ROOT/cache HF_HOME=$ROOT/cache/hf HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
py=$ROOT/envs/doctor-rsi/bin/python
[[ "$(readlink -f "$py")" == "$ROOT/envs/doctor-rsi/"* ]]
exec "$py" -m hrsi.rq2 "$@"
