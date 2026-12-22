#!/usr/bin/env bash
# Run the learning baselines (python -m hrsi.baselines: er | gepa | ace | budget) with the doctor-rsi env from the
# repository root, like hrsi.sh. No API key is ever exported here (stack L is local); TIKTOKEN_CACHE_DIR holds the
# encoding the vendored ACE code counts tokens with.
set -euo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$ROOT")" == /raid ]]
cd "$(dirname "$0")/../.."
mkdir -p "$ROOT/tmp/hrsi"
export TMPDIR=$ROOT/tmp/hrsi TMP=$ROOT/tmp/hrsi TEMP=$ROOT/tmp/hrsi
export XDG_CACHE_HOME=$ROOT/cache HF_HOME=$ROOT/cache/hf TIKTOKEN_CACHE_DIR=$ROOT/cache/tiktoken
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
unset OPENAI_API_KEY HBENCH_ALLOW_REMOTE
py=$ROOT/envs/doctor-rsi/bin/python
[[ "$(readlink -f "$py")" == "$ROOT/envs/doctor-rsi/"* ]]
exec "$py" -m hrsi.baselines "$@"
