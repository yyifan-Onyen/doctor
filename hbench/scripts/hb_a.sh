#!/usr/bin/env bash
# Stack A variant of hb.sh: python -m hbench.stack_a (gpt-oss role clients wrapped with the GOAL §2.4 parse retry).
# Run the hbench CLI with the doctor project's runtime env (doctor-rsi) from the repository root:
#   bash hbench/scripts/hb.sh run hbench/configs/smoke/maque.qwen3-8b-nothink.yaml
#   bash hbench/scripts/hb.sh selftest | callcount | ping CONFIG | summarize CONFIG
# For long runs, detach it: setsid nohup bash hbench/scripts/hb.sh run CONFIG > LOG 2>&1 < /dev/null &
set -euo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$ROOT")" == /raid ]]
cd "$(dirname "$0")/../.."
mkdir -p "$ROOT/tmp/hbench"
export TMPDIR=$ROOT/tmp/hbench TMP=$ROOT/tmp/hbench TEMP=$ROOT/tmp/hbench
export XDG_CACHE_HOME=$ROOT/cache HF_HOME=$ROOT/cache/hf
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
py=$ROOT/envs/doctor-rsi/bin/python
[[ "$(readlink -f "$py")" == "$ROOT/envs/doctor-rsi/"* ]]
exec "$py" -m hbench.stack_a "$@"
