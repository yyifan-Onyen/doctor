#!/usr/bin/env bash
# Run the hrsi CLI with the doctor project's runtime env (doctor-rsi) from the repository root:
#   bash hrsi/scripts/hrsi.sh selftest | run CONFIG... --seed S --name NAME | eval ... | compare A B
# Long runs: setsid nohup bash hrsi/scripts/hrsi.sh run ... > LOG 2>&1 < /dev/null &   (no tmux windows)
set -euo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$ROOT")" == /raid ]]
cd "$(dirname "$0")/../.."
mkdir -p "$ROOT/tmp/hrsi"
export TMPDIR=$ROOT/tmp/hrsi TMP=$ROOT/tmp/hrsi TEMP=$ROOT/tmp/hrsi
export XDG_CACHE_HOME=$ROOT/cache HF_HOME=$ROOT/cache/hf
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
py=$ROOT/envs/doctor-rsi/bin/python
[[ "$(readlink -f "$py")" == "$ROOT/envs/doctor-rsi/"* ]]
exec "$py" -m hrsi "$@"
