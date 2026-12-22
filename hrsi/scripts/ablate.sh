#!/usr/bin/env bash
# Run the harness-RSI ablations (python -m hrsi.ablate; GOAL §4.6, Am40 item 6) with the doctor project's runtime env
# (doctor-rsi) from the repository root, like hrsi/scripts/hrsi.sh:
#   bash hrsi/scripts/ablate.sh selftest | check CONFIG... --seed S --name N | run CONFIG... --seed S --name N
#                               | replicate RUN_DIR | classify RUN_DIR | status
# Long runs are started by <RAID>/runs/hrsi/phase4_abl.sh (detached, no tmux). No OpenAI API: the key is never passed.
set -euo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
[[ "$(findmnt -n -o TARGET -T "$ROOT")" == /raid ]]
cd "$(dirname "$0")/../.."
mkdir -p "$ROOT/tmp/hrsi"
unset OPENAI_API_KEY HBENCH_ALLOW_REMOTE
export TMPDIR=$ROOT/tmp/hrsi TMP=$ROOT/tmp/hrsi TEMP=$ROOT/tmp/hrsi
export XDG_CACHE_HOME=$ROOT/cache HF_HOME=$ROOT/cache/hf
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TQDM_DISABLE=1
py=$ROOT/envs/doctor-rsi/bin/python
[[ "$(readlink -f "$py")" == "$ROOT/envs/doctor-rsi/"* ]]
exec "$py" -m hrsi.ablate "$@"
