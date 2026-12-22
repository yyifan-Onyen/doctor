#!/usr/bin/env bash
# One paid (OpenAI API) invocation of the formal phase (GOAL §4.7; authorized by the coordinator 2026-12-02 within the
# US$1,000 total cap, including the pilot):
#
#   bash hbench/scripts/paid_formal.sh {hb|hrsi|maque_batch} BUDGET_USD RUN_DIR -- <arguments>
#
#   hb           -> bash hbench/scripts/hb.sh <arguments>
#   hrsi         -> bash hrsi/scripts/hrsi.sh <arguments> (it must write its records to RUN_DIR/generations.jsonl)
#   maque_batch  -> python -m hbench.maque_batch <arguments> (GPT-5 MAQuE diagnosis via the Batch API)
#
# 1. Under the pilot's lock (<RAID>/runs/hbench/pilot/.budget.lock, shared with hb_paid.sh / hrsi_paid.sh), refuses
#    unless  spent(pilot ledger) + spent(formal ledger) + budgets of still-running paid invocations of both phases
#    + BUDGET_USD <= cap (HBENCH_PAID_CAP_USD, default 1000). Formal ledger: <RAID>/runs/hbench/cost_ledger.jsonl
#    (the pilot total is counted from the pilot ledger instead of being copied as a first line: amendment Am24).
# 2. Records a reservation in <RAID>/runs/hbench/budget_reservations.jsonl.
# 3. Reads OPENAI_API_KEY from the project .env into this process only (never printed or logged), sets
#    HBENCH_ALLOW_REMOTE=1 and HBENCH_REMOTE_BUDGET_USD=BUDGET_USD (in-process hard stop), runs the tool.
# 4. Appends the cumulative paid usage of RUN_DIR (all its records, list or batch price) to the formal ledger.
set -euo pipefail
NO_API=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/hbench/NO_API   # kill switch (user instruction 2026-12-03)
no_api() { [[ -e $NO_API ]] && { echo "refusing: the OpenAI API is disabled by user instruction ($NO_API exists)" >&2; exit 5; }; return 0; }
no_api
umask 077
(($# >= 4)) || { sed -n 2,19p "$0"; exit 2; }
tool=$1 budget=$2 run_dir=$3
shift 3
[[ "${1:-}" == -- ]] && shift
[[ "$tool" =~ ^(hb|hrsi|maque_batch)$ ]] || { echo "bad tool $tool" >&2; exit 2; }
[[ "$budget" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "bad budget $budget" >&2; exit 2; }
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
PILOT=$ROOT/runs/hbench/pilot
LEDGER=$ROOT/runs/hbench/cost_ledger.jsonl
RES=$ROOT/runs/hbench/budget_reservations.jsonl
cap=${HBENCH_PAID_CAP_USD:-1000}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
PY=$ROOT/envs/doctor-rsi/bin/python
[[ "$(readlink -f "$PY")" == "$ROOT/envs/doctor-rsi/"* ]]
case "$(readlink -m "$run_dir")" in "$ROOT"/runs/*) ;; *) echo "RUN_DIR must be under $ROOT/runs" >&2; exit 2 ;; esac
case "$(readlink -m "$run_dir")" in "$PILOT"/*) echo "pilot runs use hb_paid.sh" >&2; exit 2 ;; esac
mkdir -p "$PILOT" "$run_dir"

exec 9>"$PILOT/.budget.lock"
flock 9
decision=$(PYTHONNOUSERSITE=1 "$PY" - "$PILOT/cost_ledger.jsonl" "$LEDGER" "$PILOT/budget_reservations.jsonl" "$RES" "$budget" "$cap" <<'PYEOF'
import json, os, sys
sys.path.insert(0, os.getcwd())
from hbench import cost
pilot_ledger, ledger, pilot_res, res, budget, cap = sys.argv[1:7]
budget, cap = float(budget), float(cap)
spent_pilot = cost.ledger_total(pilot_ledger)
spent_formal = cost.ledger_total(ledger)
active = 0.0
for path in (pilot_res, res):
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            try:
                os.kill(int(r["pid"]), 0)
                active += float(r["budget_usd"])
            except (ProcessLookupError, PermissionError):
                pass
ok = spent_pilot + spent_formal + active + budget <= cap
print(json.dumps({"spent_pilot_usd": spent_pilot, "spent_formal_usd": spent_formal, "active_reservations_usd": round(active, 4),
                  "budget_usd": budget, "cap_usd": cap, "ok": ok}))
PYEOF
)
echo "budget check: $decision"
[[ "$decision" == *'"ok": true'* ]] || { echo "refusing: over the cap" >&2; exit 4; }
printf '{"ts": "%s", "pid": %d, "budget_usd": %s, "run_dir": "%s", "tool": "%s", "argv": "%s"}\n' \
  "$(date -Is)" "$$" "$budget" "$run_dir" "$tool" "$(tr -d '"\\' <<<"$*")" >>"$RES"
flock -u 9

no_api
key=$(sed -n 's/^OPENAI_API_KEY=//p' "$REPO/.env" | head -n 1)
[[ -n "$key" ]] || { echo "OPENAI_API_KEY missing in .env" >&2; exit 2; }
rc=0
case "$tool" in
  hb) OPENAI_API_KEY=$key HBENCH_ALLOW_REMOTE=1 HBENCH_REMOTE_BUDGET_USD=$budget bash hbench/scripts/hb.sh "$@" || rc=$? ;;
  hrsi) OPENAI_API_KEY=$key HBENCH_ALLOW_REMOTE=1 HBENCH_REMOTE_BUDGET_USD=$budget bash hrsi/scripts/hrsi.sh "$@" || rc=$? ;;
  maque_batch) OPENAI_API_KEY=$key HBENCH_ALLOW_REMOTE=1 HBENCH_REMOTE_BUDGET_USD=$budget \
      ROOT=$ROOT bash -c 'export TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache HF_HOME=$ROOT/cache/hf PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; exec "$0" -m hbench.maque_batch "$@"' "$PY" "$@" || rc=$? ;;
esac
unset key
if [[ -d "$run_dir" ]]; then
  bash hbench/scripts/hb.sh cost "$run_dir" --ledger "$LEDGER" --label "$(basename "$run_dir")" --note "rc=$rc tool=$tool" |
    tail -n 1
fi
exit "$rc"
