#!/usr/bin/env bash
# hrsi copy of hbench/scripts/hb_paid.sh: one paid (OpenAI API) hrsi invocation under the same pilot cap, lock,
# reservations and ledger (authorized 2026-12-02: pilot only, US$100 in total, list prices). Used for the P2 stack-O
# dialogues (gpt-4o-mini patient); the hrsi command must write its rollout records to RUN_DIR/generations.jsonl so
# that `hb.sh cost RUN_DIR` counts every paid call.
#
#   bash hrsi/scripts/hrsi_paid.sh BUDGET_USD RUN_DIR -- <hrsi.sh arguments>
#
# 1. Under a lock, refuses unless  ledger spent + budgets of still-running paid invocations + BUDGET_USD <= cap
#    (HBENCH_PAID_CAP_USD, default 100). The ledger is <RAID>/runs/hbench/pilot/cost_ledger.jsonl.
# 2. Records a reservation (this wrapper's pid, BUDGET_USD, RUN_DIR) in budget_reservations.jsonl.
# 3. Reads OPENAI_API_KEY from the project .env into this process's environment only (never printed or logged),
#    sets HBENCH_ALLOW_REMOTE=1 and HBENCH_REMOTE_BUDGET_USD=BUDGET_USD (hbench's in-process hard stop), runs hrsi.sh.
# 4. Appends the cumulative paid usage of RUN_DIR (all its records, at list price) to the ledger.
set -euo pipefail
NO_API=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/hbench/NO_API   # kill switch (user instruction 2026-12-03)
no_api() { [[ -e $NO_API ]] && { echo "refusing: the OpenAI API is disabled by user instruction ($NO_API exists)" >&2; exit 5; }; return 0; }
no_api
umask 077
(($# >= 3)) || { sed -n 2,13p "$0"; exit 2; }
budget=$1 run_dir=$2
shift 2
[[ "${1:-}" == -- ]] && shift
[[ "$budget" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "bad budget $budget" >&2; exit 2; }
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
PILOT=$ROOT/runs/hbench/pilot
LEDGER=$PILOT/cost_ledger.jsonl
RES=$PILOT/budget_reservations.jsonl
cap=${HBENCH_PAID_CAP_USD:-100}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
PY=$ROOT/envs/doctor-rsi/bin/python
[[ "$(readlink -f "$PY")" == "$ROOT/envs/doctor-rsi/"* ]]
mkdir -p "$PILOT"
case "$(readlink -f "$run_dir")" in "$PILOT"/*) ;; *) echo "RUN_DIR must be under $PILOT" >&2; exit 2 ;; esac

exec 9>"$PILOT/.budget.lock"
flock 9
decision=$(PYTHONNOUSERSITE=1 "$PY" - "$LEDGER" "$RES" "$budget" "$cap" <<'EOF'
import json, os, sys
sys.path.insert(0, os.getcwd())
from hbench import cost
ledger, res, budget, cap = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
spent = cost.ledger_total(ledger)
active = 0.0
if os.path.exists(res):
    for line in open(res):
        r = json.loads(line)
        try:
            os.kill(int(r["pid"]), 0)
            active += float(r["budget_usd"])
        except (ProcessLookupError, PermissionError):
            pass
ok = spent + active + budget <= cap
print(json.dumps({"spent_usd": spent, "active_reservations_usd": active, "budget_usd": budget, "cap_usd": cap, "ok": ok}))
EOF
)
echo "budget check: $decision"
[[ "$decision" == *'"ok": true'* ]] || { echo "refusing: over the cap" >&2; exit 4; }
printf '{"ts": "%s", "pid": %d, "budget_usd": %s, "run_dir": "%s", "argv": "%s"}\n' \
  "$(date -Is)" "$$" "$budget" "$run_dir" "$(tr -d '"\\' <<<"$*")" >>"$RES"
flock -u 9

no_api
key=$(sed -n 's/^OPENAI_API_KEY=//p' "$REPO/.env" | head -n 1)
[[ -n "$key" ]] || { echo "OPENAI_API_KEY missing in .env" >&2; exit 2; }
rc=0
OPENAI_API_KEY=$key HBENCH_ALLOW_REMOTE=1 HBENCH_REMOTE_BUDGET_USD=$budget bash hrsi/scripts/hrsi.sh "$@" || rc=$?
unset key
if [[ -d "$run_dir" ]]; then
  bash hbench/scripts/hb.sh cost "$run_dir" --ledger "$LEDGER" --label "$(basename "$run_dir")" --note "rc=$rc" |
    tail -n 1
fi
exit "$rc"
