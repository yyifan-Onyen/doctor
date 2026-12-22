#!/usr/bin/env bash
# Test procedure of one frozen learning run (GOAL §4.3 rows 5-9; amendment Am33), sealed:
#
#   bash hrsi/scripts/test_row.sh LABEL RUN_DIR BENCH TEST_SEED DOCTOR_CFG STACK SET
#
#   LABEL       output folder name: <RAID>/runs/hbench/test/learn/LABEL
#   RUN_DIR     a run directory with frozen.json (harness RSI, GEPA, ACE or experience retrieval)
#   BENCH       maque | healthbench
#   TEST_SEED   1, 2 or 3 (per-rollout seeds item_seed(TEST_SEED, "test", item))
#   DOCTOR_CFG  hbench/configs/stack_L/doctor.yaml (Qwen3-8B) or hbench/configs/stack_L/doctor.doctor-r1.yaml
#   STACK       A (gpt-oss-120b in every role, with the parse retry of hbench/stack_a.py) or O (official: gpt-4o-mini
#               patient and judges, gpt-oss-120b reader; GPT-4.1 Batch grader; paid, refused while runs/hbench/NO_API
#               exists: API stop 2026-12-03, amendment Am38)
#   SET         MAQuE: ignored (Test-ID and Test-X). HealthBench: full (Test-Main + Test-Hard) or reduced
#               (Test-Main-500 + Test-Hard)
#
# MAQuE: per split, (1) dialogues of the frozen harness with the stack's patient (python -m hrsi testgen; paid under O
# through hbench/scripts/paid_formal.sh), (2) hbench grade stage on the exported dialogues (reader + judges), --seal.
# HealthBench: per split, (1) replies of the frozen harness (local; shared by the O and A gradings), (2) hbench grade
# stage (GPT-4.1 Batch under O via paid_formal.sh; gpt-oss-120b under A via hbench/scripts/hb_a.sh), --seal.
# Stack-A HealthBench grading uses the grader reasoning effort chosen by D7 (runs/hrsi/pilot/d7.json; low before D7).
# Steps already finished are skipped (a stage counts as finished once stages.jsonl records it with no failed record);
# unfinished ones resume. Exit code 0 only when every step of this call finished.
set -uo pipefail
(($# == 7)) || { sed -n 2,24p "$0"; exit 2; }
label=$1 run=$2 bench=$3 seed=$4 doc=$5 stack=$6 set=$7
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
OUT=$ROOT/runs/hbench/test/learn/$label
T=hbench/configs/test O=hbench/configs/stack_O A=hbench/configs/stack_A
PY=$ROOT/envs/doctor-rsi/bin/python
[[ -f $run/frozen.json ]] || { echo "$run has no frozen.json" >&2; exit 2; }
[[ $bench =~ ^(maque|healthbench)$ && $seed =~ ^[123]$ && $stack =~ ^[OA]$ && -f $doc ]] || { echo "bad arguments" >&2; exit 2; }
[[ $label =~ ^[a-z0-9][a-z0-9._-]*$ ]] || { echo "bad label" >&2; exit 2; }
log() { echo "[$(date -Is)] test_row $label $*"; }

# finished DIR STAGE: stages.jsonl records STAGE and no record of the stage's output failed
finished() {
  [[ -f $1/stages.jsonl ]] || return 1
  PYTHONNOUSERSITE=1 "$PY" - "$1" "$2" <<'PYEOF'
import json, sys
d, stage = sys.argv[1], sys.argv[2]
recs = [json.loads(l) for l in open(f"{d}/stages.jsonl") if l.strip()]
ok = any(r.get("stage") in (stage, "all") and not any((s or {}).get("failed", 0) for s in (r.get("stats") or {}).values()) for r in recs)
sys.exit(0 if ok else 1)
PYEOF
}
gen_done() { [[ -f $1/export/generations.jsonl && -f $1/testgen.done ]]; }

testgen() {  # testgen DIR SPLIT PAID STACK_FILES...
  local d=$1 split=$2 paid=$3; shift 3
  gen_done "$d" && return 0
  mkdir -p "$d"
  local args=(testgen --bench "$bench" --run "$run" --split "$split" --seed "$seed" --stack "$@" --out-dir "$d"
              --concurrency "${TESTGEN_CONCURRENCY:-48}")
  if [[ $paid == 0 ]]; then
    bash hrsi/scripts/hrsi.sh "${args[@]}" >> "$d/testgen.log" 2>&1
  else
    bash hbench/scripts/paid_formal.sh hrsi "$paid" "$d/rollouts" -- "${args[@]}" >> "$d/testgen.log" 2>&1
  fi || { log "testgen $d failed"; return 1; }
  date -Is > "$d/testgen.done"
}

grade() {  # grade DIR GEN_EXPORT RUNNAME MODE(paid budget | A) CONFIGS...
  local d=$1 src=$2 name=$3 mode=$4; shift 4
  finished "$d" grade && return 0
  local args=(run "$@" --stage grade --generations-from "$src" --set run_name="$name" --set output_dir="$d" --seal)
  if [[ $mode == A ]]; then
    bash hbench/scripts/hb_a.sh "${args[@]}" >> "$d.log" 2>&1
  else
    bash hbench/scripts/paid_formal.sh hb "$mode" "$d" -- "${args[@]}" >> "$d.log" 2>&1
  fi
  finished "$d" grade || { log "grade $d failed"; return 1; }
}

rc=0
mkdir -p "$OUT"
[[ -f $OUT/run.json ]] || "$PY" -c 'import json,sys; fz=json.load(open(sys.argv[1]+"/frozen.json")); print(json.dumps({"run": sys.argv[1], "frozen": fz, "bench": sys.argv[2], "test_seed": int(sys.argv[3]), "doctor_cfg": sys.argv[4]}, indent=2))' \
  "$run" "$bench" "$seed" "$doc" > "$OUT/run.json"
if [[ $bench == maque ]]; then
  for split in id x; do
    d=$OUT/mq-$split-$stack
    if [[ $stack == O ]]; then
      testgen "$d" "$split" 4 "$O/maque.yaml" "$doc" &&
        grade "$d/grade" "$d/export" "learn-$label-mq-$split-O" 3 "$T/maque.test-$split.yaml" "$O/maque.yaml" || rc=1
    else
      testgen "$d" "$split" 0 "$A/maque.yaml" "$doc" &&
        grade "$d/grade" "$d/export" "learn-$label-mq-$split-A" A "$T/maque.test-$split.yaml" "$A/maque.yaml" || rc=1
    fi
  done
else
  main=main; [[ $set == reduced ]] && main=main500
  [[ $set =~ ^(full|reduced)$ ]] || { echo "SET must be full or reduced" >&2; exit 2; }
  # stack-A grader reasoning effort: D7's choice (runs/hrsi/pilot/d7.json), low until D7 is decided
  effort=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["grader_reasoning_effort"])' "$ROOT/runs/hrsi/pilot/d7.json" 2>/dev/null || echo low)
  for split in $main hard; do
    d=$OUT/hb-$split
    testgen "$d" "$split" 0 "$doc" || { rc=1; continue; }
    if [[ $stack == O ]]; then
      grade "$d/grade-O" "$d/export" "learn-$label-hb-$split-O" 30 "$T/healthbench.test-$split.yaml" "$O/healthbench.yaml" || rc=1
    else
      grade "$d/grade-A" "$d/export" "learn-$label-hb-$split-A" A "$T/healthbench.test-$split.yaml" "$A/healthbench.yaml" \
        --set roles.grader.extra_body.reasoning_effort="$effort" || rc=1
    fi
  done
fi
log "stack $stack: rc $rc"
exit $rc
