#!/usr/bin/env bash
# Pilot 2026-12-02 (docs/exps/2026-12-02_pilot.md). Runs hbench on the hbench-split-v1 pilot sample (100 MAQuE
# cases, 200 HealthBench examples) for the systems below; every run directory is <RAID>/runs/hbench/pilot/<name>.
#
#   bash hbench/scripts/pilot.sh PHASE        # PHASE: mq-official | hb-local | hb-gpt41 | mq-regrade | mq-local | all
#
# Launch detached (no tmux):  setsid nohup bash hbench/scripts/pilot.sh all > <RAID>/tmp/hbench-logs/pilot-all.log 2>&1 < /dev/null &
# Paid phases go through hb_paid.sh (ledger + reservation check against the US$100 pilot cap, per-process budget).
#
# Systems (all doctors: thinking on, Qwen3 thinking-mode sampling T 0.6 / top_p 0.95 / top_k 20, max_tokens 8192,
# per-request seeds from seed 0; Doctor-R1 sensitivity row r1-t0: temperature 0, local judges only):
#   q8b     Qwen3-8B, official prompt          q8b-hw  Qwen3-8B, handwritten prompt v1 (hbench/prompts/)
#   r1      Doctor-R1, official prompt         r1-t0   Doctor-R1, official prompt, temperature 0
set -uo pipefail
umask 077
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
P=$ROOT/runs/hbench/pilot
C=hbench/configs
cd "$(dirname "$0")/../.."
mkdir -p "$P"
MQ_OFFICIAL_BUDGET=${MQ_OFFICIAL_BUDGET:-8}   # USD per system (expected ~2)
HB_GPT41_BUDGET=${HB_GPT41_BUDGET:-10}        # USD per system at batch price (expected ~4.5)

log() { echo "[$(date -Is)] $*"; }

doctor_cfg() {  # SYSTEM BENCH -> config files for the doctor role
  case "$1" in
    q8b) echo "$C/pilot/doctor.q8b.yaml" ;;
    q8b-hw) if [[ "$2" == maque ]]; then echo "$C/pilot/doctor.q8b.yaml $C/pilot/harness.maque-hw.yaml"
            else echo "$C/pilot/doctor.q8b.yaml $C/pilot/harness.hb-hw.yaml"; fi ;;
    r1) echo "$C/pilot/doctor.r1.yaml" ;;
    r1-t0) echo "$C/pilot/doctor.r1-t0.yaml" ;;
    *) echo "unknown system $1" >&2; return 2 ;;
  esac
}

run_local() {  # NAME -- hb.sh run args
  local name=$1; shift; [[ "$1" == -- ]] && shift
  log "start $name"
  bash hbench/scripts/hb.sh run "$@" --set "run_name=pilot-$name" --set "output_dir=$P/$name" >>"$P/$name.console.log" 2>&1
  log "end $name rc=$?"
}

run_paid() {  # BUDGET NAME -- hb.sh run args
  local budget=$1 name=$2; shift 2; [[ "$1" == -- ]] && shift
  log "start $name (paid, budget $budget USD)"
  bash hbench/scripts/hb_paid.sh "$budget" "$P/$name" -- run "$@" --set "run_name=pilot-$name" --set "output_dir=$P/$name" \
    >>"$P/$name.console.log" 2>&1
  log "end $name rc=$?"
}

mq_official() {
  for s in q8b q8b-hw r1; do
    # shellcheck disable=SC2046
    run_paid "$MQ_OFFICIAL_BUDGET" "mq-off-$s" -- $C/pilot/maque.pilot.yaml $C/maque.judges-official.yaml $(doctor_cfg $s maque) &
    sleep 5
  done
  wait
}

hb_local() {
  for s in q8b q8b-hw r1 r1-t0; do
    # shellcheck disable=SC2046
    run_local "hb-$s" -- $C/pilot/healthbench.pilot.yaml $C/healthbench.grader-local.yaml $(doctor_cfg $s healthbench) &
  done
  wait
}

hb_gpt41() {  # one after another: the org's batch queue holds ~1.35M gpt-4.1 tokens at a time
  for s in q8b q8b-hw r1; do
    run_paid "$HB_GPT41_BUDGET" "hb-$s.gpt41" -- $C/pilot/healthbench.pilot.yaml $C/pilot/healthbench.grader-gpt41-batch.yaml \
      --stage grade --generations-from "$P/hb-$s"
  done
}

mq_regrade() {
  for s in q8b q8b-hw r1; do
    run_local "mq-off-$s.rj-loc" -- $C/pilot/maque.pilot.yaml $C/maque.judges-local.yaml --stage grade --generations-from "$P/mq-off-$s" &
  done
  wait
}

mq_local() {
  for s in q8b q8b-hw r1 r1-t0; do
    # shellcheck disable=SC2046
    run_local "mq-loc-$s" -- $C/pilot/maque.pilot.yaml $C/maque.judges-local.yaml $(doctor_cfg $s maque) &
  done
  wait
}

case "${1:-}" in
  mq-official) mq_official ;;
  hb-local) hb_local ;;
  hb-gpt41) hb_gpt41 ;;
  mq-regrade) mq_regrade ;;
  mq-local) mq_local ;;
  all)  # HealthBench generation first (short), then the gpt-4.1 batches wait at OpenAI while MAQuE runs
    log "pilot: all phases"
    hb_local
    hb_gpt41 & pid_hb=$!
    mq_official
    mq_regrade & pid_rg=$!
    mq_local
    wait "$pid_rg" "$pid_hb"
    log "pilot: all phases done"
    ;;
  *) sed -n 2,16p "$0"; exit 2 ;;
esac
