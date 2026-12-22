#!/usr/bin/env bash
# 2026-12-02 smoke follow-up: thinking-on doctors with the models' recommended sampling instead of greedy decoding
# (greedy thinking looped until max_tokens on some MAQuE turns in hbench/scripts/smoke.sh), plus a grade-only
# re-judge of existing generations to exercise --generations-from. Detached use:
#   setsid nohup bash hbench/scripts/smoke_followup.sh > <RAID>/tmp/hbench-logs/smoke-followup.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../.."
RUNS=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/hbench
for cfg in maque.qwen3-8b-think-sampled maque.doctor-r1-sampled \
           healthbench.qwen3-8b-think-sampled healthbench.doctor-r1-sampled; do
  echo "=== $(date -Is) $cfg"
  bash hbench/scripts/hb.sh run "hbench/configs/smoke/$cfg.yaml" || echo "=== $cfg exited with $?"
done
echo "=== $(date -Is) regrade healthbench doctor-r1 (grade stage only, no doctor endpoint in the config)"
bash hbench/scripts/hb.sh run hbench/configs/healthbench.base.yaml hbench/configs/healthbench.grader-local.yaml \
  --stage grade --generations-from "$RUNS/smoke-healthbench-doctor-r1" --set run_name=smoke-regrade-healthbench-doctor-r1 \
  || echo "=== regrade healthbench exited with $?"
echo "=== $(date -Is) regrade maque qwen3-8b-nothink (grade stage only)"
bash hbench/scripts/hb.sh run hbench/configs/maque.base.yaml hbench/configs/maque.judges-local.yaml \
  --stage grade --generations-from "$RUNS/smoke-maque-qwen3-8b-nothink" --set run_name=smoke-regrade-maque-qwen3-8b-nothink \
  || echo "=== regrade maque exited with $?"
echo "=== $(date -Is) all done"
