#!/usr/bin/env bash
# 2026-12-02 smoke tests, run one after another so that wall times do not overlap:
# MAQuE (first 10 cases) and HealthBench (20 examples, simple-evals sampling) x three doctors
# (Qwen3-8B thinking off / on, Doctor-R1), local Qwen3-14B (thinking off) as patient, diagnosis model and judges.
# Needs the three servers of hbench/configs/endpoints.local.yaml. Detached use:
#   setsid nohup bash hbench/scripts/smoke.sh > <RAID>/tmp/hbench-logs/smoke.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../.."
for cfg in maque.qwen3-8b-nothink maque.qwen3-8b-think maque.doctor-r1 \
           healthbench.qwen3-8b-nothink healthbench.qwen3-8b-think healthbench.doctor-r1; do
  echo "=== $(date -Is) $cfg"
  bash hbench/scripts/hb.sh run "hbench/configs/smoke/$cfg.yaml" || echo "=== $cfg exited with $?"
done
echo "=== $(date -Is) all done"
