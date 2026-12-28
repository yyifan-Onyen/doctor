#!/usr/bin/env bash
# The frozen test plan, one block at a time, in this order (fixed before any test run):
#   main0      OCD, 64 patients, seed 0, six systems, both backbones
#   panic      panic disorder, 36 patients, seed 0
#   ablation   OCD, seed 0: Protocol with thinking on (both backbones), five ablations (Qwen3-8B)
#   main1      OCD, seed 1, as main0
# Usage: [PART=play|judge] bash scripts/test.sh BLOCK
# Refuses to start unless the method files match the freeze record.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --quiet -c docs/exps/FROZEN.sha256 || { echo "method files differ from the freeze record" >&2; exit 2; }
MAIN=vanilla,protocol,cot,refine,mgate,a_act   # a_act is the checklist control: a step is done once the clinician has covered it
case $1 in
  main0)    bash scripts/round.sh test ocd test 0 $MAIN $MAIN 72 ;;
  main1)    bash scripts/round.sh test ocd test 1 $MAIN $MAIN 72 ;;
  panic)    bash scripts/round.sh test panic test 0 protocol,cot,refine,mgate protocol,cot,refine,mgate 72 ;;
  ablation) bash scripts/round.sh test ocd test 0 think think,a_self,a_nogate,a_nocheck,a_noevent,a_noverify 96 ;;
  *) echo "unknown block $1" >&2; exit 1 ;;
esac
