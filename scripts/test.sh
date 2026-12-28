#!/usr/bin/env bash
# The frozen test plan, in order of importance. Refuses to start unless the method files match the freeze record.
#   setsid nohup bash scripts/test.sh > LOG 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --quiet -c docs/exps/FROZEN.sha256 || { echo "method files differ from the freeze record" >&2; exit 2; }
MAIN=vanilla,protocol,cot,refine,mgate,a_act   # a_act is the checklist control: a step is done once the clinician has covered it
bash scripts/round.sh test ocd test 0 $MAIN $MAIN            # main comparison, seed 0
bash scripts/round.sh test ocd test 1 $MAIN $MAIN            # main comparison, seed 1
bash scripts/round.sh test ocd test 0 - a_self,a_nogate,a_nocheck,a_noevent,a_noverify   # ablations, 8B
bash scripts/round.sh test panic test 0 protocol,cot,refine,mgate protocol,cot,refine,mgate   # second disorder
