"""Pilot decision D3 (GOAL §4.1): which prompt Doctor-R1 uses on each benchmark. Read-only on its inputs.

Since the API stop of 2026-12-03 (amendment Am38) both arms are evaluated under stack A (gpt-oss-120b in every role,
hbench/stack_a.py) on the calibration sets, with the same Doctor-R1 settings (pilot doctor.r1.yaml: sampling seed 0,
max_tokens 8192), so only the prompt differs:

  python -m hrsi.pilot_d3 maque        # d3/mq-r1-off.A (official prompt) vs d3/mq-r1-policy.A (adapted training prompt)
  python -m hrsi.pilot_d3 healthbench  # d3/hb-r1-off.A (P1 hb-r1 replies) vs d3/hb-r1-policy.A, stack-A grader

Rule (GOAL §4.1 with the stack-A primary reader in place of GPT-5 / GPT-4.1): MAQuE accuracy read by gpt-oss-120b;
when the two differ by less than 2 points, the higher coverage. HealthBench: the stack-A score. Ties keep the
official prompt. Writes runs/hrsi/pilot/d3/d3_<bench>.json with the overlay file the test configs add for row 3
(none = official).
"""
from __future__ import annotations

import json
import sys

from hbench import core

OUT = core.RAID / "runs" / "hrsi" / "pilot" / "d3"
RUNS = {"maque": (OUT / "mq-r1-off.A", OUT / "mq-r1-policy.A"), "healthbench": (OUT / "hb-r1-off.A", OUT / "hb-r1-policy.A")}
OVERLAY = {"maque": "hbench/configs/test/harness.maque-r1-policy.yaml", "healthbench": "hbench/configs/test/harness.hb-r1-policy.yaml"}


def n_ok(run) -> int:
    return sum(1 for r in core.latest_records(run / "grades.jsonl").values() if r.get("status") == "ok")


def decide(bench: str) -> dict:
    off_run, pol_run = RUNS[bench]
    off = json.loads((off_run / "summary.json").read_text())
    pol = json.loads((pol_run / "summary.json").read_text())
    if bench == "maque":
        a = {"official": off["scores"]["task_success"]["accuracy"], "training": pol["scores"]["task_success"]["accuracy"]}
        c = {"official": off["scores"]["info_quality"]["coverage"], "training": pol["scores"]["info_quality"]["coverage"]}
        diff = 100 * (a["training"] - a["official"])
        if abs(diff) >= 2:
            pick, why = ("training" if diff > 0 else "official"), f"gpt-oss-120b accuracy differs by {diff:+.1f} points"
        else:
            cd = 100 * (c["training"] - c["official"])
            pick, why = ("training" if cd > 0 else "official"), f"accuracy within 2 points ({diff:+.1f}); coverage {cd:+.1f} points"
        values = {"accuracy": a, "coverage": c}
    else:
        s = {"official": off["score"], "training": pol["score"]}
        diff = 100 * (s["training"] - s["official"])
        pick, why = ("training" if diff > 0 else "official"), f"stack-A score differs by {diff:+.1f} points"
        values = {"score": s}
    return {"bench": bench, "decided_at": core.now_iso(), "stack": "A", "runs": {"official": str(off_run), "training": str(pol_run)},
            "n_graded": {"official": n_ok(off_run), "training": n_ok(pol_run)}, "values": values, "pick": pick, "why": why,
            "row3_overlay": OVERLAY[bench] if pick == "training" else None}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in RUNS:
        raise SystemExit(__doc__)
    res = decide(argv[0])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"d3_{argv[0]}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
