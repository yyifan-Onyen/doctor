"""Pilot decision D7 (GOAL §4.1): is stack A (gpt-oss-120b in every role) usable?

  python -m hrsi.pilot_d7

Inputs (runs/hbench/test/phase1.sh, lane oss):
- HealthBench meta-evaluation of the gpt-oss-120b grader: runs/hrsi/pilot/meta/gpt-oss-120b-low.score.json, and
  gpt-oss-120b-medium.score.json when low missed the bar;
- MAQuE calibration dialogues with the gpt-oss-120b patient (stack_A/maque.yaml through hbench.stack_a, Qwen3-8B doctor,
  official prompt): runs/hbench/pilot/d7-mq-stackA-q8b. A patient format error is a first answer that fails the
  stack-A format check (hbench/stack_a.valid): emotion level not an integer 1-5, or an information selection with no
  item copied exactly from the list. It shows as a "|a-retry1" call after the first call of that purpose.
Rule: MF1 >= 0.65 (reasoning low; else medium) and patient format errors < 2%. Otherwise stack-A HealthBench analyses
are labelled exploratory. Writes runs/hrsi/pilot/d7.json.
"""
from __future__ import annotations

import json
import sys

from hbench import core

META = core.RAID / "runs" / "hrsi" / "pilot" / "meta"
PATIENT_RUN = core.RAID / "runs" / "hbench" / "pilot" / "d7-mq-stackA-q8b"
OUT = core.RAID / "runs" / "hrsi" / "pilot" / "d7.json"
PURPOSES = ("get_new_emotion_score", "select_info")


def patient_errors(run_dir=PATIENT_RUN) -> dict:
    first = {p: 0 for p in PURPOSES}
    bad = {p: 0 for p in PURPOSES}
    for r in core.latest_records(run_dir / "generations.jsonl").values():
        for c in r.get("calls") or []:
            if c.get("role") != "patient":
                continue
            purpose = str(c.get("purpose") or "")
            base, _, tail = purpose.partition("|")
            if base not in first:
                continue
            if not tail:
                first[base] += 1
            elif tail == "a-retry1":
                bad[base] += 1
    n, e = sum(first.values()), sum(bad.values())
    return {"first_calls": first, "first_answer_format_errors": bad, "rate": e / n if n else None, "n_cases": len(core.latest_records(run_dir / "generations.jsonl"))}


def decide() -> dict:
    mf1 = {}
    for effort in ("low", "medium"):
        p = META / f"gpt-oss-120b-{effort}.score.json"
        if p.exists():
            mf1[effort] = json.loads(p.read_text())["MF1"]
    effort = "low" if mf1.get("low", 0) >= 0.65 else ("medium" if mf1.get("medium", 0) >= 0.65 else None)
    pe = patient_errors()
    usable = effort is not None and pe["rate"] is not None and pe["rate"] < 0.02
    return {"decided_at": core.now_iso(), "mf1": mf1, "grader_reasoning_effort": effort or ("medium" if "medium" in mf1 else "low"),
            "patient_format": pe, "stack_A_usable": usable,
            "consequence": "stack A as planned" if usable else "stack-A HealthBench analyses are labelled exploratory (GOAL §4.1 D7)"}


def main(argv=None) -> int:
    res = decide()
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
