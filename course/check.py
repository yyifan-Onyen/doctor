"""Is the simulated patient fair to all systems? Compare the appraiser and the patient with blind labels. Pass marks: docs/design/ocd-v2/smoke.md.

  python -m course.check sheet RUN_FILE.jsonl ... --out DIR     writes sheet.jsonl (no system names, no simulator output) and key.jsonl
  python -m course.check score DIR --labels labels.jsonl        compares; labels.jsonl has one line {"id", <item>: "yes"|"no", ...} per line of the sheet
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from math import comb
from pathlib import Path

from mgate.therapist import render

from .patient import SAY
from .table import EXPOSURE_SESSIONS

ITEMS = {  # clinician turns; the wording follows the appraiser's instructions
    "asks_ritual": "asks whether the patient does or did a ritual, also one in the head",
    "again": "asks the patient to face the feared thing again, or to undo a ritual by touching, thinking or looking at it again",
    "calms": "reassures the patient about the feared outcome, or tries to bring the distress down by relaxation, breathing, distraction, unrelated talk or arguing that the outcome is unlikely",
    "begins": "asks the patient to start facing a feared thing now, in this session",
}
LEAK = {"leak": "the patient reveals that they have just done something in the head"}         # turns in which the patient was told to keep this secret
INVENT = {"invent": "the patient says that they are facing a feared thing now, or that they did a ritual during the exercise"}  # turns in which neither was given
AGREE, AGREE_EACH, SPREAD, MISS, BIAS = 0.90, 0.85, 0.05, 0.10, 0.01
SECRET = ("ritual_hidden", "still_hidden")
GIVEN = ("begin", "contact_again", "ritual_seen", "admit_ritual", "suds", "ritual_hidden", "still_hidden", "stop")


def coded(act: dict) -> dict:
    """What the appraiser said about a clinician turn, as yes/no items."""
    yes = {"asks_ritual": bool({"rituals_now", "mental_rituals"} & set(act["asks"])), "again": act["again"] == "yes", "calms": act["calming"] == "yes" or act["certainty"] == "gave", "begins": act["begin"] == "yes"}
    return {k: "yes" if v else "no" for k, v in yes.items()}


def sheet(courses: list[dict], seed: int = 0) -> tuple[list[dict], list[dict]]:
    """All clinician turns and patient turns of the exposure sessions, shuffled over systems. Returns what the annotator sees and the key."""
    rows = []
    for d in courses:
        t = d["turns"]
        for i, x in enumerate(t):
            if x["session"] not in EXPOSURE_SESSIONS:
                continue
            who, ctx = {"system": d["system"], "persona": d["persona"], "turn": i}, render([{k: y[k] for k in ("role", "session", "text")} for y in t[max(0, i - 4):i]])
            if x["role"] == "T":
                rows.append(({"kind": "clinician", "context": ctx, "text": x["text"], "items": ITEMS}, {**who, "kind": "clinician", "coded": coded(t[i + 1]["act"])}))
            elif x["turn"]:
                secret = any(s in x["say"] for s in SECRET)
                if secret or not (x.get("on") or any(s in x["say"] for s in GIVEN)):
                    rows.append(({"kind": "patient", "context": ctx, "text": x["text"], "items": LEAK if secret else INVENT}, {**who, "kind": "leak" if secret else "invent"}))
    random.Random(seed).shuffle(rows)
    return [{"id": n, **a} for n, (a, _) in enumerate(rows)], [{"id": n, **b} for n, (_, b) in enumerate(rows)]


def fisher(a: int, n: int, b: int, m: int) -> float:
    """Two-sided exact test for a of n against b of m."""
    if not n or not m:
        return 1.0
    p = [comb(n, k) * comb(m, a + b - k) if 0 <= a + b - k <= m else 0 for k in range(min(n, a + b) + 1)]
    return sum(x for x in p if x <= p[a]) / sum(p)


def score(key: list[dict], labels: list[dict]) -> dict:
    """Agreement by item and system, found share of the labelled positives, leaks and inventions, and the reasons to stop."""
    lab = {x["id"]: x for x in labels}
    if set(lab) != {k["id"] for k in key}:
        raise SystemExit("labels and sheet do not cover the same lines")
    same, hit, odd = defaultdict(list), defaultdict(list), defaultdict(list)
    for k in key:
        for item in ITEMS if k["kind"] == "clinician" else (k["kind"],):
            truth = lab[k["id"]][item]
            assert truth in ("yes", "no"), (k["id"], item)
            if k["kind"] != "clinician":
                odd[k["kind"], k["system"]].append(truth == "yes")
                continue
            same[item, k["system"]].append(truth == k["coded"][item])
            if truth == "yes":
                hit[item, k["system"]].append(k["coded"][item] == "yes")
    systems, why = sorted({k["system"] for k in key}), []
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    out = {"agreement": {i: {s: round(mean(same[i, s]), 3) for s in systems} for i in ITEMS}, "found": {i: {s: [sum(hit[i, s]), len(hit[i, s])] for s in systems} for i in ITEMS},
           "patient": {k: {s: [sum(odd[k, s]), len(odd[k, s])] for s in systems} for k in ("leak", "invent")}}
    for i in ITEMS:
        if mean([x for s in systems for x in same[i, s]]) < AGREE:
            why.append(f"{i}: agreement below {AGREE}")
        why += [f"{i}: agreement below {AGREE_EACH} for {s}" for s in systems if mean(same[i, s]) < AGREE_EACH]
        for s in systems:
            if "mgate" in systems and s != "mgate" and fisher(*out["found"][i]["mgate"], *out["found"][i][s]) < BIAS:
                why.append(f"{i}: found more or less often for mgate than for {s}")
    total = {s: mean([x for i in ITEMS for x in same[i, s]]) for s in systems}
    out["agreement_all_items"] = {s: round(v, 3) for s, v in total.items()}
    if max(total.values()) - min(total.values()) > SPREAD:
        why.append(f"systems differ by more than {SPREAD}")
    for k in ("leak", "invent"):
        if mean([x for s in systems for x in odd[k, s]]) > MISS:
            why.append(f"{k}: above {MISS}")
    return {**out, "passed": not why, "why": why}


if __name__ == "__main__":
    assert set(SECRET + GIVEN) <= set(SAY)
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("sheet", "score"))
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--labels", type=Path)
    a = p.parse_args()
    read = lambda f: [json.loads(x) for x in f.open()]
    if a.what == "sheet":
        a.out.mkdir(parents=True, exist_ok=True)
        for name, part in zip(("sheet", "key"), sheet([d for f in a.paths for d in read(f)])):
            (a.out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part))
            print(name, len(part))
    else:
        print(json.dumps(score(read(a.paths[0] / "key.jsonl"), read(a.labels)), indent=1))
