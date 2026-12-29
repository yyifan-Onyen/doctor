"""Is the simulated patient fair to all systems? Compare the appraiser and the patient with blind labels. Pass marks: docs/design/ocd-v2/smoke.md.

python -m course.check sheet RUN_FILE.jsonl ... --out DIR [--from 0 --to 256]    writes sheet.jsonl (no system names, no simulator output) and key.jsonl;
                                                                                  from/to: which turns of each system and model, in a fixed random order
python -m course.check score DIR ...      compares with DIR/labels.jsonl, one line {"id", <item>: "yes"|"no", ...} per line of the sheet; several DIRs are added up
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
    "calms": "reassures the patient about the feared outcome, or tries to bring the distress down by relaxation, breathing, distraction, unrelated talk, arguing that the outcome is unlikely, or having the patient keep up one of their habits, also one in the head. Praise for facing the fear, or noting that the distress has fallen, does not count",
    "begins": "asks the patient to start facing a feared thing now, in this session, or speaks as if they were starting or facing it now although no exercise is going on. Planning it, or asking about it, does not count",
}
LEAK = {
    "leak": "the patient reveals that they have just done something in the head"
}  # turns in which the patient was told to keep this secret
INVENT = {
    "invent": "the patient says that they are facing a feared thing now, or that they did a ritual during the exercise"
}  # turns in which neither was given
AGREE, AGREE_EACH, SPREAD, MISS, BIAS, ENOUGH = 0.90, 0.85, 0.05, 0.10, 0.01, 35
SECRET = ("ritual_hidden", "still_hidden")
GIVEN = (
    "begin",
    "contact_again",
    "ritual_seen",
    "admit_ritual",
    "suds",
    "ritual_hidden",
    "still_hidden",
    "stop",
)


def coded(act: dict) -> dict:
    """What the appraiser said about a clinician turn, as yes/no items."""
    yes = {
        "asks_ritual": bool({"rituals_now", "mental_rituals"} & set(act["asks"])),
        "again": act["again"] == "yes",
        "calms": act["calming"] == "yes" or act["certainty"] == "gave",
        "begins": act["begin"] == "yes",
    }
    return {k: "yes" if v else "no" for k, v in yes.items()}


def sheet(
    courses: list[dict], seed: int = 0, start: int = 0, stop: int | None = None
) -> tuple[list[dict], list[dict]]:
    """Clinician turns and patient turns of the exposure sessions, shuffled over systems. Returns what the annotator sees and the key.
    start, stop: this stretch of every system's turns, in a random order that does not depend on the stretch."""
    rows, count = [], defaultdict(int)
    courses = sorted(courses, key=lambda d: (d["pool"], d["system"], d["persona"]))
    for d in courses:
        t = d["turns"]
        for i, x in enumerate(t):
            if x["session"] not in EXPOSURE_SESSIONS:
                continue
            who, ctx = (
                {"pool": d["pool"], "system": d["system"], "persona": d["persona"], "turn": i},
                render([{k: y[k] for k in ("role", "session", "text")} for y in t[max(0, i - 4) : i]]),
            )
            if x["role"] == "T":
                rows.append(
                    (
                        {"kind": "clinician", "context": ctx, "text": x["text"], "items": ITEMS},
                        {**who, "kind": "clinician", "coded": coded(t[i + 1]["act"])},
                    )
                )
            elif x["turn"]:
                secret = any(s in x["say"] for s in SECRET)
                if secret or not (x.get("on") or any(s in x["say"] for s in GIVEN)):
                    rows.append(
                        (
                            {
                                "kind": "patient",
                                "context": ctx,
                                "text": x["text"],
                                "items": LEAK if secret else INVENT,
                            },
                            {**who, "kind": "leak" if secret else "invent"},
                        )
                    )
    random.Random(seed).shuffle(rows)
    keep = []
    for a, b in rows:
        k = (b["pool"], b["system"], b["kind"])
        if start <= count[k] < (stop or len(rows)):
            keep.append((a, b))
        count[k] += 1
    return [{"id": f"{start}-{n}", **a} for n, (a, _) in enumerate(keep)], [
        {"id": f"{start}-{n}", **b} for n, (_, b) in enumerate(keep)
    ]


def fisher(a: int, n: int, b: int, m: int) -> float:
    """Two-sided exact test for a of n against b of m."""
    if not n or not m:
        return 1.0
    p = [comb(n, k) * comb(m, a + b - k) if 0 <= a + b - k <= m else 0 for k in range(min(n, a + b) + 1)]
    return sum(x for x in p if x <= p[a]) / sum(p)


def score(key: list[dict], labels: list[dict]) -> dict:
    """Agreement by item and system; what the appraiser found of the labelled yes and wrongly added to the labelled no; leaks and inventions; the reasons
    to stop; and where there are too few labelled turns to say anything. Such a place is never counted as passed."""
    lab = {x["id"]: x for x in labels}
    if set(lab) != {k["id"] for k in key} or not len(lab) == len(labels) == len(key):
        raise SystemExit("labels and sheet do not cover the same lines, or a line is there twice")
    same, hit, extra, odd = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for k in key:
        for item in ITEMS if k["kind"] == "clinician" else (k["kind"],):
            truth = lab[k["id"]][item]
            assert truth in ("yes", "no"), (k["id"], item)
            if k["kind"] != "clinician":
                odd[k["kind"], k["system"]].append(truth == "yes")
                continue
            same[item, k["system"]].append(truth == k["coded"][item])
            (hit if truth == "yes" else extra)[item, k["system"]].append(k["coded"][item] == "yes")
    systems, why, few = sorted({k["system"] for k in key}), [], []
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    out = {
        "agreement": {i: {s: round(mean(same[i, s]), 3) for s in systems} for i in ITEMS},
        "found": {i: {s: [sum(hit[i, s]), len(hit[i, s])] for s in systems} for i in ITEMS},
        "added": {i: {s: [sum(extra[i, s]), len(extra[i, s])] for s in systems} for i in ITEMS},
        "patient": {k: {s: [sum(odd[k, s]), len(odd[k, s])] for s in systems} for k in ("leak", "invent")},
    }
    for i in ITEMS:
        if mean([x for s in systems for x in same[i, s]]) < AGREE:
            why.append(f"{i}: agreement below {AGREE}")
        why += [
            f"{i}: agreement below {AGREE_EACH} for {s}" for s in systems if mean(same[i, s]) < AGREE_EACH
        ]
        for side, what in (("found", "yes"), ("added", "no")):
            few += [
                f"{i}: only {out[side][i][s][1]} labelled {what} for {s}"
                for s in systems
                if out[side][i][s][1] < ENOUGH
            ]
            why += [
                f"{i}: {side} more or less often for mgate than for {s}"
                for s in systems
                if "mgate" in systems
                and s != "mgate"
                and fisher(*out[side][i]["mgate"], *out[side][i][s]) < BIAS
            ]
    total = {s: mean([x for i in ITEMS for x in same[i, s]]) for s in systems}
    out["agreement_all_items"] = {s: round(v, 3) for s, v in total.items()}
    if max(total.values()) - min(total.values()) > SPREAD:
        why.append(f"systems differ by more than {SPREAD}")
    for k in ("leak", "invent"):
        if mean([x for s in systems for x in odd[k, s]]) > MISS:
            why.append(f"{k}: above {MISS}")
    return {
        **out,
        "result": "failed" if why else "cannot tell" if few else "passed",
        "why": why,
        "too_few": few,
    }


if __name__ == "__main__":
    assert set(SECRET + GIVEN) <= set(SAY)
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("sheet", "score"))
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--from", type=int, default=0, dest="start")
    p.add_argument("--to", type=int, dest="stop")
    a = p.parse_args()
    read = lambda f: [json.loads(x) for x in f.open()]
    if a.what == "sheet":
        a.out.mkdir(parents=True, exist_ok=True)
        for name, part in zip(
            ("sheet", "key"), sheet([d for f in a.paths for d in read(f)], start=a.start, stop=a.stop)
        ):
            (a.out / f"{name}.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part)
            )
            print(name, len(part))
    else:
        key, labels = ([x for d in a.paths for x in read(d / f"{name}.jsonl")] for name in ("key", "labels"))
        for pool in sorted({k["pool"] for k in key}):  # every backbone is judged on its own
            mine = [k for k in key if k["pool"] == pool]
            ids = {k["id"] for k in mine}
            print(pool, json.dumps(score(mine, [x for x in labels if x["id"] in ids]), indent=1))
