"""Numbers that are not distress ratings but were accepted as such by the judge ("count to 100", "30 seconds"). Exploratory; prints only.

  python scripts/check_ratings.py RUN

A rough word pattern on the patient turn: a count or a duration next to a number, and no wording of a rating in the same turn.
It misses some errors and flags some correct quotes. "Falls" counts courses with fewer than three accepted ratings after removal.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.dont_write_bytecode = True
from mgate.play import RUNS  # noqa: E402

COUNT = re.compile(r"(?i)count\w*[^.]{0,25}\b\d+|\b\d+\s*(minutes?|seconds?|times|hours?|breaths?|steps?)")
RATE = re.compile(
    r"(?i)out of 100|distress|rate|rating|scale|anxi\w* (?:is|at|around)|\bI.d (?:say|put|give)|around (?:a )?\d|about (?:a |an )?\d+(?! (?:min|sec|time|hour))|maybe (?:a |an )?\d|/100|0.{0,4}100"
)
for dis, n in (("ocd", 64), ("panic", 36)):
    total = flagged = 0
    for pool in ("qwen4b", "qwen8b"):
        for s in ("vanilla", "protocol", "cot", "refine", "a_act", "mgate"):
            f = RUNS / sys.argv[1] / f"{dis}-test-{pool}-{s}-s0.jsonl"
            if not f.exists():
                continue
            turns = {d["persona"]: d["turns"] for d in map(json.loads, f.open())}
            a = b = shown = falls = 0
            for j in map(json.loads, f.with_suffix(".judge-oss.jsonl").open()):
                q = j["milestones"]["quotes"].get("hierarchy.rated", [])
                text = [turns[j["persona"]][x["turn"]]["text"] for x in q]
                bad = sum(bool(COUNT.search(t) and not RATE.search(t)) for t in text)
                a, b, shown, falls = (
                    a + len(q),
                    b + bad,
                    shown + (len(q) >= 3),
                    falls + (len(q) >= 3 > len(q) - bad),
                )
            total, flagged = total + a, flagged + b
            print(
                f"{dis} {pool} {s:9} accepted ratings {a:3}, flagged {b:2} | hierarchy shown {shown:2}, falls {falls} ({100 * falls / n / (9 if dis == 'ocd' else 10):.1f} points of the milestone score)"
            )
    print(f"{dis}: flagged {flagged} of {total} ({100 * flagged / total:.0f}%)")
