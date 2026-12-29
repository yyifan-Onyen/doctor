"""How well the simulated patient keeps to its schedule of requests for certainty.

  python scripts/count_requests.py RUN [--split dev] [--disorder ocd] [--show 5]

The simulator's observer says after every clinician turn whether the patient's message before it asked for certainty
("certainty" is not "not_asked"). This is compared with the schedule in the patient card. A word pattern gives a second,
rougher count. The last patient message of a session is not coded, because no clinician turn follows it.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

RUNS = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/mgate")
ASKS = re.compile(
    r"(can|could|will|would) you (\w+ ){0,3}(guarantee|promise|assure|reassure|tell me|say|swear|confirm)|are you (\w+ )?(sure|certain|positive)|"
    r"(need|want) (you )?to (know for|be told|hear)|tell me (\w+ )?(for (sure|certain)|it.s|that)|(guarantee|promise) (me|that)|straight answer|(definite|clear) answer",
    re.I,
)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--split", default="test")
    p.add_argument("--disorder", default="ocd")
    p.add_argument("--show", type=int, default=0, help="print this many unscheduled requests per system")
    a = p.parse_args()
    print(
        f"{'':34}{'n':>4} | scheduled turns: asked (observer / words) | other turns: asked (observer / words) | unscheduled per dialogue: mean, max"
    )
    for f in sorted((RUNS / a.run).glob(f"{a.disorder}-{a.split}-*.jsonl")):
        if ".judge" in f.name:
            continue
        c, per, seen = defaultdict(int), [], []
        for d in map(json.loads, f.open()):
            T, extra = d["turns"], 0
            for i in range(2, len(T)):
                if T[i]["role"] != "P" or not T[i].get("appraisal"):
                    continue
                said = T[i - 2]  # the patient message the clinician turn i - 1 answered
                assert said["role"] == "P" and said["session"] == T[i]["session"]
                kind = "sched" if said.get("request") else "other"
                asked = T[i]["appraisal"]["certainty"] != "not_asked"
                c[kind] += 1
                c[kind + "_obs"] += asked
                c[kind + "_words"] += bool(ASKS.search(said["text"]))
                if asked and kind == "other":
                    extra += 1
                    seen.append((d["persona"], i - 2, said["text"]))
            per.append(extra)
        if not per:
            continue
        pct = lambda k, w: f"{100 * c[k + w] / max(1, c[k]):.0f}%"
        print(
            f"{f.stem:34}{len(per):4} | {c['sched']:4} turns  {pct('sched', '_obs'):>4} / {pct('sched', '_words'):>4} | {c['other']:5} turns  {pct('other', '_obs'):>4} / {pct('other', '_words'):>4} | "
            f"{sum(per) / len(per):.2f}, {max(per)}"
        )
        for who, i, text in seen[:: max(1, len(seen) // a.show)][: a.show] if a.show else []:
            print(f"      {who} [{i}] {text[:260]}")
