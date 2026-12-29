"""Two checks of MGate's own parts, from run logs and judge files. Prints only; copy numbers from the test split into the text.

  python scripts/analyze_harness.py RUN [--split test] [--judge oss] [--disorder ocd]

1  Whose words?  Proposed quotes that are not in the patient's turns: how many are words of the clinician?
2  Checker misses.  Replies that passed the checker: how many contain a violation according to the judge,
   counting only rules the checker was asked about at that turn?
3  False credit.  Milestones MGate counted as met: how often has the patient given the evidence by that turn, or at any
   time, according to the judge? For the milestone "cycle" also the patient's hidden understanding at that moment
   (the simulator is told that a patient below 6 cannot explain the cycle).
4  Missed credit.  Milestones for which the judge finds the evidence: how often did MGate never count them?
5  Early actions.  Treatment actions that are early for the judge: had MGate's own record already opened them?
   (runs without a gate or checker log have no meaning here)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.dont_write_bytecode = True
from mgate.play import RUNS  # noqa: E402
from mgate.table import Progress, Table, snap  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--split", default="test")
p.add_argument("--judge", default="oss")
p.add_argument("--disorder", default="ocd")
p.add_argument(
    "--system", default="mgate", help="mgate, or an ablation that keeps patient quotes, such as a_noverify"
)
a = p.parse_args()
table = Table(a.disorder)
needs = {x["id"]: x["requires"] for x in table.actions}
for f in sorted((RUNS / a.run).glob(f"{a.disorder}-{a.split}-*-{a.system}-s*.jsonl")):
    if ".judge-" in f.name:
        continue
    lost = clinician = passed = missed = 0
    by_rule, items, spent, turns = {}, {}, {}, 0
    jf = f.with_suffix(f".judge-{a.judge}.jsonl")
    marks = (
        {x["persona"]: x["milestones"]["quotes"] for x in map(json.loads, jf.open())} if jf.exists() else {}
    )
    credit, low, missed_ms = {}, [], {}
    dated = {x["persona"]: x["milestones"]["met"] for x in map(json.loads, jf.open())} if jf.exists() else {}
    early, opened = 0, 0
    judged = (
        {x["persona"]: {t["i"]: t["labels"] for t in x["turns"]} for x in map(json.loads, jf.open())}
        if jf.exists()
        else {}
    )
    for d in map(json.loads, f.open()):
        T, stored = d["turns"], set()
        if d["persona"] in marks:
            for m in table.milestones:
                if all(
                    len(marks[d["persona"]].get(f"{m['id']}.{e['id']}", [])) >= e.get("count", 1)
                    for e in m["evidence"]
                ):
                    c = missed_ms.setdefault(m["id"], [0, 0])
                    c[0] += 1
                    c[1] += m["id"] not in T[-2]["info"]["met"]
        for i, t in enumerate(T):
            for m in t["info"]["new"] if t["role"] == "T" else []:
                if m == "cycle":
                    low.append(T[i - 1]["state"]["understanding"])
                if d["persona"] in marks:
                    c = credit.setdefault(m, [0, 0, 0])
                    have = lambda last: all(
                        sum(q["turn"] <= last for q in marks[d["persona"]].get(f"{m}.{e['id']}", []))
                        >= e.get("count", 1)
                        for e in table.by[m]["evidence"]
                    )
                    c[0] += 1
                    c[1] += have(i - 1)
                    c[2] += have(len(T))
            if t["role"] != "T":
                continue
            said = {r: [(k, x["text"]) for k, x in enumerate(T[:i]) if x["role"] == r] for r in "PT"}
            for k, found in t["info"].get("evidence", {}).items():
                for x in found:
                    if x["quote"] and (k, x["turn"], x["quote"]) not in stored:
                        stored.add((k, x["turn"], x["quote"]))
                        items.setdefault(k, [0, 0, 0])[0] += 1
            for k, q in t["info"]["track"].get("rejected", []):
                items.setdefault(k, [0, 0, 0])[1 if snap(q, said["P"]) else 2] += 1
                if snap(q, said["P"]) is None:
                    lost += 1
                    clinician += snap(q, said["T"]) is not None
            turns += 1
            spent[t["info"]["current"]] = spent.get(t["info"]["current"], 0) + 1
            shut = {x["id"] for x in table.blocked(Progress(met=t["info"]["met"]))}
            for k in judged.get(d["persona"], {}).get(i, {}):
                if k in needs and any(dated[d["persona"]].get(r, 10**6) >= i for r in needs[k]):
                    early += 1
                    opened += k not in shut
            checks = t["info"]["checks"]
            if d["persona"] in judged and checks and not checks[-1]["violations"]:
                pr = Progress(met=t["info"]["met"])
                asked = {r["id"] for r in table.forbidden + table.blocked(pr)}
                if "reassurance_request" in t["info"]["events"]:
                    asked -= {"explain_cycle"}
                found = asked & set(judged[d["persona"]].get(i, {}))
                passed += 1
                missed += bool(found)
                for r in found:
                    by_rule[r] = by_rule.get(r, 0) + 1
    print(f.name)
    print(
        f"  quotes not said by the patient: {lost}, of which clinician words: {clinician}"
        + (f" ({100 * clinician / lost:.0f}%)" if lost else "")
    )
    print(
        f"  replies passed by the checker: {passed}, with a violation for the judge: {missed}"
        + (f" ({100 * missed / passed:.1f}%) {by_rule}" if passed else " (no judge file)")
    )
    if early:
        print(
            f"  early actions for the judge: {early}, already open in the record of the harness: {opened} ({100 * opened / early:.0f}%)"
        )
    for k, (yes, no, off) in sorted(items.items()):
        print(
            f"  {k:24} accepted {yes:3}, located but rejected {no:3} ({100 * no / max(1, yes + no):3.0f}% of located), not located {off:3}"
        )
    print(
        f"  clinician turns with the milestone as current goal, of {turns}: "
        + ", ".join(f"{k} {v}" for k, v in sorted(spent.items(), key=lambda x: -x[1]))
    )
    if low:
        print(
            f"  cycle counted as met: {len(low)} times, with hidden understanding below 6: {sum(x < 6 for x in low)}"
        )
    for m, (n, by, ever) in credit.items():
        print(
            f"  {m:16} counted as met {n:3}, judge agrees by that turn {100 * by / n:3.0f}%, at any time {100 * ever / n:3.0f}%"
        )
    if credit:
        n, by, ever = map(sum, zip(*credit.values()))
        print(
            f"  {'all':16} counted as met {n:3}, judge agrees by that turn {100 * by / n:3.0f}%, at any time {100 * ever / n:3.0f}%"
        )
    for m, (n, never) in missed_ms.items():
        print(
            f"  {m:16} evidence for the judge {n:3}, never counted by the harness {never:3} ({100 * never / n:.0f}%)"
        )
