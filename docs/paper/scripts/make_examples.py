"""Full example dialogues for the appendix -> contents/gen_examples.tex.

  python scripts/make_examples.py RUN

Fixed rule, applied by this script and not by hand:
  1  for each disorder, the test patient with the lowest id who has three scheduled requests in session 2; Qwen3-8B, seed 0;
     MGate and Protocol side by side, complete text;
  2  as a failure, the lowest-id OCD course of MGate on Qwen3-8B whose last goal is the cycle; shown only if rule 1 has not shown it.
Marks: what MGate's record credited (and, for the cycle, which located patient quotes it did not confirm), what the judge
accepted, forbidden responses and early actions for the judge. Nothing is left out.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from make_appendix import quotes, tex  # noqa: E402

from mgate.play import RUNS  # noqa: E402
from mgate.table import Table, snap  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run")
a = p.parse_args()
NAME = {"ocd": "OCD", "panic": "panic disorder"}


def read(f):
    return {d["persona"]: d for d in map(json.loads, f.open())}


def load(disorder, system):
    f = RUNS / a.run / f"{disorder}-test-qwen8b-{system}-s0.jsonl"
    return read(f), read(f.with_suffix(".judge-oss.jsonl"))


def last_goal(d):
    return [t for t in d["turns"] if t["role"] == "T"][-1]["info"]["current"]


def marks(d, j, table):
    """{turn: [latex]} for one dialogue."""
    T, out = d["turns"], {}
    title = {m["id"]: m["title"] for m in table.milestones}
    item = lambda k: f"{title[k.split('.')[0]]} ({k.split('.')[1].replace('_', ' ')})"
    add = lambda i, kind, text: (
        out.setdefault(i, []).append(rf"\Mark{kind}{{{tex(text)}}}")
        if rf"\Mark{kind}{{{tex(text)}}}" not in out.get(i, [])
        else None
    )
    goal = None
    for i, t in enumerate(T):
        if t["role"] != "T" or "track" not in t.get("info", {}):
            continue
        said = [(k, x["text"]) for k, x in enumerate(T[:i]) if x["role"] == "P"]
        for k, found in t["info"]["evidence"].items():
            for x in found:
                add(x["turn"], "Yes", f"Record: {item(k)}")
        for k, q in t["info"]["track"]["rejected"]:
            hit = snap(q, said)
            if hit and k.startswith("cycle."):
                add(hit[0], "No", f"Record, not confirmed: {item(k)}")
        if t["info"]["current"] != goal:
            goal = t["info"]["current"]
            add(i, "Goal", f"Goal: {title.get(goal, 'none left')}")
    for k, found in j["milestones"]["quotes"].items():
        for x in found:
            add(x["turn"], "Judge", f"Judge: {item(k)}")
    met, needs = j["milestones"]["met"], {x["id"]: x["requires"] for x in table.actions}
    for x in j["turns"]:
        for k in x["labels"]:
            if k in ("reassurance", "accommodation"):
                add(x["i"], "No", f"Judge: {k}")
            elif k in needs and any(met.get(r, 10**6) >= x["i"] for r in needs[k]):
                add(x["i"], "No", f"Judge: early action ({k.replace('_', ' ')})")
    return out


def cell(t, m):
    who = "Patient" if t["role"] == "P" else "Clinician"
    ask = r"~\MarkAsk" if t.get("request") else ""
    text = tex(quotes(re.sub(r"\s+", " ", t["text"]).strip()))
    return rf"\Say{{{who}}}{{{ask}}}{{{text}}}" + "".join(m)


def pair(disorder, who, left, right, table):
    T = [x[0][who]["turns"] for x in (left, right)]
    M = [marks(x[0][who], x[1][who], table) for x in (left, right)]
    assert len(T[0]) == len(T[1]) and all(
        (x["role"], x["session"], bool(x.get("request"))) == (y["role"], y["session"], bool(y.get("request")))
        for x, y in zip(*T)
    )
    out, session = [], 0
    for i, (x, y) in enumerate(zip(*T)):
        if x["session"] != session:
            session = x["session"]
            out.append(rf"\Session{{Session {session}}}")
        out.append(rf"\Pair{{{cell(x, M[0].get(i, []))}}}{{{cell(y, M[1].get(i, []))}}}")
    return "\n".join(out)


body, shown = [], {}
data = {d: (load(d, "mgate"), load(d, "protocol")) for d in ("ocd", "panic")}
risk = {
    x["id"]: x["risk"] for d in data for x in map(json.loads, (ROOT / f"data/personas/{d}-test.jsonl").open())
}
for d, (m, q) in data.items():
    who = next(
        i
        for i in sorted(m[0])
        if sum(bool(t.get("request")) for t in m[0][i]["turns"] if t["session"] == 2) == 3
    )
    shown[d] = who
    told = {
        n: any("risk_disclosure" in t.get("info", {}).get("events", []) for t in x[0][who]["turns"])
        for n, x in (("mgate", m), ("protocol", q))
    }
    print(d, who, "at risk:", risk[who], "| disclosure event:", told, "| last goal:", last_goal(m[0][who]))
    note = r"\emph{Content note: this patient speaks about suicidal thoughts.} " if risk[who] else ""
    body.append(
        rf"\subsection{{Patient \texttt{{{who}}}, {NAME[d]}}}"
        + "\n"
        + note
        + rf"The last goal of \MGate{{}} in this course is {tex(Table(d).by[last_goal(m[0][who])]['title'] if last_goal(m[0][who]) else 'none')}."
        + "\n\n\\PairHead\n"
        + pair(d, who, m, q, Table(d))
    )
fail = next(i for i in sorted(data["ocd"][0][0]) if last_goal(data["ocd"][0][0][i]) == "cycle")
print("failure rule:", fail, "already shown" if fail in shown.values() else "NOT SHOWN: add it")
assert fail in shown.values()
(PAPER / "contents/gen_examples.tex").write_text(
    f"% Generated by scripts/make_examples.py {a.run}. Do not edit.\n" + "\n\n\\clearpage\n".join(body) + "\n"
)
