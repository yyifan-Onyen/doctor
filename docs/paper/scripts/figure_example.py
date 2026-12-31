"""The example patient of Figures 1 and 2: do the numbers and quotes in the two sources equal the stored files?

python docs/paper/scripts/figure_example.py          compare (no judge needed)
python docs/paper/scripts/figure_example.py trace    first read her eight drafts once more with gpt-oss-20b, to store which line went to which link
"""

import asyncio
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

from plan.eights import OUT, READ, plans, stored
from plan.judge import advice, judge, numbered
from plan.links import VALUE, links, reward
from plan.llm import LLM
from plan.pairs import DATA
from plan.people import cards, texts

WHO, SRC = "plan-train-0625", Path(__file__).parents[1] / "figures/src"
TRACE = OUT / "example-0625-trace.jsonl"
CASE = ["a fire at the office", "each lock ... twice", "stove knobs ... three times", "my hand over ... 30 seconds", "I count silently to ten", "Holding the keys", "Charging devices at night", "absolutely sure", "Thomas reassures me", "What if it overheats?", "It’s just a machine"]
Y1 = ["refrain from checking the office locks", "count silently to ten while looking at a lock", "We have fire sprinklers, and we both know that.", "observing the copy machine ... from a distance of 5 meters", "leaving the stove on for a short time", "Weekly progress will be reviewed"]
Y8 = ["Leave the office unlocked ... and return the next day", "resist ... counting numbers", "refrain from providing reassurance", "Leave the office without any checks", "Leave the stove on (with supervision)"]


async def trace(eight: list[str], card: dict):
    got = await asyncio.gather(*(judge(LLM(900), "oss20b", p, card) for p in eight))
    with TRACE.open("w") as h:
        h.writelines(json.dumps(dict(who=WHO, copy=k, lines=numbered(advice(eight[k])), links=g), ensure_ascii=False) + "\n" for k, g in enumerate(got))


def said(quotes: list[str], text: str):
    for q in quotes:
        assert re.search(".*?".join(map(re.escape, q.split(" ... "))), text, re.S), q


eight, card = plans("last")[WHO], cards("train")[WHO]
if sys.argv[1:] == ["trace"]:
    asyncio.run(trace(eight, card))
said(CASE, texts("train")[WHO])
said(Y1, eight[0])
said(Y8, eight[7])
judged, rubric = stored("last-links-oss20b-again")[WHO], stored("last-rubric-oss20b")[WHO]["scores"]
method, teaser = (SRC / "method.tex").read_text(), (SRC / "teaser.tex").read_text()
grid = [[int(v) for v in row.split(",")] for row in re.findall(r"\d/\{((?:-?[01],){7}-?[01])\}", method)]
assert grid == [[VALUE[e[r["id"]]] for e in judged["effects"]] for r in links(card)], "matrix"
r = [reward(list(e.values())) for e in judged["effects"]]
assert r == judged["scores"] and [f"{x:g}".lstrip("0") or "0" for x in r] == re.search(r"in \{(0,\.2[^}]*)\}", method)[1].split(","), "rewards"
bars = [float(x) for x in re.findall(r"(-?[\d.]+)/(?:red|green)D/", method)]
assert all(abs(a - (x - mean(r)) / stdev(r)) < 6e-4 for a, x in zip(bars, r, strict=True)), "advantages"
reader = next(x for x in map(json.loads, (Path(DATA) / READ["clean"][0]).open()) if x["who"] == WHO)["readers"][0]
assert [reader["changes"][k] for k in (0, 7)] == [int(x) for x in re.findall(r"textbf\{(\d)\} changes", teaser)] and reader["order"][0] == 7 and reader["order"][-1] == 0, "changes"
assert [f"{rubric[k]:.3f}".lstrip("0") for k in (0, 7)] == re.findall(r"(?:203|342)/(\.\d{3})/", teaser), "rubric"
print("figures equal the stored files:", r, [round(x, 2) for x in bars])
