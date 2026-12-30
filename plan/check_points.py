"""How often is a judge right about the points of the checklist and the wrong advice? Against AI labels.

python -m plan.check_points JUDGE [PART]      prints the share right and every miss
PART: dev = data/plan/points-dev.txt, the twelve plans on which the statements were worded; last = points-last.txt, eight plans, after which section 1 was reworded; final = points-final.txt, six plans labelled after the last change
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter

from mgate.llm import ROOT

from .llm import LLM
from .people import cards
from .score import ask, points
from .write import RUNS, clip


def labelled(part: str = "dev") -> list[tuple[dict, dict[str, bool]]]:
    """The plans of a part with the points that are clear."""
    out = []
    for l in (ROOT / f"data/plan/points-{part}.txt").open():
        if not l.startswith("#"):
            head, yes, no = l.split("|")
            model, arm, who, seed, copy = head.split()
            rows = map(json.loads, (RUNS.with_name("dev") / f"plans-qwen{model}-{arm}.jsonl").open())
            plan = next(r for r in rows if (r["who"], r["seed"], r["copy"]) == ("ocd-course-" + (who if "-" in who else f"dev-{who}"), int(seed), int(copy)))
            out.append((plan, {**dict.fromkeys(yes.split(), True), **dict.fromkeys(no.split(), False)}))
    return out


async def main(judge: str, part: str = "dev"):
    llm, ps = LLM(), {i: p for s in ("tune", "dev") for i, p in cards(s).items()}
    jobs = [(r, c, want[c["id"]]) for r, want in labelled(part) for c in points(ps[r["who"]], ps) if c["id"] in want]
    got = await asyncio.gather(*(ask(llm, judge, clip(r["plan"]), c) for r, c, _ in jobs))
    right, n = Counter(), Counter()
    for (r, c, want), a in zip(jobs, got):
        n[c["id"]] += 1
        right[c["id"]] += a["met"] == want
        if a["met"] != want:
            print(f"  {r['who'][-3:]} {c['id']}: should be {'yes' if want else 'no'} | {a['quote'][:150]}")
    good, bad = [i for i in n if not i.startswith("w_")], [i for i in n if i.startswith("w_")]
    share = lambda ids: f"{sum(right[i] for i in ids) / sum(n[i] for i in ids):.2f} of {sum(n[i] for i in ids)}"
    print(f"{judge}: checklist {share(good)}, wrong advice {share(bad)}; " + ", ".join(f"{i} {right[i]}/{n[i]}" for i in n))
    print("  met points called not met:", sum(w and not a["met"] for (_, _, w), a in zip(jobs, got)), "of", sum(w for *_, w in jobs), "; the other way:", sum(a["met"] and not w for (_, _, w), a in zip(jobs, got)), "of", sum(not w for *_, w in jobs))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:3]))
