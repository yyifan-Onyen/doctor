"""Is a judge right about plan fragments whose effect was fixed when they were written?

python -m plan.check_judge JUDGE HALF [REASONING] [ROUNDS]      HALF: tune (patients 000-007, for wording the question) or check (008-023, read once)

Each fragment of data/plan/fragments.txt is judged on its own, with all links of its patient, and counts for the link it was written for. A kind of link passes at .90 (GOAL.md 4.4).
Put together into one plan, the fragments of a patient change each other's labels ("hums a hymn until the thought is gone" also pushes the distress down), so the second line, for the joined plans, is only a hint.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter

from mgate.llm import ROOT, Usage

from .cases import patients
from .judge import judge
from .links import VALUE, kind
from .llm import LLM
from .write import RUNS

FILE = ROOT / "data/plan/fragments.txt"
ORDER = ["fear", "avoid", "distress", "visible", "covert", "certainty", "family"]  # as in the sections of a plan
NAME = {v: k for k, v in VALUE.items()}


def fragments(half: str) -> dict[str, dict[str, tuple[str, str]]]:
    out: dict = {}
    for l in FILE.read_text().splitlines():
        if not l.startswith("#"):
            who, link, label, text = l.split(" ", 3)
            if (int(who) < 8) == (half == "tune"):
                out.setdefault(f"ocd-course-tune-{who}", {})[link] = (NAME[int(label)], text)
    return out


def plan(rows: dict[str, tuple[str, str]]) -> str:
    return "\n".join(rows[k][1] for k in sorted(rows, key=lambda k: (ORDER.index(kind(k)), k)))


async def main(name: str, half: str, reasoning: str = "low", rounds: str = "1"):
    """More rounds (with other seeds) show how much the answers move; the first round is the one that counts."""
    llm, ps, data, use, n = LLM(), {p["id"]: p for p in patients()}, fragments(half), Usage(), int(rounds)
    jobs = [(k, i, [link], text) for k in range(n) for i, r in data.items() for link, (_, text) in r.items()] + [(-1, i, list(r), plan(r)) for i, r in data.items()]
    got = await asyncio.gather(*(judge(llm, name, text, ps[i], reasoning=reasoning, seed=100 * max(k, 0), usage=use) for k, i, _, text in jobs))
    rows = [dict(round=k, who=i, link=x, label=data[i][x][0], text=data[i][x][1], **((g or {}).get(x) or {"effect": "none", "passage": ""})) for (k, i, ls, _), g in zip(jobs, got) for x in ls]
    path = RUNS.with_name("judge") / f"{half}-{name}-{reasoning}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for title, part in [("alone", [r for r in rows if r["round"] == 0]), (f"alone, all {n} rounds", [r for r in rows if r["round"] >= 0]), ("joined", [r for r in rows if r["round"] < 0])]:
        c, ok = Counter(kind(r["link"]) for r in part), Counter(kind(r["link"]) for r in part if r["effect"] == r["label"])
        print(f"{name} {half} {reasoning}, {title}: {sum(ok.values()) / len(part):.3f};", " ".join(f"{k} {ok[k]}/{c[k]}{'' if ok[k] >= 0.9 * c[k] else ' (below .90)'}" for k in c))
        print("  written -> judged:", ", ".join(f"{a}->{b} {m}" for (a, b), m in sorted(Counter((r["label"], r["effect"]) for r in part).items())))
    print(f"  per plan: {use.calls / len(jobs):.0f} calls, {use.prompt / len(jobs):.0f} tokens in, {use.completion / len(jobs):.0f} out")
    for r in rows:
        if r["round"] == 0 and r["effect"] != r["label"]:
            print(f"  {r['who'][-3:]} {r['link']}: {r['label']} -> {r['effect']} | {r['text'][:170]} | {r['passage'][:60]}")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
