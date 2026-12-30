"""Is a judge right about plan fragments whose effect was fixed when they were written?

python -m plan.check_judge JUDGE HALF [REASONING] [ROUNDS]      HALF: tune (patients 000-007, for wording the question) or check (008-023, read once)

The fragments of a patient (data/plan/fragments.txt) are put together into one short plan and judged as one, as in training. A kind of link passes at .90 (GOAL.md 4.4).
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter

from mgate.llm import ROOT, Usage

from .cases import patients
from .judge import judge
from .links import VALUE
from .llm import LLM
from .write import RUNS

FILE = ROOT / "data/plan/fragments.txt"
ORDER = ["fear", "avoid", "distress", "visible", "covert", "certainty", "family"]  # as in the sections of a plan
NAME = {v: k for k, v in VALUE.items()}


def kind(link: str) -> str:
    return link.rstrip("0123456789")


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
    llm, ps, data, use = LLM(), {p["id"]: p for p in patients()}, fragments(half), Usage()
    path = RUNS.with_name("judge") / f"{half}-{name}-{reasoning}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(int(rounds)):
        got = dict(zip(data, await asyncio.gather(*(judge(llm, name, plan(r), ps[i], reasoning=reasoning, seed=100 * k, usage=use) for i, r in data.items()))))
        for i, r in data.items():
            for link, (label, text) in r.items():
                rows.append(dict(round=k, who=i, link=link, label=label, text=text, **((got[i] or {}).get(link) or {"effect": "none", "passage": ""})))
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for title, part in [("first round", [r for r in rows if not r["round"]])] + ([(f"all {rounds} rounds", rows)] if int(rounds) > 1 else []):
        n, ok = Counter(kind(r["link"]) for r in part), Counter(kind(r["link"]) for r in part if r["effect"] == r["label"])
        print(f"{name} {half} {reasoning}, {title}: {sum(ok.values()) / len(part):.3f};", " ".join(f"{k} {ok[k]}/{n[k]}{'' if ok[k] >= 0.9 * n[k] else ' (below .90)'}" for k in n))
        print("  written -> judged:", ", ".join(f"{a}->{b} {c}" for (a, b), c in sorted(Counter((r["label"], r["effect"]) for r in part).items())))
    print(f"  per plan: {use.calls / len(data) / int(rounds):.0f} calls, {use.prompt / len(data) / int(rounds):.0f} tokens in, {use.completion / len(data) / int(rounds):.0f} out")
    wrong = Counter((r["who"][-3:], r["link"], r["label"], r["effect"], r["text"]) for r in rows if r["effect"] != r["label"])
    for (who, link, label, effect, text), c in wrong.most_common(40):
        print(f"  {who} {link}: {label} -> {effect} x{c} | {text[:160]}")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
