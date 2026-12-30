"""Treatment plans for the development patients, one call each.

python -m plan.write MODEL ARM [SPLIT]      MODEL qwen4b or qwen8b, or qwen4b:RUN for a training run (scripts/serve.sh, LORA); ARM untrained or manual, a trained model gets the prompt of untrained; writes runs/plan/dev/plans-MODEL-ARM.jsonl and keeps the plans already there; SPLIT dev2 takes the 40 patients of plan/people.py instead (plans-MODEL-ARM-dev2.jsonl)

Two plans per patient and evaluation seed (GOAL.md 4.1). The pilot of 2026-12-29 (runs/plan/pilot) was written by the version of this file in commit 26ebb12.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from .cases import DEV, cases
from .checklist import SECTIONS
from .llm import LLM
from .manual import MANUAL

RUNS = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/plan/pilot")
WORDS, TOKENS = 900, 1500
SEEDS = (71103, 71104, 71105)
SAMPLING = dict(temperature=0.7, max_tokens=TOKENS)  # with top_p 0.8 and top_k 20, set by the client for every Qwen model
TASK = (
    "Write the treatment plan for this patient: cognitive behavioural therapy with exposure and response prevention, as an outpatient. "
    "Make it so concrete that another therapist can start tomorrow and carry it out without asking you anything.\n"
    "Use exactly these four sections, in this order:\n"
    + "\n".join(f"{i}. {s}" for i, s in SECTIONS.items())
    + f"\nUse at most {WORDS} words in total. Write the plan only."
)
ARMS = {"untrained": "{case}\n\n{task}", "manual": "{manual}\n\nCASE FILE\n{case}\n\n{task}"}


def prompt(case: str, arm: str = "untrained") -> str:
    return ARMS[arm].format(case=case, task=TASK, manual=MANUAL)


def clip(plan: str) -> str:
    """The first 900 words, with the line breaks; judges do not see the rest."""
    out, left = [], WORDS
    for line in plan.splitlines():
        words = line.split()
        if len(words) >= left:
            return "\n".join([*out, " ".join(words[:left])])
        out.append(line)
        left -= len(words)
    return "\n".join(out)


async def main(model: str, arm: str, split: str = ""):
    from .people import texts as more

    assert split in ("", "dev2")
    llm, texts = LLM(), more(split) if split else cases(*DEV)
    base, _, run = model.partition(":")
    if run:
        assert arm == "untrained", "trained models get the standard prompt (GOAL.md 4.1)"
        llm.trained(model)
    path = RUNS.with_name("dev") / f"plans-{base}-{run or arm}{split and '-' + split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["who"], r["seed"], r["copy"]) for r in map(json.loads, path.open())} if path.exists() else set()

    async def one(who, seed, copy):
        plan = await llm.chat(model, [{"role": "user", "content": prompt(texts[who], arm)}], seed=seed * 10 + copy, key=who, **SAMPLING)
        with path.open("a") as h:
            h.write(json.dumps(dict(model=base, arm=run or arm, who=who, seed=seed, copy=copy, words=len(plan.split()), plan=plan), ensure_ascii=False) + "\n")

    todo = [(w, s, c) for w in texts for s in SEEDS for c in range(2) if (w, s, c) not in done]
    await asyncio.gather(*(one(*j) for j in todo))
    n = sorted(json.loads(l)["words"] for l in path.open())
    print(f"{path.name}: {len(todo)} new, {len(n)} in all, words median {n[len(n) // 2]}, over {WORDS}: {sum(x > WORDS for x in n)}")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
