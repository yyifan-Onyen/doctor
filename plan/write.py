"""Plans for the 24 tuning patients, one call each.

python -m plan.write MODEL [SEEDS]      e.g. qwen32b 2; writes runs/plan/pilot/plans-MODEL.jsonl on the RAID and keeps the plans already there

kind `case`: the model reads the case file. kind `template`: it is told only the type of OCD, so whatever this plan scores can be had without reading the patient.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mgate.llm import ROOT
from supervise.models import LLM

from .cases import OUT, patients
from .checklist import SECTIONS

RUNS = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/plan/pilot")
WORDS = 900
TASK = (
    "Write the treatment plan for this patient: cognitive behavioural therapy with exposure and response prevention, as an outpatient. "
    "Make it so concrete that another therapist can start tomorrow and carry it out without asking you anything.\n"
    "Use exactly these four sections, in this order:\n"
    + "\n".join(f"{i}. {s}" for i, s in SECTIONS.items())
    + f"\nUse at most {WORDS} words in total. Write the plan only."
)
CONFIG = {  # sampling per model; thinking is on for the strong ones
    "oss": dict(reasoning="high", max_tokens=9000, temperature=0.7),
    "qwen32b": dict(think=True, max_tokens=8000, temperature=0.7),
    "qwen4b": dict(think=False, max_tokens=3000, temperature=0.7),
}


async def main(model: str, seeds: int):
    llm = LLM()
    cases = {r["id"]: r["case"] for r in map(json.loads, OUT.read_text().splitlines())}
    ps = patients()
    jobs = [("case", p["id"], cases[p["id"]], s) for p in ps for s in range(seeds)]
    jobs += [("template", t, f"An adult outpatient. Diagnosis: obsessive-compulsive disorder, {t}. Nothing else is known about the patient.", 0) for t in sorted({p["subtype"] for p in ps})]

    path = RUNS / f"plans-{model}.jsonl"
    done = {(r["kind"], r["who"], r["seed"]): r for r in map(json.loads, path.read_text().splitlines()) if r["words"]} if path.exists() else {}

    async def one(kind, who, text, seed):
        if (kind, who, seed) in done:
            return done[kind, who, seed]
        for k in range(4):  # gpt-oss sometimes spends the whole budget on thinking and returns nothing
            plan = await llm.chat(model, [{"role": "user", "content": f"{text}\n\n{TASK}"}], seed=seed + 1000 * k, key=who, **CONFIG[model])
            if plan:
                break
        return {"model": model, "kind": kind, "who": who, "seed": seed, "words": len(plan.split()), "plan": plan}

    rows = await asyncio.gather(*(one(*j) for j in jobs))
    RUNS.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(model, len(rows), "plans, words", sorted(r["words"] for r in rows))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2))
