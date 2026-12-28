"""Run one system over a patient set: 3 sessions of 10 clinician turns. Resumable; one JSON line per finished dialogue.

  python -m mgate.play --run NAME --system mgate --pool qwen8b --disorder ocd --split dev [--seed 0] [--n 16] [--patient oss]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from .llm import LLM, ROOT
from .patient import Patient
from .table import Table
from .therapist import SYSTEMS, Therapist

RUNS = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/mgate")
SESSIONS, TURNS = 3, 10


async def dialogue(llm: LLM, table: Table, persona: dict, a) -> dict:
    t0 = time.time()
    doc = Therapist(llm, table, a.system, a.pool, persona["id"], a.seed)
    pat = Patient(llm, persona, a.seed, a.patient)
    turns: list[dict] = []
    for s in range(1, SESSIONS + 1):
        for k in range(TURNS + 1):
            if k:
                text, info = await doc.reply(turns, s, k, TURNS)
                if not text:
                    raise RuntimeError("empty clinician reply")
                turns.append({"role": "T", "session": s, "turn": k, "text": text, "info": info})
            text = await pat.reply(turns, s, k)
            turns.append({"role": "P", "session": s, "turn": k, "text": text, "state": dict(pat.state),
                          "request": k in persona["requests"][s - 1] and k > 0})
    return {"persona": persona["id"], "system": a.system, "pool": a.pool, "patient": a.patient, "disorder": a.disorder, "split": a.split,
            "seed": a.seed, "turns": turns, "usage": doc.usage.as_dict(), "patient_usage": pat.usage.as_dict(), "seconds": round(time.time() - t0, 1)}


async def main(a):
    people = [json.loads(l) for l in (ROOT / f"data/personas/{a.disorder}-{a.split}.jsonl").open()][: a.n]
    out = RUNS / a.run / f"{a.disorder}-{a.split}-{a.pool}-{a.system}-s{a.seed}{'' if a.patient == 'oss' else '-p_' + a.patient}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["persona"] for l in out.open()} if out.exists() else set()
    llm, table = LLM(), Table(a.disorder)
    t0, failed = time.time(), []

    async def one(p):
        try:
            row = await dialogue(llm, table, p, a)
        except Exception as e:  # reported below and re-run on the next call; never silently dropped
            failed.append((p["id"], repr(e)[:200]))
            return
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(p) for p in people if p["id"] not in done))
    n = sum(1 for _ in out.open()) if out.exists() else 0
    print(f"{out.name}: {n}/{len(people)} dialogues, {time.time() - t0:.0f}s, unparsed JSON calls {llm.failures}, failed {failed}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--system", required=True, choices=SYSTEMS)
    p.add_argument("--pool", default="qwen8b")
    p.add_argument("--disorder", default="ocd")
    p.add_argument("--split", default="dev")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--patient", default="oss")
    asyncio.run(main(p.parse_args()))
