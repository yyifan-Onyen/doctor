"""Run one system over a patient set: 3 sessions of 10 clinician turns. Resumable; one JSON line per finished dialogue.

  python -m mgate.play --run NAME --systems mgate,protocol --seeds 0,1 --pool qwen8b --disorder ocd --split dev [--n 16] [--patient oss]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from .llm import LLM, ROOT
from .patient import Patient
from .table import Table, fingerprint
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
            turns.append({"role": "P", "session": s, "turn": k, "text": text, "state": dict(pat.state), "appraisal": pat.appraisal,
                          "request": k in persona["requests"][s - 1] and k > 0})
    return {"persona": persona["id"], "system": a.system, "pool": a.pool, "patient": a.patient, "disorder": a.disorder, "split": a.split,
            "seed": a.seed, "code": a.code, "turns": turns, "usage": doc.usage.as_dict(), "patient_usage": pat.usage.as_dict(), "seconds": round(time.time() - t0, 1)}


def path(a, system: str, seed: int) -> Path:
    tail = "" if a.patient == "oss" else "-p_" + a.patient
    return RUNS / a.run / f"{a.disorder}-{a.split}-{a.pool}-{system}-s{seed}{tail}.jsonl"


async def main(a):
    """One queue for all systems and seeds. Few dialogues at a time keeps their prefixes in the patient server's cache."""
    people = [json.loads(l) for l in (ROOT / f"data/personas/{a.disorder}-{a.split}.jsonl").open()][: a.n]
    llm, table, gate = LLM(), Table(a.disorder), asyncio.Semaphore(a.active)
    (RUNS / a.run).mkdir(parents=True, exist_ok=True)
    a.code = {"table": fingerprint(a.disorder), "play": fingerprint(a.disorder, "table", "therapist", "patient", "llm")}

    async def one(system, seed, p, out, failed):
        async with gate:
            try:
                row = await dialogue(llm, table, p, argparse.Namespace(**{**vars(a), "system": system, "seed": seed}))
            except Exception as e:  # reported below and re-run on the next call; never silently dropped
                failed.append((p["id"], repr(e)[:200]))
                return
            with out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def cell(system, seed):
        out, failed, t0 = path(a, system, seed), [], time.time()
        old = [json.loads(l) for l in out.open()] if out.exists() else []
        if any(d.get("code") != a.code for d in old):
            raise SystemExit(f"{out.name} was made with other code or another table; use a new --run")
        done = {d["persona"] for d in old}
        await asyncio.gather(*(one(system, seed, p, out, failed) for p in people if p["id"] not in done))
        n = sum(1 for _ in out.open()) if out.exists() else 0
        print(f"{time.strftime('%H:%M')} {out.name}: {n}/{len(people)} dialogues, {time.time() - t0:.0f}s, unparsed JSON calls so far {llm.failures}, failed {failed}", flush=True)

    await asyncio.gather(*(cell(y, s) for s in a.seeds for y in a.systems))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--systems", required=True, type=lambda x: x.split(","))
    p.add_argument("--seeds", default=[0], type=lambda x: [int(i) for i in x.split(",")])
    p.add_argument("--pool", default="qwen8b")
    p.add_argument("--disorder", default="ocd")
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--patient", default="oss")
    p.add_argument("--active", type=int, default=48, help="dialogues in progress at the same time")
    a = p.parse_args()
    assert set(a.systems) <= set(SYSTEMS), a.systems
    asyncio.run(main(a))
