"""Run whole courses: six sessions, 128 clinician turns. Resumable; one JSON line per finished course.

python -m course.play --run NAME --systems mgate,cot,protocol --pool qwen8b --split dev [--n 16] [--rate 0.25] [--learning expectancy] [--repair asked]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from mgate.llm import LLM, ROOT, Usage

from .patient import Patient
from .sim import Rules
from .table import TURNS, fingerprint
from .therapist import SYSTEMS, Clinician

RUNS = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/course")
CODE = fingerprint(
    "table",
    "flow",
    "sim",
    "measure",
    "patient",
    "therapist",
    "play",
    "mgate/llm",
    "mgate/table",
    "mgate/patient",
    "mgate/therapist",
)


async def course(
    llm,
    persona: dict,
    system: str,
    pool: str,
    seed: int,
    rules: Rules,
    patient: str = "oss",
    turns_per_session=TURNS,
    live: Path | None = None,
) -> dict:
    t0, use = time.time(), Usage()
    doc = Clinician(llm, system, pool, persona["id"], seed)
    pat, turns = Patient(llm, persona, seed, patient, rules, use), []
    for s, n in enumerate(turns_per_session, 1):
        for k in range(n + 1):
            if k:
                text, info = await doc.reply(turns, s, k, n)
                if not text:
                    raise RuntimeError("empty clinician reply")
                turns.append({"role": "T", "session": s, "turn": k, "text": text, "info": info})
            text, entry = await pat.reply(turns, s, k)
            turns.append({"role": "P", "session": s, "turn": k, "text": text, **entry})
            if (
                live
            ):  # to read a course while it runs; the result file is written only when the course is complete
                with live.open("a") as f:
                    f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in turns[-2 if k else -1 :])
    return {
        "persona": persona["id"],
        "system": system,
        "pool": pool,
        "patient": patient,
        "seed": seed,
        "rules": vars(rules),
        "facts": pat.c.card["facts"],
        "intent": pat.c.card["intent"],
        "learnt": pat.c.learnt,
        "code": CODE,
        "turns": turns,
        "usage": doc.usage.as_dict(),
        "patient_usage": use.as_dict(),
        "seconds": round(time.time() - t0, 1),
    }


def path(a, system: str) -> Path:
    r = a.rules
    tail = "" if r == Rules() else f"-r{r.ritual_rate}-{r.learning}-{r.repair}"
    return (
        RUNS
        / a.run
        / f"{a.split}-{a.pool}-{system}-s{a.seed}{tail}{'' if a.patient == 'oss' else '-p_' + a.patient}.jsonl"
    )


async def main(a):
    people = [json.loads(l) for l in (ROOT / f"data/personas/ocd-course-{a.split}.jsonl").open()][
        a.skip : a.n
    ]
    llm, gate = LLM(), asyncio.Semaphore(a.active)
    (RUNS / a.run).mkdir(parents=True, exist_ok=True)

    async def cell(system):
        out, failed, t0 = path(a, system), [], time.time()
        old = [json.loads(l) for l in out.open()] if out.exists() else []
        if any(d["code"] != CODE for d in old):
            raise SystemExit(f"{out.name} was made with other code; use a new --run")

        async def one(p):
            async with gate:
                try:
                    live = (RUNS / a.run / "live" / f"{a.pool}-{system}-{p['id']}.jsonl") if a.live else None
                    if live:
                        live.parent.mkdir(exist_ok=True)
                        live.unlink(missing_ok=True)
                    row = await course(
                        llm, p, system, a.pool, a.seed, a.rules, a.patient, TURNS[: a.until], live
                    )
                except Exception as e:  # reported below and run again on the next call
                    failed.append((p["id"], repr(e)[:200]))
                    return
                with out.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        done = {d["persona"] for d in old}
        await asyncio.gather(*(one(p) for p in people if p["id"] not in done))
        n = sum(1 for _ in out.open()) if out.exists() else 0
        print(
            f"{time.strftime('%H:%M')} {out.name}: {n}/{len(people)} courses, {time.time() - t0:.0f}s, unparsed JSON calls so far {llm.failures}, failed {failed}",
            flush=True,
        )

    await asyncio.gather(*(cell(s) for s in a.systems))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--systems", required=True, type=lambda x: x.split(","))
    p.add_argument("--pool", default="qwen8b")
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, help="patients up to this number")
    p.add_argument("--skip", type=int, default=0, help="leave out the first ones")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patient", default="oss")
    p.add_argument("--active", type=int, default=48)
    p.add_argument("--rate", type=float, default=Rules.ritual_rate)
    p.add_argument("--learning", default=Rules.learning, choices=("expectancy", "habituation"))
    p.add_argument("--repair", default=Rules.repair, choices=("asked", "any"))
    p.add_argument(
        "--until",
        type=int,
        default=len(TURNS),
        help="stop after this session; for the starts of evolve.episode",
    )
    p.add_argument("--live", action="store_true", help="also write every turn at once to RUN/live/")
    a = p.parse_args()
    assert set(a.systems) <= set(SYSTEMS), a.systems
    a.rules = Rules(a.rate, a.learning, a.repair)
    asyncio.run(main(a))
