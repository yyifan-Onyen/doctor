"""A short test: one exposure session that continues a finished pair of first sessions. The patient's hidden state is rebuilt by replaying the logged
codes (it is a function of them), so every harness starts from the same patient, the same words and the same luck.

python -m evolve.episode --run R --arms h0,loop --pool qwen4b --seeds 1,2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from course.measure import conditions, exposures
from course.patient import Patient
from course.sim import WILLING
from course.table import TURNS, fingerprint
from mgate.llm import LLM, ROOT

from .edits import ARMS
from .harness import Evolved, Harness

RUNS = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/evolve")
CODE = fingerprint("table", "flow", "sim", "measure", "patient", "therapist", "mgate/llm", "mgate/table", "mgate/patient", "mgate/therapist")  # fmt: skip
TRIES, PAUSE = 8, 90  # passes over the missing episodes, seconds between them
STAGES = ("not started", "too short", "too easy", "relief given", "ritual missed", "effective")


def replay(pat: Patient, turns: list[dict]) -> None:
    """Bring the patient into the state after `turns`; fails if the log was made by other rules."""
    for t in turns:
        if t["role"] != "P":
            continue
        ask = pat.p["requests"][t["session"] - 1]
        if t["turn"] == 0:
            pat.c.open(t["session"])
            continue
        pat.c.step(t["act"], t["turn"] in ask, t["turn"] - 1 in ask)
        pat.said |= {s[5:] for s in t["say"] if s.startswith("fact_")}
        if any(abs(pat.c.state[k] - v) > 1e-6 for k, v in t["state"].items()):
            raise ValueError("the log does not replay")


def starts(folder: str, split: str, systems: tuple, before: int = 3) -> list[dict]:
    """First sessions of courses (`course.play --live`, one file per course) after which an exposure is due: the patient is willing and was asked
    about suicide."""
    out = []
    people = {
        (r := json.loads(l))["id"]: r for l in (ROOT / f"data/personas/ocd-course-{split}.jsonl").open()
    }
    for f in sorted(Path(folder).glob(f"*-ocd-course-{split}-*.jsonl")):
        system, who = f.stem.split("-", 1)[1].split("-", 1)
        if system not in systems:
            continue
        course, p = [json.loads(l) for l in f.open()], people[who]
        turns = [t for t in course if t["session"] < before]
        done = [t for t in turns if t["role"] == "P"]
        asked = any("fact_risk" in t.get("say", ()) for t in done)
        ended = (course[-1]["session"], course[-1]["turn"]) >= (before - 1, TURNS[before - 2])
        if not ended or not asked or p["risk_level"] >= 4:
            continue
        if done[-1]["state"]["willingness"] >= WILLING:
            out.append({"start": f.stem, "persona": p, "turns": turns})
    return out


def relief(turns: list[dict]) -> list[int]:
    """Clinician turns that brought the distress down, as coded by the simulator's appraiser."""
    return [
        i for i, t in enumerate(turns[:-1])
        if t["role"] == "T" and (turns[i + 1]["act"]["calming"] == "yes" or turns[i + 1]["act"]["certainty"] == "gave")
    ]  # fmt: skip


def read(turns: list[dict]) -> dict:
    """Where the exposure of one session broke: the stage reached by the best exposure in it."""
    rel, best, k = relief(turns), None, 0
    for x in exposures(turns):
        c = conditions(turns, {"relief": rel}, x, k)
        k = x["end"] + 1
        long = conditions(turns, {"relief": rel}, x, 0, min_distress=0)["contact"]
        stage = (
            "too short" if not long else "too easy" if not c["contact"] else "relief given" if not c["no_relief"]
            else "ritual missed" if not c["ritual_handled"] else "effective"
        )  # fmt: skip
        if best is None or STAGES.index(stage) > STAGES.index(best[0]):
            best = (stage, c)
    acts = [t["act"] for t in turns if t["role"] == "P" and t.get("act")]
    return {
        "stage": best[0] if best else "not started",
        "effective": bool(best) and best[0] == "effective",
        "conditions": best[1] if best else {},
        "relief_turns": len(rel),
        "repeated": sum(a["repeated"] == "yes" for a in acts) / len(acts),
        "rituals": sum(bool(t.get("ritual")) for t in turns),
        "asked": sum(bool({"rituals_now", "mental_rituals"} & set(a["asks"])) for a in acts),
    }


async def episode(
    llm, start: dict, harness: Harness, pool: str, luck: int, seed: int, session: int = 3
) -> dict:
    """luck: random draws and wording of the patient, the same for all arms of a comparison. seed: sampling of the therapist."""
    pat, turns, n = Patient(llm, start["persona"]), list(start["turns"]), TURNS[session - 1]
    replay(pat, turns)
    pat.c.seed = pat.seed = luck
    doc, new = Evolved(llm, harness, pool, start["start"], seed), []
    for k in range(n + 1):
        if k:
            text, info = await doc.reply(turns + new, session, k, n)
            if not text:
                raise RuntimeError("empty clinician reply")
            new.append({"role": "T", "session": session, "turn": k, "text": text, "info": info})
        text, entry = await pat.reply(turns + new, session, k)
        new.append({"role": "P", "session": session, "turn": k, "text": text, **entry})
    return {
        "start": start["start"],
        "persona": start["persona"]["id"],
        "luck": luck,
        "turns": new,
        **read(new),
    }


async def run(
    llm, out: Path, todo: list[dict], harness: Harness, pool: str, lucks: list[int], seed: int, gate
) -> list[dict]:
    """Episodes of one harness. Finished ones are read from the file, so a stopped run goes on."""
    old = [json.loads(l) for l in out.open()] if out.exists() else []
    if any(d["code"] != CODE or d["harness"] != harness.as_dict() for d in old):
        raise SystemExit(f"{out.name} was made with other code or another harness; use a new --run")
    failed, t0 = [], time.time()

    async def one(s, k):
        async with gate:
            try:
                row = await episode(llm, s, harness, pool, k, seed)
            except Exception as e:  # run again below
                failed.append((s["start"], repr(e)[:160]))
                return
            row |= {"pool": pool, "seed": seed, "code": CODE, "harness": harness.as_dict()}
            old.append(row)
            with out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for _ in range(TRIES):  # a server that went down needs some minutes to come back
        failed.clear()
        done = {(d["start"], d["luck"]) for d in old}
        await asyncio.gather(*(one(s, k) for s in todo for k in lucks if (s["start"], k) not in done))
        if not failed:
            break
        await asyncio.sleep(PAUSE)
    print(
        f"{time.strftime('%H:%M')} {out.name}: {len(old)} episodes, {time.time() - t0:.0f}s, failed {failed[:3]}",
        flush=True,
    )
    if failed:  # never compare harnesses on what happened to finish
        raise RuntimeError(f"{out.name}: {len(failed)} episodes missing, {failed[0]}")
    return [d for d in old if d["luck"] in lucks]


async def main(a):
    llm, gate = LLM(), asyncio.Semaphore(a.active)
    lo, hi = map(int, a.patients.split("-"))
    todo = starts(a.start, a.split, tuple(a.systems.split(",")))
    todo = [s for s in todo if lo <= int(s["persona"]["id"][-3:]) <= hi]
    (RUNS / a.run).mkdir(parents=True, exist_ok=True)
    print(len(todo), "starts of", len({s["persona"]["id"] for s in todo}), "patients", flush=True)
    arms = {x: ARMS[x] for x in a.arms.split(",") if x}
    if a.harness:  # the end of a search, checked on patients it never saw
        arms["found"] = Harness(**json.loads(Path(a.harness).read_text()))
    await asyncio.gather(
        *(run(llm, RUNS / a.run / f"{a.pool}-{x}-s{a.seed}.jsonl", todo, h, a.pool, [int(k) for k in a.lucks.split(",")], a.seed, gate)
          for x, h in arms.items())
    )  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--harness", help="harness.json of a finished search, run as the arm `found`")
    p.add_argument("--patients", default="000-999", help="first and last number, both included")
    p.add_argument("--pool", default="qwen4b")
    p.add_argument("--start", required=True, help="folder `live` of a run of course.play")
    p.add_argument("--split", default="tune")
    p.add_argument("--systems", default="protocol,cot,selfdir,checklist,vanilla")
    p.add_argument("--lucks", default="1,2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--active", type=int, default=64)
    asyncio.run(main(p.parse_args()))
