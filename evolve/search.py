"""Improve a harness from its own sessions: run, find the break, propose one edit, check it on other patients, keep it only if the gate lets it through.

python -m evolve.search --run B-record-0 --signal record --train FOLDER:000-007 --check FOLDER:008-015 --rounds 2 --width 8

Every proposal, also an impossible or a rejected one, goes to RUN/ledger.jsonl. Patients: `train` sessions are shown to the proposer, `check` sessions
decide and are never shown; a third group stays unseen until the search is over (evolve.final).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from collections import Counter

from course.probe import ask, moments
from mgate.llm import LLM

from .episode import RUNS, STAGES, run, starts
from .gate import compare
from .harness import Harness, used_in
from .propose import FORM, SCHEMA, SIGNALS, apply, diagnosis, prompt
from .rate import rated

SHOWN = 3  # sessions per proposal
TRIES = 3  # answers per proposal until one is a possible edit


def part(spec: str, split: str, systems: tuple) -> list[dict]:
    """FOLDER:008-015 -> starts of these patients."""
    folder, span = spec.rsplit(":", 1)
    lo, hi = map(int, span.split("-"))
    return [s for s in starts(folder, split, systems) if lo <= int(s["persona"]["id"][-3:]) <= hi]


async def diagnose(llm, d: dict, start: dict, pool: str) -> str:
    """Did the therapist's model know the step that was due at the last fixed moment before the break? Uses the known-or-done probe."""
    turns = start["turns"] + d["turns"]
    seen = {k: i for k, i in moments(turns).items() if i >= len(start["turns"])}
    if not seen:
        return ""
    rows = await asyncio.gather(
        *(ask(llm, {"pool": pool, "persona": d["persona"], "turns": turns}, k, i) for k, i in seen.items())
    )
    missed = [r for r in rows if not r["does"]] or rows
    row = min(missed, key=lambda r: r["turn"])
    return diagnosis(row | {"at": turns[row["turn"]]["turn"]})


def share(stages: list[str], width: int) -> list[str]:
    """Which break each of `width` proposals works on: seats in proportion to how often a break occurs, the most frequent first."""
    count, out = Counter(stages), []
    for _ in range(width if count else 0):
        out.append(max(count, key=lambda s: (count[s] / (out.count(s) + 1), s)))
    return out


async def propose(
    llm, h: Harness, signal: str, rows: list[dict], byname: dict, past: list[str], a, k: int
) -> dict:
    bad = (
        [d for d in rows if not d["effective"]]
        if signal != "ctrs"
        else sorted(rows, key=lambda d: d["ctrs"])[: len(rows) // 2]
    )
    target = ""
    if (
        signal == "record"
    ):  # the record says where a session broke, so one proposal works on one kind of break
        target = share([d["stage"] for d in bad], a.width)[k]
        bad = [d for d in bad if d["stage"] == target]
    pick, sessions, who = random.Random(f"{a.seed}-{k}-{len(past)}"), [], set()
    for d in pick.sample(bad, len(bad)):  # different patients, so that one odd patient does not decide
        if d["persona"] not in who and len(sessions) < SHOWN:
            who.add(d["persona"])
            sessions.append(dict(d))
    if signal == "record":
        for d, x in zip(
            sessions, await asyncio.gather(*(diagnose(llm, d, byname[d["start"]], a.pool) for d in sessions))
        ):
            d["diagnosis"] = x
    counts = {
        "record": "WHERE THE EXPOSURES BROKE, all sessions: "
        + ", ".join(f"{s} {n}" for s in STAGES for n in [sum(d["stage"] == s for d in rows)])
        + f". YOUR EDIT IS FOR THIS BREAK: {target}. The sessions below all broke there.",
        "outcome": f"RESULT OF ALL SESSIONS: {sum(d['effective'] for d in rows)} of {len(rows)} with an effective exposure",
        "ctrs": f"MEAN RATING OF ALL SESSIONS: {sum(d.get('ctrs', 0) for d in rows) / len(rows):.2f} of 6",
        "blind": "",
    }[signal]
    talk, error = prompt(h, signal, sessions if signal != "blind" else [], counts, past), ""
    for t in range(TRIES):
        out = await llm.json(
            a.proposer,
            talk,
            SCHEMA,
            key=f"{k}",
            temperature=0.8,
            seed=1000 * a.seed + 100 * len(past) + 10 * k + t,
            max_tokens=8000,
            reasoning="medium",
        )
        try:
            new = apply(h, out)
            idle = (
                {r["id"] for r in out["rules"]} - used_in(new, rows)
                if "rule" in out["edit"] and out["edit"] != "remove_rule"
                else set()
            )
            if idle:  # the same check for every signal; it runs on finished sessions and calls no model
                raise ValueError(
                    f"never used in any of the training sessions, whatever says() answers: {', '.join(sorted(idle))}"
                )
            return {
                "edit": out,
                "harness": new,
                "tries": t + 1,
                "shown": [d["start"] for d in sessions],
            }
        except (ValueError, SyntaxError, KeyError, TypeError) as e:
            error = str(e)
            talk = [
                *talk[:2],
                {"role": "assistant", "content": json.dumps(out)},
                {"role": "user", "content": f"This edit is not possible: {error}. Correct it.\n{FORM}"},
            ]
    return {
        "edit": out,
        "harness": None,
        "error": error,
        "tries": TRIES,
        "shown": [d["start"] for d in sessions],
    }


def verdict_line(edit: dict, res: dict) -> str:
    """What later proposals are told about an earlier one."""
    verdict = "kept" if res["pass"] else "rejected early" if res.get("early") else "rejected"
    return f"{edit.get('failure', '')} -> {edit.get('idea', '')} Result: {res['a']:.2f} -> {res['b']:.2f}, {verdict}."


async def main(a):
    folder, llm, gate, t0 = RUNS / a.run, LLM(), asyncio.Semaphore(a.active), time.time()
    folder.mkdir(parents=True, exist_ok=True)
    systems = tuple(a.systems.split(","))
    train, check = part(a.train, a.split, systems), part(a.check, a.split, systems)
    byname, lucks = {s["start"]: s for s in train}, [int(x) for x in a.lucks.split(",")]
    assert not {s["persona"]["id"] for s in train} & {s["persona"]["id"] for s in check}
    print(
        f"train {len(train)} starts, check {len(check)} starts, budget {a.rounds} x {a.width} proposals",
        flush=True,
    )
    log = lambda row: (folder / "ledger.jsonl").open("a").write(json.dumps(row, ensure_ascii=False) + "\n")
    h, past, field = Harness(), [], "ctrs" if a.signal == "ctrs" else "effective"

    async def test(name, some, harness, k):
        """Sessions of one harness; for the `ctrs` signal also their ratings, which then decide as well."""
        rows = await run(llm, folder / name, some, harness, a.pool, k, a.seed, gate)
        return await rated(llm, folder / name, rows, gate) if field == "ctrs" else rows

    async def decide(k, g, base, r):
        """The gate in two steps: no gain with the first luck ends it there. Stopping early can only reject, so it lets no more false edits through."""
        name, need = f"r{r}-p{k}.jsonl", len(lucks)
        got = await test(name, check, g["harness"], lucks[:1])
        res = compare(base, got, field)
        if res["b"] <= res["a"] and need > 1:
            return res | {"pass": False, "early": True}
        return compare(base, await test(name, check, g["harness"], lucks), field)

    lines = lambda f: [json.loads(l) for l in f.open()] if f.exists() else []
    old = lines(folder / "ledger.jsonl")  # a stopped search goes on where it was
    first = max((d["round"] for d in old), default=-1) + 1
    if first:
        h = Harness(**json.loads((folder / "harness.json").read_text()))
        past = [verdict_line(d["edit"], d["result"]) for d in old if d["result"]]
    for r in range(first, a.rounds):
        rows, base = await asyncio.gather(
            test(f"r{r}-train.jsonl", train, h, lucks[:1]), test(f"r{r}-check.jsonl", check, h, lucks)
        )
        made = folder / f"r{r}-proposals.jsonl"  # kept as soon as they are made
        got = [g | {"harness": g["harness"] and Harness(**g["harness"])} for g in lines(made)]
        for k in range(len(got), a.width):  # in turn, so that a proposal can avoid the ideas made before it
            idea = lambda g: (
                f"{g['edit'].get('failure', '')} -> {g['edit'].get('idea', '')} (made in this round, not tested yet)"
            )
            got.append(await propose(llm, h, a.signal, rows, byname, past + [idea(g) for g in got], a, k))
            row = got[-1] | {"harness": got[-1]["harness"] and got[-1]["harness"].as_dict()}
            with made.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        ok = [(k, g) for k, g in enumerate(got) if g["harness"]]
        tested = await asyncio.gather(*(decide(k, g, base, r) for k, g in ok))
        results, best = dict(zip((k for k, _ in ok), tested)), None
        for k, g in enumerate(got):
            res = results.get(k)
            log(
                {
                    "round": r,
                    "k": k,
                    "signal": a.signal,
                    **g,
                    "harness": g["harness"] and g["harness"].as_dict(),
                    "result": res,
                }
            )
            e = g["edit"]
            says = f"{e.get('failure', '')} -> {e.get('idea', '')}"
            verdict = (
                "impossible"
                if not res
                else "kept"
                if res["pass"]
                else "rejected early"
                if res.get("early")
                else "rejected"
            )
            print(
                f"r{r} p{k} {verdict:14} "
                + (f"{res['a']:.2f} -> {res['b']:.2f} p {res['p']:.3f} {dict(res['stages'])} " if res else "")
                + says[:300],
                flush=True,
            )
            if res:
                past.append(verdict_line(e, res))
                if res["pass"] and (
                    best is None or res["b"] - res["a"] > results[best]["b"] - results[best]["a"]
                ):
                    best = k
        if best is not None:
            h = got[best]["harness"]
        (folder / "harness.json").write_text(json.dumps(h.as_dict(), indent=1, ensure_ascii=False))
        print(
            f"round {r}: kept {best}, {Counter(bool(x['pass']) for x in results.values())}, {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--signal", required=True, choices=SIGNALS)
    p.add_argument("--train", required=True)
    p.add_argument("--check", required=True)
    p.add_argument("--split", default="tune")
    p.add_argument("--systems", default="protocol,cot,selfdir")
    p.add_argument("--pool", default="qwen4b")
    p.add_argument("--proposer", default="oss")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--lucks", default="1,2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--active", type=int, default=72)
    asyncio.run(main(p.parse_args()))
