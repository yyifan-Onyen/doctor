"""Improve a harness from its own sessions: run, find the break, propose one edit, check it on other patients, keep it only if the gate lets it through.

python -m evolve.search --run B2-record-0 --signal record --train FOLDER:000-007 --check FOLDER:008-023 --rounds 2 --width 8

The gate has two steps. Screen: all proposals of a round are ranked against each other on the check patients. Fresh: the best ones and the harness as it
is run again with luck that nobody has seen, and only these sessions decide. No control of the screen can sink or lift a whole round.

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
from .propose import FORM, SCHEMA, SIGNALS, apply, diagnosis, prompt, repeats, steps
from .rate import rated

SHOWN = 3  # sessions per proposal
TRIES = 5  # answers per proposal until one is a possible edit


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
    llm, h: Harness, signal: str, rows: list[dict], byname: dict, past: list[str], tried: list[str], a, k: int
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
            if old := await repeats(llm, a.proposer, out, tried, key=f"{k}"):
                raise ValueError(f"it repeats an earlier proposal: {old}")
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


def said(d: dict) -> str:
    """What later proposals are told about an earlier one: its steps and, once it was run, what came of it."""
    return f"{steps(d['edit'])} -> {d.get('verdict', 'made in this round, not tested yet')}"


def luck(r: int, a) -> tuple[list[int], list[int]]:
    """Random draws of round r for the screen and for the fresh sessions; no draw is used twice."""
    return [100 * r + i for i in range(1, a.screen + 1)], [100 * r + 50 + i for i in range(1, a.fresh + 1)]


async def main(a):
    folder, llm, gate, t0 = RUNS / a.run, LLM(), asyncio.Semaphore(a.active), time.time()
    folder.mkdir(parents=True, exist_ok=True)
    systems = tuple(a.systems.split(","))
    train, check = part(a.train, a.split, systems), part(a.check, a.split, systems)
    byname, field = {s["start"]: s for s in train}, "ctrs" if a.signal == "ctrs" else "effective"
    assert not {s["persona"]["id"] for s in train} & {s["persona"]["id"] for s in check}
    print(
        f"train {len(train)} starts, check {len(check)} starts, budget {a.rounds} x {a.width} proposals",
        flush=True,
    )

    async def test(name, some, harness, lucks):
        """Sessions of one harness; for the `ctrs` signal also their ratings, which then decide as well."""
        rows = await run(llm, folder / f"{name}.jsonl", some, harness, a.pool, lucks, a.seed, gate)
        return await rated(llm, folder / f"{name}.jsonl", rows, gate) if field == "ctrs" else rows

    lines = lambda f: [json.loads(l) for l in f.open()] if f.exists() else []
    old, h = lines(folder / "ledger.jsonl"), Harness()  # a stopped search goes on where it was
    if old:
        h = Harness(**json.loads((folder / "harness.json").read_text()))
    for r in range(max((d["round"] for d in old), default=-1) + 1, a.rounds):
        screen, fresh = luck(r, a)
        rows = await test(f"r{r}-train", train, h, screen[:1])
        made = folder / f"r{r}-proposals.jsonl"  # kept as soon as they are made
        new = lines(made)
        for k in range(len(new), a.width):  # in turn, so that a proposal can avoid the ideas made before it
            seen = [d for d in old + new if d["harness"]]
            g = await propose(
                llm,
                h,
                a.signal,
                rows,
                byname,
                [said(d) for d in seen],
                [steps(d["edit"]) for d in seen],
                a,
                k,
            )
            new.append(
                g
                | {"round": r, "k": k, "signal": a.signal, "harness": g["harness"] and g["harness"].as_dict()}
            )
            with made.open("a") as f:
                f.write(json.dumps(new[-1], ensure_ascii=False) + "\n")
        able = [d for d in new if d["harness"]]
        for d, got in zip(
            able,
            await asyncio.gather(
                *(test(f"r{r}-p{d['k']}", check, Harness(**d["harness"]), screen) for d in able)
            ),
        ):
            d["screen"] = sum(x[field] for x in got) / len(got)
            d["verdict"] = f"screened {d['screen']:.2f}, not among the best"
        best = sorted(able, key=lambda d: (-d["screen"], d["k"]))[: a.best]
        names = [(f"r{r}-base-fresh", h)] + [(f"r{r}-p{d['k']}-fresh", Harness(**d["harness"])) for d in best]
        base, *tested = await asyncio.gather(*(test(n, check, x, fresh) for n, x in names))
        for d, got in zip(best, tested):
            res = d["result"] = compare(base, got, field)
            d["verdict"] = (
                f"{'kept' if res['pass'] else 'rejected'}, {res['a']:.2f} -> {res['b']:.2f} on fresh sessions"
            )
        won = max((d for d in best if d["result"]["pass"]), key=lambda d: d["result"]["b"], default=None)
        if won:
            h = Harness(**won["harness"])
        (folder / "harness.json").write_text(json.dumps(h.as_dict(), indent=1, ensure_ascii=False))
        with (folder / "ledger.jsonl").open("a") as f:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in new)
        old += new
        for d in new:
            p = f" p {d['result']['p']:.3f} {dict(d['result']['stages'])}" if d.get("result") else ""
            print(
                f"r{r} p{d['k']} {d.get('verdict', 'impossible: ' + d.get('error', ''))}{p} | {steps(d['edit'])[:400]}",
                flush=True,
            )
        print(f"round {r}: kept {won and won['k']}, {time.time() - t0:.0f}s", flush=True)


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
    p.add_argument("--screen", type=int, default=2, help="sessions per start for every proposal")
    p.add_argument(
        "--fresh",
        type=int,
        default=4,
        help="new sessions per start for the best proposals and the harness as it is",
    )
    p.add_argument("--best", type=int, default=2, help="proposals of a round that get fresh sessions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--active", type=int, default=72)
    asyncio.run(main(p.parse_args()))
