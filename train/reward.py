"""The rewards as verl calls them: once per plan, as soon as the plan is written, while the other plans are still being sampled. TRAIN_REWARD names the one in use.
"side-by-side" compares the eight plans of a patient, so each call waits until all eight are there and one of them asks the judge.

A plan the judge cannot read gets 0 and is counted (`read` = 0). Every call leaves a line with its times, so that the judge can be timed apart from the sampling (train/timing.py).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from functools import cache, partial
from pathlib import Path

import openai

from mgate.llm import Usage
from plan import rubric
from plan.judge import asking, judge, passages
from plan.links import VALUE, same_for_all
from plan.llm import LLM
from plan.signals import by_items, table
from plan.write import clip

REWARDS = {  # judge, and what differs from Break-or-Feed (GOAL.md 4.1 and 4.2)
    "break-or-feed": dict(judge="oss20b"),
    "rubric": dict(judge="oss20b"),
    "no-minus": dict(judge="oss20b", value={**VALUE, "feeds": 0}),
    "same-links": dict(judge="oss20b", rows=same_for_all()),
    "small-judge": dict(judge="qwen4b"),
    "side-by-side": dict(judge="oss20b", effort="medium"),
}
PLANS = 8  # of one patient, as in train/grpo.py


@cache
def client(name: str) -> LLM:
    llm = LLM()
    # More requests than the server can run would wait there until they time out; they wait here instead.
    llm.sem[name] = asyncio.Semaphore(int(os.environ["TRAIN_IN_FLIGHT"]) // int(os.environ["TRAIN_JUDGES"]))
    return llm


async def by_links(text: str, truth: dict, how: dict, use: Usage) -> tuple[dict, dict | None]:
    got = await judge(client(how["judge"]), how["judge"], text, truth["card"], usage=use, rows=how.get("rows"))
    e = [a["effect"] for a in got.values()] if got else []
    value, n = how.get("value", VALUE), max(len(e), 1)
    return dict(score=sum(value[x] for x in e) / n, read=float(bool(e)), breaks=e.count("breaks") / n, feeds=e.count("feeds") / n), got


async def by_rubric(text: str, truth: dict, how: dict, use: Usage) -> tuple[dict, list | None]:
    got = await rubric.score(client(how["judge"]), text, truth["items"], use)
    return dict(score=got[0] if got else 0.0, read=float(bool(got))), got and got[1]


def put(file: Path, content) -> bool:
    """Writes the file whole or not at all; False if another process was first."""
    part = file.with_name(f"{file.name}.{os.getpid()}.{id(content)}")
    part.write_text(json.dumps(content, ensure_ascii=False))
    try:
        os.link(part, file)
        return True
    except FileExistsError:
        return False
    finally:
        part.unlink()


async def side_by_side(text: str, truth: dict, how: dict, use: Usage, index: int) -> tuple[dict, dict | None]:
    """The plans of one row of the training table meet in a folder. Whoever puts down the last one asks the judge for all; the others wait for the grades.
    A plan whose lines the judge cannot sort counts as one that says nothing; without grades all plans of the patient get 0, so that they teach nothing."""
    llm, rows = client(how["judge"]), table(truth["card"])
    folder = Path(os.environ["TRAIN_FOLDER"]) / "groups" / str(index)
    folder.mkdir(parents=True, exist_ok=True)
    said, grades = None, folder / "grades.json"
    try:
        said = await passages(asking(llm, how["judge"], text, usage=use), text, rows)
    finally:  # also after an error, or the other seven would wait for ever
        mine = next(k for k in range(PLANS) if put(folder / f"{k}.json", said or {r["id"]: "" for r in rows}))
    if mine == PLANS - 1:
        got = None
        try:
            got = await by_items(llm, how["judge"], [json.loads((folder / f"{k}.json").read_text()) for k in range(PLANS)], rows, how["effort"], use)
        finally:
            put(grades, got or {})
    while not grades.exists():
        await asyncio.sleep(1)
    got = {k: [v[0][mine], v[1][mine]] for k, v in json.loads(grades.read_text()).items()}
    g = [sum(v) / 2 for v in got.values()]
    return dict(score=sum(g) / len(g) / 4 if g else 0.0, read=float(bool(g and said))), got or None


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_):
    """What verl averages over the batch; the details go into the log."""
    name, start, truth, use = os.environ["TRAIN_REWARD"], time.time(), json.loads(ground_truth), Usage()
    by, got, error = {"rubric": by_rubric, "side-by-side": partial(side_by_side, index=extra_info["index"])}.get(name, by_links), None, ""
    try:
        out, got = await by(clip(solution_str), truth, REWARDS[name], use)
    except openai.OpenAIError as e:
        out, error = dict(score=0.0, read=0.0) | ({} if name in ("rubric", "side-by-side") else dict(breaks=0.0, feeds=0.0)), type(e).__name__
    out["words"] = float(len(solution_str.split()))
    line = dict(index=extra_info["index"], who=extra_info["who"], start=start, end=time.time(), **out, found=got, error=error, tokens_in=use.prompt, tokens_out=use.completion, calls=use.calls)
    with (Path(os.environ["TRAIN_FOLDER"]) / "judged" / f"{os.getpid()}.jsonl").open("a") as h:
        h.write(json.dumps(line, ensure_ascii=False) + "\n")
    return out
