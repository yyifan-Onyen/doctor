"""The rewards as verl calls them: once per plan, as soon as the plan is written, while the other plans are still being sampled. TRAIN_REWARD names the one in use.

A plan the judge cannot read gets 0 and is counted (`read` = 0). Every call leaves a line with its times, so that the judge can be timed apart from the sampling (train/timing.py).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from functools import cache
from pathlib import Path

import openai

from mgate.llm import Usage
from plan import rubric
from plan.judge import judge
from plan.links import VALUE, same_for_all
from plan.llm import LLM
from plan.write import clip

REWARDS = {  # judge, and what differs from Break-or-Feed (GOAL.md 4.1 and 4.2)
    "break-or-feed": dict(judge="oss20b"),
    "rubric": dict(judge="oss20b"),
    "no-minus": dict(judge="oss20b", value={**VALUE, "feeds": 0}),
    "same-links": dict(judge="oss20b", rows=same_for_all()),
    "small-judge": dict(judge="qwen4b"),
}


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


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_):
    """What verl averages over the batch; the details go into the log."""
    name, start, truth, use = os.environ["TRAIN_REWARD"], time.time(), json.loads(ground_truth), Usage()
    by, got, error = by_rubric if name == "rubric" else by_links, None, ""
    try:
        out, got = await by(clip(solution_str), truth, REWARDS[name], use)
    except openai.OpenAIError as e:
        out, error = dict(score=0.0, read=0.0) | ({} if name == "rubric" else dict(breaks=0.0, feeds=0.0)), type(e).__name__
    out["words"] = float(len(solution_str.split()))
    line = dict(index=extra_info["index"], who=extra_info["who"], start=start, end=time.time(), **out, found=got, error=error, tokens_in=use.prompt, tokens_out=use.completion, calls=use.calls)
    with (Path(os.environ["TRAIN_FOLDER"]) / "judged" / f"{os.getpid()}.jsonl").open("a") as h:
        h.write(json.dumps(line, ensure_ascii=False) + "\n")
    return out
