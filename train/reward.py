"""The Break-or-Feed reward as verl calls it: once per plan, as soon as the plan is written, while the other plans are still being sampled.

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
from plan.judge import judge
from plan.links import reward
from plan.llm import LLM
from plan.write import clip

JUDGE = "oss20b"


@cache
def client() -> LLM:
    llm = LLM()
    # More requests than the server can run would wait there until they time out; they wait here instead.
    llm.sem[JUDGE] = asyncio.Semaphore(int(os.environ["TRAIN_IN_FLIGHT"]) // int(os.environ["TRAIN_JUDGES"]))
    return llm


async def score(text: str, p: dict) -> tuple[dict, dict]:
    """What verl averages over the batch, and what goes into the log."""
    use, got, error = Usage(), None, ""
    try:
        got = await judge(client(), JUDGE, clip(text), p, usage=use)
    except openai.OpenAIError as e:
        error = type(e).__name__
    effects = [a["effect"] for a in got.values()] if got else []
    share = lambda k: effects.count(k) / len(effects) if effects else 0.0
    out = dict(score=reward(effects) if effects else 0.0, read=float(bool(effects)), breaks=share("breaks"), feeds=share("feeds"), words=float(len(text.split())))
    return out, dict(links=got, error=error, tokens_in=use.prompt, tokens_out=use.completion, calls=use.calls)


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_):
    start, p = time.time(), json.loads(ground_truth)
    out, more = await score(solution_str, p)
    line = dict(index=extra_info["index"], who=p["id"], start=start, end=time.time(), **out, **more)
    with (Path(os.environ["TRAIN_FOLDER"]) / "judged" / f"{os.getpid()}.jsonl").open("a") as h:
        h.write(json.dumps(line, ensure_ascii=False) + "\n")
    return out
