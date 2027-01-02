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

from plan import rubric
from plan.judge import judge
from plan.links import VALUE, same_for_all
from plan.llm import LLM, Usage
from plan.write import clip

JUDGE = "oss20b"
WAIT = 60  # tries, half a minute apart, while the server of the judge does not answer; without them a crash of the server would teach the policy zeros
REWARDS = {  # what differs from Break-or-Feed; the last two are the ablations (docs/design/plan/experiments.md)
    "break-or-feed": {},
    "rubric": {},
    "no-minus": dict(value={**VALUE, "feeds": 0}),
    "same-links": dict(rows=same_for_all()),
}


@cache
def client(server: str) -> LLM:
    llm = LLM()
    llm.clients[JUDGE] = llm.clients[server]
    # More requests than the server can run would wait there until they time out; they wait here instead.
    llm.sem[JUDGE] = asyncio.Semaphore(int(os.environ["TRAIN_IN_FLIGHT"]) // int(os.environ["TRAIN_JUDGES"]))
    return llm


async def by_links(llm: LLM, text: str, truth: dict, how: dict, use: Usage) -> tuple[dict, dict | None]:
    got = await judge(llm, JUDGE, text, truth["card"], usage=use, rows=how.get("rows"))
    e = [a["effect"] for a in got.values()] if got else []
    value, n = how.get("value", VALUE), max(len(e), 1)
    return dict(score=sum(value[x] for x in e) / n, read=float(bool(e)), breaks=e.count("breaks") / n, feeds=e.count("feeds") / n), got


async def by_rubric(llm: LLM, text: str, truth: dict, how: dict, use: Usage) -> tuple[dict, list | None]:
    got = await rubric.score(llm, text, truth["items"], use)
    return dict(score=got[0] if got else 0.0, read=float(bool(got))), got and got[1]


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_):
    """What verl averages over the batch; the details go into the log."""
    name, start, truth, use = os.environ["TRAIN_REWARD"], time.time(), json.loads(ground_truth), Usage()
    by, got, error, servers = by_rubric if name == "rubric" else by_links, None, "", os.environ.get("TRAIN_SERVERS", JUDGE).split(",")
    llm = client(servers[extra_info["index"] % len(servers)])  # the eight plans for one patient go to the same server
    try:
        for k in range(WAIT):
            try:
                out, got = await by(llm, clip(solution_str), truth, REWARDS[name], use)
                break
            except openai.APIConnectionError as e:
                if k == WAIT - 1 or isinstance(e, openai.APITimeoutError):
                    raise
                await asyncio.sleep(30)
    except openai.OpenAIError as e:
        out, error = dict(score=0.0, read=0.0) | ({} if name == "rubric" else dict(breaks=0.0, feeds=0.0)), type(e).__name__
    out["words"] = float(len(solution_str.split()))
    line = dict(index=extra_info["index"], who=extra_info["who"], start=start, end=time.time(), **out, found=got, error=error, tokens_in=use.prompt, tokens_out=use.completion, calls=use.calls)
    with (Path(os.environ["TRAIN_FOLDER"]) / "judged" / f"{os.getpid()}.jsonl").open("a") as h:
        h.write(json.dumps(line, ensure_ascii=False) + "\n")
    return out
