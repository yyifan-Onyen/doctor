"""GRPO with verl: the batch of GOAL.md 4.1, the reward and its log, the split of the time."""

import asyncio
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import openai

from plan.cases import DEV, cases
from plan.write import TASK
from train import reward as R
from train.data import rows, schedule
from train.grpo import SETTINGS
from train.timing import steps


def test_the_settings_are_those_of_the_goal():
    s = SETTINGS
    assert (s["patients"], s["plans"], s["minibatch"], s["epochs"], s["steps"]) == (256, 8, 32, 1, 50)
    assert s["patients"] // s["minibatch"] * s["steps"] == 400 and s["patients"] * s["plans"] * s["steps"] == 102400
    assert (s["rank"], s["alpha"], s["lr"], s["length"], s["seed"]) == (16, 32, 1e-4, 1500, 20261207)


def test_every_patient_comes_once_per_round():
    ids = [f"p{i}" for i in range(40)]
    out = schedule(ids, 100, 1)
    assert set(Counter(out[:40]).values()) == set(Counter(out[40:80]).values()) == {1} and out == schedule(ids, 100, 1) != schedule(ids, 100, 2)


def test_a_row_has_the_case_file_and_the_card_but_the_prompt_has_no_card():
    table, texts = rows(50, 1), cases(*DEV)
    for r in table:
        text, p = r["prompt"][0]["content"], json.loads(r["reward_model"]["ground_truth"])
        assert texts[p["id"]] in text and text.endswith(TASK) and p["id"] == r["extra_info"]["who"] and "hidden_ritual" not in text


def test_the_reward_is_the_mean_and_an_unreadable_answer_gives_zero_and_is_counted():
    async def fake(llm, name, plan, p, usage=None):
        assert name == "oss20b" and len(plan.split()) <= 900
        if "broken" in plan:
            raise openai.OpenAIError("no answer")
        return None if "unread" in plan else {k: {"effect": e} for k, e in zip("abcd", ("breaks", "breaks", "feeds", "leaves"))}

    old, folder = (R.judge, R.client), tempfile.mkdtemp()
    os.environ["TRAIN_FOLDER"] = folder
    (Path(folder) / "judged").mkdir()
    R.judge, R.client = fake, lambda: None
    try:
        got = [asyncio.run(R.compute_score("plan", t, '{"id": "x"}', {"index": i})) for i, t in enumerate(("word " * 1000, "unread", "broken"))]
    finally:
        R.judge, R.client = old
    assert [g["score"] for g in got] == [0.25, 0.0, 0.0] and [g["read"] for g in got] == [1.0, 0.0, 0.0]
    log = [json.loads(l) for f in (Path(folder) / "judged").glob("*") for l in f.read_text().splitlines()]
    assert [l["error"] for l in log] == ["", "", "OpenAIError"] and len({tuple(g) for g in got}) == 1  # verl needs the same names for every plan


def test_the_wait_for_the_judge_is_taken_out_of_the_sampling_time():
    j = dict(score=0.0, breaks=0.0, feeds=0.0, read=1.0, words=1.0, tokens_out=100)
    m = [dict(step=1, data={"timing_s/step": 100.0, "timing_s/gen": 60.0, "timing_s/update_actor": 30.0})]
    (s,) = steps(m, [dict(index=0, start=5.0, end=9.0, **j), dict(index=3, start=40.0, end=55.0, **j), dict(index=300, start=400.0, end=900.0, **j)], 256)
    assert s["sampling"] == 45.0 and s["wait_for_judge"] == 15.0 and s["judge_busy"] == 50.0 and s["plans"] == 2
