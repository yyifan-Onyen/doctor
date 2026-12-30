"""GRPO with verl: the batch of GOAL.md 4.1, the rewards and their log, the split of the time."""

import asyncio
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import openai

from mgate.llm import ROOT
from plan.links import links
from plan.people import cards, texts
from plan.write import TASK
from train import reward as R
from train.data import rows, schedule
from train.grpo import MODELS, PROMPT, RAID, SETTINGS
from train.sft import BATCH, UPDATES, tokens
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
    table, case = rows(300, 1), texts("train")
    for r in table:
        text, truth = r["prompt"][0]["content"], json.loads(r["reward_model"]["ground_truth"])
        p, who = truth["card"], r["extra_info"]["who"]
        assert case[who] in text and text.endswith(TASK) and p["id"] == who and "hidden_ritual" not in text
        assert len(links(p)) >= 9 and 7 <= len(truth["items"]) <= 20 and not any(x["description"] in text for x in truth["items"])
    assert {"-".join(i.split("-")[:2]) for i in cards("train")} == {"plan-train"}


def test_every_training_prompt_fits():
    from transformers import AutoTokenizer

    from plan.write import prompt

    tok = AutoTokenizer.from_pretrained(RAID / "models" / MODELS["4b"])
    longest = max(len(tok(prompt(c)).input_ids) for c in texts("train").values())
    assert longest + 20 < PROMPT, longest


def scored(name: str, plans: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """compute_score with judges that answer from the words of the plan."""

    async def judge(llm, judge, plan, p, usage=None, rows=None):
        assert judge == R.REWARDS[name]["judge"] and len(plan.split()) <= 900 and (len(rows) == 7 if name == "same-links" else rows is None)
        if "broken" in plan:
            raise openai.OpenAIError("no answer")
        return None if "unread" in plan else {k: {"effect": e} for k, e in zip("abcd", ("breaks", "breaks", "feeds", "leaves"))}

    async def score(llm, plan, items, usage=None):
        return None if "unread" in plan else (0.7, [True, False])

    old, folder = (R.judge, R.client, R.rubric.score), tempfile.mkdtemp()
    os.environ |= dict(TRAIN_FOLDER=folder, TRAIN_REWARD=name)
    (Path(folder) / "judged").mkdir()
    R.judge, R.client, R.rubric.score = judge, lambda _: None, score
    try:
        got = [asyncio.run(R.compute_score("plan", t, '{"card": {"id": "x"}, "items": []}', {"index": i, "who": "x"})) for i, t in enumerate(plans)]
    finally:
        R.judge, R.client, R.rubric.score = old
    return got, [json.loads(l) for f in (Path(folder) / "judged").glob("*") for l in f.open()]


def test_the_reward_is_the_mean_and_an_unreadable_answer_gives_zero_and_is_counted():
    got, log = scored("break-or-feed", ("word " * 1000, "unread", "broken"))
    assert [g["score"] for g in got] == [0.25, 0.0, 0.0] and [g["read"] for g in got] == [1.0, 0.0, 0.0]
    assert [l["error"] for l in log] == ["", "", "OpenAIError"] and len({tuple(g) for g in got}) == 1  # verl needs the same names for every plan


def test_each_ablation_changes_one_thing():
    assert set(R.REWARDS) == {"break-or-feed", "rubric", "no-minus", "same-links", "small-judge", "side-by-side"}
    assert scored("no-minus", ("plan",))[0][0]["score"] == 0.5  # two of four links broken, the fed one costs nothing
    assert scored("same-links", ("plan",))[0][0]["score"] == scored("small-judge", ("plan",))[0][0]["score"] == 0.25
    got, _ = scored("rubric", ("plan", "unread"))
    assert [g["score"] for g in got] == [0.7, 0.0] and len({tuple(g) for g in got}) == 1


def test_the_kinds_of_link_that_are_the_same_for_all_name_no_patient():
    words = " ".join(r["about"] for r in R.REWARDS["same-links"]["rows"])
    assert [r["id"] for r in R.REWARDS["same-links"]["rows"]] == ["fear", "visible", "covert", "avoid", "certainty", "family", "distress"]
    assert "patient" in words and not any(ch.isdigit() for ch in words)


def test_the_wait_for_the_judge_is_taken_out_of_the_sampling_time():
    j = dict(score=0.0, breaks=0.0, feeds=0.0, read=1.0, words=1.0, tokens_out=100)
    m = [dict(step=1, data={"timing_s/step": 100.0, "timing_s/gen": 60.0, "timing_s/update_actor": 30.0})]
    (s,) = steps(m, [dict(index=0, start=5.0, end=9.0, **j), dict(index=3, start=40.0, end=55.0, **j), dict(index=300, start=400.0, end=900.0, **j)], 256)
    assert s["sampling"] == 45.0 and s["wait_for_judge"] == 15.0 and s["judge_busy"] == 50.0 and s["plans"] == 2


def test_sft_sees_the_prompt_that_plans_are_written_from():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(RAID / "models" / MODELS["4b"])
    q, a = tokens(tok, "Case.", "The plan.")
    assert tok.decode(q).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and tok.decode(a) == "The plan.<|im_end|>"
    whole = tok.apply_chat_template([dict(role="user", content="Case."), dict(role="assistant", content="The plan.")], tokenize=False, enable_thinking=False)
    assert tok.decode(q + a) == whole.rstrip("\n")
    assert BATCH == 256 and BATCH * UPDATES * SETTINGS["steps"] == 102400  # as many plans and updates as GRPO


def test_the_launcher_names_every_reward_it_accepts():
    assert "--reward REWARD" in (ROOT / "scripts/train.sh").read_text()


def test_side_by_side_waits_for_the_eight_plans_of_a_row_and_every_plan_gets_its_own_grade():
    card = next(iter(cards("train").values()))
    asked = []

    async def passages(ask, plan, rows):
        await asyncio.sleep(0.01 * (int(plan[-1]) % 3))
        if "broken" in plan:
            raise openai.OpenAIError("no answer")
        return {r["id"]: plan for r in rows}

    async def by_items(llm, judge, plans, rows, effort, usage):
        asked.append(plans)
        return {r["id"]: [[int(p[r["id"]][-1]) % 5 if p[r["id"]] else 1 for p in plans]] * 2 for r in rows}

    async def run():
        truth = json.dumps(dict(card=card, items=[]))
        words = [[f"row {i} {'broken' if (i, k) == (1, 3) else 'plan'} {k}" for k in range(8)] for i in range(2)]
        return await asyncio.wait_for(asyncio.gather(*(R.compute_score("plan", w, truth, {"index": i, "who": card["id"]}) for i in range(2) for w in words[i])), 30)

    old, folder = (R.passages, R.by_items, R.client), tempfile.mkdtemp()
    os.environ |= dict(TRAIN_FOLDER=folder, TRAIN_REWARD="side-by-side")
    (Path(folder) / "judged").mkdir()
    R.passages, R.by_items, R.client = passages, by_items, lambda _: None
    try:
        got = asyncio.run(run())
    finally:
        R.passages, R.by_items, R.client = old
    assert len(asked) == 2 and all(len({x[:5] for p in plans for x in p.values() if x}) == 1 for plans in asked)  # two rows, never mixed
    assert [round(g["score"] * 4) for g in got[:8]] == [k % 5 for k in range(8)]
    assert got[11]["score"] == 0.0 and got[11]["read"] == 0.0 and [round(g["score"] * 4) for g in got[8:11]] == [0, 1, 2]
