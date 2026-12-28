"""Test model-based review sensitivity to answer prefilling, with fixed orders.

Every scored item is already in the source panel. The two modes differ
only in whether the final answer channel is already open. Save only a
choice, status and token/time counts. No analysis text is retained.
"""

import argparse
from collections import Counter
from functools import lru_cache
import json
from statistics import mean

from . import panel, seal
from .engine import RUN, checksum, identity
from .infer import key
from .make import load
from .measure import inference
from .record import passages

ROOT = RUN / "judge-mode"
MODES = ("prefill", "normal")
PARTS = ("dev", "test")
CAP = 768
MARKER = "<|channel|>final<|message|>"
MODEL = "oss120"


def flip(letter):
    return {"A": "B", "B": "A"}.get(letter, letter)


def reverse(question):
    lines = question.split("\n")
    assert lines[-5].startswith("A. ") and lines[-4].startswith("B. ")
    assert lines[-3].startswith("C. ") and lines[-2].startswith("D. ")
    lines[-5], lines[-4] = "A. " + lines[-4][3:], "B. " + lines[-5][3:]
    return "\n".join(lines)


@lru_cache(None)
def population(part):
    rows = load(part)
    ids = panel.cohort(rows, part)
    assert ids and len(ids) % 4 == 0
    tasks = []
    truth = []
    for idx in ids:
        r = rows[idx]
        u = panel.interview(r)
        assert tuple(passages(u.opening, u.response).items) == tuple(r["items"])
        q, answer = panel.read_task(r)
        assert answer in "AB" and reverse(reverse(q)) == q
        truth.append(dict(item=idx, answer=answer, source=r["source"], kind=r["kind"]))
        for order, prompt in enumerate((q, reverse(q))):
            tasks.append(dict(item=idx, order=order, text=prompt, seed=key("rating", checksum(prompt))))
    assert all(len({o["source"] for o in truth[j:j+4]}) == 1 for j in range(0, len(ids), 4))
    assert len({o["source"] for o in truth}) == len(ids)//4
    return tasks, truth


def scope():
    files = ("revisit/judge_mode", "drsi/judge_mode", "revisit/panel", "revisit/record",
             "revisit/seal", "revisit/measure", "revisit/open_interview")
    return dict(
        files={name: identity(name + ".py") for name in files},
        model=identity(seal.attest(MODEL)), modes=list(MODES),
        effort="low", cap=CAP, temperatures=[0.0], block=128,
        marker=MARKER,
        task={p: checksum(population(p)[0]) for p in PARTS},
        population={p: len(population(p)[1]) for p in PARTS},
        added="after fixed-channel development panel, before any generation for this diagnostic",
        primary="normal minus prefill on truth recovered in BOTH orders per wording",
        aggregation="average the four wordings per source before paired resampling",
    )


@lru_cache(None)
def fixed():
    x = seal.read(ROOT / "study.json")
    assert x == scope()
    return checksum(x)


def decode(tok, ids, finish, mode):
    assert mode in MODES
    if finish != "stop":
        return "?", "limit" if finish == "length" else "not_stopped"
    s = tok.decode(ids, skip_special_tokens=False)
    if mode == "normal":
        if s.count(MARKER) != 1:
            return "?", "no_final"
        s = s.split(MARKER, 1)[1]
    s = s.strip().removesuffix("<|return|>").strip()
    answer = panel.decode(s, "stop")
    return answer, "invalid" if answer == "?" else "parsed"


def path(part, mode):
    return ROOT / part / (mode + ".jsonl")


def earlier(part):
    q, _ = panel.design(part, "source")
    folder = panel.PANEL / part / "source" / MODEL
    spec = seal.read(folder / "spec.json")
    assert spec["prompts"] == checksum(q)
    by_code = {}
    with (folder / "judgments.jsonl").open() as f:
        for r in map(json.loads, f):
            by_code[r["id"]] = panel.decode(r["text"], r["stop"])
    assert set(q) == set(by_code)
    return by_code


def measured(part, mode):
    target = path(part, mode)
    tasks, truth = population(part)
    info = seal.read(target.with_suffix(".json"))
    assert info == dict(study=fixed(), part=part, mode=mode, file=identity(target), n=len(tasks))
    with target.open() as f:
        responses = list(map(json.loads, f))
    assert len(responses) == 2 * len(truth)
    for u, r in zip(tasks, responses, strict=True):
        assert r["digest"] == checksum(u) and r["output"] <= CAP and r["choice"] in ("A", "B", "C", "D", "?")
    prev = earlier(part)
    results = []
    for j, meta in enumerate(truth):
        i = j * 2
        a, b = responses[i]["choice"], flip(responses[i+1]["choice"])
        expected = meta["answer"]
        old = prev[checksum(tasks[i]["text"])]
        results.append(dict(
            orig=int(a == expected), reversed=int(b == expected), prior=int(old == expected),
            changed=int(a != old), stable=int(a == b and a in "AB"),
            both=int(a == b == expected), wrong=int(a == b and a in "AB" and a != expected),
            opt_out=mean(int(v in "CD") for v in (a, b)), unread=mean(int(v == "?") for v in (a, b))
        ))
    summary = {k: mean(x[k] for x in results) for k in results[0]}
    summary.update(
        n=len(truth), raw=Counter(r["reason"] for r in responses),
        tokens=sum(r["output"] for r in responses), seconds=sum(r["seconds"] for r in responses),
        joint=sum(all(r["both"] for r in results[i:i+4]) for i in range(0, len(results), 4)),
    )
    return summary, results


def report(part):
    if part == "test":
        seal.authorize_panel(MODEL, ("source",))
    scores, by = {}, {}
    for mode in MODES:
        scores[mode], by[mode] = measured(part, mode)
        print(part, mode, scores[mode], flush=True)
    intervals = {}
    for k in ("both", "orig", "reversed", "opt_out", "unread"):
        shifts = [y[k] - x[k] for x, y in zip(by["prefill"], by["normal"], strict=True)]
        intervals[k] = inference([mean(shifts[i:i+4]) for i in range(0, len(shifts), 4)])
    seal.commit(ROOT / part / "report.json", dict(plan=fixed(), summary=scores, effects=intervals))
    print("Normal minus prefilled", part, intervals["both"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("register", "check", *PARTS))
    arg = cli.parse_args()
    if arg.action == "register":
        seal.commit(ROOT / "study.json", scope())
    if arg.action in PARTS:
        report(arg.action)
    else:
        print(fixed())
