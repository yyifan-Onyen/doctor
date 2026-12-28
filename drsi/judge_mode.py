"""Run the same menu with and without a final-channel prefill on physical GPU 4."""

import argparse
import json
import os
import time

from revisit import exit_spoken, judge_mode as task, panel, seal
from revisit.engine import MODELS, checksum, identity
from .scope import validate


def prepare(worker, prompt, mode):
    text = worker.tok.apply_chat_template(
        [dict(role="user", content=prompt)], add_generation_prompt=True, tokenize=False, reasoning_effort="low"
    )
    ids = worker.tok.encode(text, add_special_tokens=False)
    original = worker.tokens(prompt)
    assert ids + worker.tok.encode(task.MARKER, add_special_tokens=False) == original
    assert len(original) + task.CAP <= 1536
    return original if mode == "prefill" else ids


def test():
    from transformers import AutoTokenizer
    worker = panel.Judge.__new__(panel.Judge)
    worker.mistral = False
    worker.tok = tok = AutoTokenizer.from_pretrained(
        MODELS[4].parent / panel.MODELS[task.MODEL], local_files_only=True
    )
    for split in task.PARTS:
        requests, _ = task.population(split)
        counts = [len(prepare(worker, q["text"], "prefill")) for q in requests]
        print(split, len(counts), max(counts))
    for a, mode, finish, expected in (
        ("A", "prefill", "stop", "A"),
        ("D.", "prefill", "stop", "D"),
        (task.MARKER+" B <|return|>", "normal", "stop", "B"),
        ("<|channel|>analysis<|message|>A<|end|><|start|>assistant"+task.MARKER+"C", "normal", "stop", "C"),
        ("A", "normal", "stop", "?"),
        (task.MARKER+"A", "normal", "length", "?"),
        ("A or B", "prefill", "stop", "?"),
        (task.MARKER+"B"+task.MARKER+"A", "normal", "stop", "?"),
    ):
        labels = tok.encode(a, add_special_tokens=False)
        assert task.decode(tok, labels, finish, mode)[0] == expected
    print("Passed formatting, length and label checks.")


def apply(worker, part, mode):
    from vllm import SamplingParams
    assert worker.name == task.MODEL and mode in task.MODES
    out = task.path(part, mode)
    out.parent.mkdir(exist_ok=True, parents=True)
    prompts, _ = task.population(part)
    step = task.scope()["block"]
    if not out.is_file():
        tmp = out.with_suffix(".part")
        previous = list(map(json.loads, tmp.read_text().splitlines())) if tmp.exists() else []
        start = len(previous)
        assert start <= len(prompts) and start % step == 0
        assert all(x["digest"] == checksum(prompts[i]) for i, x in enumerate(previous))
        with tmp.open("a") as f:
            for i in range(start, len(prompts), step):
                block = prompts[i:i+step]
                inputs = [dict(prompt_token_ids=prepare(worker, q["text"], mode)) for q in block]
                opts = [SamplingParams(max_tokens=task.CAP, temperature=0.,
                                       seed=q["seed"], skip_special_tokens=False) for q in block]
                tic = time.monotonic()
                replies = worker.engine.generate(inputs, opts, use_tqdm=False)
                dt = time.monotonic()-tic
                for q, response in zip(block, replies, strict=True):
                    y = response.outputs[0]
                    letter, why = task.decode(worker.tok, y.token_ids, y.finish_reason, mode)
                    item = dict(digest=checksum(q), choice=letter, reason=why,
                                output=len(y.token_ids), input=len(response.prompt_token_ids), seconds=dt/len(block))
                    print(json.dumps(item), file=f)
                f.flush()
                print(part, mode, i+len(block), len(prompts), round(dt, 3), flush=True)
        with tmp.open() as f:
            assert sum(1 for _ in f) == len(prompts)
        tmp.rename(out)
    seal.commit(out.with_suffix(".json"), dict(
        study=task.fixed(), part=part, mode=mode, file=identity(out), n=len(prompts)
    ))


def run():
    validate()
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--panel", action="store_true", help="Complete the existing source, review and early-exit panels.")
    cli.add_argument("--meaning", action="store_true", help="Also finish the two existing oral checks.")
    cli.add_argument("--parts", nargs="+", choices=task.PARTS, default=task.PARTS)
    opt = cli.parse_args()
    if opt.check:
        test()
        return
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4"
    print(task.fixed(), flush=True)
    if "test" in opt.parts:
        seal.authorize_panel(task.MODEL, ("source", "review"))
    if opt.panel:
        exit_spoken.check()
    if opt.meaning:
        from .meaning import apply as meaning
        from .oral import Runner, apply as pairs
        from revisit import meaning as protocol
        assert seal.read(protocol.ROOT/"plan.json") == protocol.registry()
        worker = Runner(task.MODEL)
    else:
        worker = panel.Judge(task.MODEL)
    if opt.panel:
        for p in opt.parts:
            for phase in ("source", "review"):
                worker.assess(p, phase)
            exit_spoken.collect(worker, p)
    if opt.meaning:
        for p in opt.parts:
            pairs(worker, p, "check")
        for p in opt.parts:
            meaning(worker, p)
    for p in opt.parts:
        for mode in task.MODES:
            apply(worker, p, mode)
        task.report(p)


if __name__ == "__main__":
    run()
