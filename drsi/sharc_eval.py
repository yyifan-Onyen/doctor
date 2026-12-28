"""One-step inference over public ShARC turns, without IDs or paired inputs.

A table predicts both hypothetical responses to the last question using the
same logits. A scalar model needs a second prompt for the hypothetical. The
official, factual score always uses that model's original factual output.
"""
import argparse
from functools import lru_cache
import os
import time

import numpy as np

from drsi import chat
from drsi import sharc_sft as sft
from revisit import sharc as data
from revisit import sharc_code as code
from revisit.engine import Engine, MODELS, checksum, identity, weights
from revisit.infer import key
from revisit.seal import attest, commit, read

FROZEN = ("base", "checklist")
OPTIONS = FROZEN + code.ARMS
CHECK = (
    "Decide from the rule, not general knowledge. First check whether the rule "
    "addresses the question. For each condition, use the background and replies to "
    "distinguish true, false, and unknown. Check negation, alternatives, and exceptions. "
    "Ask only when an unknown could change the answer. Return one action letter only."
)
VIEWS = ("ordinary", "no-rule", "no-history")
WINDOW = 1536


class Reader(Engine):
    def __init__(self, b, board, memory=0.86):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.uuid = sft.gpu(board)
        assert b in data.SIZES and 0.42 <= memory <= 0.9
        self.b, self.board, self.memory = b, board, memory
        self.model = str(MODELS[b])
        assert self.model == os.environ["DRSI_QWEN"]
        self.tok = AutoTokenizer.from_pretrained(self.model, local_files_only=True)
        chat.check(self.tok, [dict(role="user", content="Which?")])
        self.window = WINDOW
        self.llm = LLM(model=self.model, max_model_len=self.window, max_num_seqs=256,
                       dtype="bfloat16", gpu_memory_utilization=memory, enable_lora=True,
                       max_lora_rank=16, max_logprobs=32, disable_log_stats=True,
                       generation_config="vllm", seed=3107)
        self.adapters = {}


def fmt(turn, arm, view="ordinary"):
    assert arm in OPTIONS and view in VIEWS and type(turn) is data.Turn
    if view == "no-rule":
        turn = data.replace(turn, rule="(withheld)")
    if view == "no-history":
        turn = turn.without()
    if arm == "checklist":
        return f"{code.DIRECTIONS}\n\n{code.body(turn, False)}\n\n{CHECK}"
    return code.prompt(turn, code.SINGLE if arm == "base" else arm)


def selector(turn, arm, view="ordinary"):
    if not turn.history or arm in FROZEN or view == "no-history":
        return None
    return code.position(turn, arm)


def pair(turn, arm, view="ordinary"):
    """Return factual and synthetic slot indices, never another record."""
    active = selector(turn, arm, view)
    text = fmt(turn, arm, view)
    if not turn.history or view == "no-history":
        return ((text, active),)
    if active is not None:
        return ((text, 0), (text, 1))
    return tuple((fmt(turn.branch(reply), arm, view), None) for reply in data.LABELS[:2])


@lru_cache(maxsize=8)
def inputs(part, arm, view):
    assert part in ("dev", "test")
    turns = data.public(part)
    addresses = tuple(pair(t, arm, view) for t in turns)
    unique = {}
    for t, opts in zip(turns, addresses, strict=True):
        own = t.observed() if len(opts) == 2 else 0
        assert opts[own] == (fmt(t, arm, view), selector(t, arm, view))
        unique.setdefault(opts[own][0], len(unique))
    factual = len(unique)
    # Additional synthetic scalar inputs form a trailing block. They never
    # affect ordering or group membership of factual model requests.
    for opts in addresses:
        for text, _ in opts:
            unique.setdefault(text, len(unique))
    endpoints = tuple(tuple((unique[text], side) for text, side in opts) for opts in addresses)
    return list(unique), endpoints, factual


def adapter(b, trial, arm):
    if arm in FROZEN:
        assert trial == 0
        return None
    logs, path = sft.paths(b, trial, arm)
    receipt = read(logs/"done.json")
    assert receipt["weights"] == weights(path)
    meta = read(logs/"begun.json")
    assert receipt["start"] == checksum(meta)
    assert meta["info"]["release"] == sft.manifest(b, trial, arm)
    return path


def meta(b, part, arm, trial, view):
    path = adapter(b, trial, arm)
    texts, ends, factual = inputs(part, arm, view)
    return dict(size=b, model=identity(attest(b)), part=part, method=arm, seed=trial, view=view,
                bundle=data.SHA, prompts=checksum(texts), slots=checksum(ends), actual=factual, total=len(texts),
                adapter=weights(path), alphabet=code.ALPHABET, package=sft.files(),
                evaluator=identity("drsi/sharc_eval.py"), runner=identity("drsi/sharc_eval.sh"))


def folder(b, part, arm, trial, view):
    assert arm in OPTIONS and view in VIEWS and part in ("dev", "test") and b in data.SIZES
    assert trial in ((0,) if arm in FROZEN else data.TRIALS)
    return data.ROOT / "scores" / part / str(b) / f"{arm}-{trial}-{view}"


def blocks(n, actual):
    for start, stop in ((0, actual), (actual, n)):
        for i in range(start, stop, 512):
            yield i, min(i+512, stop)


def generate(model, part, arm, trial, view):
    b = model.b
    path = adapter(b, trial, arm)
    base = folder(b, part, arm, trial, view)
    texts, _, actual = inputs(part, arm, view)
    spec = meta(b, part, arm, trial, view)
    commit(base/"manifest.json", spec)
    rec = []
    start = time.time()
    for i, j in blocks(len(texts), actual):
        dest = base/f"{i}.json"
        if not dest.is_file():
            batch = [(t, key("sharc", t)) for t in texts[i:j]]
            result = list(model.gen(batch, alphabet=code.ALPHABET, adapter=path))
            assert len(result) == len(batch)
            assert all(x["output"] == 1 and x["input"] < WINDOW for x in result)
            commit(dest, dict(spec=checksum(spec), board=model.board, accelerator=model.uuid,
                              memory=model.memory, rows=result))
        rec.append((i, identity(dest)))
    commit(base/"done.json", dict(spec=checksum(spec), chunks=rec))
    print("Scored", part, b, arm, trial, view, actual, len(texts), round(time.time()-start, 2),
          checksum(rec), flush=True)


@lru_cache(maxsize=12)
def columns(b, part, arm, trial, view):
    base = folder(b, part, arm, trial, view)
    spec = meta(b, part, arm, trial, view)
    assert read(base/"manifest.json") == spec
    expected = checksum(spec)
    receipt = read(base/"done.json")
    out = []
    segments = []
    for i, j in blocks(spec["total"], spec["actual"]):
        path = base/f"{i}.json"
        payload = read(path)
        assert payload["spec"] == expected and len(payload["rows"]) == j-i
        out.extend(payload["rows"])
        segments.append([i, identity(path)])
    assert receipt == dict(spec=expected, chunks=segments)
    scores = np.array([r["score"] for r in out])
    assert scores.shape == (spec["total"], len(code.ALPHABET)) and np.isfinite(scores).all()
    costs = {}
    for label, rows in (("actual", out[:spec["actual"]]), ("total", out)):
        costs[label] = dict(sequences=len(rows), input=sum(x["input"] for x in rows),
                            seconds=sum(x["seconds"] for x in rows))
    return scores, costs, checksum(receipt)


def readouts(b, part, arm, trial, view="ordinary"):
    scores, costs, signature = columns(b, part, arm, trial, view)
    _, endpoints, _ = inputs(part, arm, view)
    values = []
    for opts in endpoints:
        p = [code.distribution(scores[i], side) for i, side in opts]
        values.append(p if len(p) == 2 else [p[0], p[0]])
    return np.array(values), costs, signature


def own(values, turns):
    assert values.shape == (len(turns), 2, 4)
    idx = np.array([t.observed() if t.history else 0 for t in turns], dtype=int)
    return values[np.arange(len(turns)), idx]


def check():
    turns = data.public("dev")
    for arm in OPTIONS:
        for view in VIEWS:
            texts, endpoints, n = inputs("dev", arm, view)
            all_inputs = [fmt(t, arm, view) for t in turns]
            assert texts[:n] == list(dict.fromkeys(all_inputs))
            assert len(set(texts)) == len(texts)
            if arm in (code.PAIRED, code.RANDOM, code.SEPARATE):
                assert n == len(texts)
            for t, opts in zip(turns, endpoints, strict=True):
                if len(opts) == 2:
                    assert (opts[0][0] == opts[1][0]) == (selector(t, arm, view) is not None)
                if view == "no-history":
                    assert len(opts) == 1 and opts[0][1] is None
            print(arm, view, len(turns), n, len(texts), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("dev", "test", "check"))
    parser.add_argument("size", type=int, choices=data.SIZES)
    parser.add_argument("board", type=int, choices=(4, 5, 6, 7))
    parser.add_argument("--arms", nargs="+", choices=OPTIONS, default=OPTIONS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=data.TRIALS, default=data.TRIALS)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=("ordinary",))
    parser.add_argument("--memory", type=float, default=0.86)
    args = parser.parse_args()
    if args.part == "check":
        check()
        return
    if args.part == "test":
        from revisit.sharc_lock import verify
        verify()
    jobs = [(arm, trial, view) for arm in args.arms
            for trial in ((0,) if arm in FROZEN else args.seeds) for view in args.views]
    pending = []
    for arm, trial, view in jobs:
        if (folder(args.size, args.part, arm, trial, view)/"done.json").exists():
            columns(args.size, args.part, arm, trial, view)
        else:
            adapter(args.size, trial, arm)
            pending.append((arm, trial, view))
    if pending:
        model = Reader(args.size, args.board, args.memory)
        for arm, trial, view in pending:
            generate(model, args.part, arm, trial, view)
            columns(model.b, args.part, arm, trial, view)


if __name__ == "__main__":
    main()
