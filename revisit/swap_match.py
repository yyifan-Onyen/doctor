"""Matched forward-only references in the same CPU Qwen runtime as the probe.

We use the public one-turn API, coalesce byte-identical prompts for offline
inference, then replay each frozen procedure with its own view and sign.
No probabilities are transferred from a different engine on the fresh set.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import time

import numpy as np

from . import cascade_run, margins, swap_state as st
from .engine import prompt, identity, checksum
from .policy import replace
from .record import public
from .seal import commit, read as get
from .search import SEEDS
from .strong_rules import program
from .swap_fit import choose

DIGITS = ("red", "blue")
EXTRA = ("swap", "options", "both", "list", "list-inverse", "complete", "complete-inverse")
ROOT = st.ROOT / "forward"


def selected(b):
    c = margins.selections(b)
    return {name: config for name, config in c.items() if name.startswith("calibrated-")}


def recipes(b):
    ids = {j for cfg in selected(b).values() for j in cfg} | {0,1,2}
    return tuple(str(t) for t in sorted(ids)) + EXTRA


def opinion(t, name):
    # Always emit the coefficient restoring the *alphabetical* mark order,
    # even when the first-mentioned object has the second alphabetical mark.
    if name.isdigit():
        return margins.reader(t, int(name))
    first = margins.reader(t, 0)
    local = st.canon(t)
    if name in ("swap", "options", "both"):
        x, y = first.text.split("\nA. red\nB. blue\n")
        assert local in x
        if name != "options":
            x = x.replace(local, replace(local, DIGITS, DIGITS[::-1]))
        opts = ("red", "blue") if name == "swap" else ("blue", "red")
        text = f"{x}\nA. {opts[0]}\nB. {opts[1]}\n{y}"
        return margins.Query(text, first.orient * (1 if name == "both" else -1))
    inv = name.endswith("-inverse")
    surface = replace(local, DIGITS, DIGITS[::-1]) if inv else local
    if name.startswith("list"):
        text = (f'I looked at both red and blue. Here is my account.\n"{surface}"\n'
                'Which one did I personally go back to, according to my final account?\n'
                'A. red\nB. blue\nGive just the letter.')
    elif name.startswith("complete"):
        text = (f'I saw a red item and a blue item. I went back to only one of them.\n'
                f'My account was as follows.\n{surface}\n'
                'Complete the summary "I personally looked twice at ___."\n'
                'A. red\nB. blue\nChoose A or B. Give only the letter.')
    else:
        raise ValueError(name)
    return margins.Query(text, first.orient * (-1 if inv else 1))


def prompts(turns, name):
    sign = []
    strings = []
    for t in turns:
        q = opinion(t, name)
        strings.append(prompt(q.text))
        sign.append(q.orient)
    return strings, np.asarray(sign, dtype=int)


def forward(model, strings):
    bank = {s:j for j,s in enumerate(dict.fromkeys(strings))}
    inv = np.asarray([bank[x] for x in strings])
    ids = model.tokenizer(list(bank), add_special_tokens=False)["input_ids"]
    lengths = np.array(list(map(len, ids)), dtype=np.int32)
    order = np.argsort(lengths, kind='stable')
    assert lengths.max() < 320
    values = []
    begin = time.time()
    with model.torch.inference_mode():
        for i in range(0, len(order), st.BATCH):
            values.append(model.forward([ids[j] for j in order[i:i+st.BATCH]], []))
            if i % (40*st.BATCH) == 0 and i > 0:
                print('batch', i, len(order), round(time.time()-begin, 2), flush=True)
    margin = np.concatenate(values)[np.argsort(order)][inv]
    assert np.isfinite(margin).all()
    return dict(values=margin.tolist(), tokens=lengths[inv].tolist(), unique=len(order),
                seconds=time.time()-begin, actual=int(lengths.sum()), meta=model.meta)


def file(b, part, name):
    return ROOT / str(b) / part / f"{name}.json"


def observe(turns, b, part, name, model=None):
    texts, signs = prompts(turns, name)
    ref = file(b, part, name)
    stamp = dict(extractor=identity(st.__file__), script=identity(__file__),
                 size=b, part=part, name=name, inputs=checksum(texts), model=st.MODELS[b].name)
    if model and not ref.exists():
        assert model.b == b and model.device == 'cpu'
        commit(ref, dict(**forward(model, texts), stamp=stamp))
    doc = get(ref)
    assert doc['stamp'] == stamp and doc['unique'] == len(set(texts))
    assert len(doc["values"]) == len(doc["tokens"]) == len(turns)
    delta = np.asarray(doc["values"], dtype=float)
    assert np.all(np.isfinite(delta))
    prob = np.tanh(delta/2)
    prob[delta == 0.] = 1.e-12
    return signs * prob, signs * delta, doc


@lru_cache(maxsize=12)
def interpreter(b, t):
    return cascade_run.Interpreter.build(b, t)


@dataclass
class Reference:
    size: int
    turns: list
    columns: dict
    logit: dict
    tokens: dict

    @classmethod
    def build(cls, b, part):
        inputs = list(map(public, st.corpus(part)))
        v, m, l = {}, {}, {}
        for n in recipes(b):
            v[n], m[n], z = observe(inputs, b, part, n)
            l[n] = z['tokens']
        return cls(b, inputs, v, m, l)

    def legacy(self):
        data = {}
        sig = [{int(k):float(x[i]) for k,x in self.columns.items() if k.isdigit()}
               for i in range(len(self.turns))]
        for label, cfg in {"key-numbers": margins.ANCHOR, **selected(self.size)}.items():
            data[label] = [margins.decide(t, v, cfg) for t, v in zip(self.turns, sig, strict=True)]
        data["hand"] = []
        for t in self.turns:
            e = margins.read(t)
            data["hand"].append(e.legal()[margins.mechanical(e)^program(e)])
        counts = {}
        for seed in SEEDS:
            r = interpreter(self.size, seed)
            for mode in cascade_run.MODES:
                path = [r.act(t, s.__getitem__, mode) for t,s in zip(self.turns, sig, strict=True)]
                label = f"{mode}-{seed}"
                data[label] = [row[0] for row in path]
                counts[label] = [row[1] for row in path]
        return data, counts

    def proposals(self):
        # Translate all margins to the first mention's coordinates.
        orientation = np.array([margins.reader(t,0).orient for t in self.turns])
        rel = {k:v*orientation for k,v in self.logit.items()}
        groups = dict(index=("0",), reverse=("swap",),
                      index_names=("0","swap"), index_letters=("0","options"),
                      index_cross=("0","both"), four=("0","swap","options","both"),
                      list_single=("list",), list_pair=("list","list-inverse"),
                      complete_single=("complete",), complete_pair=("complete","complete-inverse"),
                      renderings=("0","swap","list","list-inverse","complete","complete-inverse"))
        return {k: np.mean([rel[n] for n in v], axis=0) for k,v in groups.items()}

    def direct(self):
        return {k:[choose(t, z) for t, z in zip(self.turns, val, strict=True)]
                for k, val in self.proposals().items()}


def confirm():
    for b in (4,8):
        t = list(map(public, st.corpus("dev")))
        for name in recipes(b):
            s, d = prompts(t, name)
            assert len(set(s)) == len(t)//2
            for i in range(0,len(t),4):
                assert s[i:i+2] == s[i+2:i+4]
                assert all(v in (-1,1) for v in d[i:i+4])
        x = Reference(b, t, {n:np.ones(len(t)) for n in recipes(b)},
                      {n:np.ones(len(t)) for n in recipes(b)}, {})
        assert len(x.direct()) == 11
        assert all(len(a)==len(t) for a in x.legacy()[0].values())
        print(b, recipes(b), checksum(selected(b)), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("check", "dev", "reserve"))
    a.add_argument("--size", type=int, choices=(4,8))
    a.add_argument("--views", nargs="+")
    args = a.parse_args()
    if args.part == "check":
        confirm()
    else:
        assert args.size
        ts = list(map(public, st.corpus(args.part)))
        model = st.Model(args.size)
        for tag in (args.views if args.views else recipes(args.size)):
            assert tag in recipes(args.size)
            _, _, info = observe(ts, args.size, args.part, tag, model)
            print(args.size, args.part, tag, info["unique"], round(info["seconds"], 2), flush=True)
