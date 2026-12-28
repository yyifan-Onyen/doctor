"""Prepare hypothetical follow-ups to a *new* question. No answers are read.

The writer in the separate authoring analysis is unchanged. Here we charge
for writing a question even when the decision will be to stop. The control
uses exactly the same whitespace-delimited words in reverse order.
"""
import argparse
from dataclasses import replace
from functools import lru_cache
import time

import numpy as np

from drsi import ask_eval as writer, sharc_eval as ev
from revisit import sharc as d, sharc_code as code
from revisit.engine import MODELS, checksum, identity, prompt, weights
from revisit.infer import key
from revisit.seal import attest, commit, read


ROOT = d.ROOT/"lookahead"
VIEWS = ("proposed", "reverse")


def hypothetical(t, q):
    assert type(t) is d.Turn and type(q) is str and q
    yes = replace(t, history=t.history+((q, "Yes"),))
    no = yes.branch("No")
    text = ev.fmt(yes, code.PAIRED)
    assert text == ev.fmt(no, code.PAIRED)
    assert ev.selector(yes, code.PAIRED) == 0 and ev.selector(no, code.PAIRED) == 1
    return text


def variants(item):
    text = " ".join(item["text"].split())
    if item["finish"] != "stop" or not text:
        return None
    if any(x in text.casefold() for x in ("<|", "|>", "<think>", "</think>")):
        return None
    sham = " ".join(reversed(text.split()))
    assert sorted(sham.split()) == sorted(text.split())
    return text, sham


@lru_cache(None)
def tokenizer(b):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(MODELS[b]/"tokenizer.json"))


def arrange(b, turns, rows):
    # Work entirely within each instance, then merge identical LM calls.
    paired = [variants(r) for r in rows]
    assert len(paired) == len(turns)
    texts = [[hypothetical(t, q) for q in pair] if pair else None
             for t, pair in zip(turns, paired, strict=True)]
    unique = list(dict.fromkeys(x for pair in texts if pair for x in pair))
    limits = {}
    for i, j in writer.blocks(len(unique)):
        block = [prompt(s) for s in unique[i:j]]
        tokens = tokenizer(b).encode_batch(block, add_special_tokens=False)
        limits.update({x:len(a.ids) for x,a in zip(unique[i:j], tokens, strict=True)})
    bad = [bool(pair) and max(limits[p] for p in pair) >= ev.WINDOW for pair in texts]
    keep = [bool(pair) and not b for b,pair in zip(bad,texts,strict=True)]
    result = {}
    for k, name in enumerate(VIEWS):
        refs = {}
        idx = [refs.setdefault(pair[k],len(refs)) if ok else -1
               for ok,pair in zip(keep,texts,strict=True)]
        result[name] = (list(refs), idx, [limits[x] for x in refs])
    report = dict(seen=len(turns), invalid=paired.count(None), too_long=sum(bad), kept=sum(keep),
                  same=sum(k and pair[0]==pair[1] for k,pair in zip(keep,texts,strict=True)))
    assert report["invalid"]+report["too_long"]+report["kept"] == len(turns)
    return result, report


@lru_cache(None)
def inputs(b, part):
    from revisit import ahead_plan as a
    stamp = a.permitted(part)
    rows, cost = writer.columns(b, part, "write")
    data, info = arrange(b, d.public(part), rows)
    return data, dict(size=b, part=part, plan=stamp, writer=cost, audit=info,
                      model=identity(attest(b)), raw=checksum(rows), release=d.SHA)


def source(b, part, trial, name):
    assert trial in d.TRIALS and name in VIEWS
    data, prior = inputs(b, part)
    strings, idx, count = data[name]
    path = ev.adapter(b, trial, code.PAIRED)
    card = dict(**prior, trial=trial, view=name, adapter=weights(path),
                texts=checksum(strings), slots=checksum(idx), lengths=checksum(count),
                total=len(strings), tokens=code.ALPHABET)
    dest = ROOT/"records"/part/str(b)/f"{name}-{trial}"
    return dest, path, data[name], card


def check(rows, counts):
    assert len(rows) == len(counts)
    for r,c in zip(rows, counts, strict=True):
        assert 0 < c == r["input"] < ev.WINDOW
        assert r["finish"] == "menu" and r["output"] == 1
        assert r["seconds"] >= 0 and len(r["score"]) == 24 and np.isfinite(r["score"]).all()
        assert r["text"] == code.ALPHABET[np.argmax(r["score"])]


def forward(net, part, trial, name):
    dest, path, (texts, _, lengths), card = source(net.b, part, trial, name)
    commit(dest/"manifest.json", card)
    sig = checksum(card)
    receipt = []
    start = time.monotonic()
    for i, j in writer.blocks(len(texts)):
        target = dest/f"{i}.json"
        if not target.is_file():
            query = [(t, key("lookahead",t)) for t in texts[i:j]]
            rows = list(net.gen(query, alphabet=code.ALPHABET, adapter=path))
            check(rows, lengths[i:j])
            commit(target, dict(spec=sig, uuid=net.uuid, board=net.board, memory=net.memory, rows=rows))
        receipt.append([i, identity(target)])
        print(name, trial, j, len(texts), round(time.monotonic()-start, 1), flush=True)
    commit(dest/"done.json", dict(spec=sig, files=receipt))


def outputs(b, part, trial, name):
    base, _, (texts, idx, count), card = source(b, part, trial, name)
    assert read(base/"manifest.json") == card
    sig = checksum(card)
    receipt, rows = [], []
    for i,j in writer.blocks(len(texts)):
        file = base/f"{i}.json"
        item = read(file)
        assert item["spec"] == sig and item["board"] in (4,5,6,7)
        assert item["memory"] == .86 and len(item["uuid"]) >= 32
        check(item["rows"], count[i:j])
        rows.extend(item["rows"])
        receipt.append([i,identity(file)])
    record = read(base/"done.json")
    assert record == dict(spec=sig, files=receipt)
    price = {k:sum(r[k] for r in rows) for k in ("seconds","input","output")}
    price.update(receipt=checksum(record), unique=len(rows))
    scores = np.zeros((len(idx),24))
    ok = np.asarray(idx) >= 0
    if ok.any():
        scores[ok] = np.asarray([r["score"] for r in rows])[np.asarray(idx)[ok]]
    return scores, ok, price


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("dev","test"))
    parser.add_argument("size", type=int, choices=d.SIZES)
    parser.add_argument("board", type=int, choices=(4,5,6,7))
    args = parser.parse_args()
    b, part = args.size, args.part
    print(inputs(b,part)[1], flush=True)
    net = None
    for trial in d.TRIALS:
        for name in VIEWS:
            dest = source(b, part, trial, name)[0]
            if not (dest/"done.json").exists():
                if net is None:
                    net = ev.Reader(b, args.board)
                forward(net, part, trial, name)
            print(b, trial, name, outputs(b,part,trial,name)[2], flush=True)


if __name__ == "__main__":
    run()
