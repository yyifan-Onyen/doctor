"""Supplementary judge audit on original prompts, with one vote per exact prompt.

An audit unit is a question when studying agreement, a cited use when
evaluating a policy, and a source when all four phrasings must pass.
Never reinterpret a failed parse as approval. The originally prefilled
reader and a separate family keep their original budgets and parsers.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import itertools
import json
import math
from statistics import mean

from . import exit_spoken as exit_review, meaning, mode_audit as opening, oral
from . import panel, seal, standard_input as inventory
from .engine import checksum, identity
from .make import load

OUT = inventory.plan.ROOT / "comparisons"


def compared(records, expected=None):
    """Report letter agreement, valid agreement, and errors with fixed denominators."""
    n, = {len(v) for v in records.values()}
    assert n > 0
    if expected is not None:
        assert len(expected) == n and "?" not in expected
    choices = {}
    for name, seq in records.items():
        counts = Counter(seq)
        correct = None if expected is None else sum(x == y for x, y in zip(seq, expected, strict=True))
        choices[name] = dict(n=n, counts=dict(counts), valid=n-counts["?"], correct=correct)
    agreement = {}
    for a, b in itertools.combinations(records, 2):
        x, y = records[a], records[b]
        cells = Counter(zip(x, y, strict=True))
        gross = sum(count for (p, q), count in cells.items() if p == q)
        valid = sum(count for (p, q), count in cells.items() if "?" not in (p, q))
        z = panel.agreement(x, y)
        assert abs(gross/n - z["agreement"]) < 1.e-10
        agreement[a+"+"+b] = dict(n=n, same=gross, parsed=valid, same_parsed=gross-cells["?","?"],
                                  kappa=z["kappa"], table={"/".join(k):v for k,v in cells.items()})
    return dict(n=n, readers=choices, pairs=agreement)


def groups(records, answers):
    """All four versions must pass. Consecutive blocks are checked at the caller."""
    out = {}
    for name, labels in records.items():
        rate = [v in q for v, q in zip(labels, answers, strict=True)]
        assert len(rate) % 4 == 0
        out[name] = [int(all(rate[j:j+4])) for j in range(0,len(rate),4)]
    return out


@lru_cache(None)
def normal(section, part):
    bank, cost = inventory.results(section, part)
    status = Counter(z["status"] for z in bank.values())
    bill = dict(sec=cost["elapsed"], records=checksum(cost), n=len(bank), status=dict(status),
                input=sum(z["input"] for z in bank.values()), output=sum(z["length"] for z in bank.values()))
    return {k:v["answer"] for k,v in bank.items()}, bill


@lru_cache(None)
def original(part, phase, model):
    path = panel.PANEL / part / phase / model
    spec = seal.read(path / "spec.json")
    inputs, meta = panel.design(part, phase)
    assert spec["prompts"] == checksum(inputs) and spec["map"] == checksum(meta)
    assert spec["model"] == panel.MODELS[model] and spec["n"] == len(inputs)
    file = path / "judgments.jsonl"
    rows = list(map(json.loads, file.read_text().splitlines()))
    byid = {z["id"]:panel.decode(z["text"],z["stop"]) for z in rows}
    assert len(byid) == len(rows) and set(inputs) == set(byid)
    return byid, identity(file)


def control():
    _, refs = panel.design("fit", "calibration")
    new, bill = normal("control", "dev")
    scores = {k:original("fit","calibration",k)[0] for k in panel.MODELS} | dict(normal=new)
    assert all(set(x) == {z["code"] for z in refs} for x in scores.values())
    def selection(pool):
        return compared({k:[v[r["code"]] for r in pool] for k,v in scores.items()},
                        [r["expected"] for r in pool])
    details = {label:selection([r for r in refs if r["label"] == label])
               for label in sorted({r["label"] for r in refs})}
    return dict(all=selection(refs), by_type=details, bill=bill, partition="fit")


def source(part, models):
    data = load(part)
    out = {}
    _, refs = panel.design(part, "source")
    ids = [z for z in refs if z["task"] == "read"]
    prose = [z for z in refs if z["task"] == "plausible"]
    assert [z["index"] for z in ids] == [z["index"] for z in prose] == list(range(len(data)))
    assert all(len({r["source"] for r in data[i:i+4]}) == 1 for i in range(0,len(data),4))
    labels = {m:original(part,"source",m)[0] for m in models}
    normal_labels, price = normal("prose",part)
    normal_labels = normal_labels.copy()
    evidence = {}
    for stage, reader in (("first",opening.small), ("complement",opening.rest)):
        truth, choices, token = reader(part,"normal")
        evidence[stage] = token
        assert len(choices) == 2*len(truth)
        for row, decision in zip(truth, choices[::2], strict=True):
            meta = ids[row["item"]]
            assert meta["expected"] == row["answer"] and meta["code"] not in normal_labels
            normal_labels[meta["code"]] = decision[0]
    assert all(set(normal_labels) == set(v) for v in labels.values())
    labels["normal"] = normal_labels
    read = {m:[v[r["code"]] for r in ids] for m,v in labels.items()}
    text = {m:[v[r["code"]] for r in prose] for m,v in labels.items()}
    answers = [r["expected"] for r in ids]
    out["read"] = compared(read, answers)
    out["natural"] = compared(text)
    passed = groups(read, answers)
    coherent = groups(text, ["AB"]*len(data))
    out["sources"] = {name:dict(n=len(passed[name]), read=sum(passed[name]), coherent=sum(coherent[name]),
                          both=sum(a*b for a,b in zip(passed[name],coherent[name],strict=True)))
                      for name in labels}
    out["sources"]["all"] = dict(n=len(data)//4,
        read=sum(map(all,zip(*passed.values(),strict=True))),
        coherent=sum(map(all,zip(*coherent.values(),strict=True))),
        both=sum(map(all,zip(*passed.values(),*coherent.values(),strict=True))))
    return out | dict(prose=price, name_logs=evidence)


def wordings(part, models):
    deck = oral.pairs(part)
    bank, cost = normal("wording",part)
    answers = {}
    refs = {}
    for m in models:
        path = oral.ROOT / part / f"check-{m}.jsonl"
        earlier = list(map(json.loads,path.read_text().splitlines()))
        refs[m] = identity(path)
        votes = []
        for task, old in zip(deck, earlier, strict=True):
            assert task["seed"] == old["seed"]
            votes.append(panel.decode(old["text"],old["finish"]))
        answers[m] = votes
    answers["normal"] = [bank[str(i)] for i in range(len(deck))]
    result = {}
    for kind in oral.TARGETS:
        chosen = [i for i,t in enumerate(deck) if t["kind"] == kind]
        assert sorted(deck[i]["i"] for i in chosen) == list(range(len(oral.prepared(part))))
        labels = {k:[deck[i]["order"]["ABC".index(v[i])] if v[i] in ("A","B","C") else "?"
                     for i in chosen] for k,v in answers.items()}
        key = {"same":"same","swap":"different"}.get(kind)
        result[kind] = compared(labels, [key]*len(chosen) if key else None)
    return dict(panel=result, evidence=refs, cost=cost)


def facts(part, models):
    # Original scores are logits under two fixed rotations. Never pool a
    # probability and an output letter. Restore the frame of each question.
    prompts = meaning.tasks(part)
    expected = meaning.gold(part)
    answers = {}
    records = {}
    for name in models:
        path = meaning.path(part,name)
        verified = meaning.predictions(part,name)
        records[name] = identity(path)
        results = []
        check = defaultdict(list)
        for q, r in zip(prompts, map(json.loads, path.read_text().splitlines()), strict=True):
            order = q["order"]
            assert q["seed"] == r["seed"] and len(order) == len(r["scores"])
            assert all(map(math.isfinite, r["scores"]))
            value = max(range(len(order)), key=lambda v: r["scores"][order.index(v)])
            results.append(value)
            check[q["version"], q["index"], q["axis"]].append(value)
        assert all(verified[key]["answers"] == opts for key,opts in check.items())
        answers[name] = results
    bank, cost = normal("semantics",part)
    result = []
    for i, q in enumerate(prompts):
        letter = bank[str(i)]
        result.append(None if letter == "?" else q["order"]["ABCDE".index(letter)])
    answers["normal"] = result
    by_version = {}
    for ver in meaning.VERSIONS:
        positions = [i for i,q in enumerate(prompts) if q["version"] == ver]
        indices = sorted({prompts[i]["index"] for i in positions})
        assert len(indices)*len(meaning.AXES)*meaning.VIEWS == len(positions)
        valid = [i for i,r in enumerate(oral.prepared(part)) if r["valid"]]
        assert indices == (list(range(len(expected))) if ver == "literal" else valid)
        metrics = {}
        for axis in (*meaning.AXES, "all"):
            section = [i for i in positions if axis == "all" or prompts[i]["axis"] == axis]
            key = [expected[prompts[i]["index"]][prompts[i]["axis"]] for i in section]
            rec = {k:[str(t[i]) if t[i] is not None else "?" for i in section] for k,t in answers.items()}
            hits = compared(rec, list(map(str,key)))
            strict = {}
            for k,v in answers.items():
                passes = defaultdict(list)
                for i,y in zip(section,key,strict=True):
                    passes[prompts[i]["index"]].append(v[i] == y)
                assert sorted(passes) == indices
                assert all(len(c) == meaning.VIEWS*(len(meaning.AXES) if axis=="all" else 1) for c in passes.values())
                strict[k] = dict(n=len(indices), correct=sum(map(all,passes.values())),
                                 n_matched=len(valid), matched=sum(all(passes[i]) for i in valid))
            metrics[axis] = dict(per_reading=hits, all_views=strict)
        by_version[ver] = metrics
    return dict(panel=by_version, evidence=records, cost=cost)


def speech_ratings(part, m, texts, refs):
    previous, sig = original(part,"review",m)
    directory = exit_review.ROOT / part / m
    doc = seal.read(directory/"plan.json")
    missing = seal.read(directory/"additional.json")
    ids = exit_review.subset(texts,previous,m)
    assert doc["reuse"] == sig and doc["order"] == checksum(ids)
    assert doc["prompts"] == checksum(texts) and doc["meta"] == checksum(refs)
    assert set(ids) == set(missing)
    extra = {h:panel.decode(r["text"],r["stop"]) for h,r in missing.items()}
    return previous | extra, [sig,checksum(doc),checksum(missing)]


def policy_metrics(rows, uses, scores):
    """Grade full paths under the same reader and stated stop rule, then aggregate seeds."""
    methods = defaultdict(dict)
    for u in uses:
        where = u["index"], u["task"]
        bank = methods[u["b"],u["method"],u["trial"]]
        assert where not in bank
        bank[where] = u
    batches = defaultdict(dict)
    rules = {name:(name,) for name in scores}
    if "mistral" in scores:
        rules.update(prior_pair=("mistral","oss120"), second_pair=("mistral","normal"))
    for (size, method, trial), bank in methods.items():
        positions = sorted(i for i,task in bank if task == "first")
        assert len(positions) % 4 == 0
        for i, j in enumerate(positions):
            assert j % 4 == i % 4 and rows[j]["source"] == rows[positions[4*(i//4)]]["source"]
            assert ((j,"final") in bank) == (rows[j]["truth"] < 2)
        results = {}
        for name, pair in rules.items():
            def accepts(rec):
                return int(rec["normal"] and all(scores[m][rec["code"]] == "A" for m in pair))
            start = [accepts(bank[i,"first"]) for i in positions]
            end = [ok * (accepts(bank[i,"final"]) if (i,"final") in bank else 1)
                   for i,ok in zip(positions,start,strict=True)]
            tests = {"first":start, "full":end}
            row = {k:mean(v) for k,v in tests.items()}
            row.update({"joint_"+k:mean(int(all(v[j:j+4])) for j in range(0,len(v),4))
                        for k,v in tests.items()})
            assert row["joint_full"] <= row["joint_first"] <= row["first"]
            assert row["joint_full"] <= row["full"] <= row["first"]
            results[name] = row
        batches[f"{size}/{method}"][str(trial)] = dict(n=len(positions)//4, values=results)
    table = {}
    for key, runs in batches.items():
        assert set(runs) in ({"None"},set(map(str,panel.TRIALS)))
        n, = {x["n"] for x in runs.values()}
        table[key] = dict(n=n, seeds=runs, mean={
            name:{k:mean(z["values"][name][k] for z in runs.values())
                  for k in ("first","full","joint_first","joint_full")}
            for name in rules})
    return table


def speech(part, models):
    rows = load(part)
    first, meta = panel.design(part,"review")
    extra, lookup = exit_review.plan(part)
    labels, refs = {}, {}
    for m in models:
        labels[m], refs[m] = speech_ratings(part, m, extra, lookup)
    labels["normal"], bill = normal("spoken",part)
    uses = meta+lookup
    ids = sorted(set(first) | set(extra))
    assert all(set(v) == set(ids) for v in labels.values())
    assert {q["code"] for q in uses} == set(ids)
    result = {}
    for task in ("first","final","all"):
        part_uses = [u for u in uses if u["task"] == task or task=="all"]
        unique = sorted({u["code"] for u in part_uses})
        result[task] = dict(uses=len(part_uses), unique=compared({k:[v[q] for q in unique]
                                                                  for k,v in labels.items()}))
    return dict(panel=result, scores=policy_metrics(rows,uses,labels), evidence=refs, cost=bill)


def report(section, part, models):
    stamp = inventory.verify()
    calls = dict(control=lambda p,_:control(), sources=source, speech=speech, wording=wordings, facts=facts)
    assert section != "control" or part == "dev"
    obj = calls[section](part,models)
    tag = "controls" if section=="control" else "-".join(models)
    result = dict(plan=stamp, program=identity(__file__), section=section, part=part, data=obj,
                  models=[*panel.MODELS,"normal"] if section=="control" else [*models,"normal"])
    seal.commit(OUT / tag / part / (section+".json"), result)
    print(part,section,tag,checksum(result),flush=True)
    return result


def selftest():
    a = compared(dict(x=["A","A","?","B"],y=["B","A","?","?"]), ["B","A","A","B"])
    assert a["readers"]["x"]["correct"] == 2
    assert a["pairs"]["x+y"]["same"] == 2 and a["pairs"]["x+y"]["same_parsed"] == 1
    assert a["pairs"]["x+y"]["parsed"] == 2
    assert groups(dict(x=["B","A","C","?"]),["AB"]*4) == {"x":[0]}
    uses = [dict(index=i, b=4, method="example", trial=None, task="first", normal=True, code=i)
            for i in range(4)]
    uses.append(uses[0] | {"task":"final", "code":4})
    rows = [dict(source="k",truth=i) for i in (1,2,3,4)]
    x = policy_metrics(rows,uses,dict(normal=list("AAAAB")))["4/example"]["mean"]["normal"]
    assert x == dict(first=1, full=.75, joint_first=1, joint_full=0)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("section",nargs="+",choices=("control","sources","speech","wording","facts","check"))
    p.add_argument("--both",action="store_true")
    args = p.parse_args()
    selftest()
    models = tuple(panel.MODELS) if args.both else ("oss120",)
    for item in args.section:
        if item == "check":
            continue
        for part in (("dev",) if item == "control" else inventory.PARTS):
            report(item,part,models)
