"""One feedback stream for induction, key demonstrations and account ranking.

The signs used by the account model are inferred from final action rewards
after withholding the current opening's evidence from the key estimate.
No key parser, per-word numerical direction, intermediate label or account
cue list is used by the learned predictors. The public span extractor and
literal menu feasibility check remain part of the task interface.
"""
import argparse
from dataclasses import dataclass
import itertools
import math
from statistics import mean

import numpy as np

from . import induction as prior, local_vote as windows, relative_amount as amount, seal
from .aggregate import VIEWS
from .engine import RUN, cached, checksum, identity
from .infer import key
from .make import load, RESULTS
from .measure import summarize, inference
from .record import read, public, grade
from .search import Outcomes, eligible, audit, SEEDS

ROOT = RUN / "weak-reader"
GOALS = ("individual", "joint")
KEYS = ("bare", "demonstrated", "placebo")
SIZES = (4, 8)
CRITERIA = ("joint", "full", "unsupported", "hit")


def protocol():
    return dict(files={f: identity("revisit/" + f + ".py") for f in
                       ("weak_read", "relative_amount", "induction", "local_vote", "aggregate",
                        "fusion", "record", "policy", "measure", "fixed", "search", "seal")},
                data=identity(str(RESULTS/"manifest.json")),
                dictionaries={str(b):identity(str(prior.filename(b))) for b in SIZES},
                goals=list(GOALS), sizes=list(SIZES), keys=list(KEYS), trials=list(SEEDS),
                arms={k:list(v) for k,v in amount.DESIGNS.items()},
                main="rank-joint demonstrated", baseline="abs-joint demonstrated",
                prompt_control="rank-joint placebo", charges=[1280,2048,6144],
                note="Exploratory after dev inspection, before either original holdout seal")


def registered():
    obj = seal.read(ROOT/"design.json")
    assert obj == protocol()
    return checksum(obj)


def path(b, method, trial):
    return ROOT / "fit" / str(b) / (method+"-"+str(trial)+".json")


def inputs(turns, columns):
    def one(t, c):
        parsed = read(t)
        return amount.sample(parsed.account,parsed.marks,[c["account",v] for v in VIEWS])
    return [one(t,c) for t,c in zip(turns,columns,strict=True)]


def account_initial(values):
    return [int((math.fsum(z.scores) or z.scores[0]) < 0) for z in values]


def compose(turns, switches, marks):
    return [read(t).legal()[u ^ v] for t,u,v in zip(turns,switches,marks,strict=True)]


def sample(b):
    turns, cols, outcomes, calls = prior.observe(b)
    dictionary, labels = prior.induction(turns,cols,outcomes)
    stored = prior.learned(b)
    assert dictionary == stored["dictionary"]
    assert checksum(calls) == stored["receipt"] and checksum(labels.tolist()) == stored["targets"]
    assert np.all(np.abs(labels)==1) and len(calls)==1280
    return inputs(turns,cols), labels, dict(count=len(calls),receipt=checksum(calls))


def charge(rows, decisions, phase, log):
    scores = [grade(r,k) for r,k in zip(rows, decisions, strict=True)]
    result = Outcomes([x["hit"] for x in scores], [x["unsupported"] for x in scores])
    log.append(dict(count=len(scores),phase=phase,actions=checksum(decisions),
                    scores=checksum([result.hit,result.harm])))
    return result


@dataclass
class Screen:
    rows: list
    turns: list
    switches: list
    features: list
    matrix: dict

    @classmethod
    def make(cls,b,part,reference):
        rows = load(part)
        turns = list(map(public,rows))
        lexicon = prior.learned(b)["dictionary"]
        signs = [prior.coo(t) for t in turns]
        switches = [s.key_flip ^ lexicon[s.key]["direction"] for s in signs]
        features = inputs(turns,prior.inputs(b,part,turns))
        return cls(rows,turns,switches,features,amount.kernels(reference,features))

    def gate(self, model, part, log):
        before = compose(self.turns,self.switches,account_initial(self.features))
        after = compose(self.turns,self.switches,amount.decode(self.matrix,model,self.features))
        old = charge(self.rows,before,part,log)
        new = charge(self.rows,after,part,log)
        return eligible(old,new) if part=="screen" else audit(old,new)


def fit(b):
    stamp = registered()
    reference, labels, first = sample(b)
    phases = ("screen","confirm")
    bank = [Screen.make(b,p,reference) for p in phases]
    matrix = amount.kernels(reference,reference)
    for name in amount.DESIGNS:
        gram = amount.combine(matrix,name)
        for trial in SEEDS:
            rng = np.random.default_rng(key("early-exit",trial))
            group = np.sort(rng.choice(len(reference)//4,size=256,replace=False))
            order = (group[:,None]*4+np.arange(4)).ravel()
            for goal in GOALS:
                ix = order if goal=="joint" else rng.permutation(order)
                dual, score = windows.solve(gram[np.ix_(ix,ix)],labels[ix],goal=="joint")
                beta = np.zeros(len(gram))
                beta[ix] = dual
                model = dict(name=name,goal=goal,seed=trial,sample=group.tolist(),dual=beta.tolist(),
                             optimization=score,protocol=stamp)
                log = [first]
                ok, result = [x.gate(model,p,log) for x,p in zip(bank,phases,strict=True)]
                assert [x["count"] for x in log]==[1280,1024,1024,3072,3072]
                model.update(log=log,feedback=sum(x["count"] for x in log),screen=ok,
                             confirm=result,approved=bool(ok and result["accepted"]))
                seal.commit(path(b,name+"-"+goal,trial),model)
                print(b,name,goal,trial,"approved",model["approved"],"net",result["net"],"broken",result["breaks"],flush=True)


def infer_keys(b,part,turns,mode):
    assert mode in KEYS
    columns = [(i,cached(b,part,tag)) for style,i,tag in prior.tags() if style==mode]
    assert len(columns)==3
    seen = set(prior.learned(b)["dictionary"])
    decisions, by_text = [], {}
    for k,t in enumerate(turns):
        xy = prior.coo(t)
        assert xy.key not in seen
        scores = [prior.query(b,t,mode,j).value(column[k]["score"]) for j,column in columns]
        bit = int((math.fsum(scores) or scores[0]) < 0)
        local = bit ^ xy.key_flip
        assert by_text.setdefault(xy.key,local)==local
        decisions.append(bit)
    return decisions,by_text


def compare(rows,methods,values,metric):
    def quantity(k, name):
        summary = values[methods[name][k]["final"]]
        return summary["values"][metric]
    a,b = rows
    x = np.asarray([np.subtract(quantity(k,a),quantity(k,b)) for k in range(len(SEEDS))])
    out = inference(x.mean(axis=0),safety=metric=="unsupported")
    return out | dict(trials=x.mean(axis=1).tolist())


def report(b,part):
    stamp = registered()
    if part=="test":
        for size in SIZES:
            assert seal.finished(size)
    reference, _, _ = sample(b)
    rows = load(part)
    turns = list(map(public,rows))
    features = inputs(turns,prior.inputs(b,part,turns))
    matrix = amount.kernels(reference,features)
    endings = cached(b,part,"end")
    hypotheses = {s:infer_keys(b,part,turns,s) for s in KEYS}
    # The diagnostic reference is obtained only after the key predictions
    # are fixed. It cannot influence training, approval or decoding.
    from .heuristics import mechanical
    truth = [mechanical(read(t)) for t in turns]
    local = {}
    for t,bit in zip(turns,truth,strict=True):
        k = prior.coo(t)
        assert local.setdefault(k.key,bit ^ k.key_flip)==(bit ^ k.key_flip)
    assert all(x.keys()==local.keys() for _,x in hypotheses.values())
    count = {mode:sum(y[k]==v for k,v in local.items()) for mode,(_,y) in hypotheses.items()}
    count["n"] = len(local)
    conditions = {k:v[0] for k,v in hypotheses.items()} | {"given":truth}
    table = {}
    stats = {}
    def evaluate(mapping,marks):
        decisions = compose(turns,mapping,marks)
        id_ = checksum(decisions)
        if id_ not in table:
            out = summarize(rows,decisions,endings)
            assert out["means"]["flips_item"] == 1
            values = {k:[g[k] for g in out["groups"]] for k in CRITERIA}
            table[id_] = dict(scores={k:out["means"][k] for k in CRITERIA},values=values)
        return id_
    initial = account_initial(features)
    start = {style:evaluate(u,initial) for style,u in conditions.items()}
    for name,goal in itertools.product(amount.DESIGNS,GOALS):
        method = name+"-"+goal
        for trial in SEEDS:
            record = seal.read(path(b,method,trial))
            assert record["protocol"]==stamp and record["feedback"]==9472
            marks = amount.decode(matrix,record,features)
            for style, switches in conditions.items():
                raw = evaluate(switches,marks)
                final = raw if record["approved"] else start[style]
                stats.setdefault(method+"-"+style,[]).append(
                    dict(seed=trial, approved=record["approved"], candidate=raw, final=final))
        def result(style, field):
            return round(100*mean(table[v[field]]["scores"]["joint"] for v in stats[method+"-"+style]),2)
        print(b,part,method,sum(v["approved"] for v in stats[method+"-demonstrated"]),
              "raw given",result("given","candidate"),"approved",
              *[result(s,"final") for s in conditions],flush=True)
    lead = "rank-joint-demonstrated"
    tests = {}
    for other in ("abs-joint-demonstrated","rank-joint-placebo","rank-joint-bare",
                  "span-joint-demonstrated","rank-joint-given","rank-individual-demonstrated",
                  "words-joint-demonstrated"):
        tests[other] = {k:compare((lead,other),stats,table,k) for k in CRITERIA}
    report = dict(protocol=stamp,started=start,results=stats,outcomes=table,templates=count,
                  contrasts=tests,reference=lead,records=checksum(rows))
    seal.commit(ROOT/part/f"{b}.json",report)
    print(part,b,"key templates",count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("register","train","dev","test"))
    cli.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES)
    args = cli.parse_args()
    if args.phase == "register":
        if not (ROOT/"design.json").is_file():
            assert not any((seal.ROOT/f"seal-{b}.json").exists() for b in SIZES)
        amount.test()
        seal.commit(ROOT/"design.json",protocol())
        print(registered())
    else:
        for size in args.sizes:
            if args.phase=="train":
                fit(size)
            else:
                report(size,args.phase)
