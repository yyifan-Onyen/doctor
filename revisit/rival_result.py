"""Check the paired-interpretation outputs and produce a blinded task summary.

Every public reading is resolved before diagnostic labels are used.
The eight key types, 142 written pairs and registered interview sources
are different units and are kept in different arrays.
"""
import argparse
from itertools import product
from statistics import mean

import numpy as np

from . import rival_tables as r, weak_read as w
from .engine import cached, checksum, identity
from .record import read, public
from .search import SEEDS
from .seal import commit, read as get

CHOICES = ("first", "second", "paired")


def prediction(b,part):
    document = get(r.output(b,part))
    keys, prompts = r.prompts(b, part)
    inputs = r.bank(part)
    assert document["stamp"]==dict(registration=r.registered(),size=b,split=part,
                                   questions=checksum(prompts),records=checksum(keys))
    assert prompts.keys()==document["columns"].keys()==document["tokens"].keys()
    decisions, breakdown = {}, {}
    for tag, values in document["columns"].items():
        readings = values["values"]
        lengths = document["tokens"][tag]
        assert len(readings)==len(lengths)==2*len(keys)
        assert all(0<x<=r.LIMIT for x in lengths)
        decoded = {word:r.readout(readings[2*i:2*i+2]) for i,word in enumerate(keys)}
        per = []
        for control in CHOICES:
            out = [decoded[x.key][control] ^ x.key_flip for x in inputs]
            decisions[f"{tag}-{control}"] = out
        for x in inputs:
            per.append(lengths[2*keys.index(x.key)]+lengths[2*keys.index(x.key)+1])
        breakdown[tag] = dict(ties=sum(x["tie"] for x in decoded.values()),
                              agree=sum(x["agreement"] for x in decoded.values()),
                              n=len(keys),tokens=mean(per),maximum=max(per),
                              seconds=sum(values["times"]),recorded_tokens=sum(lengths))
    return decisions,breakdown


def basic(b,part):
    registered = r.registered()
    return dict(registered=registered,script=identity(__file__),size=b,part=part,
                readings=identity(str(r.output(b,part))))


def dest(b,part):
    return r.ROOT / part / f"summary-{b}.json"


def tasks(b,part):
    predictions, info = prediction(b,part)
    truth = [u^v^x["a"]^x["b"] for x in get(r.link_diverse.ROOT / "corpus.json")["rows"]
             for u,v in product((0,1),repeat=2)]
    checked = get(r.link_diverse.ROOT / "audited.json")["audit"]["approved"]
    assert len(checked)==142 and sum(checked)==33 and len(truth)==568
    data={}
    for arm,values in predictions.items():
        bundles=[values[k:k+4] for k in range(0,len(values),4)]
        a=[x==y for x,y in zip(truth,values,strict=True)]
        outcomes=[int(all(a[k:k+4])) for k in range(0,len(a),4)]
        # Both single exchanges must change the assignment and the double
        # exchange must return to the first one. The answer can still be wrong.
        ok=[int(a==d and b==c and a!=b) for a,b,c,d in bundles]
        assert all(q<=s for q,s in zip(outcomes,ok,strict=True))
        item=dict(whole=sum(outcomes),checked=sum(x*v for x,v in zip(outcomes,checked,strict=True)),
                  accuracy=mean(a),consistent=sum(ok),per_key=outcomes)
        data[arm]=item
        print(part,b,arm,item["whole"],item["checked"],item["consistent"],round(item["accuracy"]*100,2))
    base = basic(b,part)
    commit(dest(b,part),dict(base=base,scores=data,columns=info))


def run(b,part):
    if part=="links":
        return tasks(b,part)
    preds, info=prediction(b,part)
    original=get(w.ROOT / part / f"{b}.json")
    assert original["protocol"]==w.registered()
    fit_rows,_,_=w.sample(b)
    rows=w.load(part)
    turns=list(map(public,rows))
    assert original["records"]==checksum(rows)
    features=w.inputs(turns,w.prior.inputs(b,part,turns))
    basis=w.amount.kernels(fit_rows,features)
    end=cached(b,part,"end")
    reference=w.account_initial(features)
    marks=[]
    for trial in SEEDS:
        model=get(w.path(b,"rank-joint",trial))
        assert model["protocol"]==original["protocol"]
        marks.append(w.amount.decode(basis,model,features) if model["approved"] else reference)
    # Published comparison under identical account predictions.
    fixed = w.infer_keys(b,part,turns,"demonstrated")[0]
    for i,word in enumerate(marks):
        ref=checksum(w.compose(turns,fixed,word))
        assert ref==original["results"]["rank-joint-demonstrated"][i]["final"]
    preds["demonstrated-queries"]=fixed
    # Only now use the task grammar to count diagnostic key errors.
    from .heuristics import mechanical
    truth=[mechanical(read(t)) for t in turns]
    table={}
    plans={}
    for arm,values in preds.items():
        key_ok={}
        for t,y,z in zip(turns,truth,values,strict=True):
            status=int(y==z)
            k=w.prior.coo(t).key
            assert status==key_ok.setdefault(k,status)
        digests=[]
        for group in marks:
            actions=w.compose(turns,values,group)
            index=checksum(actions)
            digests.append(index)
            if index not in table:
                d=w.summarize(rows,actions,end)
                assert all(x["flips_item"]==1 for x in d["groups"])
                table[index]=dict(means={k:d["means"][k] for k in w.CRITERIA},
                                  per={k:[g[k] for g in d["groups"]] for k in w.CRITERIA})
        result={k:mean(table[ix]["means"][k] for ix in digests) for k in w.CRITERIA}
        plans[arm]=dict(keys=len(key_ok),correct=sum(key_ok.values()),actions=digests,avg=result,
                        agreements=checksum(key_ok))
        if arm.endswith(("paired","queries")):
            print(part,b,arm,sum(key_ok.values()),len(key_ok),
                  *(round(100*result[k],2) for k in ("joint","full","unsupported")))
    primary="demonstrated-verify-paired"
    contrasts={}
    for ref in ("demonstrated-verify-first","demonstrated-verify-second",
                "demonstrated-choose-paired","placebo-verify-paired","bare-verify-paired",
                "demonstrated-queries"):
        cols={}
        for k in w.CRITERIA:
            diffs=np.array([np.subtract(table[l]["per"][k],table[q]["per"][k])
                            for l,q in zip(plans[primary]["actions"],plans[ref]["actions"],strict=True)])
            cols[k]=w.inference(diffs.mean(0),safety=k=="unsupported")|dict(seeds=diffs.mean(1).tolist())
        contrasts[ref]=cols
    commit(dest(b,part),dict(base=basic(b,part),scores=plans,columns=info,outcomes=table,
                             proposal=primary,contrasts=contrasts))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part",choices=("dev","links","test"))
    cli.add_argument("--sizes",nargs="+",type=int,choices=w.SIZES,default=w.SIZES)
    args=cli.parse_args()
    for size in args.sizes:
        run(size,args.part)
