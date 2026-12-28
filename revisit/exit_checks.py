"""Do cheap verdicts survive changed wordings and removal of the key?

All policies use the fitted, screened and confirmed coefficients. No
test or development scores enter the choice of model or threshold.
"""
import argparse
from collections import Counter
from dataclasses import replace
import itertools
import re
from statistics import mean

from . import (aggregate, closing, contrast_terms, efficient, experts, margins,
               oral, oral_eval, orbit, plain, policy, seal, transfer)
from .engine import RUN, cached, checksum, identity
from .make import load
from .measure import inference
from .record import grade, passages, public, read
from .search import SEEDS
from .strong_rules import comparative

ROOT=efficient.ROOT/"checks"
PARTS=("dev","test")
TASKS=("orbit","post","plain","oral")
INDEX=("joint","hit","target","unsupported","invalid")


def models(b):
    yield "anchor",None
    for kind,metric in itertools.product(("existing","both"),efficient.OBJECTIVES):
        for t in SEEDS:
            d=seal.read(efficient.path(b,kind,metric,t))
            yield f"{kind}-{metric}-{t}",d["model"]["weights"] if d["accepted"] else None


def rotated(b,part):
    tag=part+"-orbit"
    rows=orbit.dataset(part)
    turns=list(map(public,rows))
    v=policy.read_columns(b,turns,tag,[("account",view) for view in efficient.VIEWS])
    ds=efficient.Block(rows,[efficient.observe(t,z) for t,z in zip(turns,v,strict=True)],
                       [read(t).marker_order("account")[0] for t in turns])
    results={}
    for name,model in models(b):
        decisions,calls,_=ds.evaluate(model)
        outcomes=orbit.summary(rows,decisions)
        results[name]=dict(decisions=checksum(decisions),cost=mean(calls),**outcomes)
        print(b,part,name,*(round(outcomes["means"][k]*100,2) for k in ("joint","all16","responsive","stable")))
    return results


def terminal(b,part):
    ds=efficient.data(b,part)
    plans,dup=closing.panel(b,part)
    strict={m:closing.metrics(ds.rows,plans,m)[1] for m in closing.QUALIFIED}
    results={}
    for name,model in models(b):
        decisions=ds.evaluate(model)[0]
        doc={m:closing.compose(ds.rows,v,decisions) for m,v in strict.items()}
        results[name]=dict(decisions=checksum(decisions),composed=doc)
        print(b,part,name,*(round(100*doc[k]["avg"]["six"],2) for k in ("menu","object","average","syntax")))
    return dict(results=results,replication=dup)


def first_mentions(e):
    # The unmarked reply may mention one object several times, especially
    # when explaining the original reason. Use only the first occurrence
    # as a slot. All other words are retained. No hidden boundaries.
    used=set()
    def f(m):
        x=m[0].lower()
        if x in used:
            return "it"
        used.add(x)
        return x
    body=re.sub(r"\b(?:blue|red)\b",f,e.account,flags=re.I)
    assert used==set(e.marks)=={"blue","red"}
    return replace(e,account=body)


def unmarked(turn,signals):
    e=first_mentions(passages(turn.opening,turn.response))
    return efficient.Observation((0,1),0,comparative(e),tuple(signals),
           tuple(map(aggregate.direction,experts.observe(e))),tuple(map(aggregate.direction,contrast_terms.observe(e))))


def evidence(turns,get):
    ts=oral_eval.assign(turns)
    cols=[get(margins.name(i)) for i in margins.ANCHOR]
    readers=[get("purpose-"+str(i)) for i in (0,1)]
    assert all(len(z)==len(turns) for z in cols+readers)
    options=[transfer.choices(t) for t in turns]
    parsed=[transfer.literal(t) for t in turns]
    learned=[[transfer.choose(z[i]["score"]) for z in readers] for i in range(len(turns))]
    signals=[]
    first=[]
    for i,t in enumerate(ts):
        scores=[margins.reader(t,j).value(col[i]["score"]) for j,col in enumerate(cols)]
        signals.append(unmarked(t,scores))
        first.append(passages(t.opening,t.response).marker_order("account")[0])
    return efficient.Block([],signals,first),options,{"literal":parsed,"reader":learned}


def classify(b,turns,get,valid,n):
    ds,options,status=evidence(turns,get)
    collection={}
    for name,model in models(b):
        y,calls,_=ds.evaluate(model)
        for classifier,levels in status.items():
            out=[-1]*n
            for i,j in enumerate(valid):
                obj=y[i]
                out[j]=options[i].get(obj,levels[i][obj])
            collection[name+"-"+classifier]=dict(acts=out,account_calls=mean(calls))
    return collection


def evaluate(rows,choices):
    assert len(rows)%4==0
    scores=[grade(r,z) for r,z in zip(rows,choices,strict=True)]
    table=[]
    for j in range(0,len(rows),4):
        s=scores[j:j+4]
        table.append(dict(joint=int(all(k["hit"] for k in s)),target=int(all(k["target"] for k in s)),
                           **{f:mean(k[f] for k in s) for f in ("hit","invalid","unsupported")}))
    return table


def aggregate_group(table,sel):
    summary={}
    for reader in ("literal","reader"):
        base=table["anchor-"+reader]["scores"]
        classes={"anchor":["anchor-"+reader]}
        for kind,metric in itertools.product(("existing","both"),efficient.OBJECTIVES):
            prefix=kind+"-"+metric
            classes[prefix]=[f"{prefix}-{t}-{reader}" for t in SEEDS]
        for m,names in classes.items():
            cols=[table[k]["scores"] for k in names]
            measure={k:mean(c[j][k] for c in cols for j in sel) for k in INDEX}
            changes=[mean(c[j]["joint"] for c in cols)-base[j]["joint"] for j in sel]
            summary[m+"-"+reader]=dict(n=len(sel),means=measure,paired=inference(changes),
                                      calls=mean(table[k]["account_calls"] for k in names))
    return summary


def no_key(b,part):
    rows=load(part)
    ts=list(map(transfer.visible,plain.dataset(part)))
    def source(k):
        return cached(b,part+"-plain",k)
    table=classify(b,ts,source,range(len(rows)),len(rows))
    for item in table.values():
        item["scores"]=evaluate(rows,item["acts"])
    stats=aggregate_group(table,range(len(rows)//4))
    print(b,part,"plain",{k:round(100*v["means"]["joint"],2) for k,v in stats.items()})
    return dict(table=table,stats=stats)


def speech(b,part):
    oral_eval.authorization(b,part)
    d=oral_eval.ROOT/part/str(b)
    record=seal.read(d/"completed.json")
    def get(k):
        f=d/(k+".json")
        assert record[k]==identity(f)
        return seal.read(f)["outputs"]
    rows=load(part)
    turns,ids=oral_eval.rowset(part)
    source=oral.cohort(part)[1]
    clean=set.intersection(*[{j for j,x in enumerate(oral.ratings(part,a)["rewrite"]) if x=="same"}
                             for a in oral.CHECKS])
    selected=[rows[j] for j in source]
    col=classify(b,[turns[j] for j in ids],get,ids,len(turns))
    unedited=seal.read(ROOT/"plain"/part/f"{b}.json")["table"]
    for k,v in col.items():
        v["scores"]=evaluate(selected,v["acts"])
        v["old"]=evaluate(selected,[unedited[k]["acts"][j] for j in source])
    groups=list(range(len(source)//4))
    cohort={"all":groups,"formed":[i for i in groups if all(4*i+j in set(ids) for j in range(4))],
            "same":[i for i in groups if all(4*i+j in clean and 4*i+j in set(ids) for j in range(4))]}
    stats={}
    for label,sel in cohort.items():
        if len(sel)<2:continue
        stats[label]=aggregate_group(col,sel)
        for reader in ("literal","reader"):
            names=[f"both-joint-{t}-{reader}" for t in SEEDS]
            pairs=[mean(col[k]["scores"][j]["joint"]-col[k]["old"][j]["joint"] for k in names) for j in sel]
            stats[label]["both-joint-"+reader]["change"]=inference(pairs)
        print(b,part,"oral",label,len(sel),*(round(100*stats[label][s]["means"]["joint"],2)
                                        for s in ("anchor-literal","both-joint-literal","anchor-reader","both-joint-reader")))
    return dict(table=col,stats=stats,cohort=cohort)


def scope():
    fn=("exit_checks","oral","oral_eval","orbit","plain","margins","closing","transfer","seal")
    families={f"{b}-{s}-{g}-{t}":identity(efficient.path(b,s,g,t))
              for b,s,g,t in itertools.product((4,8),("both","existing"),efficient.OBJECTIVES,SEEDS)}
    return dict(basis=checksum(efficient.scope()),models=families,code={n:identity(f"revisit/{n}.py") for n in fn})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("part",choices=("register",*PARTS))
    ap.add_argument("tasks",choices=TASKS,nargs="+")
    ap.add_argument("--sizes",nargs="+",type=int,choices=(4,8),default=(4,8))
    a=ap.parse_args()
    if a.part=="register":
        assert not any((RUN/"columns"/str(b)/"test").exists() for b in (4,8)) and set(a.tasks)==set(TASKS)
    seal.commit(ROOT/"protocol.json",scope())
    print(checksum(scope()),flush=True)
    for b,task in itertools.product(a.sizes,a.tasks):
        if a.part=="register":continue
        if a.part=="test":seal.finished(b)
        result={"orbit":rotated,"post":terminal,"plain":no_key,"oral":speech}[task](b,a.part)
        seal.commit(ROOT/task/a.part/f"{b}.json",result)
