"""Reconstruct logical work and audit held trainer logs.

A logical request is charged even on a cache hit. Measured seconds in a
shared column are a batched throughput estimate. We account for physical
cache hits separately and never allocate a shared computation to two runs
when summing machine-wide use.
"""
import argparse
from collections import Counter
from functools import lru_cache
import itertools
import json
from statistics import mean

from drsi import binary_scope,last_question
from . import baselines,duel,policy,search
from .engine import RUN,atomic,cached,checksum,column,weights
from .fusion import label
from .make import load
from .record import grade,LETTERS
from .search import SEEDS,LIMIT

HERE=RUN/"audit"/"cost"


def fetch(p):
    return json.loads(p.read_bytes())


@lru_cache(160)
def log(b,phase,name):
    return cached(b,phase,name)


def usage(rows):
    x=Counter()
    for r in rows:
        x["input"]+=r["input"]
        x["output"]+=r["output"]
        x["calls"]+=1
        x["batch_seconds"]+=r["seconds"]
    return x


def searches(b):
    folder=RUN/"search"/str(b)
    specs=[f"evidence-{task}-{t}" for t in SEEDS for task in ("paired","hidden")]
    specs+=["single"]+[f"prompt-paired-{t}" for t in SEEDS]
    stored={}
    out={}
    for name in specs:
        spec=fetch(folder/(name+".json"))
        costs=Counter()
        bank=set()
        unique=Counter()
        for action in spec["ledger"]:
            cfg=search.config_tuple(action["cfg"])
            phase=action["split"]
            indices=search.flat(action["groups"])
            assert len(indices)==action["feedback"]
            costs.update(feedback=len(indices))
            if name.startswith("prompt-"):
                wanted=[j for j in indices if (phase,j,cfg) not in stored]
                if wanted:
                    tag="sentence-"+checksum([cfg,wanted])[:16]
                    block=cached(b,phase,tag)
                    assert len(block)==len(wanted)
                    for i,r in zip(wanted,block,strict=True):stored[phase,i,cfg]=r
                parts=[("prompt",cfg,[(i,stored[phase,i,cfg]) for i in indices])]
            else:
                parts=[]
                for axis,views in zip(policy.AXES,cfg,strict=True):
                    for view in views:
                        rows=log(b,phase,policy.tag(axis,view))
                        parts.append((axis,view,[(i,rows[i]) for i in indices]))
            for a,v,data in parts:
                costs.update(usage(row for _,row in data))
                fresh=[]
                for i,row in data:
                    ident=phase,a,v,i
                    if ident not in bank:
                        bank.add(ident)
                        fresh.append(row)
                unique.update(usage(fresh))
        assert costs["feedback"]==spec["feedback"]<=LIMIT
        out[name]=dict(logical=dict(costs),distinct_question_views=dict(unique))
    return out


def alternatives(b):
    out={}
    for name,t in itertools.product(baselines.OPTIMIZERS,SEEDS):
        key=f"{name}-{t}"
        result=baselines.ROOT/str(b)/key/"result.json"
        if not result.exists():continue
        z=fetch(result)
        total=Counter()
        for call in z["ledger"]:
            col=cached(b,"opt-"+key,call["tag"])
            amount=usage(col)
            assert amount["input"]==call["input"] and amount["output"]==call["output"]
            assert len(col)==call["n"]
            total.update(amount)
            total.update(feedback=call["feedback"],clipped=call["clipped"],incomplete=call["incomplete"])
        assert total["feedback"]==z["feedback"]<=LIMIT
        out[key]=dict(logical=dict(total),elapsed=z["elapsed"])
    return out


@lru_cache(4)
def targets(arm):
    data=load("fit")
    if arm=="menu":
        return [{c:grade(r,c)["hit"] for c in LETTERS} for r in data]
    return binary_scope.inputs(data,arm)[1]


def audit_training(b,learner,trial,arm="menu"):
    name=f"{learner}-{b}-{trial}"+("-"+arm if arm!="menu" else "")
    folder=RUN/"adaptation"/name
    if not (folder/"done.json").exists():return
    z=fetch(folder/"done.json")
    spec=fetch(folder/"spec.json")
    assert z["steps"]==128 and z["feedback"]==LIMIT
    assert weights(z["adapter"])==z["weights"]
    expected=targets(arm)
    draws=last_question.schedule(trial,len(expected))
    order=[i for i in draws for _ in range(8)]
    assert len(order)==LIMIT
    results=dict(name=name,seconds=z["seconds"],start=z.get("start",z["end"]-z["seconds"]),
                 end=z["end"],total=z.get("total_seconds",z["seconds"]),peak=z.get("peak_gib"),
                 feedback=z["feedback"],resumed=z.get("resumed",False),steps=z["steps"])
    if learner=="ppo":
        from .ppo_evidence import details
        state=details(folder,spec,z,b)
        results.update(decision_cache=state,resumed=bool(state['restored']))
        results["total"]+=state['prefix_table_seconds']
    tokens=Counter()
    if learner=="sft":
        pool=fetch(folder/"pool.json")
        assert checksum(pool)==spec["pool_hash"] and len(pool)==spec["draws"]==LIMIT
        col=log(b,"fit","base" if arm=="menu" else label(arm))
        for (i,y,w),j in zip(pool,order,strict=True):
            assert i==j and expected[i][y]==w
            tokens.update(input=col[i]["input"],output=1,calls=1,correct=w)
        assert spec["unique"]==len({i for i,y,w in pool if w})
        assert tokens["correct"]==spec["passed"]
        train=fetch(folder/"counts.json")
        assert train["output"]==LIMIT
        results.update(unique=spec["unique"],supervised=train)
    else:
        step_scores=[]
        for j in range(128):
            pack=fetch(folder/f"draw-{j:03d}.json")["samples"]
            assert len(pack)==256
            for (i,y,w,n,k),target in zip(pack,order[j*256:(j+1)*256],strict=True):
                assert i==target and expected[i][y]==w and k==1 and n>0,(i,target,y,w,n,k)
                tokens.update(input=n,output=k,calls=1,correct=w)
            binary=[x[2] for x in pack]
            step_scores.append(dict(reward=mean(binary),mixed=sum(
               len(set(binary[q:q+8]))>1 for q in range(0,256,8))))
        results.update(online=step_scores)
    assert tokens["calls"]==LIMIT
    results["sampled"]=dict(tokens)
    return results


def training(b):
    reports={}
    for kind in ("menu",*duel.fusion.ARMS):
        for m in (("sft","grpo","ppo") if kind=="menu" else ("sft","grpo")):
            for t in SEEDS:
                row=audit_training(b,m,t,kind)
                if row is not None:
                    reports[row["name"]]=row
    return reports


def evalcost(b,part):
    if part=="test":
        from .seal import finished
        assert finished(b)
    out={}
    for where in (part,part+"-orbit",part+"-plain"):
        for path in sorted((RUN/"columns"/str(b)/where).glob("*.jsonl")):
            rows=fetch(path.with_suffix(".json"))
            if path.stem=="thinking":continue
            data=cached(b,where,path.stem)
            assert len(data)==rows["n"]
            logical=usage(data)
            measured=usage(r for r in data if not r["memoized"])
            out[where+"/"+path.stem]=dict(logical=dict(logical),executed=dict(measured))
    return out


def audit(b,part):
    learned=training(b)
    searches_=searches(b)
    others=alternatives(b)
    task=evalcost(b,part)
    if part=="test":assert len(learned)==21 and len(others)==9
    record=dict(search=searches_,training=learned,external=others,evaluation=task)
    atomic(HERE/part/f"{b}.json",record)
    print(b,len(learned),"audited runs",len(task),"decoding columns",flush=True)
    for t in ("paired","hidden"):
        raw=[searches_[f"evidence-{t}-{s}"]["logical"] for s in SEEDS]
        print(t,{k:round(mean(v[k] for v in raw),2) for k in raw[0]})
    for k,r in learned.items():
        print(k,round(r["seconds"],1),r["sampled"]["input"],r["sampled"]["correct"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=("dev","test"))
    a=cli.parse_args()
    for b in (4,8):audit(b,a.part)
