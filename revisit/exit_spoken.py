"""No-menu application. Select an item from public words and score its speech.

The two judge families rate the same utterances. We reuse identical
judgment prompts and explicitly account for each previously unseen one.
"""
import argparse
from collections import defaultdict
import itertools
import json
from statistics import mean

from . import (aggregate, contrast_terms, efficient, exit_checks, experts, margins,
               open_interview as spoken, panel, panel_result, seal)
from .engine import RUN, checksum, identity
from .heuristics import mechanical
from .infer import key
from .make import load
from .measure import inference
from .record import passages
from .search import SEEDS
from .strong_rules import comparative

ROOT=efficient.ROOT/"speech"
OBJECTIVES=("joint","individual")
MODES=("cue","literal")


def choices(b,part,turns):
    assert all(not t.options for t in turns)
    # Every request is an account-only prompt. Recompute its text from
    # the menu-free transcript before using the cached scores.
    scores=margins.observe(b,turns,part,margins.ANCHOR)
    table=[]
    for t,v in zip(turns,scores,strict=True):
        e=passages(t.opening,t.response)
        obj=efficient.Observation((0,1),mechanical(e),comparative(e),tuple(v[j] for j in margins.ANCHOR),
            tuple(map(aggregate.direction,experts.observe(e))),tuple(map(aggregate.direction,contrast_terms.observe(e))))
        table.append((obj,e.marker_order("account")[0]))
    decisions={}
    for g,t in itertools.product(OBJECTIVES,SEEDS):
        d=seal.read(efficient.path(b,"both",g,t))
        assert d["accepted"]
        decisions[g,t]=[efficient.predict(obj,d["model"]["weights"],first)[0] for obj,first in table]
    return decisions


def control(b,part,rows,turns,decisions):
    doc=seal.read(efficient.ROOT/part/f"{b}.json")
    for g,t in itertools.product(OBJECTIVES,SEEDS):
        out=decisions[g,t]
        # Menu and references enter only this separate, post-hoc check.
        from .record import public,read
        actions=[read(public(row)).legal()[obj] for row,obj in zip(rows,out,strict=True)]
        old=doc["results"][f"both-{g}"]["approved"][SEEDS.index(t)]
        assert checksum(actions)==old["actions"]
        for i,target in enumerate(out):
            status,reason=spoken.initial_purpose(turns[i],target)
            info=read(public(rows[i]))
            assert status==info.status[target]
            if status==2:assert reason==info.purpose[target]


def response(r,turn,target,mode,generated):
    if mode=="cue":return generated[target]
    first=spoken.say(turn,target)
    final=None
    # A precomputed continuation is counted only if the opener passes.
    if r["truth"]<2:
        item=passages(turn.opening,turn.response).items[target]
        reply=spoken.after_valid_request(r)
        final=f"You returned to {item}. You first looked at it to "+reply.removeprefix("I first looked at it to ")
    return dict(first=first,final=final,stop=True,stop_final=True if final else None)


def plan(part,sizes=(4,8)):
    rows=load(part)
    turns=list(map(spoken.interview,rows))
    indices=panel.cohort(rows,part)
    inputs={}
    lookup=[]
    def add(prompt,**meta):
        code=checksum(prompt)
        assert inputs.setdefault(code,prompt)==prompt
        lookup.append(meta|dict(code=code))
    for b in sizes:
        decisions=choices(b,part,turns)
        control(b,part,rows,turns,decisions)
        outputs=list(zip(*(spoken.expand(b,part,rows,f"cue-{j}") for j in (0,1)),strict=True))
        for mode,g,t in itertools.product(MODES,OBJECTIVES,SEEDS):
            for i in indices:
                target=decisions[g,t][i]
                r=rows[i]
                item=response(r,turns[i],target,mode,outputs[i])
                meta=dict(index=i,b=b,method=f"{mode}-{g}",trial=t)
                add(panel.rating(r,item["first"]),**meta,task="first",normal=item["stop"])
                if r["truth"]<2:
                    add(panel.rating(r,item["final"],item["first"]),**meta,task="final",normal=item["stop_final"])
    return inputs,lookup


def original(part,name):
    directory=panel.PANEL/part/"review"/name
    ref,look=panel.design(part,"review")
    spec=seal.read(directory/"spec.json")
    assert spec["prompts"]==checksum(ref) and spec["map"]==checksum(look)
    path=directory/"judgments.jsonl"
    scores={}
    with path.open() as f:
        for v in map(json.loads,f):
            assert v["id"] not in scores
            scores[v["id"]]=panel.decode(v["text"],v["stop"])
    assert set(scores)==set(ref)
    return scores,identity(path)


def subset(inputs,old,name):
    return sorted(set(inputs)-set(old),key=lambda h:key("shuffle-rubric",name,h))


def collect(judge,part):
    from vllm import SamplingParams
    name=judge.name
    inputs,look=plan(part)
    old,digest=original(part,name)
    order=subset(inputs,old,name)
    spec=dict(backend=name,version=panel.MODELS[name],prompts=checksum(inputs),meta=checksum(look),
              reuse=digest,n=len(inputs),additional=len(order),order=checksum(order),temperature=0,limit=12)
    dest=ROOT/part/name
    seal.commit(dest/"plan.json",spec)
    target=dest/"additional.json"
    print(name,part,len(inputs),"total",len(order),"previously unseen",flush=True)
    if target.exists():
        assert set(order)==set(seal.read(target))
        return
    replies={}
    for i in range(0,len(order),512):
        keys=order[i:i+512]
        texts=[dict(prompt_token_ids=judge.tokens(inputs[h])) for h in keys]
        assert max(len(x["prompt_token_ids"]) for x in texts)<=1524
        params=[SamplingParams(temperature=0,max_tokens=12,seed=key("rating",h)) for h in keys]
        out=judge.engine.generate(texts,params,use_tqdm=False)
        for h,y in zip(keys,out,strict=True):
            s=y.outputs[0]
            replies[h]=dict(text=s.text.strip(),stop=s.finish_reason,
                            tokens=len(s.token_ids),context=len(y.prompt_token_ids))
    assert set(order)==set(replies)
    seal.commit(target,replies)


def combined(part):
    texts,look=plan(part)
    versions={}
    counts={}
    for name in panel.MODELS:
        scores,f=original(part,name)
        d=ROOT/part/name
        spec=seal.read(d/"plan.json")
        delta=seal.read(d/"additional.json")
        additions=subset(texts,scores,name)
        assert spec["reuse"]==f and spec["order"]==checksum(additions)
        assert spec["prompts"]==checksum(texts) and spec["meta"]==checksum(look) and set(delta)==set(additions)
        scores.update({h:panel.decode(o["text"],o["stop"]) for h,o in delta.items()})
        versions[name]=scores
        counts[name]=dict(prompts=len(texts),new=len(delta))
    result=defaultdict(dict)
    for x in look:
        k=(x["b"],x["method"],x["trial"])
        result[k][x["index"],x["task"]]=x|dict(labels={m:s[x["code"]] for m,s in versions.items()})
    return result,counts


def report(part):
    rows=load(part)
    all_scores,counts=combined(part)
    results={}
    for b in (4,8):
        relevant={(m,t):v for (size,m,t),v in all_scores.items() if size==b}
        for mode,g in itertools.product(MODES,OBJECTIVES):
            method=mode+"-"+g
            records=[panel_result.counted(rows,method,t,relevant) for t in SEEDS]
            groups=[]
            for R in zip(*records,strict=True):
                assert len({r["source"] for r in R})==1
                groups.append({k:mean(v[k] for v in R) for k in R[0] if k!="source"}|dict(source=R[0]["source"]))
            means={k:mean(v[k] for v in groups) for k in groups[0] if k!="source"}
            results[f"{b}-{method}"]=dict(n=len(groups),means=means,groups=groups)
            print(part,b,method,len(groups),*(round(100*means[k],2) for k in ("ok","joint_ok","joint_end")))
    diffs={}
    for b in (4,8):
        x,y=[results[f"{b}-{m}-joint"]["groups"] for m in MODES]
        assert [v["source"] for v in x]==[v["source"] for v in y]
        diffs[str(b)]={k:inference([v[k]-u[k] for v,u in zip(x,y,strict=True)])
                       for k in ("joint_ok","joint_end")}
    seal.commit(ROOT/part/"report.json",dict(counts=counts,results=results,contrasts=diffs))


def check():
    doc=dict(study=checksum(exit_checks.scope()),arms=MODES,goals=OBJECTIVES,
             code={s:identity(f"revisit/{s}.py") for s in ("exit_spoken","panel","panel_result","open_interview")},
             driver=identity("drsi/panel_finish.py"))
    seal.commit(ROOT/"design.json",doc)
    print(checksum(doc),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("check","register","dev","test"))
    a=p.parse_args()
    if a.part=="check":
        x,y=plan("dev",(4,))
        print(len(x),len(y))
    else:
        check()
        if a.part!="register":
            if a.part=="test":seal.authorize_panel("mistral",["review"])
            report(a.part)
