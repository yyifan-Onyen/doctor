"""Swap only the phrasing of the key in a public interview.

This follow-up is explicitly conditional on the choices made by the existing
searches. The meaning of each key, the two objects, their order, mark names,
layout, speaker history and menu stay fixed. No new model fits.
"""
import argparse
from dataclasses import replace
from functools import lru_cache
from itertools import product, permutations
from pathlib import Path

from . import order_sweep as net, seal, second, policy
from .engine import checksum, identity, RUN
from .record import read, public, grade
from .make import load

ROOT=RUN/"diagnostics"/"key-rendering"
SPEC=ROOT/"design.json"
ORIGINAL={"dev":1,"test":2}
STYLES=(0,1,2)
SIZES=(4,8)
SEEDS=(27,37,47)
ARMS=("hidden","paired")
SCRIPTS=["key_switch.py","key_forward.py","key_outcomes.py","key_replay.sh",
         "second.py","policy.py","record.py","order_sweep.py","search.py","engine.py"]


@lru_cache(None)
def configs(b):
    assert b in SIZES and seal.finished(b)
    return tuple(tuple(net.compact(net.saved(b,t,arm))["config"]for arm in ARMS)for t in SEEDS)


@lru_cache(None)
def features(b):
    return tuple((axis,v)for j,axis in enumerate(policy.AXES)for v in policy.VIEWS
                 if any(v in config[j]for pair in configs(b)for config in pair))


def change(row,part,style):
    turn=public(row)
    e=read(turn)
    assert row["items"]==list(e.items)
    def gen(f,x,y,u,v):
        return second.legend(f,row["level"],x,y,u,v,row["variant"])
    matches=[(x,y,u,v)for x,y in permutations(e.items)for u,v in permutations(e.marks)
             if gen(ORIGINAL[part],x,y,u,v)==e.key]
    ((x,y,u,v),)=matches
    target=gen(style,x,y,u,v)
    assert turn.response.count("Key. "+e.key)==1
    edited=replace(turn,response=turn.response.replace("Key. "+e.key,"Key. "+target))
    reading=read(edited)
    assert replace(reading,key=e.key)==e
    assert reading.item_order()==e.item_order() and reading.marker_order("key")==e.marker_order("key")
    assert (edited==turn)==(style==ORIGINAL[part])
    item_bit=int((x==e.items[0])!=(u==e.marks[0]))
    # Keep only immutable parameters for checking changes between worlds.
    return edited,item_bit


def audit(part):
    items=load(part)
    for style in STYLES:
        group=[]
        bits=[]
        for r in items:
            t,k=change(r,part,style)
            group.append(r|dict(response=t.response))
            bits.append(k)
        second.check(group)
        for i in range(0,len(items),4):
            u,v=bits[i:i+2]
            assert u==v
            assert bits[i+2:i+4]==[u^int(items[i]["passage"]==0)]*2
            for row in group[i:i+4]:
                valid=[y for y in range(6)if grade(row,y)["hit"]]
                assert len(valid)==1 and valid[0] in read(public(row)).legal()
    return len(items)


def inputs(b):
    """Group by exact query text, before tokenization. No outcome is supplied."""
    index={}
    for part in ORIGINAL:
        rows=load(part)
        for style in STYLES:
            for row in rows:
                turn,_=change(row,part,style)
                for axis,view in features(b):
                    text=policy.query(turn,axis,view).text
                    if text not in index:index[text]=len(index)
    return list(index)


def baseline(b,part):
    rows=load(part)
    turns=[public(r)for r in rows]
    cols=policy.read_columns(b,turns,part,features(b))
    proofs=[]
    for t,pair in zip(SEEDS,configs(b),strict=True):
        for arm,config in zip(ARMS,pair,strict=True):
            path=RUN/"analysis"/part/str(b)/f"{arm}-{t}.json"
            actions=seal.read(path)["decisions"]
            guessed=[policy.render(r,f,config) for r,f in zip(turns,cols,strict=True)]
            assert actions==guessed
            proofs.append(identity(path))
    return proofs


def check():
    return dict(status="exploratory after the original sign reversal and a component recombination pilot",
                input="only Key replaced, both development and held-out interviews",
                conditions=STYLES,original=ORIGINAL,sizes=SIZES,arms=ARMS,seeds=SEEDS,
                cell="binary four-decision success",contrast="paired minus hidden",
                effects=["key policy shared replacement","account policy shared replacement",
                         "wording replacement","wording by key family","effects on each score channel"],
                engine="Transformers bf16 SDPA, one batch order and no caching for all texts",
                configs={str(b):configs(b)for b in SIZES},
                sources={k:checksum(load(k))for k in ORIGINAL},
                scripts=seal.digest([Path("revisit")/f for f in SCRIPTS]))


def register():
    assert not (ROOT/"responses").exists()
    d=check()
    d["issued"]={}
    for part in ORIGINAL:print("Verified items",part,audit(part),flush=True)
    for b in SIZES:
        pre={part:baseline(b,part) for part in ORIGINAL}
        texts=inputs(b)
        d["issued"][str(b)]=dict(n=len(texts),digest=checksum(texts),fields=features(b),replay=pre)
        print("Registered",b,len(texts),features(b),flush=True)
    seal.commit(SPEC,d)
    print("Design",checksum(d),flush=True)


def proof(b):
    record=seal.read(SPEC)
    assert checksum(check())==checksum({k:v for k,v in record.items() if k!="issued"})
    texts=inputs(b)
    known=record["issued"][str(b)]
    assert known["n"]==len(texts) and known["digest"]==checksum(texts)
    return texts,checksum(record)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("test","lock"))
    a=p.parse_args()
    if a.mode=="test":
        for part in ORIGINAL:
            print(part,audit(part),flush=True)
            for b in SIZES:print(b,len(baseline(b,part)),flush=True)
    else:register()
