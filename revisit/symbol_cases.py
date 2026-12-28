"""Render a 2x2x2x2 test of word order and binding in the indirect key.

Each sentence has two independent operations. Reorder the complete associations
or exchange only the two symbols. Use the first to preserve the truth and the
second to change it. All sixteen forms are rendered from one public turn.
"""
import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import re

from . import key_switch as fit, link_cases as cases, link_reader as chain, seal, policy
from .engine import checksum, identity, RUN
from .record import public,read,grade

ROOT=RUN/"diagnostics"/"indirect-order"
SPEC=ROOT/"design.json"
SIZES=fit.SIZES
SEEDS=fit.SEEDS
OPS=tuple(product((0,1),repeat=4))
DOC="b6d3da9a610e260bd1a2c61045910d3c33c96f702cd1b1a6865ad24ded5ba111"
FILES=("symbol_cases.py","symbol_forward.py","symbol_run.sh","symbol_results.py","key_switch.py",
       "key_forward.py","key_effects.py","link_cases.py","link_reader.py","local_vote.py",
       "policy.py","record.py","heuristics.py","efficient.py","engine.py")


@lru_cache(None)
def selected():
    rows,ix=cases.matched("test")
    data=[rows[i] for i in ix]
    assert len(data)==1024 and len({r["source"]for r in data})==256
    for i,r in enumerate(data):
        assert (r["world"],r["variant"])==((i//2)%2,i%2)
        assert set(r["ids"])==set(range(6))
    return data


def altered(t,variant,op):
    e=read(t)
    a,b,u,v=op
    p,q=(b,a) if variant else (a,b)
    obj=tuple(e.items[j]for j in e.item_order()[::1-2*p])
    colors=tuple(e.marks[j]for j in e.marker_order("key")[::1-2*q])
    description=cases.render(obj,colors,variant,"shapes",(u^a,v^b))
    assert t.response.count("Key. "+e.key)==1
    return replace(t,response=t.response.replace("Key. "+e.key,"Key. "+description))


def independent(turn):
    """Parse by pairing slots by explicit syntax, separate from the chain reader."""
    e=read(turn)
    def parse(text):
        if text.startswith("I put "):
            m=re.fullmatch(r"I put a (star|ring) by (.+?) and a (star|ring) by (.+?)\. The (star|ring) is (\w+) and the (star|ring) is (\w+)\.",text)
            a,x,b,y,c,q,d,p=m.groups()
        else:
            m=re.fullmatch(r"The (\w+) symbol is a (star|ring), the (\w+) symbol a (star|ring)\. I gave (.+?) the (star|ring) and (.+?) the (star|ring)\.",text)
            q,c,p,d,x,a,y,b=m.groups()
        assert {a,b}=={c,d}=={"star","ring"}
        assert {x,y}==set(e.items) and {q,p}==set(e.marks)
        return e.items.index({a:x,b:y}[{q:c,p:d}[e.marks[0]]])
    return parse(e.key)


def wordbag(key):
    return Counter(re.findall(r"[\w]+|[^\w\s]",key))


def audit():
    examples={}
    allkeys=set()
    for i,row in enumerate(selected()):
        t=public(row)
        e=read(t)
        base=independent(t)
        assert base==(e.item_order()[0]^e.marker_order("key")[0]^1)
        seen=set()
        for op in OPS:
            a,b,u,v=op
            r=altered(t,row["variant"],op)
            new=read(r)
            assert replace(new,key=e.key)==e
            assert wordbag(new.key)==wordbag(e.key) and r.options==t.options
            assert new.key not in seen and (r==t)==(op==OPS[0])
            seen.add(new.key)
            allkeys.add(new.key)
            which=independent(r)
            assert which==base^u^v and chain.links(new)==which
            assert (new.item_order()[0]^new.marker_order("key")[0]^1)==base^a^b
            peer=selected()[i^(2*(u^v))]
            assert peer["source"]==row["source"] and peer["options"]==row["options"]
            hits=[j for j in range(6)if grade(peer,j)["hit"]]
            assert hits==[new.legal()[row["world"]^u^v]]
            label=(peer["truth"],which)
            assert label==examples.setdefault((r.dialog(),t.options),label)
        assert len(seen)==16
    assert 8192<=len(examples)<=16384
    return dict(uses=16384,unique_turns=len(examples),keys=len(allkeys),sources=256)


def features(b):
    # Include all three locally renamed key questions for isolated readings.
    return tuple(dict.fromkeys([*fit.features(b),*(("key",v)for v in policy.SYMMETRIC[0])]))


def inputs(b):
    feats=features(b)
    index={}
    for row in selected():
        t=public(row)
        for op in OPS:
            r=altered(t,row["variant"],op)
            for pair in feats:
                q=policy.query(r,*pair)
                if q.text not in index:index[q.text]=len(index)
    return list(index)


def design():
    from . import local_vote as lv
    previous=seal.read(fit.ROOT/"effects"/(DOC+".json"))
    assert checksum(previous)==DOC
    return dict(reason="exploratory, after the adverse effect for indirect descriptions at 8B",
                record=DOC,rows=checksum(selected()),operations=OPS,
                arms=["turn","set","window endpoints","window manual","window path","window local","window three"],
                measurements=["key","event","first","joint","wrong_close","all_correct","both_flips","both_stable"],
                target="Four under one phrase reversal, averaged over which phrase, versus original",
                contrasts="paired ranking gap and its change, in each size, simultaneous over four",
                n=20000,seed=74421,model={str(b):dict(features=features(b),choices=fit.configs(b),
                    fit=[identity(lv.filename(b,"constant","joint",s))for s in SEEDS])for b in SIZES},
                code=seal.digest([Path("revisit")/k for k in FILES]))


def token_audit(b):
    """Compare the actual token inventories of the two full-record questions."""
    from .engine import MODELS,prompt
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODELS[b],local_files_only=True)
    calls=0
    same=0
    widths=0
    for j in range(0,len(selected()),16):
        inputs=[prompt(policy.query(altered(public(r),r["variant"],op),axis,"joint").text)
                for r in selected()[j:j+16]for axis in policy.AXES for op in OPS]
        ids=tok(inputs,add_special_tokens=False,padding=False,return_attention_mask=False)["input_ids"]
        for k in range(0,len(ids),16):
            checked=ids[k:k+16]
            assert len(checked)==16
            same+=int(len(set(tuple(sorted(x))for x in checked))==1)
            widths+=int(len(set(len(x)for x in checked))==1)
            calls+=1
    return dict(stable=same,block_length=widths,blocks=calls)


def register():
    assert not SPEC.exists() and not (ROOT/"responses").exists()
    plan=design()
    plan["passed"]=audit()
    plan["vocabulary"]={str(b):token_audit(b)for b in SIZES}
    print("Tokenization",plan["vocabulary"],flush=True)
    plan["jobs"]={}
    for b in SIZES:
        texts=inputs(b)
        plan["jobs"][str(b)]=dict(n=len(texts),sha=checksum(texts))
        print("Planned",b,len(texts),flush=True)
    seal.commit(SPEC,plan)
    print("Design",checksum(plan),flush=True)


def proof(b):
    doc=seal.read(SPEC)
    assert checksum(design())==checksum({k:v for k,v in doc.items()if k not in ("passed","jobs","vocabulary")})
    texts=inputs(b)
    assert doc["jobs"][str(b)]==dict(n=len(texts),sha=checksum(texts))
    return texts,checksum(doc)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("check","lock","verify"))
    a=cli.parse_args().mode
    if a=="check":print("Validated",audit(),flush=True)
    if a=="lock":register()
    if a=="verify":
        for b in SIZES:print(b,proof(b)[1],flush=True)
