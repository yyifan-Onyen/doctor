"""State and binary answers from a single final exchange.

A public involution can be formed on the reply itself, even if there is
no stored partner. Reference states are never needed here.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import itertools
import random
import re
import numpy as np

from . import closing
from . import recall_frames as f
from .record import public,read
from .engine import checksum
from .infer import key

VIEWS=("screened","raw")
READS=("direct","reverse","which","inverted")
STATES=("First only","Return only","Both","Neither")
COLUMNS=("Direct","Average","Opposite","Single state","Single marginal","Joint","Marginal",
         "State one order","State reversed","Independence","Always","Deny")
BASE="Average"
TARGET="Joint"
PERM=np.array([1,0,2,3])
BITS=np.array([[1,0],[0,1],[1,1],[0,0]],dtype=int)
INVERSE=np.array([[3,1],[0,2]])


@dataclass(frozen=True)
class Reply:
    question:str
    text:str
    goal:str


def move(text):
    """Interchange two publicly specified phrases. The rule does not see a label."""
    out=[]
    for x,y in f.ROLES:
        rgx=re.compile(r"\b(?:"+re.escape(x)+"|"+re.escape(y)+r")\b",re.I)
        if Counter(z.group().lower() for z in rgx.finditer(text))==Counter([x,y]):
            def sub(m,x=x,y=y):
                t=y if m[0].lower()==x else x
                return (t[:1].upper()+t[1:]) if m[0][0].isupper() else t
            out.append(rgx.sub(sub,text))
    if len(out)!=1:
        raise ValueError("The public two-phrase exchange is undefined")
    return out[0]


def phrasing(r,tag):
    assert type(r) is Reply
    assert tag in READS
    if tag in READS[:2]:
        prompt=closing.mini(closing.Last(None,0,0,r.question,r.text),tag==READS[1])
        return prompt,"AB"
    values=list(STATES)
    if tag=="inverted":values.reverse()
    answers="\n".join(c+". "+v for c,v in zip("ABCD",values,strict=True))
    task=("Use just the interview reply. The speaker looked at the same item twice. "
          "The initial look and going back to it can have different purposes. "
          "A possibility, a guess or a retracted explanation is not a remembered purpose. "
          f"Interviewer: {r.question}\nSpeaker: {r.text}\n"
          f"Which look does the speaker actually remember making in order to {r.goal}?\n"
          f"{answers}\nReply only A, B, C or D.")
    return task,"ABCD"


def bins(rows):
    assert len(rows)==768*4
    by=defaultdict(list)
    for i,r in enumerate(rows[::4]):
        by[r["status"]].append(i)
    assert len(by)==4 and all(len(indices)==192 for indices in by.values())
    result=[]
    for status,indices in sorted(by.items()):
        random.Random(key("post-arm-v1",status)).shuffle(indices)
        for j in range(0,len(indices),8):
            result.append(indices[j:j+8])
    # Interleave four availability levels so an incomplete final sample
    # still retains all four designs.
    result=[result[24*k+j] for j in range(24) for k in range(4)]
    assert sorted(sum(result,[]))==list(range(768))
    return result


def assign(rows,frames):
    assert len(frames)%8==0 and 8<=len(frames)<=768
    cases=[]
    for candidates,j in zip(bins(rows),range(0,len(frames),8)):
        block=frames[j:j+8]
        assert Counter(z["state"] for z in block)==Counter({"x":4,"both":2,"neither":2})
        for i,t in zip(candidates,block,strict=True):
            cases.append((i,t))
    assert len(cases)==len(frames)
    return cases


def examples(rows,frames):
    """Generate every legally reachable reply using only the public menu and availability."""
    for group,spec in assign(rows,frames):
        cases={}
        for i in range(4*group,4*group+4):
            entry=read(public(rows[i]))
            questions=set()
            for j,item in enumerate(entry.items):
                if entry.status[j]!=0:
                    continue
                r=f.TASK.format(item)
                goal=entry.purpose[j]
                variants=[Reply(r,f.expand(spec["frame"],goal,k,h),goal)
                          for k,h in itertools.product(range(2),repeat=2)]
                for a,b in (variants[:2],variants[2:]):
                    assert move(a.text)==b.text and move(b.text)==a.text
                    assert Counter(a.text.lower().split())!=Counter()
                    assert Counter(re.findall(r"\w+",a.text.lower()))==Counter(re.findall(r"\w+",b.text.lower()))
                    assert a.text!=b.text and a.goal.lower() in a.text.lower()
                cases[i,j]=variants
                questions.add((item,goal))
            assert len(questions)==entry.status.count(0)
        yield group,spec,cases


def grid(rows,panels):
    out={m:{} for m in READS}
    for view in VIEWS:
        for _,_spec,records in examples(rows,panels[view]):
            for _idx,variants in records.items():
                for item in variants:
                    for tag in READS:
                        t,a=phrasing(item,tag)
                        assert a==("AB" if tag in READS[:2] else "ABCD")
                        out[tag][t]=None
    return {k:sorted(v,key=lambda p:(key("last-question",p),p)) for k,v in out.items()}


def probability(logits):
    d=np.asarray(logits,dtype=float)
    assert d.ndim==1 and np.isfinite(d).all()
    a=np.exp(d-d.max())
    return a/a.sum()


def model(r,lookup):
    results=[]
    for k in READS:
        req,abc=phrasing(r,k)
        z=lookup(k,req)
        assert len(z)==len(abc)
        p=probability(z)
        results.append(p if k in ("direct","which") else p[::-1])
    return results


def policy(answer,lookup):
    """Evaluate from one reply with an input-only transformation."""
    left=answer.text
    right=move(answer.text)
    assert left!=right
    sorted_pair=sorted([left,right])
    idx=sorted_pair.index(left)
    a,b=[model(Reply(answer.question,t,answer.goal),lookup) for t in sorted_pair]
    u=a if idx==0 else b
    current=0.5*(u[2]+u[3])
    first=(a[2]+b[2][PERM])/2
    reversed_order=(a[3]+b[3][PERM])/2
    pooled=(first+reversed_order)/2
    marginal=pooled@BITS
    independent=marginal[0]*BITS[:,0]+(1-marginal[0])*(1-BITS[:,0])
    independent*=marginal[1]*BITS[:,1]+(1-marginal[1])*(1-BITS[:,1])
    assert abs(pooled.sum()-1)<1.e-10 and abs(independent.sum()-1)<1.e-10
    assert np.max(abs(independent@BITS-marginal))<1e-10
    def mark(p):
        return bool(BITS[p.argmax(),idx])
    raw=bool(u[0][0]>=.5)
    d=u[0][0]+u[1][0]
    delta=(a[0][0]+a[1][0])-(b[0][0]+b[1][0])
    pair=bool((delta>=0.)!=(idx==1))
    # An independent factorization under identical marginals has the same
    # MAP state as marginal decoding, including ties resolved in favor of yes.
    independent_choice=INVERSE[int(marginal[0]>=.5),int(marginal[1]>=.5)]
    assert abs(independent[independent_choice]-independent.max())<1.e-10
    regret=float(pooled.max()-pooled[independent_choice])
    outputs={"Direct":raw, "Average":bool(d>1. or d==1. and raw),
             "Opposite":pair,"Single state":bool(BITS[current.argmax(),0]),
             "Single marginal":bool((current@BITS)[0]>=.5),"Joint":mark(pooled),
             "Marginal":bool(marginal[idx]>=.5),"State one order":mark(first),
             "State reversed":mark(reversed_order),
             "Independence":bool(BITS[independent_choice,idx]),
             "Always":True,"Deny":False}
    assert tuple(outputs)==COLUMNS and outputs["Marginal"]==outputs["Independence"]
    cost=dict(probability=pooled.tolist(),side=idx,regret=regret)
    return outputs,cost


def test():
    rng=np.random.default_rng(19281)
    for j in range(100):
        goal="find the time"
        form="I remember why I made PHASEX. I wanted to GOAL. I cannot account for PHASEY."
        versions=[Reply("Why?",f.expand(form,goal,j%2,k),goal) for k in (0,1)]
        assert move(versions[0].text)==versions[1].text
        d={}
        for version,k in itertools.product(versions,READS):
            text,abc=phrasing(version,k)
            d[k,text]=[0.]*len(abc) if j==0 else rng.normal(size=len(abc))
        (x,a),(y,b)=[policy(r,lambda k,z,d=d:d[k,z]) for r in versions]
        assert a["side"]!=b["side"] and np.array_equal(a["probability"],b["probability"])
        assert abs(a["regret"]-b["regret"])<1e-12 and x["Opposite"]!=y["Opposite"]
        pair=[x,y][::1-2*a["side"]]
        for col,fun in (("Joint",lambda p:p.argmax()),("Marginal",lambda p:INVERSE[tuple((p@BITS>=.5).astype(int))])):
            assert tuple(q[col] for q in pair)==tuple(BITS[fun(np.array(a["probability"]))])
    print("Reversal checks",100,"including a full tie",checksum(COLUMNS))
