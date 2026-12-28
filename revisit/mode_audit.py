"""Recompute the channel comparison from letters. No texts or private notes."""
import argparse
import json
import math
from collections import Counter
from itertools import product
from statistics import mean

from . import standard_input as inventory
from .engine import checksum, identity
from . import seal

j=inventory.j
plan=inventory.plan
ROOT=plan.ROOT/"independent"
STATES=("correct","wrong","fixed","abstain","invalid")


def identify(x,y,target):
    assert target in ("A","B") and {x,y}<=set("ABCD?")
    if "?" in (x,y):
        return "invalid"
    if {x,y}&set("CD"):
        return "abstain"
    if x==y:
        return "fixed"
    return "correct" if x==target else "wrong"


def outcome(x,y,key):
    label=identify(x,y,key)
    opp=identify(x,y,j.flip(key))
    return dict(state=label,primary=int(x==key),second=int(y==j.flip(key)),
                hit=int(label=="correct"),other=int(opp=="correct"),
                stable=int(label in ("correct","wrong")))


def reverse_test(steps):
    # Exact two-sided randomization, reversing the four-item contribution
    # as a unit. Repeated magnitudes are counted with multiplicity.
    totals=Counter({0:1})
    for h,n in Counter(map(abs,steps)).items():
        ways=[(h*(2*k-n),math.comb(n,k)) for k in range(n+1)]
        nxt=Counter()
        for value,freq in totals.items():
            for shift,number in ways:
                nxt[value+shift]+=number*freq
        totals=nxt
    assert sum(totals.values())==2**len(steps)
    assert all(totals[-k]==v for k,v in totals.items())
    return sum(v for k,v in totals.items() if abs(k)>=abs(sum(steps)))/2**len(steps)


def erase(diffs,flipped):
    # For independent relabellings at unit cost, selecting the largest
    # reductions gives the entire worst-case frontier.
    assert len(diffs)==len(flipped)
    effect=sum(diffs)
    order=sorted((a-b for a,b in zip(diffs,flipped,strict=True) if a>b),reverse=True)
    remaining=effect
    if effect<=0:
        return dict(k=0,residual=effect,total=len(diffs))
    for step,value in enumerate(order,1):
        remaining-=value
        if remaining<=0:
            return dict(k=step,residual=remaining,total=len(diffs))
    return dict(k=None,residual=remaining,total=len(diffs))


def group(x):
    assert len(x)%4==0
    return [sum(x[k:k+4]) for k in range(0,len(x),4)]


def small(part,mode):
    prompts,truth=j.population(part)
    j.measured(part,mode)
    file=j.path(part,mode)
    cells=[json.loads(line) for line in file.read_text().splitlines()]
    assert all(c["digest"]==checksum(p) for p,c in zip(prompts,cells,strict=True))
    choices=[(c["choice"],c["output"],c["input"],c["seconds"]) for c in cells]
    return truth,choices,identity(file)


def rest(part,mode):
    ids=inventory.remainder(part)
    rows=j.load(part)
    truth=[dict(item=i,answer=j.panel.read_task(rows[i])[1],source=rows[i]["source"],kind=rows[i]["kind"]) for i in ids]
    x,cost=inventory.results("names",part,mode)
    choices=[]
    for i,h in product(ids,(0,1)):
        cell=x[f"{i}/{h}"]
        choices.append((cell["answer"],cell["length"],cell["input"],cost["elapsed"]/len(x)))
    assert len(choices)==len(x)
    return truth,choices,checksum(cost)


def tally(part,mode,scope):
    truth,items,sha=(small if scope=="first" else rest)(part,mode)
    blocks=[]
    for i,r in enumerate(truth):
        x,y=(items[2*i+v][0] for v in (0,1))
        blocks.append(outcome(x,y,r["answer"]))
    assert len(blocks)*2==len(items)
    report=dict(n=len(blocks),file=sha,
                counts={v:sum(k["state"]==v for k in blocks) for v in STATES},
                choices=dict(Counter(item[0] for item in items)),
                tokens=sum(item[1] for item in items), time=math.fsum(item[3] for item in items),
                joint=group([item["hit"] for item in blocks]).count(4))
    report.update({k:sum(x[k] for x in blocks) for k in ("primary","second","stable","hit","other")})
    assert report["stable"]==report["hit"]+report["other"]
    if scope=="first":
        old=seal.read(j.ROOT/part/"report.json")["summary"][mode]
        for k,ref in (("primary","orig"),("second","reversed"),("hit","both"),("stable","stable"),("other","wrong")):
            assert report[k]==round(len(blocks)*old[ref])
        assert report["joint"]==old["joint"] and report["tokens"]==old["tokens"]
        assert abs(report["time"]-old["seconds"])<1.e-6
    return truth,blocks,report,[item[2] for item in items]


def evaluate(part,scope):
    truth,p,left,inputs=tally(part,"prefill",scope)
    same,n,right,outputs=tally(part,"normal",scope)
    assert same==truth
    assert len({a-b for a,b in zip(inputs,outputs,strict=True)})==1 and inputs[0]>outputs[0]
    assert all(len({t["source"] for t in truth[i:i+4]})==1 for i in range(0,len(truth),4))
    assert len({t["source"] for t in truth})==len(truth)//4
    raw=[b["hit"]-a["hit"] for a,b in zip(p,n,strict=True)]
    alt=[b["other"]-a["other"] for a,b in zip(p,n,strict=True)]
    stable=[b["stable"]-a["stable"] for a,b in zip(p,n,strict=True)]
    gains=group(raw)
    inference=j.inference([u/4 for u in gains])
    if scope=="first":
        assert inference==seal.read(j.ROOT/part/"report.json")["effects"]["both"]
    assert math.isclose(inference["delta"],mean(raw))
    swaps=Counter((a["state"],b["state"]) for a,b in zip(p,n,strict=True))
    matrix=[[swaps[r,c] for c in STATES] for r in STATES]
    assert list(map(sum,matrix))==[left["counts"][k] for k in STATES]
    assert list(map(sum,zip(*matrix,strict=True)))==[right["counts"][k] for k in STATES]
    by_kind={}
    for label in sorted({row["kind"] for row in truth}):
        ids=[i for i,r in enumerate(truth) if r["kind"]==label]
        by_kind[str(label)]=dict(n=len(ids),hits=[sum(b[i]["hit"] for i in ids) for b in (p,n)])
    result=dict(part=part,scope=scope,plan=plan.verify(),files=identity(__file__),
                left=left,right=right,marker=inputs[0]-outputs[0],changes=matrix,
                categories=list(STATES),kinds=by_kind,source_dist=dict(Counter(map(str,gains))),
                stats=inference,stable=j.inference([u/4 for u in group(stable)]),
                exact=reverse_test(gains),word_flip=erase(raw,alt),
                source_flip=erase(gains,group(alt)),erase_changed=erase(gains,[0]*len(gains)))
    assert checksum(json.loads(json.dumps(result)))==checksum(result)
    seal.commit(ROOT/part/scope/"reports"/(checksum(result)+".json"),result)
    print(part,scope,len(truth),checksum(result),result["exact"])
    print("side",left["counts"],right["counts"],result["source_dist"])
    print("sensitivity",result["word_flip"],result["source_flip"],result["erase_changed"])
    return result


def checks():
    for x,y,z in product("ABCD?","ABCD?","AB"):
        out=outcome(x,y,z)
        assert out["hit"]==int(x==z and y==j.flip(z))
        assert out["stable"]==int(x!=y and x in "AB" and y in "AB")
    for d in product(range(-2,3),repeat=4):
        expected=mean(int(abs(sum(k*x for k,x in zip(s,d,strict=True)))>=abs(sum(d)))
                      for s in product((-1,1),repeat=len(d)))
        assert reverse_test(d)==expected
        alternatives=(1,-1,0,0)
        allowed=[sum(z) for z in product(range(2),repeat=4)
                 if sum(a if selector else b for a,b,selector in zip(alternatives,d,z,strict=True))<=0]
        assert erase(d,alternatives)["k"]==(min(allowed) if allowed else None)
    print("All order, sign and relabelling checks passed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("first","rest","unit"))
    cmd=p.parse_args().phase
    checks()
    if cmd!="unit":
        for split in j.PARTS:
            evaluate(split,cmd)
