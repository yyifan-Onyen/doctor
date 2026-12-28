"""Measure inconsistent targets in the registered ShARC action controls.

No inference record or evaluation label is accessed. A score here is a
training objective ceiling for an unrestricted prompt-wise lookup, not an
estimate for any trained model. Missing entries are never treated as wrong.
"""
import csv
from collections import Counter,defaultdict
from math import log, isclose
from itertools import product

from . import sharc as d, sharc_code as code, sharc_plan as plan
from .engine import checksum,identity
from .seal import commit

ALL=(0,1,2,3,None)
ACTIONS=tuple(product(range(4),repeat=2))
TAGS=("Yes","No","Ask","Off","---")


def compatible(a,x):
    return all(i is None or i==j for i,j in zip(x,a,strict=True))


def grouped(rows,examples):
    full=defaultdict(Counter)
    seen=defaultdict(Counter)
    singles=defaultdict(Counter)
    hist=Counter()
    key=defaultdict(list)
    for i,(r,z) in enumerate(zip(rows,examples,strict=True)):
        if not r.turn.history:
            assert z.role is None and d.LETTERS.index(z.output)==r.outcome
            continue
        side=r.turn.observed()
        assert z.role==side and z.text==code.prompt(r.turn,code.PAIRED)
        target=code.CELLS[code.ALPHABET.index(z.output)]
        assert target[side]==r.outcome
        observed=(r.outcome,None) if side==0 else (None,r.outcome)
        full[z.text][target]+=1
        seen[z.text][observed]+=1
        singles[z.text,side][r.outcome]+=1
        hist[target]+=1
        key[z.text].append(i)
    assert all(len({rows[i].turn.branch("Yes") for i in v})==1 for v in key.values())
    return full,seen,hist,singles


def maxima(guesses):
    n=sum(guesses.values())
    val=[sum(v for k,v in guesses.items() if compatible(a,k)) for a in ACTIONS]
    fast=[guesses.get(a,0)+guesses.get((a[0],None),0)+guesses.get((None,a[1]),0) for a in ACTIONS]
    assert val==fast
    mode=max(guesses.values())
    entropy=sum(v*log(n/v) for v in guesses.values())
    best=max(val)
    return dict(n=n,ambiguous=int(len(guesses)>1),inconsistent=int(best<n),
                tokens=n-mode,tables=n-best,loss=entropy)


def audit(data,examples):
    full,actual,hist,singles=grouped(data,examples)
    totals=Counter()
    classes=Counter()
    for prompt,counts in full.items():
        x=maxima(counts)
        y=maxima(actual[prompt])
        totals.update(x)
        assert x["tables"]>=y["tables"]
        totals["observed"]+=y["tables"]
        if all(None not in pair for pair in counts):
            classes["full"]+=1
            classes["disagreement"]+=int(len(counts)>1)
            classes["rows_with_disagreement"]+=sum(counts.values())*int(len(counts)>1)
            assert y["tables"]==0
            assert x["tokens"]==x["tables"]
    assert totals["observed"]==sum(sum(c.values())-max(c.values()) for c in singles.values())
    assert totals["n"]==sum(hist.values())
    counts=[[hist[i,j] for j in ALL] for i in ALL]
    return dict(counts=counts,prompts=len(full),minimum_nats=totals["loss"]/totals["n"],
                **totals,**classes)


def run():
    rec=d.records("train")
    known=code.training(code.PAIRED,27)
    result={}
    for arm in (code.SEPARATE,code.PAIRED,code.RANDOM):
        for t in (d.TRIALS if arm==code.RANDOM else [27]):
            ex=code.training(arm,t)
            changed=sum(k.output!=g.output for k,g in zip(known,ex,strict=True))
            out=audit(rec,ex)
            baseline=out["observed"]
            assert all(x.text==y.text and x.role==y.role for x,y in zip(known,ex,strict=True))
            if arm!=code.RANDOM:
                assert out["tables"]==baseline
            else:
                assert out["counts"]==result["coupled-27"]["counts"]
            result[f"{arm}-{t}"]=dict(out,changed=changed)
            print(arm,t,changed,{k:v for k,v in out.items() if k not in ("counts","loss")})
    table=result["coupled-27"]["counts"]
    train=code.graph([x.turn for x in rec],[x.outcome for x in rec])
    assert sum(sum(x[:4]) for x in table[:4])==len(train)==6670
    assert sum(sum(x) for x in table)==sum(bool(r.turn.history) for r in rec)
    for i,j in ACTIONS:
        assert sum(k==(i,j) for k in train.values())==table[i][j]
    assert sum(table[3])==sum(x[3] for x in table)==0
    article=dict(registry=plan.check(),code=identity(__file__),observed=result)
    out=d.ROOT/"training-check"/checksum(article)
    commit(out/"facts.json",article)
    with (out/"codes.csv").open("w",newline="") as fh:
        dest=csv.writer(fh)
        dest.writerow(["version","yes","no","frequency"])
        for key,counts in result.items():
            for i,j in product(range(5),repeat=2):
                if (i,j)!=(4,4):
                    dest.writerow([key,TAGS[i],TAGS[j],counts["counts"][i][j]])
    print(checksum(article))
    return table


def tests():
    a=maxima(Counter({(1,0):1,(2,0):1,(1,None):2,(None,0):2}))
    b=maxima(Counter({(1,None):1,(None,0):1}))
    assert a["tables"]==1 and a["tokens"]==4 and b["tables"]==0 and b["tokens"]==1
    assert isclose(b["loss"],2*log(2))
    only=maxima(Counter({(0,0):3}))
    assert only["loss"]==only["tables"]==only["tokens"]==0


if __name__=="__main__":
    tests()
    run()
