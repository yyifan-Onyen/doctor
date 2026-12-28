"""Count effective prompts for the indirect-sentence ablations.

Position-based normalization can collapse thousands of vignettes to a
handful of strings. Count each distinct wording separately before judging.
"""
from argparse import ArgumentParser
from collections import Counter
import math

from . import seal,symbol_cases as trial,symbol_results as evaluate,policy
from .record import public
from .engine import identity,checksum


def analyze(b):
    spec=seal.read(trial.SPEC)
    values,sig=evaluate.consume(b)
    scored=seal.read(evaluate.ROOT/f"{b}.json")
    assert scored["inputs"]==sig and scored["design"]==checksum(spec)
    by_name={}
    examples={}
    counts=Counter()
    for row in trial.selected():
        t=public(row)
        for j,op in enumerate(trial.OPS):
            changed=trial.altered(t,row["variant"],op)
            y=trial.independent(changed)
            votes=[]
            full=[]
            for v in policy.SYMMETRIC[0]:
                q=policy.query(changed,"key",v)
                raw=q.value(values[q.text])
                votes.append(raw)
                target=y^int(q.orient<0)
                hit=int(raw<0)==y
                signature=(target,hit,abs(raw))
                bank=by_name.setdefault(v,{})
                k=checksum(q.text)
                assert bank.setdefault(k,signature)==signature
                full.append(k)
            item=dict(hits=[int(x<0)==y for x in votes],
                      single=int(votes[0]<0)==y,pooled=int((math.fsum(votes)or votes[0])<0)==y)
            key=checksum(full)
            assert examples.setdefault(key,item)==item
            counts[key]+=1
    stats={v:dict(n=len(z),correct=sum(int(x[1])for x in z.values()),ties=sum(x[2]==1.e-12 for x in z.values()))
           for v,z in by_name.items()}
    for method,k in (("single","local"),("pooled","three")):
        rate=sum(counts[u]*int(examples[u][method])for u in counts)/sum(counts.values())
        assert abs(rate-sum(scored["table"][k]["key"])/16)<1.e-10
        stats[method]=dict(n=len(examples),correct=sum(int(x[method])for x in examples.values()))
    assert sum(counts.values())==16384
    turns=dict(support=[min(counts.values()),max(counts.values())],changes=sum(
           int(t["single"]!=t["pooled"])for t in examples.values()))
    card=dict(size=b,verification=identity(__file__),scores=checksum(scored),stats=stats,frequency=turns,
              sets=examples,distinct=by_name,counts=counts)
    seal.commit(trial.ROOT/"support"/f"{b}-{checksum(card)}.json",card)
    print(b,stats,turns,checksum(card))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("size",type=int,choices=trial.SIZES)
    analyze(p.parse_args().size)
