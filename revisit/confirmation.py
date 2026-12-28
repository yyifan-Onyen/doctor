"""Construct an attaining set for the conditional reference audit.

All items are synthetic. The review sheets contain no system identities,
predictions, answer key or supplied human decisions. Verification of every
answer in a selected set is a hypothetical assumption for the sensitivity
analysis. Selection cannot estimate error prevalence.
"""
import argparse
from itertools import islice

import numpy as np

from . import ballot, human, interpretations as ref, seal
from .engine import checksum


def select(reductions, gains, k):
    """Max second reduction at given lower bound on first, using at most k.

    Backtrack stored improvements, favoring earlier dimension-blind IDs on
    equal values. Because every reduction is nonnegative, there is no need
    to store more than the largest relevant first-dimension target.
    """
    v = np.asarray(reductions, dtype=np.int32)
    n = len(v)
    assert v.shape == (n,2) and np.min(v)>=0
    target = v.sum(axis=0)-np.array(gains)+1
    goal = max(int(target[0]),0)
    if k is None:
        assert np.min(gains)<=0
        return []
    if k==0:
        assert np.max(target)<=0
        return []
    best = np.full((k+1,goal+1), -1-abs(int(target[1]))-int(v[:,1].sum()), dtype=np.int32)
    best[:,0] = 0
    hist = []
    columns = np.arange(goal+1)
    for a,b in v:
        take = best[:-1,np.maximum(0,columns-a)] + b
        prev = best[1:]
        improve = take>prev
        hist.append(np.packbits(improve,axis=None))
        np.maximum(prev,take,out=prev)
    assert best[k,goal]>=target[1] and best[k-1,goal]<target[1]
    selected = []
    need = k
    for idx in range(n-1,-1,-1):
        if not need:
            break
        offset = (need-1)*(len(columns))+goal
        byte,bit = divmod(offset,8)
        if int(hist[idx][byte]) & (128>>bit):
            selected.append(idx)
            need -= 1
            goal = max(0,goal-int(v[idx,0]))
    assert need==goal==0 and len(selected)==k
    assert np.all(v[selected].sum(axis=0)>=target)
    return sorted(selected)


def check():
    import itertools
    rng = np.random.default_rng(794)
    for n in range(1,10):
        for _ in range(60):
            scores = rng.integers(0,7,(n,2))
            gains = rng.integers(-2,5*n+1,2)
            options = [(j,c) for j in range(n+1) for c in itertools.combinations(range(n),j)]
            need = scores.sum(axis=0)-gains+1
            k = next((j for j,c in options if np.all(scores[list(c)].sum(axis=0)>=need)),None)
            pick = select(scores, gains, k)
            assert len(pick)==(k or 0)
            if k is not None:
                assert np.all(scores[pick].sum(axis=0)>=need)
    print("Constructive set checks",9*60,flush=True)


def pack(part,variant):
    assert ref.definition()==seal.read(ref.PLAN)
    if part=="test":
        assert all(seal.finished(b) for b in ref.SIZES)
    analysis = seal.read(ref.ROOT/(part+".json"))
    values = seal.read(ref.ROOT/(part+"-effects.json"))
    assert checksum(values)==analysis["effects"]
    values.sort(key=lambda row:checksum([part,row["source"],"reading"]))
    k = analysis["change"][variant]["confirm"]["both"]
    cost = []
    for row in values:
        changes,_ = ref.effects(row,variant,True)
        cost.append((max(0,max(u for u,v in changes)),max(0,max(v for u,v in changes))))
    chosen = select(cost,analysis["gain"],k)
    spare = [analysis["gain"][j]-sum(c[j] for i,c in enumerate(cost) if i not in chosen) for j in range(2)]
    print(part,variant,k,"worst remaining numerators",spare,flush=True)
    assert k is None or min(spare)>0
    names = {values[i]["source"] for i in chosen}
    case_rows = ref.load(part)
    questions, links = {}, []
    if k:
        for p,r in islice(human.sources(part),len(case_rows)):
            assert r["task"]=="action"
            if case_rows[r["index"]]["source"] in names:
                q = ballot.digest(p)
                assert questions.setdefault(q,p)==p
                links.append(r|dict(qid=q))
        assert len(links)==len(questions)==k*4
        ballot.generate(human.ROOT,f"priority-{part}-{variant}",questions,links)
    seal.commit(ref.ROOT/f"confirm-{variant}-{part}.json",
                dict(ids=sorted(names),count=k,worst=spare,denominator=len(values)*len(ref.SEEDS),
                     audit=checksum(analysis),selection_code=seal.digest(['revisit/confirmation.py'])))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("check","dev","test"))
    cfg = cli.parse_args()
    if cfg.part=="check":
        check()
    else:
        for mode in ("source","wording"):
            pack(cfg.part,mode)
