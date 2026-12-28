"""Post hoc sensitivity of an opposite sign at two sizes to one shared relabeling.

No model refitting or optimization of the prompt. An independent integer program
uses counts of identical alternatives. Each family has an exactly checked primal
witness, and the original source-level recurrence gives the same integer bound.
"""
import argparse
from collections import Counter
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from . import interpretations as ref, regrade, seal
from .engine import checksum, identity

ROOT = ref.ROOT/"signs"
TAGS = ("4","8","both","interaction")


def independent(changes, goal, maximum):
    pool=Counter(tuple(sorted(set(opt)))for opt in changes)
    columns=[(j,k)for j,opts in enumerate(pool)for k in opts]
    k=len(columns)
    mask=np.zeros((len(pool)+1+len(goal),k),dtype=int)
    bounds=list(pool.values())+[maximum]+[-x for x in goal]
    for i,(j,v) in enumerate(columns):
        mask[j,i]=1
        mask[len(pool),i]=1
        mask[len(pool)+1:,i]=-np.asarray(v)
    assert all(len(v)==len(goal)for j,v in columns)
    result=milp(np.ones(k),integrality=np.ones(k),bounds=Bounds(0,np.inf),
                constraints=LinearConstraint(mask,-np.inf,bounds),options=dict(mip_rel_gap=0.))
    if result.status==2:return None
    assert result.success and abs(result.mip_gap)<1.e-9,(result.status,result.message)
    use=np.rint(result.x).astype(np.int64)
    assert np.all(use>=0) and np.all(mask@use<=bounds)
    assert abs(result.fun-int(use.sum()))<1.e-7 and abs(result.mip_dual_bound-int(use.sum()))<1e-7
    return int(use.sum())


def project(changes,tag,goal):
    if tag=="both":return changes,goal
    j={"4":0,"8":1,"interaction":2}[tag]
    def f(x):
        return x[j] if j<2 else sum(x)
    return [[(f(e),)for e in opts]for opts in changes],(f(goal),)


def interaction(changes,goal,maximum):
    x,y=project(changes,"interaction",goal)
    best=[max(e[0] for e in opts)for opts in x]
    return regrade.single(best,y[0],maximum)


def certify(changes,goal):
    cap=len(changes)
    common=[[(max(0,max(u for u,v in x)),max(0,max(v for u,v in x)))]for x in changes]
    need=[1-goal[j]+sum(row[0][j]for row in common)for j in range(2)]
    solved=regrade.confirm(changes,goal)
    for tag in TAGS[:3]:
        arg,vec=project(common,tag,need)
        assert independent(arg,vec,cap)==solved[tag]
    scores=[max(0,max(u+v for u,v in opts)) for opts in changes]
    target=1-sum(goal)+sum(scores)
    one=regrade.single(scores,target,cap)
    assert independent([[(z,)]for z in scores],[target],cap)==one
    return solved|dict(interaction=one)


def solve(changes,goal,maximum,confirm):
    point=regrade.query(changes,goal,maximum)
    point["interaction"]=interaction(changes,goal,maximum)
    for tag in TAGS:
        x,y=project(changes,tag,goal)
        assert independent(x,y,maximum)==point[tag]
    answer=dict(erase=point)
    if confirm:answer["verify"]=certify(changes,goal)
    return answer


def gap_bounds(data,targets,frac):
    n=len(data)
    k=n*frac//100
    out={}
    for j,t in enumerate(("4","8","interaction")):
        fn=(lambda u,v:u+v) if j==2 else (lambda u,v:(u,v)[j])
        actual=fn(*targets)
        vals=[sorted([0]+[fn(*p) for p in opts])for opts in data]
        lower=actual-sum(sorted([v[-1] for v in vals],reverse=True)[:k])
        upper=actual-sum(sorted([v[0] for v in vals])[:k])
        assert lower<=actual<=upper
        out[t]=[lower,upper]
    return dict(k=k,bounds=out)

def verify():
    rng=np.random.default_rng(24481)
    count=0
    for n in (3,4,5,6):
        for _ in range(6):
            changes=[[tuple(map(int,p)) for p in rng.integers(-4,5,(3,2))]for _ in range(n)]
            cap=int(rng.integers(1,n+1))
            target=list(map(int,rng.integers(1,3*n+1,2)))
            answer=solve(changes,target,cap,True)
            for tag in TAGS:
                x,y=project(changes,tag,target)
                minima=None
                for path in product(*[[None,*opts]for opts in x]):
                    cost=sum(z is not None for z in path)
                    if cost>cap or (minima is not None and cost>=minima):continue
                    if all(sum(z[j]for z in path if z is not None)>=t for j,t in enumerate(y)):
                        minima=cost
                assert answer["erase"][tag]==minima
                best=n
                for keep in product((0,1),repeat=n):
                    if sum(keep)>=best:continue
                    if all(sum(max([0]+[p[j]for p in opt])for opt,k in zip(x,keep,strict=True)if not k)<t
                           for j,t in enumerate(y)):best=sum(keep)
                assert answer["verify"][tag]==best
                count+=2
    print("Small exhaustive optima",count,flush=True)


def run():
    split="test"
    assert ref.definition()==seal.read(ref.PLAN) and all(seal.finished(b)for b in (4,8))
    prev=seal.read(ref.ROOT/"test.json")
    table=seal.read(ref.ROOT/"test-effects.json")
    assert checksum(table)==prev["effects"]
    verify()
    n=len(table)
    assert n==len(set(z["source"]for z in table))==1024
    gain=[sum(z["scores"][0]["gain"][j]for z in table)for j in range(2)]
    assert gain==prev["gain"]
    assert gain[0]>0>gain[1]
    goal=[gain[0],-gain[1]]
    out=dict(n=n,unit=n*3,goal=goal,split=split,changes={})
    for kind in ref.VARIANTS:
        options=[]
        for group in table:
            base,*alts=group["scores"]
            u,v=base["gain"]
            if kind=="withhold":row=[(u,-v)]
            else:
                assert kind in ("source","wording")
                row=[(u-a["gain"][0],a["gain"][1]-v)for a in alts[:1 if kind=="source"else 3]]
            options.append(row)
        change=kind!="withhold"
        study=solve(options,goal,n if change else n-1,change)
        if change:study["quality"]={str(p):gap_bounds(options,goal,p)for p in (1,5,10)}
        assert study["erase"]["4"]==prev["change"][kind]["erase"]["4"]
        if change:assert study["verify"]["4"]==prev["change"][kind]["confirm"]["4"]
        out["changes"][kind]=study
        print(kind,study,flush=True)
    out["files"]={f: identity("revisit/"+f+".py")for f in ("opposite_signs","regrade","interpretations")}
    out["inputs"]=checksum(table)
    seal.commit(ROOT/(checksum(out)+".json"),out)
    print("Separated comparison",checksum(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("verify","test"))
    args=parser.parse_args()
    (verify if args.action=="verify" else run)()

