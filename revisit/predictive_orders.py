"""Sensitivity of a fixed predictive ranking to all 24x24 block orders.

An exploratory follow-up to the observed reversal. The cached transition
routine is locally adapted from order_sweep.optimizer in this project. Only
the two sort keys change. No changes to the registered selector or scores.
"""
import argparse
from collections import Counter
from functools import lru_cache

from . import seal, validation as predictive, order_sweep as net
from . import search as alg
from .engine import checksum, identity

ROOT=net.ROOT/"predict"
BLOCKS, COST, chunk=net.BLOCKS, net.COST, net.chunk


def spec():
    doc=dict(status="after both primary evaluation results",
             design="predictive utility, complete acceptance check, original assignments and all orderings",
             comparisons=["paired vs hidden","predict vs original in each arm","interaction"],
             outputs=["joint","full","hit","unsupported"],sizes=[4,8],splits=["dev","test"],
             prior={str(b):dict(paths=identity(net.dest(b)),predictive=identity(predictive.filename(b))) for b in (4,8)},
             code=seal.digest([__file__,"revisit/order_sweep.py","revisit/validation.py","revisit/search.py"]),
             order=net.ORDERS)
    seal.commit(ROOT/"spec.json",doc)
    return checksum(doc)


def optimizer(bank,seed,paired):
    """Share only computations that cannot depend on the unobserved order.

    A state's next proposal depends on the screening block, but not
    approval. Its approval depends on the second block, but the ranking
    is fixed by then. Every transition is still charged separately.
    """
    ask=bank.evaluate
    rank=alg.rankinfo
    def objective(q):return predictive.score(q,paired,'predict')

    @lru_cache(None)
    def discovery(cfg,r):
        edits=bank.edits(cfg)
        fit,rest,order,groups=alg.randomization(seed,r,len(edits))
        anchor=ask("fit",fit,cfg)
        sampled=[]
        total=4*len(fit)
        for j in order:
            name,new=edits[j]
            positions=groups[j]
            group=[fit[k]for k in positions]
            before=alg.pick(anchor,positions)
            after=ask("fit",group,new)
            total+=4*len(group)
            if alg.eligible(before,after):
                sampled.append((name,new,objective(rank(before,after,paired))))
        assert total==COST['discover']
        # Both descending sorts must be stable, including exact ties.
        top=sorted(sampled,key=lambda x:x[2],reverse=True)[:4]
        return tuple((name,new)for name,new,_ in top),rest

    @lru_cache(None)
    def nominate(cfg,r,s):
        candidates,extra=discovery(cfg,r)
        if not candidates:
            return [],None,cfg,COST['discover']
        labels=[name for name,_ in candidates]
        ids=chunk(s,64)
        def combined(x):
            replay=ask("fit",extra,x)
            return ask("screen",ids,x).prepend(replay)
        old=combined(cfg)
        nom=max(candidates,key=lambda x:objective(rank(old,combined(x[1]),paired)))
        cost=COST['discover']+COST['replay_and_screen']*(1+len(candidates))+COST['approval']
        assert cost<=8192 and len(extra)+len(ids)==128
        return labels,nom[0],nom[1],cost

    @lru_cache(None)
    def approved(prev,proposed,c):
        ids=chunk(c,192)
        x,y=[ask("confirm",ids,z) for z in (prev,proposed)]
        return bool(alg.audit(x,y)['accepted'])

    @lru_cache(None)
    def step(cfg,r,s,c):
        ranking,name,proposed,cost=nominate(cfg,r,s)
        yes=name is not None and approved(cfg,proposed,c)
        return (proposed if yes else cfg),dict(ranking=ranking,proposed=name,accepted=yes,feedback=cost)

    def optimize(i,j):
        cfg=bank.origin
        records=[]
        wait=0
        for r,(s,c) in enumerate(zip(BLOCKS[i],BLOCKS[j],strict=True)):
            cfg,result=step(cfg,r,s,c)
            records.append(result)
            wait=0 if result['accepted'] else wait+1
            if wait==3:break
        paid=sum(t['feedback']for t in records)
        assert paid<=alg.LIMIT and len(records) in (3,4)
        return dict(config=cfg,feedback=paid,accepted=sum(t['accepted']for t in records),rounds=records)
    return optimize



def dest(b):
    return ROOT/f"paths-{b}.json"


def run(b):
    version=spec()
    source=seal.read(predictive.filename(b))
    assert source["implementation"]==identity("revisit/validation.py")
    assert source["initial"]==identity(net.old.filename(b))
    assert [z["seed"] for z in source["sequences"]]==list(net.ORDERS)
    assert source["size"]==b and source["mode"]=="predict"
    bank=net.old.Reuse(b)
    keys={}
    paths=[]
    checks=[]
    costs=Counter()
    for j,x in enumerate(source["sequences"]):
        seed=x["seed"]
        arms=[]
        for arm in net.ARMS:
            fast=optimizer(bank,seed,arm=="paired")
            assert net.compact(x[arm])==fast(0,0)
            spots=[(0,0),(12,0),(0,20),(23,23)] if seed in alg.SEEDS else []
            if j%12==3:spots.extend([((j+1)%24,(7*j)%24),((j+2)%24,7)])
            for a,h in spots:
                step,_=predictive.replay(net.ByBlock(bank,a,h),seed,arm=="paired","predict")
                assert net.compact(step)==fast(a,h),(seed,arm,a,h)
                checks.append(checksum(step))
            screen=[]
            for a in range(24):
                approve=[]
                for h in range(24):
                    out=fast(a,h)
                    k=keys.setdefault(out["config"],len(keys))
                    approve.append([k,out["feedback"],out["accepted"]])
                    costs[out["feedback"]]+=1
                screen.append(approve)
            arms.append(screen)
        paths.append(arms)
        if (j+1)%48==0:print(b,j+1,len(keys),flush=True)
    bank.outcome.cache_clear()
    assert sum(costs.values())==len(net.ORDERS)*1152 and max(costs)<=32768
    grid=dict(plan=version,configs=list(keys),paths=paths,checks=checks,cost=sorted(costs.items()))
    seal.commit(dest(b),grid)
    print(b,len(keys),len(checks),checksum(grid),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("spec","4","8"))
    mode=p.parse_args().mode
    if mode=="spec":print(spec())
    else:run(int(mode))
