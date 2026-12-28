"""Finite sensitivity to the order of the original screening and approval blocks.

The same discovery draws, block permutations and candidate menus are used
for both arms. No source is moved across data partitions. This code never
opens development or held-out observations.
"""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path

from . import seal
from . import search as alg
from . import stability as old
from .engine import RUN,checksum,identity


ROOT=RUN/'diagnostics'/'block-orders'
BLOCKS=tuple(permutations(range(4)))
ORDERS=alg.SEEDS+old.REPEATS
COST={"discover":4096,"replay_and_screen":512,"approval":1536}
SIZES=alg.SIZES
ARMS=tuple(old.ARMS)
assert len(BLOCKS)==24 and len(ORDERS)==259 and len(set(ORDERS))==259
assert ARMS==("paired","hidden")


class ByBlock:
    """Reference evaluator for calling the original search on a reordered bank."""
    kind='evidence'
    origin=alg.ORIGIN

    def __init__(self,bank,i,j):
        self.bank=bank
        self.b=bank.b
        self.edits=bank.edits
        self.assignments={"screen":(64,BLOCKS[i]),"confirm":(192,BLOCKS[j])}

    def evaluate(self,split,groups,config):
        if split in self.assignments:
            width,index=self.assignments[split]
            q,rem=divmod(groups[0],width)
            assert rem==0 and groups==list(range(q*width,(q+1)*width))
            groups=chunk(index[q],width)
        return self.bank.evaluate(split,groups,config)


def chunk(which,width):
    assert which in range(4)
    return list(range(which*width,(which+1)*width))


def compact(solution):
    return dict(config=alg.config_tuple(solution['config']),feedback=solution['feedback'],
                accepted=sum(s['accepted']for s in solution['rounds']),
                rounds=[{f:t[f] for f in ('ranking','proposed','accepted','feedback')}for t in solution['rounds']])


def optimizer(bank,seed,paired):
    """Share only computations that cannot depend on the unobserved order.

    A state's next proposal depends on the screening block, but not
    approval. Its approval depends on the second block, but the ranking
    is fixed by then. Every transition is still charged separately.
    """
    ask=bank.evaluate
    rank=alg.rankinfo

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
                sampled.append((name,new,alg.best_key(rank(before,after,paired))))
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
        nom=max(candidates,key=lambda x:alg.best_key(rank(old,combined(x[1]),paired)))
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


def inventory(b):
    source=old.filename(b)
    files={name:identity(str(Path(__file__).with_name(name+'.py'))) for name in
           ('order_sweep','stability','search','policy','engine','make','record')}
    doc=seal.read(source)
    assert all(files[k]==v for k,v in doc['program'].items())
    folder=RUN/'search'/str(b)
    assert all(identity(str(folder/k))==v for k,v in doc['original'].items())
    return dict(size=b,code=files,inputs=identity(str(source)),orders=ORDERS,blocks=BLOCKS,arms=ARMS,
                budget=alg.LIMIT,cost=COST)


def saved(b,t,m):
    if t in alg.SEEDS:return seal.read(RUN/'search'/str(b)/f'evidence-{m}-{t}.json')
    return existing(b)[t][m]


@lru_cache(None)
def existing(b):
    observed=seal.read(old.filename(b))['sequences']
    assert tuple(z['seed']for z in observed)==old.REPEATS
    return {q['seed']:q for q in observed}


def verify_path(bank,t,m,i,j,opt):
    # A distinct implementation reruns the original budget ledger.
    ref=alg.learn(ByBlock(bank,i,j),t,m=='paired')
    got=opt(i,j)
    assert compact(ref)==got,(bank.b,t,m,i,j)
    assert sum(cell['feedback']for cell in ref['ledger'])==got['feedback']
    return checksum(ref)


def grid(b,short=False):
    spec=inventory(b)
    bank=old.Reuse(b)
    levels=[]
    cfg_ids={}
    checks=[]
    costs=Counter()
    for a,t in enumerate(ORDERS[:4] if short else ORDERS):
        row=[]
        for name in ARMS:
            fast=optimizer(bank,t,name=='paired')
            assert compact(saved(b,t,name))==fast(0,0),(b,t,name)
            # Include noncanonical orderings, crossing the two sources
            # of variation even for seeds that stop in three rounds.
            probes=[(0,0),(23,23),(1,19),(6,4)] if t in alg.SEEDS else []
            if a%16==3:
                probes.extend(((a%24,(7*a+1)%24),(17,2)))
            checks.extend([verify_path(bank,t,name,i,j,fast) for i,j in probes])
            cells=[]
            for i in range(24):
                bounds=[]
                for j in range(24):
                    v=fast(i,j)
                    k=cfg_ids.setdefault(v['config'],len(cfg_ids))
                    costs[v['feedback']]+=1
                    bounds.append((k,v['feedback'],v['accepted']))
                cells.append(bounds)
            row.append(cells)
        levels.append(row)
        if (a+1)%16==0:
            print(b,'completed orders',a+1,len(cfg_ids),'final readers',flush=True)
    bank.outcome.cache_clear()
    assert sum(costs.values())==len(levels)*2*24**2
    asset=dict(spec=spec,verifications=len(checks),reference=checksum(checks),
               configs=list(cfg_ids),counts=[[k,v]for k,v in sorted(costs.items())],paths=levels)
    print(b,'trials, configurations, checks',len(levels),len(cfg_ids),len(checks),dict(costs),flush=True)
    if not short:
        seal.commit(dest(b),asset)
        print(checksum(asset),flush=True)


def dest(b):
    return ROOT/f'{b}-order-grid.json'


def read(b):
    raw=seal.read(dest(b))
    assert checksum(raw['spec'])==checksum(inventory(b))
    return raw


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int,choices=SIZES)
    p.add_argument('--check',action='store_true')
    x=p.parse_args()
    grid(x.size,x.check)

