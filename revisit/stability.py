"""Replay the exact acquisition code with a larger fixed set of order seeds.

This sensitivity analysis never requests additional LM samples. The budget
object still charges every requested outcome in each independent trajectory.
"""
import argparse
from collections import Counter
from functools import lru_cache
import itertools
import json
from statistics import mean
import numpy as np

from .engine import RUN, checksum, identity, cached
from .search import Bank, SEEDS, Outcomes, learn, config_tuple, flat, LIMIT
from .make import load
from .record import public, grade
from .policy import render, read_columns, ORIGIN, changes
from .measure import inference, summarize
from .seal import commit

REPEATS=tuple(range(1729,1985))
DEST=RUN/'diagnostics'/'stability'
ARMS=['paired','hidden']


class Reuse(Bank):
    @lru_cache(maxsize=480000)
    def outcome(self,split,j,cfg):
        action=render(self.turns[split][j],self.values[split][j],cfg)
        v=grade(self.episodes[split][j],action)
        return v['hit'],v['unsupported']

    def evaluate(self,split,groups,cfg):
        h,v=zip(*(self.outcome(split,i,cfg) for i in flat(groups)))
        return Outcomes(list(h),list(v))


def filename(b):
    return DEST/f'{b}-frozen.json'


def trace(o):
    return dict(config=o['config'],accepted=sum(d['accepted'] for d in o['rounds']),
                feedback=o['feedback'],rounds=[{k:r.get(k) for k in
                ('ranking','proposed','accepted','audit','feedback')} for r in o['rounds']],
                ledger=checksum(o['ledger']))


def freeze(b):
    bank=Reuse(b)
    signatures={}
    for t,k in itertools.product(SEEDS,ARMS):
        f=RUN/'search'/str(b)/f'evidence-{k}-{t}.json'
        x=learn(bank,t,k=='paired')
        assert checksum(x)==checksum(json.loads(f.read_bytes())), (b,t,k)
        signatures[f.name]=identity(str(f))
    print(b,'original trajectories reproduced',len(signatures),flush=True)
    res=[]
    for j,t in enumerate(REPEATS):
        y=[learn(bank,t,k=='paired') for k in ARMS]
        assert y[0]['ledger'][:13]==y[1]['ledger'][:13]
        assert all(x['feedback']<=LIMIT for x in y)
        res.append(dict(seed=t,paired=trace(y[0]),hidden=trace(y[1]),
                        initial=checksum(y[0]['ledger'][:13])))
        if (j+1)%32==0:print(b,j+1,bank.outcome.cache_info(),flush=True)
    commit(filename(b),dict(original=signatures,program={s:identity('revisit/'+s+'.py') for s in
             ['stability','search','record','policy']},sequences=res))
    bank.outcome.cache_clear()
    print('Frozen',b,checksum(res),flush=True)


def rejected(c):
    out=Counter()
    for j,r in enumerate(c['rounds']):
        a=r['audit']
        out['rounds']+=1
        out[f'round{1+j}']+=1
        if a is None:
            out['empty']+=1
            continue
        if a['accepted']:
            out['accepted']+=1
            continue
        out['rejected']+=1
        why=[a['net']<4,a['breaks']>5,a['unsupported_delta']>.01]
        assert any(why)
        for key,flag in zip(['net','breaks','risk'],why,strict=True):
            if not flag:continue
            out[key]+=1
            if sum(why)==1:out['only_'+key]+=1
    return out


def spread(a):
    z=np.asarray(a,float)
    return dict(n=len(z),mean=float(z.mean()),sd=float(z.std(ddof=1)),
                 quantiles=np.quantile(z,[0,.05,.25,.5,.75,.95,1]).tolist(),
                 win=int((z>1e-12).sum()),tie=int((abs(z)<=1e-12).sum()),
                 loss=int((z< -1e-12).sum()))


def report(b,split):
    if split=='test':
        from .seal import finished
        finished(b)
    meta=json.loads(filename(b).read_bytes())
    assert all(identity('revisit/'+s+'.py')==h for s,h in meta['program'].items())
    selected=meta['sequences']
    assert tuple(z['seed'] for z in selected)==REPEATS
    data=load(split)
    inputs=list(map(public,data))
    vals=read_columns(b,inputs,split)
    post=cached(b,split,'end')
    fields=['joint','full','hit','unsupported']
    @lru_cache(None)
    def performance(cfg):
        picked=[render(t,v,cfg) for t,v in zip(inputs,vals,strict=True)]
        x=summarize(data,picked,post)
        return np.array([[r[f] for f in fields] for r in x['groups']])
    results={}
    if split=='dev':
        diffs={a:float((performance(cfg)-performance(ORIGIN))[:,0].mean()) for a,cfg in changes(ORIGIN)}
        results['discovery']=dict(candidates=diffs)
        ranks={}
        for m in ARMS:
            first=[z[m]['rounds'][0] for z in selected]
            gains=[[diffs[d] for d in row['ranking']] for row in first]
            x=[diffs.get(r['proposed'],0.) for r in first]
            ranks[m]=np.array([[v[0] if v else 0.,mean(v) if v else 0.,a] for v,a in zip(gains,x,strict=True)])
            results['discovery'][m]=dict(delta=ranks[m].mean(0).tolist(),
                                          proposed=dict(Counter(r['proposed'] or 'none' for r in first)))
        results['discovery']['paired_minus_hidden']=[
            spread(z) for z in (ranks['paired']-ranks['hidden']).T]
        print(b,'first edit',results['discovery']['paired']['delta'],results['discovery']['hidden']['delta'])
    matrix={}
    for m in ARMS:
        curves=[e[m] for e in selected]
        counts=Counter(config_tuple(d['config']) for d in curves)
        audit=sum((rejected(d) for d in curves),start=Counter())
        results[m]=dict(final=[dict(config=k,n=v) for k,v in counts.most_common()],history=dict(audit),
                         feedback=spread([d['feedback'] for d in curves]),
                         accepted=spread([d['accepted'] for d in curves]))
        matrix[m]=np.stack([performance(config_tuple(x['config'])) for x in curves])
        results[m]['outcomes']=dict(zip(fields,matrix[m].mean((0,1)).tolist(),strict=True))
        print(b,split,m,len(counts),counts.most_common(1),results[m]['outcomes'])
    d=matrix['paired']-matrix['hidden']
    results['effects']={k:dict(orders=spread(d[:,:,j].mean(1)),cases=inference(d[:,:,j].mean(0),
                               safety=k=='unsupported')) for j,k in enumerate(fields)}
    results['by_seed']={k:d[:,:,j].mean(1).tolist() for j,k in enumerate(fields)}
    commit(DEST/f'{b}-{split}.json',results)
    print(b,split,'joint',results['effects']['joint'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['freeze','dev','test'])
    p.add_argument('sizes',nargs='*',type=int,default=[4,8])
    args=p.parse_args()
    for size in args.sizes:
        if args.phase=='freeze':freeze(size)
        else:report(size,args.phase)
