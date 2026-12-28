"""Robustness of the paired comparison to the unit of inference."""
import argparse
from collections import defaultdict
import json
from statistics import mean

from .bounded import diagnostic
from .engine import RUN,identity
from .search import SEEDS
from .measure import compare,holm
from .seal import commit,finished

HERE=RUN/'bounded'


def study(b,part):
    if part=='test':assert finished(b)
    root=RUN/'analysis'/part/str(b)
    table={}
    for method in ('paired','hidden'):
        for t in SEEDS:
            k=f'{method}-{t}'
            table[k]=json.loads((root/(k+'.json')).read_text())
    fields=('joint','full','hit','unsupported','post_unsupported','invariant','responsive')
    result={}
    for field in fields:
        observed=compare(table,'paired','hidden',field)
        raw=[]
        for t in SEEDS:
            left=table[f'paired-{t}']['groups']
            right=table[f'hidden-{t}']['groups']
            assert [r['source'] for r in left]==[r['source'] for r in right]
            raw.append([a[field]-z[field] for a,z in zip(left,right,strict=True)])
        diag=diagnostic(raw)
        assert abs(diag['mean']-observed['delta'])<1e-11 and diag['seeds']==observed['deltas']
        groups={}
        for name in ('level','kind','status','passage'):
            strata=defaultdict(list)
            for g,r in zip(zip(*raw,strict=True),left,strict=True):strata[str(r[name])].append(mean(g))
            slices={k:dict(n=len(xs),delta=mean(xs),leave_out=(diag['n']*diag['mean']-sum(xs))/(diag['n']-len(xs)))
                    for k,xs in strata.items()}
            groups[name]=dict(slices=slices,equal_mean=mean(mean(s) for s in strata.values()))
        result[field]=dict(original=observed,sensitivity=diag,by_group=groups)
    return result


def run(part):
    result={str(b):study(b,part) for b in (4,8)}
    p=holm([result[str(b)]['joint']['original']['p'] for b in (4,8)])
    for b,v in zip((4,8),p,strict=True):
        z=result[str(b)]
        z['holm']=v
        z['pass']=bool(v<.05 and z['joint']['original']['delta']>0 and z['full']['original']['delta']>0 and
                       z['unsupported']['original']['upper']<=.01)
        print(b,'joint',z['joint']['sensitivity'],'harm',z['unsupported']['sensitivity']['upper'])
    commit(HERE/(part+'.json'),dict(results=result,code=identity(__file__),method=identity('revisit/bounded.py')))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('part',choices=('dev','test'))
    run(a.parse_args().part)
