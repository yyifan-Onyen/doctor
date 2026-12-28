"""Local-reader error cancellation audit that needs no additional decoding.

A canonical reader depends on the wording, and independent mark/wording
permutations affect only the coordinate map. Public trigger checks run on
freshly composed turns. Gold factors enter only after decoding.
"""
from collections import Counter
import json
from statistics import mean
from . import fixed, policy, orbit
from .engine import cached,atomic,RUN
from .record import read,public
from .heuristics import mechanical
from .make import load


def values(b,part):
    memory={}
    data=load(part)
    turns=list(map(public,data))
    for axis in policy.AXES:
        for view in policy.SYMMETRIC[0]:
            scores=cached(b,part,policy.tag(axis,view))
            for t,w in zip(turns,scores,strict=True):
                q=policy.query(t,axis,view)
                previous=memory.setdefault(q.text,w['score'])
                assert previous==w['score']
    return memory


def local(t,memory):
    out={}
    for axis in policy.AXES:
        for view in policy.SYMMETRIC[0]:
            q=policy.query(t,axis,view)
            out[axis,view]=q.value(memory[q.text])
    return out


def count(rows,turns,xs,cfg):
    mistakes=[]
    for r,t,z in zip(rows,turns,xs,strict=True):
        j,k=policy.evidence(t,z,cfg)
        key=mechanical(read(t))
        who=key^(r['truth']%2)
        mistakes.append((int(j<0)^key,int(k<0)^who))
    counts=Counter()
    by_level=Counter()
    for i in range(0,len(rows),16):
        (p,a),(q,b)=mistakes[i:i+2]
        expected=(p,q),(a,b)
        for r,(x,y) in zip(rows[i:i+16],mistakes[i:i+16],strict=True):
            assert expected[0][r['variant']]==x and expected[1][r['wording']]==y
        counts['both_keys']+=int(p==q==0)
        counts['both_accounts']+=int(a==b==0)
        counts['all_factors']+=int(p==q==a==b==0)
        counts['all_wrong']+=int(p==q==a==b==1)
        counts['four']+=int(p==a and q==b)
        counts['sixteen']+=int(p==a==q==b)
        counts['cancel_only']+=int(p==a and q==b and a!=b)
        by_level[rows[i]['level']]+=int(p==q==0)
    assert counts['four']==counts['sixteen']+counts['cancel_only']
    assert counts['sixteen']==counts['all_factors']+counts['all_wrong']
    return dict(counts=dict(counts),keys_by_level=dict(by_level))


def audit(b,part='dev'):
    if part=='test':
        from .seal import finished
        finished(b)
    mem=values(b,part)
    rows=orbit.dataset(part)
    turns=list(map(public,rows))
    xs=[local(t,mem) for t in turns]
    findings={}
    for name in ('canonical','symmetric','key_reader','key_numbers','rules'):
        detail={}
        if name in fixed.CONFIGS:
            cfg=fixed.CONFIGS[name]
            y=[policy.render(t,z,cfg) for t,z in zip(turns,xs,strict=True)]
            detail=count(rows,turns,xs,cfg)
        elif name=='rules':
            y=[fixed.answer(t) for t in turns]
        else:
            y=[fixed.combined(t,z,name=='key_numbers') for t,z in zip(turns,xs,strict=True)]
        s=orbit.summary(rows,y)
        if detail:
            assert detail['counts']['four']==sum(x['joint'] for x in s['groups'])
            assert detail['counts']['sixteen']==sum(x['all16'] for x in s['groups'])
        exact=s['means']['responsive']==s['means']['stable']==1
        if name!='rules':assert exact
        findings[name]=detail|s
        print(part,b,name,int(s['means']['all16']*len(rows)/16),exact,detail)
    atomic(RUN/'diagnostics'/f'{part}-cancel-{b}.json',findings)


if __name__=='__main__':
    for b in (4,8):audit(b)
