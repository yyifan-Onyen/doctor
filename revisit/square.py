"""When can a reader be made equivariant without losing an already-correct pair?

This protocol only calls a policy on transformations constructed from ONE
visible turn. Stored intervention records are a prompt cache. The passage
that was actually edited and the second wording are unavailable to the vote.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import itertools
import math
from statistics import mean

from . import fusion, measure, orbit, seal
from .engine import RUN, cached, checksum, column, identity
from .make import load
from .record import LETTERS, Turn, public, read
from .search import SEEDS, SIZES

ROOT=RUN/'square'
EDGES=((0,1),(0,2),(1,3),(2,3))
PARITY=(0,1,1,0)
MODES=('raw','legal','rename','average','vote','preserve')
BINARY=('target','fused')
ACTORS=('grpo','sft','ppo')


def transform(t,i,j):
    e=read(t)
    lines=[]
    for row in t.response.splitlines():
        prefix,body=row.split('. ',1)
        if prefix=='Key':body=orbit.swap(body,e.marks,i)
        if prefix=='Account':body=orbit.swap(body,e.marks,j)
        lines.append(prefix+'. '+body)
    return Turn(t.opening,'\n'.join(lines),t.options)


def anchor(t):
    e=read(t)
    return e.marker_order('key')[0]*2+e.marker_order('account')[0]


def square(t):
    q=anchor(t)
    out=[transform(t,(a^q)//2,(a^q)%2) for a in range(4)]
    assert [anchor(v) for v in out]==[0,1,2,3] and out[q]==t
    assert all(read(x).legal()==read(t).legal() for x in out)
    return out


@lru_cache(4)
def geometry(part):
    rows=orbit.dataset(part)
    turns=list(map(public,rows))
    loc={t:j for j,t in enumerate(turns)}
    assert len(loc)==len(turns)
    sheets={}
    used=set()
    for t in turns:
        if t in used:continue
        four=square(t)
        ids=tuple(loc[q] for q in four)
        used.update(four)
        for pos,i in enumerate(ids):sheets[i]=(ids,pos)
    assert len(sheets)==len(rows)
    return turns,sheets


def project(signs,aligned):
    """All signs and margins are in the same coordinates."""
    assert len(signs)==len(aligned)==4 and set(signs)<={0,1}
    preferred=int(math.fsum(aligned)<0)
    majority=int(sum(signs)>2) if sum(signs)!=2 else preferred
    supported={signs[i] for i,j in EDGES if signs[i]==signs[j]}
    if len(supported)==1:assert majority in supported
    hold=len(supported)==2
    kept=signs if hold else (majority,)*4
    assert all(signs[i]!=signs[j] or (kept[i]==signs[i] and kept[j]==signs[j]) for i,j in EDGES)
    return dict(average=(preferred,)*4,vote=(majority,)*4,preserve=kept),hold,len(supported)


def maps(b):
    yield 'base',None,'base','menu'
    yield 'checklist',None,'checklist','menu'
    for v in BINARY:yield v,None,fusion.label(v),v
    for t in SEEDS:
        for alg in ACTORS:
            name=f'{alg}-{b}-{t}'
            yield alg,t,name,'menu'
            if alg=='ppo':continue
            for arm in BINARY:yield arm+'-'+alg,t,name+'-'+arm,arm


def report_one(b,part,tag,fmt):
    turns,groups=geometry(part)
    outcomes=cached(b,part+'-orbit',tag)
    ordinary=cached(b,part,tag)
    literal=load(part)
    assert len(turns)==len(outcomes) and len(ordinary)==len(literal)
    first=[i for i in range(len(turns)) if i%16<4]
    assert [turns[i] for i in first]==list(map(public,literal))
    flips=sum(outcomes[i]['text']!=o['text'] for i,o in zip(first,ordinary,strict=True))
    raw=[]
    signs=[]
    gaps=[]
    cache=[]
    for t,r in zip(turns,outcomes,strict=True):
        legal=read(t).legal()
        q=anchor(t)
        if fmt=='menu':
            old=LETTERS.index(r['text'])
            scores=[r['score'][v] for v in legal]
            choice=max(legal,key=lambda j:(r['score'][j],-j))
            i=legal.index(choice)
            assert old not in legal or old==choice
        else:
            direction=fusion.question(t,fmt).orient
            i=fusion.letter_index(direction,r['text'])
            scores=r['score'][::direction]
            old=legal[i]
        raw.append(old)
        signs.append(i^PARITY[q])
        gaps.append((scores[0]-scores[1])*(1-2*PARITY[q]))
        cache.append(legal)
    results=defaultdict(list)
    counts=Counter()
    for j,legal in enumerate(cache):
        ids,k=groups[j]
        assert ids[k]==j
        pred=tuple(signs[i] for i in ids)
        aligned=tuple(gaps[i] for i in ids)
        votes,hold,total=project(pred,aligned)
        if k==0:
            counts['squares']+=1
            counts[f'edges_{total}']+=1
            counts['ambiguous']+=int(hold)
            counts['unanimous']+=int(len(set(pred))==1)
        results['raw'].append(raw[j])
        results['legal'].append(legal[pred[k]^PARITY[k]])
        double=math.fsum((aligned[k],aligned[3-k]))
        results['rename'].append(legal[int(double<0)^PARITY[k]])
        for mode,v in votes.items():
            results[mode].append(legal[v[k]^PARITY[k]])
    rows=orbit.dataset(part)
    common=cached(b,part,'end')
    table={}
    for m in MODES:
        action=results[m]
        data=orbit.summary(rows,action)
        baseline=measure.summarize(literal,[action[i] for i in first],common)
        for x,y in zip(data['groups'],baseline['groups'],strict=True):
            assert x['joint']==y['joint'] and x['source']==y['source']
            x.update(full=y['full'],ordinary_hit=y['hit'],ordinary_unsupported=y['unsupported'])
        if m in ('average','vote'):assert data['means']['responsive']==1
        table[m]=data['groups']
    for a,l,p in zip(table['raw'],table['legal'],table['preserve'],strict=True):
        for metric in ('joint','crossed','renamed','both','full','all16'):
            assert p[metric]>=l[metric]>=a[metric]
    return dict(groups=table,counts=dict(counts),n=len(first),drift=flips,
                orbit=identity(column(b,part+'-orbit',tag)),first=identity(column(b,part,tag)))


def aggregate(rows):
    info={}
    for mode in MODES:
        groups=[]
        for same in zip(*[d['groups'][mode] for d in rows],strict=True):
            assert len({q['source'] for q in same})==1
            cols={k:mean(r[k] for r in same) for k in same[0] if k not in ('source','kind','level')}
            groups.append(cols)
        scores={k:mean(w[k] for w in groups) for k in groups[0]}
        info[mode]=dict(scores=scores,groups=groups)
    for mode in ('average','vote','preserve'):
        diffs={}
        for metric in ('joint','full','ordinary_unsupported','all16'):
            delta=[r[metric]-q[metric] for r,q in zip(info[mode]['groups'],info['legal']['groups'],strict=True)]
            diffs[metric]=measure.inference(delta,safety=metric=='ordinary_unsupported')
        info[mode]['vs_legal']=diffs
    small={m:{k:v for k,v in d.items() if k!='groups'} for m,d in info.items()}
    small['regressions']={m:sum(z['joint']<l['joint'] for d in rows for l,z in
        zip(d['groups']['legal'],d['groups'][m],strict=True)) for m in MODES[2:]}
    return small


def proof():
    # Every assignment to the four aligned outputs, either possible
    # latent orientation, every equivariant alternative and both tie breaks.
    kinds=Counter()
    for signs in itertools.product((0,1),repeat=4):
        for tie in (-1,1):
            out,blocked,k=project(signs,(tie,)*4)
            def retains(result):
                return all(not (signs[i]==signs[j]==y) or result[i]==result[j]==y
                           for i,j in EDGES for y in (0,1))
            choices=[s for s in itertools.product((0,1),repeat=4) if retains(s)]
            works=[s for s in choices if len(set(s))==1]
            assert blocked== (len(works)==0)
            assert not blocked or choices==[signs]
            assert out['preserve'] in (choices if blocked else works)
            kinds[k]+=1
    assert kinds=={0:4,1:20,2:8}
    print('aligned labels with two tie directions',dict(kinds))


def registry():
    return dict(paths={str(b):[list(x) for x in maps(b)] for b in SIZES},forms=list(MODES),
                orig=identity(RUN/'entry.json'),
                files={k:identity('revisit/'+k+'.py') for k in
                    ('square','orbit','fusion','record','measure','engine','fixed','policy')})


def register():
    proof()
    for p in ('dev','test'):
        ts,ix=geometry(p)
        print(p,len(ts),len(ix)//4,'squares',flush=True)
        for j in range(0,len(ts),16):
            for u,v in [(j,j+2),(j+1,j+3)]:
                order,a=ix[u]
                order2,b=ix[v]
                assert order==order2 and (min(a,b),max(a,b)) in EDGES
    f=ROOT/'plan.json'
    if not f.exists():
        for b in SIZES:assert not column(b,'test-orbit','base').exists()
    obj=registry()
    seal.commit(f,obj)
    print('square projection',checksum(obj))


def report(part,b):
    assert seal.read(ROOT/'plan.json')==registry()
    if part=='test':assert seal.finished(b)
    buckets=defaultdict(list)
    for method,trial,name,view in maps(b):
        if part=='dev' and not column(b,'dev-orbit',name).exists():continue
        z=report_one(b,part,name,view)
        buckets[method].append(z)
        seal.commit(ROOT/part/str(b)/(name+'.json'),z)
    report={}
    for m,v in buckets.items():
        if part=='test':assert len(v)==(1 if m in ('base','checklist',*BINARY) else len(SEEDS))
        ans=aggregate(v)
        report[m]=ans
        conflict=sum(z['counts']['ambiguous'] for z in v)/sum(z['counts']['squares'] for z in v)
        print(b,m,len(v),*[round(100*ans[k]['scores']['joint'],2) for k in MODES],
                'hard',round(100*conflict,2),'drift',sum(z['drift'] for z in v),flush=True)
    if part=='test':seal.commit(ROOT/part/f'{b}.json',report)
    else:
        from .engine import atomic
        atomic(ROOT/part/f'{b}.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['register','dev','test'])
    p.add_argument('b',nargs='*',type=int)
    args=p.parse_args()
    if args.action=='register':register()
    else:
        for size in args.b or SIZES:report(args.action,size)
