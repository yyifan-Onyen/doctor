"""Simultaneous descriptive comparisons across the last-question study.

A method is the average of its three specified final policies or one fixed
reader. Proposal candidates rejected by a confirmation gate are excluded.
The equal-feedback and token-matched analyses are distinct.
"""
import argparse
from functools import lru_cache
import itertools
import json
from statistics import mean

from . import aggregate,cover,duel,fixed,induction,product,rank_range,robust
from .engine import RUN,atomic,checksum,identity
from .make import load
from .seal import commit,finished
from .search import SEEDS,SIZES

ROOT=RUN/'ranks'
ONCE=(*fixed.DIRECT,*fixed.CONFIGS,'rules','key_reader','key_numbers','single',
        'rotate_vote','rotate_mass','rotate_legal','project','legal','legal_swap','target','target_swap',
        'fused','deliberate','deliberate_fallback','reason_vote','reason_mass','thinking',
        *(f'factor-view{i}' for i in range(len(robust.RULES))))
REPLICATED=('paired','hidden','bm25','prompt','gepa','ace','experience','sft','grpo','ppo',
            'calibrated-paired','calibrated-hidden',
            *(f'{a}-{m}' for a,m in itertools.product(duel.fusion.ARMS,duel.METHODS)),
            *(f'factor-{m}-final' for m in robust.OBJECTIVES))


@lru_cache(maxsize=3)
def read(path):
    return json.loads(path.read_text())


def standard(b,part):
    d=RUN/'analysis'/part/str(b)
    for m in ONCE:
        yield m,[d/f'{m}.json']
    for m in REPLICATED:
        yield m,[d/f'{m}-{t}.json' for t in SEEDS]


def auxiliary(b,part):
    for m in product.MODES:
        yield 'product/'+m,[(product.ROOT/part/str(b)/f'{m}-final-{s}.json','main') for s in SEEDS]
    for a,m in itertools.product(aggregate.ARMS,aggregate.OBJECTIVES):
        file=aggregate.ROOT/part/str(b)/f'{a}.json'
        yield f'aggregate/{a}/{m}',[(file,('aggregate',m,j)) for j in range(len(SEEDS))]
    for a,m in itertools.product(cover.BRANCHES,cover.MODES):
        file=cover.ROOT/part/f'{b}.json'
        yield f'cover/{a}/{m}',[(file,('cover',a,f'{m}-{t}')) for t in SEEDS]
    for s,a in itertools.product(induction.STYLE,induction.FAMILIES):
        file=induction.ROOT/part/f'{b}.json'
        k=f'{s}/{a}'
        yield 'induction/'+k+'/fixed',[(file,('induction',k+'-fixed'))]
        for m in induction.TARGETS:
            yield f'induction/{k}/{m}',[(file,('induction',k+'-'+m+'-'+str(t))) for t in SEEDS]


def fetch(p,ptr):
    data=read(p)
    if ptr is None:return data
    if ptr=='main':return data['main']
    if ptr[0]=='aggregate':return data['table'][data['keys'][ptr[1]][ptr[2]]]
    if ptr[0]=='cover':
        archive=data[ptr[1]]
        return archive['table'][str(archive['keys'][ptr[2]])]
    assert ptr[0]=='induction'
    return data['table'][data['keys'][ptr[1]]]


def methods(b,part):
    for k,fs in standard(b,part):
        yield k,[(f,None) for f in fs]
    yield from auxiliary(b,part)


def systems(b,part):
    for name,refs in methods(b,part):
        if not all(p.is_file() for p,k in refs):
            if part=='dev':continue
            raise FileNotFoundError((name,refs))
        assert len(refs) in (1,len(SEEDS))
        yield name,[fetch(p,k) for p,k in refs]


def spec():
    names=[k for k,_ in methods(4,'test')]
    assert len(names)==len(set(names))
    assert names==[k for k,_ in methods(8,'test')]
    return dict(sizes=list(SIZES),compared=names,seeds=list(SEEDS),part='test',
            source='source',metric='joint',draws=10000,seed=44327,rank=identity(__file__),
            program=identity(rank_range.__file__))


def data(b,part,keys):
    result={}
    for name,arms in systems(b,part):
        for a in arms:
            assert [r['source'] for r in a['groups']]==keys
        values={key:mean(z['joint'] for z in row)
                for key,row in zip(keys,zip(*(a['groups'] for a in arms),strict=True),strict=True)}
        assert abs(mean(values.values())-mean(a['means']['joint'] for a in arms))<1.e-12
        result[name]=values
    return result


def run(part):
    reg=ROOT/'design.json'
    if part=='register':
        if not reg.exists():
            assert not any((RUN/'columns'/str(b)/'test').exists() for b in SIZES)
        commit(reg,spec())
        print('Ranking family',len(spec()['compared']),checksum(spec()))
        return
    plan=read(reg)
    assert spec()==plan
    if part=='test':assert all(finished(b) for b in SIZES)
    keys=[r['source'] for r in load(part)[::4]]
    result=rank_range.board({b:data(b,part,keys) for b in SIZES},keys,plan['draws'],plan['seed'])
    result['design']=checksum(plan)
    result['part']=part
    for b in SIZES:
        card=result['scores'][str(b)]
        top=sorted(card,key=lambda k:-card[k]['mean'])
        print(part,b,len(card),sum(z['possible_best'] for z in card.values()),
              [(k,round(100*card[k]['mean'],2)) for k in top[:4]])
    print('single margin in percentage points',round(100*result['critical'],2),result['pairs'],'differences')
    (commit if part=='test' else atomic)(ROOT/f'{part}.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('dev','test','register'))
    run(p.parse_args().action)
