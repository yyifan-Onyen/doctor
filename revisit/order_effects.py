"""How much do fixed block orders affect the reported linked advantage?

The factorial population is finite. Variance decomposition and frequency
statements are exact for that population. Confidence limits apply only
to the source sampling model, conditional on the original training pools.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import measure
from . import order_sweep as sweep
from . import seal
from . import stability as old
from .engine import RUN, checksum, identity, cached
from .make import load
from .policy import render, read_columns
from .record import public
from .search import SEEDS, config_tuple, LIMIT

METRICS = ('joint','full','hit','unsupported')
FACTORS = ('assignment','screen','approval')
DRAWS = 20000
SEED = 891702


def decompose(cube):
    """Balanced finite product measure, using population variances."""
    assert cube.ndim == 3 and np.isfinite(cube).all()
    total = float(cube.var())
    center = float(cube.mean())
    terms = {(): center}
    parts = {}
    for k in (1,2,3):
        for factor in combinations(range(3),k):
            rest = tuple(r for r in range(3) if r not in factor)
            value = cube.mean(axis=rest,keepdims=True)
            for included,previous in terms.items():
                if set(included) < set(factor):
                    value = value - previous
            for ix in factor:
                assert np.max(np.abs(value.mean(axis=ix))) < 1.e-10
            terms[factor] = value
            parts['+'.join(FACTORS[i] for i in factor)] = float((value**2).mean())
    assert abs(total-sum(parts.values())) < 1.e-10
    np.testing.assert_allclose(sum(terms.values()),cube,atol=1.e-10)
    shares = {k:v/total for k,v in parts.items()} if total>1.e-15 else None
    return dict(average=center, variance=total, components=parts, shares=shares)


def describe(cube):
    """Count gains, maintain zero differences as ties, preserve both directions."""
    out = decompose(cube)
    out['original_order'] = float(cube[:,0,0].mean())
    by_block = cube.mean(0)
    by_assignment = cube.mean((1,2))
    for name,v in (('block_averages',by_block), ('assignments',by_assignment), ('all',cube)):
        out[name] = old.spread(v.ravel())
    for i,key in enumerate(FACTORS):
        low, high = cube.min(i), cube.max(i)
        out[key] = dict(any_reversal=int(np.sum((low < -1e-12) & (high > 1e-12))),
                        comparisons=low.size, average_range=float((high-low).mean()))
        # Total-effect variance for factor i includes all its interactions.
        contributions = [v for name,v in out['components'].items() if key in name.split('+')]
        check = float(cube.var(i).mean())
        assert abs(sum(contributions)-check) < 1.e-10
        out[key]['total_effect'] = check
    return out


def validate_paths(raw,b):
    paths = np.array(raw['paths'],dtype=np.int64)
    cfg = list(map(config_tuple,raw['configs']))
    assert paths.shape == (len(sweep.ORDERS),2,24,24,3)
    assert len(cfg) == len(set(cfg)) and set(paths[...,0].ravel()) == set(range(len(cfg)))
    assert (paths[...,1] <= LIMIT).all() and (paths[...,1]>0).all()
    added = np.array([sum(map(len,k))-2 for k in cfg])
    np.testing.assert_array_equal(added[paths[...,0]],paths[...,2])
    for i,t in enumerate(sweep.ORDERS):
        for j,m in enumerate(sweep.ARMS):
            result = sweep.compact(sweep.saved(b,t,m))
            k,c,h = paths[i,j,0,0]
            assert cfg[k] == result['config'] and (c,h) == (result['feedback'], result['accepted'])
    return cfg, paths


def readout(b,part,cfg):
    if part == 'test':
        assert seal.finished(b)
    data = load(part)
    turns = list(map(public,data))
    values = read_columns(b,turns,part)
    post = cached(b,part,'end')
    metrics = []
    for c in cfg:
        actions = [render(t,v,c) for t,v in zip(turns,values,strict=True)]
        score = measure.summarize(data,actions,post)
        metrics.append([[v[m] for m in METRICS] for v in score['groups']])
    ids = [row['source']for row in data[::4]]
    assert len(set(ids)) == len(ids) == (192 if part=='dev' else 1024)
    return ids, np.asarray(metrics,np.float64)


def calculate(b,part):
    raw = sweep.read(b)
    cfg, paths = validate_paths(raw,b)
    ids, values = readout(b,part,cfg)
    means = values.mean(1)
    assert means.shape == (len(cfg),len(METRICS))
    samples = paths[...,0]
    comp = means[samples[:,0]] - means[samples[:,1]]
    checks = seal.read(old.DEST / f'{b}-{part}.json')
    for j,f in enumerate(METRICS):
        np.testing.assert_allclose(comp[3:,0,0,j],checks['by_seed'][f],atol=1e-12)
        for s,t in enumerate(SEEDS):
            def original(arm):
                path = RUN/'analysis'/part/str(b)/f'{arm}-{t}.json'
                return seal.read(path)['means'][f]
            assert abs(original('paired')-original('hidden')-comp[s,0,0,j])<1.e-12
    kinds = {'registered':slice(0,3),'diagnostic':slice(3,None)}
    reports = {}
    source = {}
    for label,group in kinds.items():
        chosen = samples[group]
        frequencies = np.stack([np.bincount(chosen[:,j].ravel(),minlength=len(cfg))
                                for j in (0,1)])
        weight = frequencies / frequencies.sum(1,keepdims=True)
        level = np.einsum('ak,ksm->asm',weight,values)
        gap = level[0]-level[1]
        np.testing.assert_allclose(gap.mean(0),comp[group].mean((0,1,2)),atol=1e-12)
        arms = {}
        for j,key in enumerate(sweep.ARMS):
            arms[key] = dict(accuracy=dict(zip(METRICS,level[j].mean(0).tolist(),strict=True)),
                             histogram=frequencies[j].tolist(),n=int(frequencies[j].sum()),
                             paid=float(paths[group,j,:,:,1].mean()),
                             accepted=float(paths[group,j,:,:,2].mean()))
        reports[label] = dict(arms=arms, metrics={
            f:describe(comp[group,...,i])for i,f in enumerate(METRICS)})
        source[label] = gap.tolist()
    summary = dict(size=b,part=part,src=ids,readers=cfg,group=reports,observations=source,
                   code=identity(__file__),grid=identity(str(sweep.dest(b))),
                   approval=identity(str(old.DEST/f'{b}-{part}.json')))
    seal.commit(location(b,part),summary)
    for label,v in reports.items():
        row=v['metrics']['joint']
        print(b,part,label,row['original_order'],row['average'],
              row['block_averages']['win'],row['shares'],flush=True)
    print(checksum(summary),flush=True)


def location(b,part):
    return sweep.ROOT/f'{b}-{part}-order.json'


def collect(part):
    out = {}
    for b in sweep.SIZES:
        rec = seal.read(location(b,part))
        assert rec['code']==identity(__file__) and rec['grid']==identity(str(sweep.dest(b)))
        assert rec['approval']==identity(str(old.DEST/f'{b}-{part}.json'))
        assert (rec['size'],rec['part']) == (b,part)
        out[b]=rec
    assert out[4]['src'] == out[8]['src']
    return out

def inference(part):
    out = collect(part)
    keys = [(b,f)for b in sweep.SIZES for f in METRICS]
    rows = np.concatenate([np.array(out[b]['observations']['diagnostic']) for b in sweep.SIZES],axis=1)
    mu = rows.mean(0)
    for j,(b,k) in enumerate(keys):
        assert abs(out[b]['group']['diagnostic']['metrics'][k]['average']-mu[j])<1.e-11
    rng = np.random.default_rng(SEED)
    n = len(rows)
    sam = np.vstack([rng.multinomial(n,np.full(n,1/n),size=500)@rows/n for _ in range(DRAWS//500)])
    assert sam.shape == (DRAWS,len(keys))
    sd = sam.std(0,ddof=1)
    use = sd>1.e-11
    crit = float(np.quantile(np.max(np.abs((sam[:,use]-mu[use])/sd[use]),axis=1),.95))
    effects = {}
    for j,(b,k) in enumerate(keys):
        effects[f'{b}-{k}'] = dict(gap=float(mu[j]),low=float(mu[j]-crit*sd[j]) if use[j] else None,
                                   high=float(mu[j]+crit*sd[j]) if use[j] else None)
    result = dict(critical=crit,split=part,code=identity(__file__),effects=effects,
                  data=[checksum(out[b]) for b in sweep.SIZES])
    seal.commit(sweep.ROOT/f'{part}-uncertainty.json',result)
    print(result,flush=True)


def check():
    rng = np.random.default_rng(76)
    # Seven independently known orthogonal contributions on an unbalanced
    # number of levels per factor. The probability measure is uniform.
    x,y,z = [rng.normal(size=s) for s in (7,5,4)]
    x,y,z = [(a-a.mean())/a.std() for a in (x,y,z)]
    x,y = x[:,None,None],y[None,:,None]
    w = x+2*y+3*z+4*x*y+5*x*z+6*y*z+7*x*y*z
    got = describe((w+5)/100)
    np.testing.assert_allclose(list(got['components'].values()),np.arange(1,8)**2/1.e4,atol=1.e-14)
    assert abs(got['average']-.05)<1.e-12
    assert describe(np.zeros((3,5,1)))['shares'] is None
    for _ in range(100):
        a = rng.choice([-1.,0.,0.,0.,1.],size=(3,4,4))
        d = describe(a)
        assert d['all']['tie']==int((a==0).sum())
        assert d['screen']['any_reversal']==sum(
             np.min(m)<0<np.max(m) for m in a.transpose(0,2,1).reshape(-1,4))
    print('Partition and conditional variance checks passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('check','dev','test'))
    p.add_argument('--size',type=int,choices=sweep.SIZES)
    x=p.parse_args()
    if x.phase=='check':
        check()
    elif x.size:
        calculate(x.size,x.phase)
    else:
        inference(x.phase)
