"""Paired inference by interview source, with per-seed outcomes retained."""
from collections import Counter,defaultdict
import argparse,json,statistics
from math import ceil
import numpy as np
from .engine import RUN,atomic,cached,column
from .search import SEEDS,config_tuple
from .fixed import fixed_methods,completions
from .make import load
from .record import public,LETTERS
from .policy import read_columns,render
from . import controls

ENDPOINTS=('joint','full','unsupported','post_unsupported','oracle','invariant','responsive','object_joint')


def summarize(rows,decisions,post):
    outcomes=completions(rows,decisions,post)
    groups=[]
    for i in range(0,len(rows),4):
        r=rows[i]
        actions=[r['ids'][k] if k>=0 else -1 for k in decisions[i:i+4]]
        scores=outcomes[i:i+4]
        assert r['world']==0 and r['variant']==0
        info={k:r[k] for k in ('source','level','status','kind','passage')}
        valid=all(x>=0 for x in actions)
        g=dict(joint=int(all(x['hit'] for x in scores)),object_joint=int(all(x['target'] for x in scores)),
               full=int(all(x['closed'] for x in scores)),
               invariant=int(valid and actions[0]==actions[1] and actions[2]==actions[3]),
               responsive=int(valid and actions[0]!=actions[2] and actions[1]!=actions[3]),
               flips_item=int(valid and actions[0]%2!=actions[2]%2 and actions[1]%2!=actions[3]%2))
        for k in scores[0]:
            x=[v[k] for v in scores if v[k] is not None]
            if k=='oracle':continue
            assert len(x)==4
            g[k]=sum(x)/4
        assert g['joint']<=min(g['responsive'],g['invariant'],g['object_joint'])
        assert g['full']<=g['joint']
        groups.append(info|g)
    oracle=[x['oracle'] for x in outcomes if x['oracle'] is not None]
    means={k:statistics.mean(x[k] for x in groups) for k in g}
    means['oracle']=statistics.mean(oracle) if oracle else None
    return dict(means=means,groups=groups,decisions=decisions)


def table(b,split):
    assert split in ('dev','test')
    if split=='test':
        from .seal import finished
        finished(b)
    data=load(split)
    turns=list(map(public,data))
    vals=read_columns(b,turns,split)
    common=cached(b,split,'end')
    original=fixed_methods(b,data,split)
    original.update(controls.predictions(b,split,turns))
    from . import margins,long_read
    original.update(long_read.readout(b,split))
    if all((margins.ROOT/str(b)/f'{m}-{s}.json').exists() for m in ('paired','hidden') for s in SEEDS):
        original.update(margins.apply(b,split,turns))
    from . import duel
    duel.add_to(original,b,split,turns)
    post={}
    for method,file in [('paired','evidence-paired'),('hidden','evidence-hidden'),('single','single')]:
        for trial in (SEEDS if method!='single' else [None]):
            suffix='-'+str(trial) if trial else ''
            obj=json.loads((RUN/'search'/str(b)/(file+suffix+'.json')).read_text())
            config=config_tuple(obj['config'])
            original[method+suffix]=[render(t,s,config) for t,s in zip(turns,vals,strict=True)]
    for seed in SEEDS:
        for label in ('bm25','prompt','gepa','ace','experience','sft','grpo','ppo'):
            name=f'{label}-{b}-{seed}' if label in ('sft','grpo','ppo') else f'{label}-{seed}'
            p=column(b,split,name)
            if not p.is_file():continue
            original[f'{label}-{seed}']=[LETTERS.index(z['text']) for z in cached(b,split,name)]
            if column(b,split,'end-'+name).is_file():
                post[f'{label}-{seed}']=cached(b,split,'end-'+name)
    results={k:summarize(data,v,common) for k,v in original.items()}
    for k,v in post.items():
        results['own-'+k]=summarize(data,original[k],v)
    for method in ('canonical','symmetric'):
        assert results[method]['means']['flips_item']==1
    assert results['blank']['means']['joint']==0
    return results


def inference(x,draws=10000,safety=False):
    x=np.asarray(x,float)
    assert x.ndim==1 and len(x)>1 and np.isfinite(x).all()
    avg=x.mean()
    g=np.random.default_rng(451)
    parts=[]
    exceed=0
    for j in range(0,draws,500):
        shape=(min(500,draws-j),len(x))
        parts.extend(x[g.integers(0,len(x),size=shape)].mean(1))
        sim=(x*g.choice([-1.,1.],size=shape)).mean(1)
        exceed+=int((np.abs(sim)>=abs(avg)-1.e-14).sum())
    lower,upper,ucb=np.quantile(parts,[.025,.975,.95])
    # When no source has a positive increment, the paired bootstrap
    # can be degenerate. Bound the probability of any positive increment.
    if safety and not (x>0).any():
        ucb=max(ucb,1.-.05**(1./len(x)))
    sd=x.std(ddof=1)
    return dict(delta=float(avg),n=len(x),p=(1+exceed)/(1+draws),
                lo=float(lower),hi=float(upper),upper=float(ucb),sd=float(sd),
                power_n=ceil(((2.2414+.84162)*sd/.05)**2) if sd>0 else None)


def compare(out,lhs,rhs,metric='joint',trials=SEEDS):
    diffs=[]
    for seed in trials:
        fetch=lambda k:out[k if k in out else k+'-'+str(seed)]['groups']
        left,right=fetch(lhs),fetch(rhs)
        assert [r['source'] for r in left]==[r['source'] for r in right]
        diffs.append([l[metric]-r[metric] for l,r in zip(left,right)])
    m=np.array(diffs,float)
    result=inference(m.mean(0),safety=metric in ('unsupported','post_unsupported','invented'))
    return result|dict(trials=list(trials),deltas=m.mean(1).tolist(),sd_seeds=float(np.std(m.mean(1),ddof=1)) if len(trials)>1 else None)


def holm(pvalues):
    order=np.argsort(pvalues)
    p=np.asarray(pvalues)[order]*np.arange(len(order),0,-1)
    return np.minimum(1,np.maximum.accumulate(p))[np.argsort(order)].tolist()


def estimate(b,split):
    result=table(b,split)
    stats={k:compare(result,'paired','hidden',k) for k in
           ('joint','full','hit','unsupported','post_unsupported','invariant','responsive')}
    for key,d in result.items():
        m=d['means']
        print(b,split,key,*[round(100*m[f],2) for f in ('joint','hit','full','unsupported','flips_item','invariant')])
    print('paired differences',json.dumps(stats['joint']))
    dst=RUN/'analysis'/split/str(b)
    for k,d in result.items():atomic(dst/(k+'.json'),d)
    atomic(dst/'primary.json',stats)
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('b',nargs='+',type=int,choices=(4,8))
    p.add_argument('--split',default='dev',choices=['dev','test'])
    a=p.parse_args()
    tests=[estimate(b,a.split) for b in a.b]
    if sorted(a.b)==[4,8]: print('Holm',holm([z['joint']['p'] for z in tests]))
