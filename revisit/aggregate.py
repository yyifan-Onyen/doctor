"""Learn a nonnegative evidence combination from one action bit.

A logged decision with two admissible moves identifies the direction in
which a score should move. Minimize a regularized log loss averaged over
turns, or tilted toward a group's worst turns. No account, legend or
instruction annotation is used. The intercept is fixed at zero so a
coordinate reversal cannot be absorbed by an action bias.
"""
import argparse
from dataclasses import dataclass
import json
from statistics import mean
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp

from . import experts,policy
from .engine import RUN,checksum,identity,cached
from .heuristics import lexical,mechanical,pattern
from .infer import key
from .make import load
from .measure import summarize
from .record import grade,read,public
from .search import SEEDS,LIMIT,Outcomes,audit,eligible,rankinfo,best_key
from .seal import commit
from .strong_rules import comparative,program


ROOT=RUN/'aggregate'
ARMS=('neural','symbolic','hybrid','legend','legend-minimal')
SCALES=(.0001,.001,.01)
VIEWS=policy.SYMMETRIC[0]
OBJECTIVES=('individual','joint')


def loss(weights,X,tilt,penalty):
    margin=X@weights
    risk=np.logaddexp(0.,-margin)
    n=len(risk)
    if tilt>0.:
        blocks=risk.reshape(-1,4)*tilt
        den=logsumexp(blocks,axis=1)
        a=((den.mean()-np.log(4.))/tilt)
        w=np.exp(blocks-den[:,None]).ravel()/(n//4)
    else:
        a=risk.mean()
        w=1./n
    f=a+penalty*.5*(weights@weights)
    g=-(w*expit(-margin))@X + penalty*weights
    return f,g


def optimize(x,paired,penalty):
    start=np.ones(x.shape[1])
    scale=4. if paired else 0.
    result=minimize(loss,start,args=(x,scale,penalty),method='L-BFGS-B',jac=True,
                  bounds=[(0,None)]*len(start),options=dict(maxiter=500,ftol=1e-12,gtol=1e-8))
    residual=np.where(result.x>1e-8,result.jac,np.minimum(result.jac,0.))
    kkt=float(np.max(abs(residual)))
    assert result.success and kkt<1e-5,(result.message,kkt)
    return dict(weights=result.x.tolist(),loss=float(result.fun),regularization=penalty,
                tilt=scale,iterations=result.nit,kkt=kkt)


def direction(a):
    return 0. if a is None else 1.-2*a


def public_features(t,signals,arm):
    """Coordinate 0 corresponds to the first item in the interview."""
    e=read(t)
    a=[signals['key',s] for s in VIEWS]
    c=[signals['account',s] for s in VIEWS]
    if arm in ('legend','legend-minimal','symbolic'):
        a=[direction(mechanical(e))]
    if arm=='symbolic':
        c=[direction(program(e)),direction(pattern(e)),direction(lexical(e))]
    if arm!='neural':
        j=comparative(e)
        if j is not None:c=[direction(j)]*len(c)
    base=0 if arm=='symbolic' else None
    anchor=np.sign(sum(a) or a[0])*np.sign(c[base] if base is not None else (sum(c) or c[0]))
    if arm in ('legend','hybrid','symbolic'):
        c.extend(direction(z) for z in experts.observe(e))
    features=np.outer(a,c).ravel()
    assert set(e.legal()) and len(e.legal())==2 and abs(anchor)==1
    return features,anchor,e.legal()


@dataclass
class Data:
    rows:list
    x:np.ndarray
    anchor:np.ndarray
    legal:np.ndarray

    def predict(self,model):
        z=self.x@np.array(model['weights']) if model is not None else self.anchor
        d=np.where(abs(z)<1e-12,self.anchor,z)
        idx=(d<0).astype(int)
        return self.legal[np.arange(len(idx)),idx].tolist()

    def charge(self,model,ledger,phase):
        choices=self.predict(model)
        feedback=[grade(r,i) for r,i in zip(self.rows,choices,strict=True)]
        out=Outcomes([f['hit'] for f in feedback],[f['unsupported'] for f in feedback])
        ledger.append(dict(phase=phase,n=len(choices),actions=checksum(choices),
                           feedback=checksum([out.hit,out.harm])))
        assert sum(x['n'] for x in ledger)<=LIMIT
        return out

    def examples(self,ledger):
        initial=self.charge(None,ledger,'fit')
        signs=(2.*np.array(initial.hit)-1.)*self.anchor
        return self.x*signs[:,None]


@lru_cache(None)
def columns(b,part):
    rows=load(part)
    turns=list(map(public,rows))
    data=policy.read_columns(b,turns,part,[(a,c) for a in policy.AXES for c in VIEWS])
    return rows,turns,data


def build(b,part,arm):
    records,turns,signals=columns(b,part)
    x,anchors,legal=zip(*(public_features(t,m,arm) for t,m in zip(turns,signals,strict=True)))
    return Data(records,np.array(x),np.array(anchors),np.array(legal))


def filename(b,arm,objective,trial):
    return ROOT/str(b)/f'{arm}-{objective}-{trial}.json'


def fit(b,arm,trial,blocks):
    train,screen,confirm=blocks
    rng=np.random.default_rng(key('aggregate',trial))
    sample=np.sort(rng.choice(len(train.rows)//4,size=256,replace=False))
    selected=(sample[:,None]*4+np.arange(4)).ravel()
    shuffled=rng.permutation(selected)
    receipts=[]
    for m in OBJECTIVES:
        paired=m=='joint'
        ledger=[]
        allx=train.examples(ledger)
        x=allx[selected if paired else shuffled]
        candidates=[optimize(x,paired,L) for L in SCALES]
        origin=screen.charge(None,ledger,'screen')
        for recipe in candidates:
            outcome=screen.charge(recipe,ledger,'screen')
            recipe.update(rank=rankinfo(origin,outcome,paired),eligible=eligible(origin,outcome))
        order=sorted(range(len(candidates)),key=lambda i:(candidates[i]['eligible'],best_key(candidates[i]['rank']),
                        candidates[i]['regularization']),reverse=True)
        first=order[0]
        before=confirm.charge(None,ledger,'confirm')
        after=confirm.charge(candidates[first],ledger,'confirm')
        result=audit(before,after)
        total=sum(x['n'] for x in ledger)
        assert total==11520
        out=dict(size=b,arm=arm,trial=trial,objective=m,code=identity(__file__),
            experts=identity(experts.__file__),train_sources=sample.tolist(),feedback=total,ledger=ledger,
            proposals=candidates,order=order,proposal=first,gate=result,
            accepted=bool(result['accepted'] and candidates[first]['eligible']))
        receipts.append(ledger[0])
        commit(filename(b,arm,m,trial),out)
    assert receipts[0]==receipts[1]


def report(b,arm,split):
    if split=='test':
        from .seal import finished
        assert finished(b)
    d=build(b,split,arm)
    post=cached(b,split,'end')
    archive={}
    def point(model):
        decisions=d.predict(model)
        name=checksum(decisions)
        if name not in archive:
            archive[name]=summarize(d.rows,decisions,post)
        return name
    base=point(None)
    results={'origin':[base]*3}
    passes=[]
    for m in OBJECTIVES:
        proposals=[]
        accepted=[]
        for t in SEEDS:
            meta=json.loads(filename(b,arm,m,t).read_text())
            assert meta['code']==identity(__file__) and meta['experts']==identity(experts.__file__)
            proposal=point(meta['proposals'][meta['proposal']])
            proposals.append(proposal)
            passes.append(int(meta['accepted']))
            accepted.append(proposal if meta['accepted'] else base)
        results['raw-'+m]=proposals
        results[m]=accepted
    result=dict(keys=results,table=archive)
    commit(ROOT/split/str(b)/f'{arm}.json',result)
    print(split,b,arm,passes,'joint:',
        {m:round(100*mean(archive[k]['means']['joint'] for k in v),2) for m,v in results.items()},flush=True)


def verify():
    rng=np.random.default_rng(27)
    for tilt in (0.,4.):
        x=rng.normal(size=(96,7))
        x[:,0]+=2.
        z=rng.normal(size=7)
        value,gradient=loss(z,x,tilt,.001)
        for j in range(len(z)):
            delta=np.eye(7)[j]*1e-5
            diff=(loss(z+delta,x,tilt,.001)[0]-loss(z-delta,x,tilt,.001)[0])/2e-5
            assert abs(gradient[j]-diff)<1e-7
        w=np.array(optimize(x,tilt>0.,.001)['weights'])
        assert (w>=0).all() and loss(w,x,tilt,.001)[0]<value
    print('Convex objective and gradient checks passed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('verify','fit','dev','test'))
    parser.add_argument('sizes',type=int,nargs='*',default=[4,8])
    args=parser.parse_args()
    verify()
    if args.task!='verify':
        for b in args.sizes:
            for arm in ARMS:
                if args.task=='fit':
                    blocks=[build(b,k,arm) for k in ('fit','screen','confirm')]
                    for t in SEEDS:fit(b,arm,t,blocks)
                else:report(b,arm,args.task)
