"""Invariance and isolation tests for the extra ShARC projection."""
from dataclasses import replace

import numpy as np
from scipy.special import softmax

from . import context_views as v
from . import sharc as d


def derivative():
    rng=np.random.default_rng(152730)
    worst=0.
    for m in (4,6,12,18,34):
        x=rng.normal(size=(71,4,m))
        y=rng.integers(4,size=len(x))
        w=rng.normal(size=m)
        for a,g in zip(np.eye(m),v.loss(w,x,y)[1],strict=True):
            upper=v.loss(w+1.e-5*a,x,y)[0]
            lower=v.loss(w-1.e-5*a,x,y)[0]
            err=abs((upper-lower)/2.e-5-g)
            worst=max(err,worst)
    print("Largest derivative discrepancy",worst)
    assert worst<1.e-8


def symmetry():
    rng=np.random.default_rng(7349)
    n=200
    side=rng.integers(2,size=n)
    normalized={k:np.log(softmax(rng.normal(size=(n,4,4)),axis=(1,2)))for k in v.VIEWS}
    start=softmax(rng.normal(size=(n,4)),axis=1)
    normalized["no-history"]=np.log(start[:,:,None]*start[:,None,:])
    z=v.expand(normalized,side)
    y=v.expand(normalized,1-side)
    for k in ("mean","empty","start"):
        np.testing.assert_allclose(z[k],y[k],atol=1.e-10)
    for k in ("contrast","bias","residual"):
        np.testing.assert_allclose(z[k],-y[k],atol=1.e-10)
    # If withholding the rule preserves the table, the residual vanishes.
    neutral=v.expand(normalized|{"no-rule":normalized["ordinary"]},side)
    np.testing.assert_allclose(neutral["residual"],0.,atol=1.e-10)
    joint=np.exp(normalized["ordinary"])
    for i in range(n):
        marginal=joint[i].sum(axis=1-side[i])
        np.testing.assert_allclose(softmax(z["factual"][i]),marginal,atol=1.e-10)
        subset=v.expand({k:w[i:i+1]for k,w in normalized.items()},side[i:i+1])
        for k,col in subset.items():
            np.testing.assert_allclose(col[0],z[k][i],atol=1.e-10)
    print("Passed",n,"reply inversions, marginals, zero restrictions and independent calls")


def exposure():
    rows=d.records("dev")
    turns=d.public("dev")
    bank=v.Bank.read(8,"dev",True)
    fold=v.old.folds(rows)
    f=fold==0
    y=np.array([x.outcome for x in rows])
    alternate=(y+f.astype(int))%4
    allow,major=v.prior(turns)
    np.testing.assert_array_equal(major,bank.majority)
    assert np.all(allow[np.arange(len(allow)),y])
    train=np.flatnonzero(~f)
    for name in v.MODELS:
        _,x=bank.design(name)
        a=v.fit(x,y,train)
        b=v.fit(x,alternate,train)
        assert a==b
    # If support shifts, masking can be harmful. Cross the support boundary.
    test=d.Turn("Which rule?","Is it enough?","",())
    examples=(test,replace(test,scenario="A statement."))
    support,_=v.prior(examples)
    assert support.tolist()==[[False,False,True,True],[True,True,True,False]]
    for y in range(4):
        score=np.zeros((2,4))
        score[:,y]=4.
        pred,mask,adj=v.project(score,support)
        assert np.all(pred==y)
        assert np.all((mask==y)==support[:,y])
        assert np.all(support[np.arange(2),adj])
    print("Held labels perturbed",int(f.sum()),"designs",len(v.MODELS),"support check passed")


if __name__=="__main__":
    derivative()
    symmetry()
    exposure()

