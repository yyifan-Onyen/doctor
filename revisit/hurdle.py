"""Pool evidence about asking separately from the polarity of an answer.

The fixed calculation takes a batch of experts with probabilities on
Yes, No, More, Irrelevant. It uses the training support convention of
context_views. It never looks at other members of a response pair.
The learned calculation uses conditional logistic regressions. Each is
convex. The development fits do not alter the original scores or labels.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from . import context_views as view
from . import possible_fit as previous, sharc_calibration as cv

ARM_HEAD = {"direct":"direct", "separate":"separate", "coupled":"coupled-marginal"}
PANELS = ("4","8","large")
FIXED = ("flat","nested","arithmetic")
STAGES = ("presence","need","polarity")
METHODS = ("original","restricted","separate","price","bridge")
RIDGE = .015
SMALL = 1.e-9


def allowed(active):
    assert active.ndim==1 and active.dtype==np.bool_
    return np.column_stack((active,active,np.ones(len(active),bool),~active))


def restrict(x,support):
    assert support.shape==x.shape and np.isfinite(x).all()
    z=np.where(support,x,-np.inf)
    return softmax(z,axis=1)


def decode(active,values):
    """presence=I vs M on blank prompts. need=M vs {Y,N}. polarity=Y vs N."""
    assert values.shape==(len(active),3) and np.isfinite(values).all()
    reject,need,yes=expit(values).T
    x=np.column_stack(((1.-need)*yes,(1.-need)*(1.-yes),need,np.zeros(len(active))))
    x[~active,:2]=0.
    x[~active,2]=1.-reject[~active]
    x[~active,3]=reject[~active]
    assert (x>=0).all() and not np.any(x[~allowed(active)])
    np.testing.assert_allclose(x.sum(1),1.,atol=1.e-12,rtol=0.)
    return x


def questions(raw):
    """Final axis is action. Other coordinates, including experts, arbitrary."""
    assert raw.shape[-1]==4 and np.isfinite(raw).all()
    y,n,m,i=np.moveaxis(raw,-1,0)
    return np.stack((i-m,m-np.logaddexp(y,n),y-n),axis=-1)


def pool(logits,active,weights=None):
    n,e,c=logits.shape
    assert (n,c)==(len(active),4)
    if weights is None:
        weights=np.full(e,1./e)
    assert weights.shape==(e,) and np.isfinite(weights).all() and min(weights)>=0.
    assert abs(weights.sum()-1.)<1.e-12
    support=allowed(active)
    # Restriction and normalized geometric mixing commute. For the arithmetic
    # control restrict each expert first. Do not reweight individual experts.
    arithmetic=np.einsum("j,ijk->ik",weights,softmax(np.where(support[:,None,:],logits,-np.inf),axis=2))
    pooled=np.einsum("j,ijk->ik",weights,logits)
    coarse=np.einsum("j,ijk->ik",weights,questions(logits))
    fine=questions(pooled)
    flat=restrict(pooled,support)
    nested=decode(active,coarse)
    penalty=fine[:,1]-coarse[:,1]
    cond=logits[:,:,:2]-logsumexp(logits[:,:,:2],axis=2,keepdims=True)
    center=np.einsum("j,ijk->ik",weights,cond)
    price=-logsumexp(center,axis=1)
    q=softmax(center,axis=1)
    # Independent derivation as an average of reverse KL divergences.
    kl=np.einsum("ik,ijk,j->i",q,center[:,None,:]+price[:,None,None]-cond,weights)
    assert penalty.min()>=-1.e-9
    assert np.allclose(price,kl,rtol=1.e-11,atol=1.e-10)
    assert np.allclose(penalty,price,rtol=1.e-11,atol=1.e-10)
    np.testing.assert_allclose(flat,decode(active,fine),atol=1.e-12,rtol=1.e-10)
    np.testing.assert_allclose(flat[~active],nested[~active],atol=1.e-12)
    assert np.min(flat[:,2]-nested[:,2])>=-1.e-10
    assert np.all(flat[:,2]-nested[:,2]<=np.tanh(penalty/4.)+1.e-10)
    nested[~active]=flat[~active]
    return dict(flat=flat,nested=nested,arithmetic=arithmetic),np.where(active,np.maximum(penalty,0.),0.)


def binaries(v):
    """Change coordinates first and then form each response contrast."""
    a=questions(v["mean"]+v["contrast"])
    b=questions(v["mean"]-v["contrast"])
    x=questions(v["empty"]+v["bias"])
    y=questions(v["empty"]-v["bias"])
    return {"mean":.5*(a+b),"contrast":.5*(a-b),"empty":.5*(x+y),"bias":.5*(x-y),
            "start":questions(v["start"])}


@dataclass
class Design:
    names: list
    array: np.ndarray
    active: np.ndarray

    def __post_init__(self):
        assert self.array.shape==(len(self.active),3,len(self.names))
        assert np.isfinite(self.array).all() and len(set(self.names))==len(self.names)
        assert self.active.dtype==np.bool_


def design(bank,columns,readers,penalty=None):
    raw={}
    for arm in ARM_HEAD:
        for head in bank.by[arm]:
            for k,v in binaries(bank.features[head]).items():raw[head+"/"+k]=v
    for reader in readers:
        for k in previous.VOTES:
            raw[reader+"/"+k]=questions(columns[reader][k])
    if penalty is not None:
        assert penalty.shape==(len(bank.support),) and min(penalty)>=0.
        zeros=np.zeros_like(penalty)
        raw["disagreement"]=np.column_stack((zeros,penalty,zeros))
    raw["intercept"]=np.ones((len(bank.support),3))
    assert np.array_equal(allowed(bank.support[:,0]),bank.support)
    return Design(list(raw),np.stack(list(raw.values()),axis=2),bank.support[:,0])


def objective(w,x,y):
    logit=x@w
    loss=np.mean(np.logaddexp(0.,logit)-y*logit)
    gradient=x.T@(expit(logit)-y)/len(y)
    return float(loss+RIDGE*(w@w)/2),gradient+RIDGE*w


def fit_stage(d,y,include):
    assert y.shape==include.shape==d.active.shape and include.dtype==np.bool_
    # Only train at a node on rows whose correct answer follows a path through it.
    selections=((~d.active)&(y>=2),d.active&(y!=3),d.active&(y<=1))
    labels=(y==3,y==2,y==0)
    ws=[]
    for j,use in enumerate(selections):
        ids=use&include
        x=d.array[ids,j]
        z=labels[j][ids].astype(float)
        assert z.min()==0. and z.max()==1.
        result=minimize(objective,np.zeros(x.shape[1]),args=(x,z),jac=True,method="L-BFGS-B",
                        options=dict(gtol=1.e-9,ftol=1.e-14,maxiter=850))
        assert result.success and np.linalg.norm(result.jac,np.inf)<1.e-5,result.message
        ws.append(result.x.tolist())
    return ws


def stage_scores(d,w,fold):
    assert d.names==w["names"]
    if fold is None:return np.einsum("ijk,jk->ij",d.array,np.asarray(w["full"]))
    return np.einsum("ijk,ijk->ij",d.array,np.asarray(w["split"])[fold])


def train_stage(d,y,fold):
    assert set(fold)==set(range(cv.N))
    return dict(names=d.names,full=fit_stage(d,y,np.ones(len(y),bool)),
                split=[fit_stage(d,y,fold!=j)for j in range(cv.N)])


def objective_flat(w,x,y,support):
    logits=np.where(support,x@w,-np.inf)
    assert support[np.arange(len(y)),y].all()
    den=logsumexp(logits,axis=1)
    v=(den-logits[np.arange(len(y)),y]).mean()
    g=softmax(logits,axis=1)
    g[np.arange(len(y)),y]-=1.
    grad=np.einsum("ij,ijk->k",g,x)/len(y)
    return float(v+RIDGE*(w@w)/2.),grad+RIDGE*w


def train_flat(names,x,y,support,fold):
    def fit(use):
        ids=use&support[np.arange(len(y)),y]
        result=minimize(objective_flat,np.zeros(x.shape[2]),args=(x[ids],y[ids],support[ids]),
                        jac=True,method="L-BFGS-B",options=dict(gtol=1.e-9,ftol=1.e-14,maxiter=850))
        assert result.success and np.linalg.norm(result.jac,np.inf)<1.e-5,result.message
        return result.x.tolist()
    return dict(names=names,full=fit(np.ones(len(y),bool)),split=[fit(fold!=j)for j in range(cv.N)])


def assess(panel,banks,signals,penalty,original,weights=None,supervision=None):
    """Evaluation calls accept public predictions only. No test labels or fold IDs."""
    assert panel in PANELS and (supervision is None)!=(weights is None)
    b=previous.SIZES[panel]
    readers=previous.READER[panel]
    bank=banks[b]
    active=bank.support[:,0]
    setting=previous.settings()[panel+"/with-joint"]
    names,x=previous.design(setting,banks,signals)
    stages=design(bank,signals,readers)
    paid=design(bank,signals,readers,penalty[b])
    assert len(stages.names)+3==len(names)
    if supervision is not None:
        y,fold=supervision
        weights=dict(restricted=train_flat(names,x,y,bank.support,fold),
                     separate=train_stage(stages,y,fold), price=train_stage(paid,y,fold))
    else:fold=None
    old=previous.predict(names,x,original,fold)
    baseline=previous.predict(names,x,weights["restricted"],fold)
    prior=restrict(old,bank.support)
    prediction=restrict(baseline,bank.support)
    separate=decode(active,stage_scores(stages,weights["separate"],fold))
    price=decode(active,stage_scores(paid,weights["price"],fold))
    # Fixed compromise between the identical-input flat and conditional fits.
    # This is one prespecified point and is never selected by test performance.
    bridge=.5*(prediction+price)
    return dict(original=prior,restricted=prediction,separate=separate,price=price,bridge=bridge),weights
