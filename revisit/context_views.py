"""How much of reply sensitivity requires a rule?

Supplementary ShARC analysis. No additional language-model scores or test
neighbors are needed. Given two responses to the last question, split an
action score into response mean and response contrast. Estimate a separate
coefficient on the contrast measured without the rule. The coefficient
need not be negative. If there is no last question both contrasts vanish.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from drsi import sharc_eval as ev
from . import sharc as d
from . import sharc_tables as t
from . import sharc_calibration as old
from . import sharc_results as primary
from .engine import checksum

# View = ordinary, without rule, without past dialogue. A direct head
# contributes two scalar calls per nonempty history, table heads one.
VIEWS=ev.VIEWS
RELATED=t.G["related"]
PSEUDO=t.G["pseudo"]
RIDGE=.015
# "fixed" subtracts the contrast with no rule. "vary" learns its sign.
MODELS={
    "pooled":(RELATED,("factual",)),
    "mean":(RELATED,("mean",)),
    "split":(RELATED,("mean","contrast")),
    "removed":(RELATED,("empty","bias")),
    "fixed":(RELATED,("mean","residual")),
    "vary":(RELATED,("mean","contrast","bias")),
    "context":(RELATED,("mean","contrast","bias","empty","start")),
    "pseudo":(PSEUDO,("mean","contrast","bias","empty","start")),
    "direct":(t.G["direct"],("mean","contrast","bias","empty","start")),
    "separate":(t.G["independent"],("mean","contrast","bias","empty","start")),
    "all":(t.G["all"],("mean","contrast","bias","empty","start")),
}


@lru_cache(maxsize=1)
def counters():
    """Use train records alone to fit support, frequencies and a null reader."""
    counts=np.zeros((2,4),dtype=int)
    for row in d.records("train"):
        stage=int(informative(row.turn))
        counts[stage,row.outcome]+=1
    assert counts.tolist()==[[0,0,628,1256],[6773,7057,6176,0]]
    assert counts.sum()==21890
    return counts


def informative(turn):
    assert type(turn) is d.Turn
    return bool(turn.scenario.strip()) or bool(turn.history)


def prior(turns):
    idx=[int(informative(x))for x in turns]
    freq=counters()
    count=freq[idx]
    support=count>0
    majority=count.argmax(1)
    return support,majority


def marginal(log_table,side):
    """Centered log probabilities for the factual and flipped response."""
    left=t.own(log_table,side)
    right=t.own(log_table,1-side)
    for x in (left,right):
        x-=np.mean(x,axis=1,keepdims=True)
    return left,right


def expand(x,side):
    factual,flipped=marginal(x["ordinary"],side)
    without,alternate=marginal(x["no-rule"],side)
    start,mirror=marginal(x["no-history"],side)
    np.testing.assert_allclose(start,mirror,atol=1.e-9)
    contrast=(factual-flipped)/2.
    mean=(factual+flipped)/2.
    bias=(without-alternate)/2.
    empty=(without+alternate)/2.
    return dict(factual=factual,mean=mean,contrast=contrast,bias=bias,
                empty=empty,start=start,residual=contrast-bias)


@dataclass
class Bank:
    by:dict
    features:dict
    support:np.ndarray
    majority:np.ndarray
    receipts:dict
    effort:dict

    @classmethod
    def read(cls,b,part,fake=False):
        turns=d.public(part)
        side=t.branch_indices(turns)
        active=np.asarray([bool(q.history)for q in turns])
        by={}
        raw={}
        ids={}
        effort={}
        rng=np.random.default_rng(593*b)
        for a in t.code.ARMS:
            for view in VIEWS:
                seq,keys,_=ev.inputs(part,a,view)
                partial={}
                for trial in d.TRIALS:
                    if fake:
                        scores=rng.normal(size=(len(seq),24))
                        charge={"total":{"sequences":len(seq),"input":len(seq),"seconds":0.}}
                        sig=checksum(scores.tolist())
                    else:
                        scores,charge,sig=ev.columns(b,part,a,trial,view)
                    col=primary.index(b,a,trial,view)
                    ids[col]=sig
                    effort[col]=charge["total"]
                    for k,arr in t.parts(a,scores,keys).items():
                        partial.setdefault(k,[]).append(arr)
                for k,z in partial.items():
                    assert len(z)==3
                    raw.setdefault(k,{})[view]=np.log(np.mean(z,axis=0))
                assert by.setdefault(a,tuple(partial))==tuple(partial)
        features={k:expand(obj,side)for k,obj in raw.items()}
        for z in features.values():
            assert np.max(abs(z["contrast"][~active]))<1.e-10
            assert np.max(abs(z["bias"][~active]))<1.e-10
            np.testing.assert_allclose(z["mean"]+z["contrast"],z["factual"],atol=1.e-10)
        assert len(ids)==36
        allow,null=prior(turns)
        return cls(by,features,allow,null,ids,effort)

    def design(self,name):
        models,signals=MODELS[name]
        cols={h+"/"+s:self.features[h][s]for a in models for h in self.by[a]for s in signals}
        n=len(self.support)
        x=np.stack(list(cols.values()),axis=2)
        predictors=np.concatenate((x,np.broadcast_to(np.eye(4),(n,4,4))),axis=2)
        assert predictors.shape==(n,4,len(cols)+4)
        assert np.isfinite(predictors).all()
        return list(cols)+list(d.LABELS),predictors

    def cost(self,name,b):
        models,signals=MODELS[name]
        views=set()
        if set(signals)&{"factual","mean","contrast","residual"}:views.add("ordinary")
        if set(signals)&{"bias","empty","residual"}:views.add("no-rule")
        if "start"in signals:views.add("no-history")
        cols=[primary.index(b,m,t,v)for m in models for t in d.TRIALS for v in sorted(views)]
        return {k:sum(self.effort[key][k]for key in cols)for k in ("sequences","input","seconds")}


def loss(w,x,y):
    logits=x@w
    logz=logsumexp(logits,axis=1)
    idx=np.arange(len(y))
    value=float((logz-logits[idx,y]).mean()+.5*RIDGE*(w@w))
    g=np.exp(logits-logz[:,None])
    g[idx,y]-=1.
    grad=np.einsum("ab,abc->c",g,x)/len(y)+RIDGE*w
    return value,grad


def fit(x,y,index):
    n=x.shape[2]
    result=minimize(loss,np.zeros(n),args=(x[index],y[index]),jac=True,method="L-BFGS-B",
            options=dict(gtol=1.e-9,ftol=1.e-14,maxiter=600))
    assert result.success and np.linalg.norm(result.jac,np.inf)<1.e-5
    return result.x.tolist()


def solve(bank,rows):
    y=np.array([q.outcome for q in rows])
    all_ids=np.arange(len(y))
    folds=old.folds(rows)
    pack={}
    for model in MODELS:
        names,x=bank.design(model)
        full=fit(x,y,all_ids)
        splits=[fit(x,y,all_ids[folds!=i])for i in range(old.N)]
        pack[model]=dict(names=names,full=full,splits=splits)
    return pack


def logits(bank,params,folds=None):
    output={}
    for name in MODELS:
        names,x=bank.design(name)
        assert names==params[name]["names"]
        if folds is None:
            raw=x@np.asarray(params[name]["full"])
        else:
            chosen=np.asarray(params[name]["splits"])[folds]
            raw=np.einsum("ijm,im->ij",x,chosen)
        assert raw.shape==bank.support.shape and np.isfinite(raw).all()
        output[name]=raw
    return output


def project(raw,support):
    """Expose the cost and benefit of the learned support rule after fitting."""
    assert raw.shape==support.shape and np.all(support.any(1))
    pred=raw.argmax(1)
    clipped=np.where(support,raw,-np.inf).argmax(1)
    adjusted=raw-np.log(counters().sum(0))
    balanced=np.where(support,adjusted,-np.inf).argmax(1)
    assert np.all((clipped!=pred)==(~support[np.arange(len(pred)),pred]))
    return pred,clipped,balanced

