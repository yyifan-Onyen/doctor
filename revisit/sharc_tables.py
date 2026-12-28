"""Secondary calibration of several public ShARC reply tables.

Each input is ONE testing turn and the model's locally generated response
to a hypothetical last answer. No neighbor lookup or official metadata.
All parameters (including four action offsets) can be learned on public
development questions. These are extra-supervision, extra-model controls.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize

from drsi import sharc_eval as evaluator
from . import sharc as data, sharc_policy as policy, sharc_code as code

G = {
    "direct": ("direct",),
    "separate": ("separate",),
    "coupled": ("coupled",),
    "shuffled": ("shuffled",),
    "independent": ("direct","separate"),
    "pseudo": ("direct","separate","shuffled"),
    "related": ("direct","separate","coupled"),
    "all": code.ARMS,
}
REG = 0.008
PAIRS = 0.2
FLOOR = 1.e-7
LOGODDS = "dependence"


def norm(x):
    assert x.ndim == 3 and x.shape[1:] == (4,4)
    y=np.maximum(x,FLOOR)
    assert np.isfinite(y).all()
    return y/y.sum((1,2),keepdims=True)


def independent(left,right):
    return norm(left[:,:,None]*right[:,None,:])


def parts(arm,scores,indices):
    """Read a distribution on two responses, never whether both were recorded."""
    first=np.asarray([p[0][0] for p in indices])
    second=np.asarray([p[-1][0] for p in indices])
    active=np.asarray([len(p)==2 for p in indices])
    x=scores[first]
    original=softmax(x[:,:4],axis=1)
    initial=independent(original,original)
    if arm=="direct":
        result = {arm:independent(original,softmax(scores[second,:4],axis=1))}
    elif arm=="separate":
        assert np.array_equal(first,second)
        result={arm:independent(original,softmax(x[:,4:8],axis=1))}
    else:
        assert np.array_equal(first,second) and arm in policy.TABLES
        u=softmax(x,axis=1)
        joint=u[:,8:].reshape(-1,4,4)
        left=u[:,:4]+joint.sum(axis=2)
        right=u[:,4:8]+joint.sum(axis=1)
        left/=left.sum(axis=1, keepdims=True)
        right/=right.sum(axis=1, keepdims=True)
        result={
            arm+"-joint":norm(softmax(x[:,8:],axis=1).reshape(-1,4,4)),
            arm+"-marginal":independent(left,right),
            arm+"-utility":norm(policy.utilities(u,"complete")),
        }
    for matrix in result.values():
        matrix[~active]=initial[~active]
        assert np.max(abs(matrix.sum((1,2))-1))<1.e-12
    return result


def branch_indices(turns):
    return np.asarray([t.observed() if t.history else 0 for t in turns])


def normalize(energy):
    return energy-logsumexp(energy,axis=(1,2),keepdims=True)


def own(x,side):
    assert x.ndim>=3 and x.shape[1:3]==(4,4)
    mask=side.astype(bool).reshape(-1,1,*([1]*(x.ndim-3)))
    return np.where(mask,logsumexp(x,axis=1),logsumexp(x,axis=2))


def rowstats(energies,side):
    pair=normalize(energies)
    probs=own(pair,side)
    picks=np.argmax(pair.reshape(-1,16),axis=1)
    hard=np.column_stack((picks//4,picks%4))
    chosen=hard[np.arange(len(side)),side]
    return dict(marginal=probs.argmax(1), map=chosen),probs


@dataclass
class Features:
    side: np.ndarray
    eligible: np.ndarray
    by: dict
    raw: dict
    tables: dict

    @classmethod
    def build(cls,b,part,fake=False):
        assert not fake or part=="dev"
        turns=data.public(part)
        features={}
        mean={}
        rng=np.random.default_rng(132777)
        for arm in code.ARMS:
            heads={}
            for seed in data.TRIALS:
                texts,slots,_=evaluator.inputs(part,arm,"ordinary")
                if fake:
                    scores=rng.normal(size=(len(texts),24))
                else:
                    scores,_,_=evaluator.columns(b,part,arm,seed,"ordinary")
                for k,t in parts(arm,scores,slots).items():
                    heads.setdefault(k,[]).append(t)
            features[arm]=tuple(heads)
            for name, xs in heads.items():
                assert len(xs)==3
                mean[name]=np.mean(xs,axis=0)
        raw={k:np.log(z) for k,z in mean.items()}
        use=np.array([bool(t.history) for t in turns])
        dep=np.log(policy.dependence())
        raw[LOGODDS]=np.where(use[:,None,None],dep[None],0.)
        return cls(branch_indices(turns),use,features,raw,mean)

    def select(self,name,prior=True):
        # A direct-only control has only the direct head. A fitted class
        # offset and temperature do not introduce a hand-coded decision.
        sub=[k for arm in G[name] for k in self.by[arm]]
        if prior and len(G[name])>1:
            sub.append(LOGODDS)
        x=np.stack([self.raw[k] for k in sub],axis=-1)
        # Energies need no sample-wise intercept. Center to avoid large
        # constants in the convex objective. Raw values retained separately.
        x -= x.mean(axis=(1,2),keepdims=True)
        assert np.isfinite(x).all()
        return sub,x


def sets(rows, locations):
    mask=np.zeros(len(rows),dtype=bool)
    mask[locations]=True
    pairs=np.array(data.siblings(rows)[0],dtype=int).reshape(-1,2)
    assert np.all(mask[pairs[:,0]]==mask[pairs[:,1]])
    return pairs[mask[pairs[:,0]]]


def structure(rows,x,side,train,pair_weight):
    """Two proper log losses sharing the same coefficient vector.

    Each term is a convex multinomial likelihood. The four-class model
    combines per-feature marginals, whereas the 16-class model first
    combines joint scores. These projections need not commute.
    """
    y=np.array([r.outcome for r in rows])
    votes=own(x,side)
    marginal=np.concatenate([votes,np.broadcast_to(np.eye(4),(len(rows),4,4))],axis=2)
    groups=sets(rows,train)
    yield marginal[train],y[train],1.
    if len(groups) and pair_weight:
        p,q=groups.T
        assert not np.any(side[p]) and np.all(side[q])
        np.testing.assert_allclose(x[p],x[q],rtol=0.,atol=1.e-9)
        offsets=np.eye(4)[:,None,:]+np.eye(4)[None,:,:]
        z=np.concatenate([x[p],np.broadcast_to(offsets,(len(p),4,4,4))],axis=-1)
        yield z.reshape(len(p),16,-1),4*y[p]+y[q],pair_weight


def loss(w,blocks,reg):
    # Same Gaussian penalty on log-pool weights and action biases.
    val=.5*reg*float(w@w)
    grad=reg*w
    for x,y,mass in blocks:
        s=x@w
        idx=np.arange(len(y))
        norm_=logsumexp(s,axis=1)
        val+=mass*np.mean(norm_-s[idx,y])
        dv=np.exp(s-norm_[:,None])
        dv[idx,y]-=1.
        grad+=mass/len(y)*np.einsum("ij,ijk->k",dv,x)
    return val,grad


def fit(rows,x,side,train,weight=PAIRS):
    blocks=list(structure(rows,x,side,train,weight))
    k=x.shape[-1]
    init=np.zeros(k+4)
    init[:k]=1./k
    out=minimize(loss,init,args=(blocks,REG),method="L-BFGS-B",jac=True,
                 bounds=k*[(0.,None)]+4*[(None,None)],
                 options=dict(maxiter=500,ftol=1.e-13,gtol=1.e-9))
    active=out.x[:k]>1.e-8
    residual=np.copy(out.jac)
    residual[:k]=np.where(active,residual[:k],np.minimum(0.,residual[:k]))
    rmax=float(abs(residual).max())
    assert out.success and rmax<1.e-5 and np.isfinite(out.x).all(),(out.message,rmax)
    return dict(coeff=out.x.tolist(),loss=float(out.fun),residual=rmax,
                iterations=int(out.nit),n=len(train),paired=len(blocks[1][1]) if len(blocks)>1 else 0)


def predict(x,side,solution):
    par=np.array(solution['coeff'])
    b=par[-4:]
    assert len(par)==x.shape[-1]+4
    energy=x@par[:-4]+b[None,:,None]+b[None,None,:]
    out,prob=rowstats(energy,side)
    direct=own(x,side)@par[:-4]+b[None,:]
    out["separable"]=direct.argmax(axis=1)
    return out,prob
