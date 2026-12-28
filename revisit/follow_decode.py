"""Preserve factual marginals while changing the association between replies.

All axes use fixed semantic order Yes, No, More. Interventions need only one
visible turn. No matching, membership or evaluation metadata enters decode().
"""
from functools import lru_cache
import numpy as np
from . import sharc as d

SMOOTH = .01
TOL = 2.e-11
MODES = ("single", "free", "paired", "naive", "other", "prior", "left", "right")
TARGET = "paired"


def soft(x):
    a=np.asarray(x,dtype=float)
    assert a.ndim>=2 and np.isfinite(a).all()
    z=np.exp(np.maximum(a-a.max(axis=-1,keepdims=True), -200.))
    return z/z.sum(axis=-1,keepdims=True)


def norms(p):
    assert p.ndim==2 and np.all(p>0.) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1),1.,rtol=0.,atol=1.e-10)


def balance(a,b,k):
    """KL projection of a positive reference measure. Keep both marginals."""
    norms(a)
    norms(b)
    x=np.array(k,dtype=float,copy=True)
    assert x.shape==(len(a),a.shape[1],b.shape[1])
    assert np.isfinite(x).all() and np.min(x)>0.
    # Remove arbitrary reference scale. Retire points only once both residuals
    # are small. Their stopping rule is independent of other items in a batch.
    x/=x.sum((1,2),keepdims=True)
    ix=np.arange(len(x))
    for tick in range(1,4097):
        z=x[ix]
        z*= (a[ix]/z.sum(2))[:,:,None]
        z*= (b[ix]/z.sum(1))[:,None,:]
        x[ix]=z
        err=np.maximum(abs(z.sum(2)-a[ix]).max(1),abs(z.sum(1)-b[ix]).max(1))
        ix=ix[err>TOL]
        if not len(ix):break
    assert not len(ix) and np.min(x)>0.
    np.testing.assert_allclose(x.sum(2),a,rtol=0.,atol=TOL)
    np.testing.assert_allclose(x.sum(1),b,rtol=0.,atol=TOL)
    return x


def possible(a,b):
    """Sharp mode-compatibility certificate conditional on the two margins.

    Use the largest attainable mass m at the target cell. This empties one
    incident row or column. All residual edges can carry m. Check all cuts
    by sorting the residual row supplies and capping column demand at k*m.
    Ties count as potentially successful.
    """
    norms(a)
    norms(b)
    n,h=a.shape
    w=b.shape[1]
    m=np.minimum(a[:,:,None], b[:,None,:])
    rows=a[:,None,None,:]-m[...,None]*np.eye(h)[None,:,None,:]
    cols=b[:,None,None,:]-m[...,None]*np.eye(w)[None,None,:,:]
    assert rows.shape==(n,h,w,h) and cols.shape==(n,h,w,w)
    need=np.cumsum(np.sort(rows,axis=-1)[...,::-1],axis=-1)
    room=np.minimum(cols[...,None,:],m[...,None,None]*np.arange(1,h+1)[:,None]).sum(-1)
    assert room.shape==need.shape
    return (need <= room+1.e-9).all(-1)


def combine(q):
    """Both directions conditional on the action in the first position."""
    assert q.ndim==4 and q.shape[1:]==(2,3,3)
    z=(1.-SMOOTH)*soft(q)+SMOOTH/3.
    left=z[:,0]
    right=z[:,1].transpose(0,2,1)
    return left,right,np.sqrt(left*right)


@lru_cache(None)
def association():
    rows=d.records("train")
    count=np.ones((3,3))
    for i,j in d.siblings(rows)[0]:
        count[rows[i].outcome,rows[j].outcome]+=1
    assert count.sum()==3333+9
    return count/count.sum()


def distributions(raw,cond,alternate):
    """Call on histories only. Full-precision arrays, no gold side required."""
    assert raw.shape==(len(cond),2,4) and cond.shape==alternate.shape
    heads=soft(raw[:,:,:3])
    a,b=heads[:,0],heads[:,1]
    u,v,k=combine(cond)
    _,_,other=combine(alternate)
    naive=k*np.sqrt(a[:,:,None]*b[:,None,:])
    naive/=naive.sum((1,2),keepdims=True)
    prior=np.broadcast_to(association(),k.shape)
    tables={
        "single":a[:,:,None]*b[:,None,:],
        TARGET:balance(a,b,k),
        "naive":naive,
        "other":balance(a,b,other),
        "prior":balance(a,b,prior),
        "left":balance(a,b,u),
        "right":balance(a,b,v),
    }
    can=possible(a,b)
    assert can.any((1,2)).all()
    for name,x in tables.items():
        assert np.isfinite(x).all() and np.min(x)>0.
        if name!="naive":
            ix=x.reshape(len(a),-1).argmax(1)
            assert can.reshape(len(a),-1)[np.arange(len(a)),ix].all()
    return tables,can


def decode(first,conditional,swapped,history):
    """Produce a decision pair from the same turn, including a stand-alone
    action for no-history records. Conditional arrays only cover histories.
    """
    assert first.shape==(len(history),2,4) and history.dtype==bool
    assert len(conditional)==history.sum()
    single=first.argmax(-1)
    assert np.array_equal(single[~history,0],single[~history,1])
    tables,can=distributions(first[history],conditional,swapped)
    actions={"free":single}
    for name,p in tables.items():
        j=p.reshape(len(p),-1).argmax(1)
        choice=single.copy()
        choice[history]=np.column_stack([j//3,j%3])
        actions[name]=choice
    assert set(actions)==set(MODES)
    np.testing.assert_array_equal(actions["single"][history],first[history,:,:3].argmax(-1))
    return actions,tables,can
