"""Independent checks of interval feasibility, conditionals, and isolated prompts."""
from collections import defaultdict
from itertools import product
import numpy as np
from scipy.optimize import linprog

from drsi import follow_eval as ev
from . import sharc as d, follow_cells as task, follow_decode as f
from .engine import checksum


def compositions(n,k):
    if k==1:
        yield (n,)
    else:
        for i in range(n+1):
            for r in compositions(n-i,k-1):
                yield (i,)+r


def exact():
    # With integer margins and integer target bound the remaining flow
    # problem has an integral optimum. Complete enumeration recovers all modes.
    checked=0
    for h,w,n in ((2,2,18),(2,3,12),(3,3,10),(3,2,11)):
        modes=defaultdict(lambda:np.zeros((h,w),bool))
        num=0
        for raw in compositions(n,h*w):
            q=np.reshape(raw,(h,w))
            a,b=q.sum(1),q.sum(0)
            if a.min()==0 or b.min()==0:continue
            modes[tuple(a),tuple(b)] |= q==q.max()
            num+=1
        a,b=map(np.asarray,zip(*modes))
        ok=f.possible(a/n,b/n)
        np.testing.assert_array_equal(ok,np.stack(list(modes.values())))
        print("integer",h,w,n,num,len(modes))
        checked+=num
    return checked


def program():
    rng=np.random.default_rng(12803)
    n=0
    for h,w in ((2,2),(2,4),(3,3),(4,4),(4,3)):
        a=rng.dirichlet(np.full(h,.8),24)
        b=rng.dirichlet(np.full(w,.8),24)
        truth=f.possible(a,b)
        np.testing.assert_array_equal(truth,f.possible(b,a).transpose(0,2,1))
        row,col=np.unravel_index(np.arange(h*w),(h,w))
        eq=np.concatenate((row==np.arange(h)[:,None],col==np.arange(w)[:,None])).astype(float)
        for ix in range(len(a)):
            for j in range(h*w):
                # Every cell must have mass at most the candidate mode.
                ub=np.eye(h*w)
                ub[:,j]-=1.
                ans=linprog(np.zeros(h*w),A_ub=ub,b_ub=np.zeros(h*w),
                            A_eq=eq,b_eq=np.r_[a[ix],b[ix]],bounds=(0,None),method="highs")
                assert ans.status in (0,2)
                assert ans.success==truth[ix,row[j],col[j]],(ix,h,w,j,ans.message)
                n+=1
    print("LP",n)


def centered(x):
    return x-x.mean(2,keepdims=True)-x.mean(1,keepdims=True)+x.mean((1,2),keepdims=True)


def balance():
    rng=np.random.default_rng(4025)
    for scale in (.1,1.,6.,100.,800.):
        q=rng.normal(size=(190,2,3,3))*scale
        delta=rng.normal(size=q.shape)*scale
        scores=rng.normal(size=(len(q),2,4))*scale
        probs=f.soft(scores[:,:,:3])
        tables,possible=f.distributions(scores,q,delta)
        x=tables[f.TARGET]
        # The log difference from the reference must be a sum of
        # row and column effects. This is stationarity for the KL objective.
        _,_,k=f.combine(q)
        np.testing.assert_allclose(centered(np.log(x/k)),0.,atol=2.e-11)
        r=f.balance(probs[:,1],probs[:,0],k.transpose(0,2,1))
        np.testing.assert_allclose(x,r.transpose(0,2,1),atol=1.e-9,rtol=1.e-9)
        no_link=f.balance(probs[:,0],probs[:,1],rng.uniform(.1,1.,(len(q),3,1))*rng.uniform(.1,1.,(len(q),1,3)))
        np.testing.assert_allclose(tables["single"],no_link,atol=1.e-12)
        for ix in (0,17,55):
            y=f.distributions(scores[ix:ix+1],q[ix:ix+1],delta[ix:ix+1])[0]
            for key,val in tables.items():
                np.testing.assert_allclose(val[ix],y[key][0],atol=1.e-15)
    # Two distributions with identical margins can prefer different pairs.
    a=np.array([[.38,.34,.28]])
    b=np.array([[.45,.32,.23]])
    k=np.array([[[1.,8.,1.],[9.,1.,1.],[1.,1.,6.]]])
    z=f.balance(a,b,k)
    assert z.argmax()!=0 and a.argmax()==b.argmax()==0
    print("balanced",z.round(3))


def isolated():
    texts,n,order,eligible=ev.inputs("dev")
    turns=d.public("dev")
    used=set(eligible)
    for i,x in enumerate(turns):
        u,n1,ix,e=ev.layout([x])
        assert n1==1 and all(texts[j]==u[k] for j,k in zip(order[i],ix[0],strict=True))
        assert bool(e)==bool(x.history) and bool(e)==(order[i][0] in used)
    rng=np.random.default_rng(26731)
    first=rng.normal(size=(len(texts),4))
    second=rng.normal(size=(len(eligible)*3,3))
    head,nexts,history=ev.unfold("dev",first,second)
    z=f.decode(head,nexts,-nexts,history)[0]
    pair=np.array(d.siblings(d.records("dev"))[0])
    for x in z.values():np.testing.assert_array_equal(x[pair[:,0]],x[pair[:,1]])
    print("identities",len(texts),n,len(order),len(eligible),checksum(order))


if __name__=="__main__":
    exact()
    program()
    balance()
    isolated()
