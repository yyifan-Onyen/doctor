"""Sensitivity to the unknown association of two categorical decisions.

Rows and columns are marginals of the joint component, NOT unconditional
action probabilities. Singleton masses are held fixed. The unit tests
check endpoint calculations over integer fibers and linear programs.
"""
from itertools import product

import numpy as np


TOL=1.e-11


def advantage(matrix):
    """Exact max_{J' with J's margins} J'[v]-J'[u]. Last axes: u,v."""
    batch,a,b=matrix.shape
    assert a>=2 and b>=2 and np.isfinite(matrix).all() and matrix.min()>=0
    left=matrix.sum(2)
    right=matrix.sum(1)
    mass=matrix.sum((1,2))
    flat=a*b
    i,j=np.unravel_index(np.arange(flat),(a,b))
    disjoint=(i[:,None]!=i)&(j[:,None]!=j)
    x=np.minimum(left[:,i],right[:,j])[:,None,:]
    floor=(left[:,i]+right[:,j]-mass[:,None])[:,:,None]
    best=x-np.maximum(0.,floor+disjoint*x)
    index=np.arange(flat)
    best[:,index,index]=0.
    assert best.shape==(batch,flat,flat)
    return best


def compare(matrix,reward):
    """Return nominal and upper utility gaps, other action minus our action."""
    assert matrix.shape==reward.shape
    s=reward.reshape(len(matrix),-1)
    u=(reward+matrix).reshape(s.shape)
    original=u[:,None,:]-u[:,:,None]
    worst=(s[:,None,:]-s[:,:,None])+advantage(matrix)
    assert np.all(worst>=original-TOL)
    return original,worst


def analyze(matrix,reward):
    original,worst=compare(matrix,reward)
    n=np.arange(len(matrix))
    standard=np.argmax((matrix+reward).reshape(len(n),-1),axis=1)
    nominal=original[n,standard]
    alternative=worst[n,standard]
    change=alternative-nominal
    assert np.max(nominal)<=TOL
    ratios=np.divide(-nominal,change,where=alternative>TOL,out=np.ones_like(change))
    radius=ratios.min(1).clip(0.,1.)
    other=alternative.copy()
    other[n,standard]=-np.inf
    margin=other.max(1)
    worst_loss=worst.max(2)
    half_loss=((original+worst)/2).max(2)
    assert np.isfinite(radius).all() and np.all(worst_loss>=-TOL)
    assert np.all((nominal+radius[:,None]*change)<=TOL+.0000000000001)
    solution=dict(nominal=standard,half=half_loss.argmin(1),robust=worst_loss.argmin(1),
                  strict=margin<-TOL,universal=margin<=TOL,radius=radius,
                  regret=worst_loss[n,standard],minimum=worst_loss.min(1))
    # If our decision wins strictly under every allowed association, it
    # must also be the only minimax decision at any intermediate radius.
    for name in ("half","robust"):
        assert not ((standard!=solution[name])&solution["strict"]).any()
    return solution


def allocations(cells,total):
    if cells==1:
        yield (total,)
        return
    for i in range(total+1):
        for row in allocations(cells-1,total-i):
            yield (i,*row)


def enumerate_fibers(a,b,limit):
    """Group ALL small integer tables by their actual margins."""
    cells={}
    n=0
    for j in range(limit+1):
        for x in allocations(a*b,j):
            arr=np.array(x).reshape(a,b)
            key=(*arr.sum(1),*arr.sum(0))
            cells.setdefault(key,[]).append(x)
            n+=1
    matrices=np.array([x[0]for x in cells.values()]).reshape(-1,a,b)
    exact=advantage(matrices)
    for got,arr in zip(exact,cells.values(),strict=True):
        q=np.array(arr)
        want=(q[:,None,:]-q[:,:,None]).max(0)
        assert np.array_equal(got,want)
    return len(cells),n


def program_examples():
    from scipy.optimize import linprog
    rng=np.random.default_rng(6806)
    count=0
    for a,b in ((2,2),(2,3),(4,4)):
        cells=np.arange(a*b)
        row,col=np.unravel_index(cells,(a,b))
        design=np.concatenate([row==np.arange(a)[:,None],col==np.arange(b)[:,None]]).astype(float)
        for _ in range(3):
            prior=rng.dirichlet(np.full(a*b,.9))
            joint=rng.random()*prior
            x=joint.reshape(1,a,b)
            value=advantage(x)[0]
            for i,j in product(cells,repeat=2):
                if i==j:
                    continue
                y=np.zeros(a*b)
                y[i]=1.
                y[j]=-1.
                fit=linprog(y,A_eq=design,b_eq=design@joint,bounds=(0,None),method="highs")
                assert fit.success
                assert abs(fit.fun+value[i,j])<1.e-9
                count+=1
    return count


def paths():
    rng=np.random.default_rng(12342)
    total=0
    for a,b in ((2,2),(2,4),(4,4)):
        n=750
        joint=rng.dirichlet(np.full(a*b,.33),size=n).reshape(n,a,b)*rng.random((n,1,1))
        reward=rng.uniform(0,.15,(n,a,1))+rng.uniform(0,.15,(n,1,b))
        exact=analyze(joint,reward)
        total+=n
        r=joint.sum(2,keepdims=True)
        c=joint.sum(1,keepdims=True)
        independent=r*c/joint.sum((1,2),keepdims=True)
        duplicate=analyze(independent,reward)
        assert np.allclose(duplicate["minimum"],exact["minimum"])
        assert np.array_equal(duplicate["robust"],exact["robust"])
        switched=duplicate["nominal"]!=exact["nominal"]
        assert not (switched&exact["strict"]).any()
        original,worst=compare(joint,reward)
        m=np.arange(n)
        at=exact["radius"]
        for ratio in (0.,.2,.5,.75,1.):
            bound=((1.-ratio)*original+ratio*worst).max(2)
            assert not ((bound[m,exact["nominal"]]>TOL*2)&(ratio<=at)).any()
            assert not ((bound[m,exact["nominal"]]<-TOL)&(ratio>at)).any()
            positive=ratio>at+1.e-5
            assert np.all(bound[m,exact["nominal"]][positive]>0)
            if ratio in (0.,.5,1.):
                predicted=exact[{0.:"nominal",.5:"half",1.:"robust"}[ratio]]
                assert np.allclose(bound[m,predicted],bound.min(1))
    return total


def run():
    equal=np.full((1,2,2),.25)
    zero=np.zeros_like(equal)
    assert advantage(equal)[0,0,3]==0
    assert advantage(equal)[0,0,2]==.5
    assert analyze(zero,zero)["universal"][0] and not analyze(zero,zero)["strict"][0]
    assert analyze(equal,zero)["radius"][0]==0.
    assert analyze(zero,zero)["radius"][0]==1.
    detail=[enumerate_fibers(a,b,m) for a,b,m in ((2,2,10),(2,3,7),(3,3,6))]
    print("Fibers and tables",detail,flush=True)
    print("Linear programs",program_examples(),flush=True)
    print("Risk paths",paths())


if __name__=="__main__":
    run()

