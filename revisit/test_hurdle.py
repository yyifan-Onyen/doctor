"""Tests without model scores or held examples."""
import numpy as np
from scipy.special import softmax
from . import hurdle as h


def gradient(f,w,*args):
    loss,analytic=f(w,*args)
    assert np.isfinite(loss)
    steps=np.eye(len(w))*1.e-5
    numeric=np.array([(f(w+d,*args)[0]-f(w-d,*args)[0])/2.e-5 for d in steps])
    np.testing.assert_allclose(analytic,numeric,rtol=1.e-7,atol=1.e-8)


def test_pool():
    rng=np.random.default_rng(4512)
    a=rng.random(601)<.7
    for n in (1,2,9,16):
        w=rng.dirichlet(.3*np.ones(n))
        r=rng.normal(size=(len(a),n,4))*7
        result,penalty=h.pool(r,a,w)
        f=result["flat"]
        g=result["nested"]
        # At unit weights the exponential and arithmetic routes agree.
        if n==1:
            np.testing.assert_allclose(f,g,atol=2.e-15)
            np.testing.assert_allclose(f,result["arithmetic"],atol=2.e-15)
        law=np.log(f[a,2]/(f[a,0]+f[a,1]))-np.log(g[a,2]/(1.-g[a,2]))
        keep=g[a,2]<1.-1.e-6
        np.testing.assert_allclose(law[keep],penalty[a][keep],atol=1.e-8)
        # Only More can disappear from a maximizing action.
        left,right=f.argmax(1),g.argmax(1)
        assert np.all(left[left!=right]==2)
        # Conditional agreement on polarity suffices for identity.
        z=r.copy()
        z[:,:,0]=z[:,:,1]+rng.normal(size=(len(a),1))
        same,price=h.pool(z,a,w)
        np.testing.assert_allclose(price,0.,atol=1.e-11)
        np.testing.assert_allclose(same["flat"],same["nested"],atol=1.e-11)
        # Equivariance under expert order, polarity, row order, per-reader shifts.
        p=rng.permutation(n)
        q=rng.permutation(len(a))
        other,mark=h.pool(r[q][:,p][:,:,[1,0,2,3]]+rng.normal(size=r.shape[:2]+(1,)),a[q],w[p])
        np.testing.assert_allclose(mark,penalty[q],atol=1.e-10)
        for key,val in result.items():
            np.testing.assert_allclose(other[key],val[q][:,[1,0,2,3]],atol=1.e-10)
    example=np.array([[[.9599,.0001,.04,.1],[.0002,.9598,.04,.1]]])
    out,gap=h.pool(np.log(example),np.array([True]))
    assert out["flat"].argmax()==2 and out["nested"].argmax()==0
    assert abs(out["nested"][0,2]-.04)<1.e-12 and out["flat"][0,2]>.60
    # Sharp probability bound. Set coarse odds exp(-penalty/2).
    strong=example.copy()
    strong[0,:,2]=strong[0,:,:2].sum(1)*np.exp(-gap[0]/2.)
    extreme,d=h.pool(np.log(strong),np.array([True]))
    np.testing.assert_allclose(extreme['flat'][:,2]-extreme['nested'][:,2],np.tanh(d/4.),atol=1.e-12)
    print("Counterexample",out["flat"].round(5).tolist(),out["nested"].round(5).tolist(),gap.tolist())


def test_fit():
    rng=np.random.default_rng(1271)
    n=500
    x=rng.normal(size=(n,4,8))
    y=rng.integers(4,size=n)
    active=(y<2)|((y==2)&(rng.random(n)<.5))
    support=h.allowed(active)
    start=rng.normal(size=8)
    gradient(h.objective_flat,start,x,y,support)
    gradient(h.objective,start,x[:,2],(y==0).astype(float))
    fold=np.arange(n)%h.cv.N
    names=list(map(str,range(x.shape[2])))
    d=h.Design(names,x[:,0:3],active)
    old=h.train_stage(d,y,fold)
    linear=h.train_flat(names,x,y,support,fold)
    stage=h.stage_scores(d,old,fold)
    z=h.previous.predict(names,x,linear,fold)
    for i in range(h.cv.N):
        rows=fold==i
        perturb=y.copy()
        switch=rows&active&(y<=1)
        perturb[switch]=1-perturb[switch]
        assert switch.any()
        # Reconstruct scores without any labels from the held fold.
        params=h.fit_stage(d,perturb,~rows)
        np.testing.assert_allclose(stage[rows],np.einsum("ijk,jk->ij",d.array[rows],params))
        direct=h.train_flat(names,x,perturb,support,fold)
        np.testing.assert_allclose(z[rows],x[rows]@np.asarray(direct["split"][i]))
    # Public prediction with no labels reduces to pointwise multiplication.
    np.testing.assert_allclose(h.stage_scores(d,old,None),np.einsum("ijk,jk->ij",d.array,old["full"]))
    output=h.decode(active,stage)
    assert output.shape==(n,4)
    obs=h.questions(x[:,:,0])
    np.testing.assert_allclose(h.decode(active,obs),softmax(np.where(support,x[:,:,0],-np.inf),axis=1),atol=1.e-12)
    print("Conditional and restricted gradients, fold isolation and support checked.")


if __name__=="__main__":
    test_pool()
    test_fit()
