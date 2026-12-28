"""Check recovery, nearest-point projection, isolation and held-source predictions."""
import numpy as np
from scipy.optimize import minimize

from . import possible as t, possible_fit as p, possible_score as sc, sharc as d


def projection():
    rng=np.random.default_rng(11652)
    x=rng.random((14000,2))
    x=np.vstack((x,[[1.,1.],[0.,0.],[1.,0.],[0.,1.],[.5,.5]]*2))
    status=np.arange(len(x))%2==1
    sup=np.stack([status,status,np.ones(len(x),bool),~status],-1)
    q=t.constrained(x,sup)
    y=q[:,:2]+q[:,2:3]
    # Characterization of the Euclidean projection by all feasible vertices.
    vertices=np.array([[1.,0.],[0.,1.],[1.,1.],[0.,0.]])
    angles=((vertices[None]-y[:,None])*(x-y)[:,None]).sum(2)
    assert angles[sup].max()<2.e-12
    np.testing.assert_allclose(t.constrained(y,sup),q,atol=1.e-12)
    for i in list(range(152))+list(range(len(x)-10,len(x))):
        a=vertices[sup[i]]
        w=np.ones(len(a))/len(a)
        f=lambda v:np.square(v@a-x[i]).sum()
        opt=minimize(f,w,bounds=[(0.,1.)]*len(a),constraints=dict(type="eq",fun=lambda v:v.sum()-1.),
                     method="SLSQP",options=dict(maxiter=300,ftol=1.e-13))
        assert opt.success
        np.testing.assert_allclose(opt.x@a,y[i],atol=2.e-6)
    print("projection",len(x),"programs",162)


def balance():
    n=208
    y=np.arange(n)%4
    sup=np.array([[1,1,1,0],[1,1,1,0],[1,1,1,0],[0,0,1,1]],bool)[y]
    logits=np.full((n,8,4),-15.,float)
    for i,a in enumerate(y):
        for k,r in enumerate(t.ORDERS):
            if k<4:idx=a
            elif k<6:idx=int(a not in (0,2))
            else:idx=int(a not in (1,2))
            logits[i,k,r.index(idx)]=15.
    columns,output,diag=t.signals(logits,sup)
    for v in output.values():np.testing.assert_array_equal(v,y)
    perturbed=logits.copy()
    perturbed[:,4:,2:]=1.e8
    _,out,_=t.signals(perturbed,sup)
    for k in out:np.testing.assert_array_equal(out[k],output[k])
    # Uniform letter preference cannot change the averaged direct or binary
    # class contrasts. The same identities hold with per-query intercepts.
    rng=np.random.default_rng(2066)
    new=logits+rng.normal(size=(n,8,1))+rng.normal(size=(n,1,4))
    col2,_,_=t.signals(new,sup)
    for k in columns:np.testing.assert_allclose(col2[k],columns[k],atol=1.e-10)
    print("counterbalanced",n)


def isolated():
    part="dev"
    turns=d.public(part)
    items,order=t.sequence(part)
    assert all(items[i]==t.texts(x)for i,x in zip(order,turns,strict=True))
    bank,readers,cost,hashes=sc.data(part,True)
    y=np.array([row.outcome for row in d.records(part)])
    fold=p.folds.folds(d.records(part))
    support=bank[4].support
    columns={k:t.signals(x,support)[0]for k,x in readers.items()}
    assert len(set(order))==2256 and len(order)==2270
    settings=p.settings()
    for name in ("8/only-binary","large/with-joint","4/with-direct"):
        names,x=p.design(settings[name],bank,columns)
        trained=p.calibrate(names,x,y,fold)
        true=p.predict(names,x,trained,fold)
        y2=np.where(fold==3,(y+1)%4,y)
        assert np.any(y2!=y)
        changed=p.calibrate(names,x,y2,fold)
        alt=p.predict(names,x,changed,fold)
        np.testing.assert_array_equal(true[fold==3],alt[fold==3])
        assert not np.array_equal(true[fold!=3],alt[fold!=3])
        for i in (0,211,len(turns)-1):
            val=p.predict(names,x[i:i+1],trained,fold[i:i+1])
            np.testing.assert_allclose(val[0],true[i],atol=1.e-10)
        print(name, x.shape)
    assert len(hashes)==72


if __name__=="__main__":
    projection()
    balance()
    isolated()
