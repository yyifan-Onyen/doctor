"""Numerical tests for calibration. Runs only on public development questions."""
import numpy as np
from scipy.special import logsumexp
from . import sharc_calibration as c, sharc_tables as t


def main():
    rng=np.random.default_rng(3020)
    rows=c.data.records('dev')
    g=c.stats.groups(rows)
    folds=c.folds(rows)
    assert g.max()+1==24
    assert all(len(set(folds[g==x]))==1 for x in set(g))
    f=t.Features.build(4,"dev",fake=True)
    name,x=f.select("related")
    own=t.own(x,f.side)
    y=rng.normal(size=(len(rows),4,4))
    y0=t.own(y,f.side)
    assert own.shape==(len(rows),4,len(name))
    for n in rng.choice(len(x),50,replace=False):
        z=x[n].swapaxes(0,1) if f.side[n] else x[n]
        v=y[n].T if f.side[n] else y[n]
        for i in range(4):
            np.testing.assert_allclose(own[n,i],logsumexp(z[i],axis=0))
            np.testing.assert_allclose(y0[n,i],logsumexp(v[i]))
    idx=np.flatnonzero(folds!=4)
    blocks=list(t.structure(rows,x,f.side,idx,t.PAIRS))
    w=np.linspace(-.25,.3,x.shape[-1]+4)
    loss,gradient=t.loss(w,blocks,t.REG)
    eps=1.e-5
    d=np.asarray([(t.loss(w+r,blocks,t.REG)[0]-t.loss(w-r,blocks,t.REG)[0])/(2*eps)
                  for r in eps*np.eye(len(w))])
    assert np.max(abs(gradient-d))<1.e-8
    sol=t.fit(rows,x,f.side,idx)
    # Changing all fitted-out outcomes cannot affect coefficients.
    altered=[r if k!=4 else c.data.replace(r,outcome=(r.outcome+1)%4)
             for r,k in zip(rows,folds,strict=True)]
    assert sol==t.fit(altered,x,f.side,idx)
    out,p=t.predict(x,f.side,sol)
    # A model's prediction for one turn is invariant to whether another
    # turn from its pair is present and to every other row in the request.
    sel=rng.choice(len(rows),120,replace=False)
    sub,pp=t.predict(x[sel],f.side[sel],sol)
    np.testing.assert_allclose(p[sel],pp)
    for k,v in sub.items():
        assert np.array_equal(out[k][sel],v)
    reverse,pr=t.predict(x.swapaxes(1,2),1-f.side,sol)
    np.testing.assert_allclose(pr,p)
    for k in out:
        assert np.array_equal(out[k],reverse[k])
    # Fix one evidence source at a time, verify its utility decoder
    # against the direct one-step rule on complete and initial inputs.
    for arm in t.code.ARMS:
        texts,ss,_=t.evaluator.inputs("dev",arm,"ordinary")
        z=rng.normal(size=(len(texts),24))
        v=t.parts(arm,z,ss)
        key=arm+"-utility" if arm in t.policy.TABLES else arm
        prob=v[key]
        flat=prob.reshape(-1,16).argmax(1)
        expect=np.column_stack([flat//4,flat%4])
        assert np.array_equal(expect,t.policy.decide(arm,z,ss))
        if arm in t.policy.TABLES:
            flat=v[arm+"-marginal"].reshape(-1,16).argmax(1)
            assert np.array_equal(np.column_stack([flat//4,flat%4]),t.policy.decide(arm+"-marginal",z,ss))
    print(c.spec()['sizes'], 'gradient',np.max(abs(d-gradient)), 'pair/order/holdout passed')


if __name__=="__main__":
    main()

