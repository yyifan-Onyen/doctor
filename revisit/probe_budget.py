"""Control the number and coverage of paid action bits in a linear model.

The budget is per reader. A feedback request contains an actual menu
action for one public training input. The only response is a bit.
"""
from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np
from . import probe_models as pm
from .engine import checksum, identity
from .seal import commit, read

st, f, links = pm.st, pm.f, pm.f.links
ROOT = st.ROOT / "allocation"
SCHEME = ("random", "unique", "diverse", "cover", "spread", "robust")
BUDGET = (40, 80, 160, 320)
RUNS = (*product(BUDGET,SCHEME), (640,"unique"))
SPEC = pm.MODELS["structured"]


def key(n,arm):
    assert (n,arm) in RUNS
    return f"{arm}-{n}"


def diversify(k, n, ridge):
    """Greedy log determinant after sorting rows by a public hash.

    Schur complements give the remaining candidate variances. The diagonal
    regularizer is not added to the features used by the classifier.
    """
    assert k.ndim==2 and k.shape[0]==k.shape[1]>=n and ridge>0
    assert np.allclose(k,k.T)
    cov=k.copy()
    cov[np.diag_indices(len(k))]+=ridge
    ret=[]
    for _ in range(n):
        power=cov.diagonal()
        j=int(np.argmax(np.round(power,12)))
        assert j not in ret and power[j]>=ridge-1e-8
        ret.append(j)
        v=cov[j].copy()/np.sqrt(power[j])
        cov-=np.outer(v,v)
    return ret


def distinct(turns, signature):
    seen=set()
    for t in turns:
        label=signature(t)
        if label not in seen:
            yield t
            seen.add(label)


def select(turns, idx, gram, n, arm):
    """No grades, split positions or source IDs."""
    ordered=sorted(turns,key=links.name)
    if arm=="random":
        return ordered[:n]
    if arm in ("cover","spread","robust"):
        return list(distinct(ordered,lambda t:t.opening))[:n]
    candidates=list(distinct(ordered,st.canon))
    if arm=="unique":
        return candidates[:n]
    assert arm=="diverse"
    loc=[idx[st.canon(t)] for t in candidates]
    pivot=diversify(gram[np.ix_(loc,loc)], n, f.RIDGE*n)
    return [candidates[i] for i in pivot]


def query(turns, issue, idx, selected, share):
    """Reconstruct the restatement's object only with the optional links."""
    if share:
        groups=links.cluster(turns[::-1])
    x,y,log=[],[],[]
    for t in selected:
        action=f.choose(t,1,numeric=False)
        bit=issue(t,action)
        assert bit in (0,1)
        log.append((links.name(t),action,bit))
        obj=f.sign(t)^(1-bit)
        members=[t,groups[t].restatement] if share else [t]
        for other in members:
            x.append(idx[st.canon(other)])
            y.append(1-2*(obj^f.sign(other)))
    return np.array(x), np.array(y,dtype=float), log


def design(b):
    return dict(reader=pm.stamp(b,"structured"),budgets=RUNS,
                implementation=identity(__file__),links=identity(links.__file__),
                criterion="Ordinary logistic loss except robust which uses tilt 4.",
                acquisition="Canonical case order fixed by SHA-256 of the public interview. "
                   "Diverse uses greedy log determinant, ridge equal to n times .001. "
                   "Cover pays the same bills as spread and robust but discards the restatement.")


def data(b,part):
    fields=list(pm.components(b,part,SPEC))
    assert all(np.all(np.asarray(v)==0) for _,_,v in fields)
    return np.column_stack([x for _,x,_ in fields])


def assemble(b):
    turns,issue=links.interface("fit")
    text,_=st.index("fit")
    idx={s:j for j,s in enumerate(text)}
    x=data(b,"fit")
    assert len(x)==len(idx)==640 and len(turns)==1280
    gram=x@x.T
    ledger,models={},{}
    for n,arm in RUNS:
        name=key(n,arm)
        selected=select(turns,idx,gram,n,arm)
        assert len(set(selected))==n
        rows,labels,book=query(turns,issue,idx,selected,arm in ("spread","robust"))
        assert len(book)==n and len(rows)==len(labels)
        if arm in ("spread","robust"):
            assert ledger[key(n,"cover")]["paid"]==book
        tilt=f.Recipe().tilt if arm=="robust" else 0.
        recipe=replace(SPEC.core,tilt=tilt)
        dual,obj=f.solve(gram[np.ix_(rows,rows)],labels,np.zeros(len(rows)),recipe)
        w=np.bincount(rows,weights=dual,minlength=len(x))@x
        np.testing.assert_allclose(gram[np.ix_(rows,rows)]@dual,(x@w)[rows],atol=1e-7)
        models[name]=w
        ledger[name]=dict(paid=book,unique=len(set(rows)),openings=len({t.opening for t in selected}),
             scores=checksum([rows.tolist(),labels.tolist()]),tilt=tilt,fit=obj)
    return ledger, models


def paths(b):
    return ROOT/f"model-{b}.npz",ROOT/f"fit-{b}.json"


def persist(b):
    dst,meta=paths(b)
    if not meta.exists():
        report,params=assemble(b)
        np.testing.assert_allclose(params["spread-320"],params["unique-640"],atol=2e-6)
        ROOT.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            with dst.open("xb") as fobj:
                np.savez(fobj,**params)
        with np.load(dst,allow_pickle=False) as dat:
            assert set(dat.files)==set(params)
            for k,v in params.items():
                np.testing.assert_allclose(dat[k],v,rtol=1e-9,atol=1e-10)
        commit(meta,dict(weights=identity(dst), report=report, plan=design(b)))
    check(b)


@lru_cache(maxsize=2)
def retrieve(b):
    dst,meta=paths(b)
    manifest=read(meta)
    assert identity(dst)==manifest["weights"]
    assert checksum(manifest["plan"])==checksum(design(b))
    report=manifest["report"]
    with np.load(dst,allow_pickle=False) as dat:
        assert set(dat.files)==set(report)=={key(n,k) for n,k in RUNS}
        weights={name:dat[name] for name in dat.files}
    for n,arm in RUNS:
        item=report[key(n,arm)]
        assert len(item["paid"])==n and item["fit"]["residual"]<1.e-5
        if arm in ("robust","spread","cover"):
            assert item["openings"]==n
            assert report[key(n,"cover")]["paid"]==item["paid"]
        if arm!="random":
            assert item["unique"]==n*(2 if arm in ("robust","spread") else 1)
    return report,weights


def outputs(b,part):
    _,params=retrieve(b)
    signals=data(b,part)@np.column_stack(list(params.values()))
    assert np.all(np.isfinite(signals))
    inv=st.index(part)[1]
    return dict(zip(params,signals[inv].T,strict=True))


def check(b):
    archive,_=retrieve(b)
    values=outputs(b,"dev")
    for lbl,ref in [("robust-320","structured"),("spread-320","structured-mean"),
                    ("unique-640","structured-mean")]:
        benchmark=pm.Model.load(b,ref)
        if lbl!="unique-640":
            assert checksum(archive[lbl]["paid"])==benchmark.details["ledger"]
        np.testing.assert_allclose(values[lbl],benchmark.decision("dev"),rtol=1.e-6,atol=2.e-6)
    for name,z in values.items():
        report=archive[name]
        trial=f.assess("dev",z)
        print(b,name,len(report["paid"]),report["openings"],report["unique"],
              round(100*trial["joint"],3),round(100*trial["unsupported"],3),flush=True)


def unit():
    rng=np.random.default_rng(827)
    n=0
    for _,r in product(range(8),(.04,.32)):
        v=rng.normal(size=(33,10))
        k=v@v.T
        order=diversify(k,16,r)
        m=np.eye(10)*r
        for j in order:
            power=np.einsum("ab,ab->a",v,v@np.linalg.inv(m))
            power[order[:order.index(j)]]=-1.
            assert j==int(np.argmax(power))
            m+=np.outer(v[j],v[j])
            n+=1
    turns,issue=links.interface("fit")
    u,_=st.index("fit")
    idx={t:j for j,t in enumerate(u)}
    paid=select(turns,idx,None,320,"cover")
    assert paid==select(turns[::-1],idx,None,320,"robust")
    order,y,ledger=query(turns,issue,idx,paid,True)
    a,b,c=f.fitting(("fit",),True)
    assert np.array_equal(order,a) and np.array_equal(y,b) and ledger==c
    u_,b_,_=query(turns,issue,idx,select(turns[::-1],idx,None,640,"unique"),False)
    assert np.array_equal(b_[np.argsort(u_)],y[np.argsort(order)])
    print(n,"pivot tests and independent query equivalence passed")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("job",choices=("unit","fit","check"))
    p.add_argument("size",nargs="?",type=int,choices=(4,8))
    a=p.parse_args()
    if a.job=="unit":unit()
    else:
        assert a.size
        (persist if a.job=="fit" else check)(a.size)
