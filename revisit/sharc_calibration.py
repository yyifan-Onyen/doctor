"""A separate, extra-label ShARC experiment, specified before GPU fitting.

Never choose a prompt, arm, seed or reader based on held performance.
The original single-model contrasts are computed in sharc_results.py.
Here each calibration problem has a closed list of input columns. We
prepare all weights on development data and then pin them before test.
"""
import argparse
from functools import lru_cache
from itertools import product
import numpy as np

from . import sharc as data, sharc_plan as plan, sharc_stats as stats
from . import sharc_results as result, sharc_tables as s
from . import sharc_lock as gate
from .engine import identity, checksum
from .seal import read, commit

ROOT = data.ROOT / "calibration"
DESIGN = ROOT / "protocol.json"
WEIGHTS = ROOT / "solution.json"
N = 5
FULL = "related"
SCALE = 8
DECODE = ("marginal", "map", "separable")
SPECS = {
    **{name: (name, True, s.PAIRS) for name in s.G},
    "no-link": (FULL, False, s.PAIRS),
    "no-pair": (FULL, True, 0.0),
    "neither": (FULL, False, 0.0),
    "pseudo-neither": ("pseudo", False, 0.0),
}
KEY = f"{SCALE}/{FULL}/marginal"
FLAVOR = ("pseudo", "independent", "no-pair", "no-link", "neither", "all", "direct")


def folds(rows):
    """Deterministic greedy size balance on held sources, without outcomes."""
    k = stats.groups(rows)
    hist = np.bincount(k)
    out = np.zeros(len(hist), dtype=int)
    load = np.zeros(N, dtype=int)
    for i in np.argsort(-hist, kind="stable"):
        a = int(load.argmin())
        out[i] = a
        load[a] += hist[i]
    fold = out[k]
    assert np.array_equal(np.bincount(fold), load) and (load > 0).all()
    for left, right in data.siblings(rows)[0]:
        assert fold[left] == fold[right]
    return fold


def spec():
    f = folds(data.records("dev"))
    return dict(core=plan.check(), aggregate=result.registry(),
                tables=identity(s.__file__), gate=identity(gate.__file__),
                calibration=identity(__file__), dev_id=data.metadata("dev"),
                public_labels=len(f), dev_fold=checksum(f.tolist()), sizes=np.bincount(f).tolist(),
                groups=s.G, controls=SPECS, registered=KEY, logits=DECODE, focus=FLAVOR,
                weights=dict(joint=s.PAIRS, penalty=s.REG, floor=s.FLOOR),
                summary=(
                    "Supplemental system comparison on all individual turns. Report micro, "
                    "macro, question-switch and all-pair exact, for both model sizes. Fixed "
                    "headline for this supplement: 8B direct + separate + coupled with "
                    "train dependence, three seeds each and fitted marginal decoder. "
                    "No subset selection, no tuning on test. Historical reference points "
                    "are contextual only. Extra labels and extra inference are required."
                ),
                comparison=(
                    "Group-preserving five-fold out-of-fold estimates on development, then "
                    "refit using all development labels. Primary descriptive contrast here "
                    "substitutes shuffled for coupled at the same adapter and query budget. "
                    "Use the same page bootstrap and joint resamples for differences. "
                    "All intervals are pointwise, conditional on the fixed development fit. "
                    "This supplement cannot establish replication of the primary conjecture."
                ),
                observed=(
                    "The task and its training and development labels, historical baselines, "
                    "and development control results were known. Only random scores were "
                    "used to validate this implementation before registration."
                ))


def register():
    assert not DESIGN.exists() and not gate.TARGET.exists() and not WEIGHTS.exists()
    assert not (data.ROOT/"scores").exists()
    for b, t, m in product(data.SIZES, data.TRIALS, s.code.ARMS):
        assert all(not p.exists() for p in gate.paths(b,t,m))
    commit(DESIGN,spec())
    return check()


@lru_cache(None)
def check():
    before=read(DESIGN)
    assert checksum(before)==checksum(spec())
    return checksum(before)


def receipt(part):
    return {result.index(b,m,t,"ordinary"): s.evaluator.columns(b,part,m,t,"ordinary")[2]
            for b,m,t in product(data.SIZES,s.code.ARMS,data.TRIALS)}


def path(part):
    assert part in ("dev","test")
    return ROOT/(part+".json")


def fitset(f,rows):
    fold=folds(rows)
    full=np.arange(len(rows))
    solutions={}
    for name,(pool,prior,mass) in SPECS.items():
        keys,x=f.select(pool,prior)
        def fit(ids):
            return s.fit(rows,x,f.side,ids,weight=mass)
        solutions[name]=dict(features=keys,full=fit(full),
                            held=[fit(full[fold!=i]) for i in range(N)])
    return solutions


def readset(f,solutions,fold):
    n=len(f.side)
    labels={}
    support={}
    for name,(pool,prior,mass) in SPECS.items():
        keys,x=f.select(pool,prior)
        sol=solutions[name]
        assert keys==sol["features"]
        z={method:np.full(n,-1,dtype=int) for method in DECODE}
        lp=np.full((n,4),np.nan)
        for i in range(1 if fold is None else N):
            keep=np.ones(n,dtype=bool) if fold is None else fold==i
            saved=sol["full"] if fold is None else sol["held"][i]
            out,prob=s.predict(x[keep],f.side[keep],saved)
            assert set(out)==set(z)
            for method,v in out.items():
                z[method][keep]=v
            lp[keep]=prob
        assert np.isfinite(lp).all()
        np.testing.assert_allclose(np.exp(lp).sum(axis=1),1.,rtol=1.e-10)
        assert (lp.argmax(axis=1)==z["marginal"]).all()
        assert all(np.min(v)>=0 and np.max(v)<4 for v in z.values())
        for method,v in z.items():
            labels[f"{name}/{method}"]=v[None]
        support[name]=lp
    # Unfitted three-run controls, averaged as normalized tables.
    for name,table in f.tables.items():
        out,lp=s.rowstats(np.log(table),f.side)
        for method,v in out.items():
            labels[f"mean-{name}/{method}"]=v[None]
        support["mean-"+name]=lp
    assert len(labels)==len(DECODE)*len(SPECS)+2*len(f.tables)
    return labels,support


def calibration(rows,logp):
    y=np.array([r.outcome for r in rows],dtype=int)
    p=np.exp(logp)
    good=p.argmax(axis=1)==y
    confidence=p.max(axis=1)
    ece=0.
    bins=[]
    edges=np.minimum((10*confidence).astype(int),9)
    for i in range(10):
        sel=edges==i
        if not np.any(sel):
            bins.append(dict(n=0))
            continue
        bins.append(dict(n=int(sel.sum()),accuracy=float(good[sel].mean()),
                         confidence=float(confidence[sel].mean())))
        ece+=abs(float((confidence[sel]-good[sel]).sum()))/len(y)
    return dict(n=len(y),accuracy=float(good.mean()),loss=float(-logp[np.arange(len(y)),y].mean()),
                brier=float(np.square(p-np.eye(4)[y]).sum()/len(y)),
                ece=ece, bins=bins, signal=checksum(logp.tolist()))


def contrasts(rows,pred,n):
    """Synchronized confidence intervals. No replication flag or p values."""
    num,den=stats.scores(rows,pred)
    g=len(den["micro"])
    rng=np.random.default_rng(plan.SEED)
    observed=stats.measures(num,den,np.ones((1,g)))
    boot=stats.measures(num,den,rng.multinomial(g,np.full(g,1/g),size=n))
    outputs={}
    for b in data.SIZES:
        a=f"{b}/{FULL}/marginal"
        for other in (*[q+"/marginal" for q in FLAVOR],"related/map","related/separable",
                      "mean-coupled-marginal/marginal","mean-direct/marginal"):
            c=f"{b}/{other}"
            i,j=map(list(pred).index,(a,c))
            diff={}
            for metric in stats.NAMES:
                point=observed[metric][0,i]-observed[metric][0,j]
                diff[metric]=dict(value=float(point) if np.isfinite(point) else None,
                                  **stats.bounds(boot[metric][:,i]-boot[metric][:,j]))
            outputs[a+" minus "+c]=diff
    return outputs


def compute(part,fake=False):
    assert not fake or part=="dev"
    if not fake:
        design=check()
        if part=="test":
            gate.verify()
    else:
        design=checksum(spec())
    rows=data.records(part)
    fids=folds(rows) if part=="dev" else None
    fixed={} if part=="dev" else read(WEIGHTS)["params"]
    pred={}
    details={}
    for b in data.SIZES:
        f=s.Features.build(b,part,fake=fake)
        if part=="dev":
            fixed[str(b)]=fitset(f,rows)
        labels,support=readset(f,fixed[str(b)],fids)
        pred.update({str(b)+"/"+k:v for k,v in labels.items()})
        details.update({str(b)+"/"+k:calibration(rows,v) for k,v in support.items()})
    cols={} if fake else receipt(part)
    if part=="dev":
        pack=dict(design=design,dev=cols,params=fixed)
        if not fake:
            commit(WEIGHTS,pack)
    n=128 if fake else plan.BOOT
    estimates=stats.analyze(rows,pred,n=n)
    diff=contrasts(rows,pred,n)
    for name,record in details.items():
        np.testing.assert_allclose(record["accuracy"],estimates["methods"][name+"/marginal"]["results"]["micro"]["value"])
    out=dict(plan=design,part=part,synthetic=fake,columns=cols,
             provenance=checksum(fixed),labels={k:checksum(v.tolist()) for k,v in pred.items()},
             probabilities=details,estimates=estimates,differences=diff)
    if not fake:
        commit(path(part),out)
    print(part,"fake" if fake else "real","decisions",len(pred),"comparisons",len(diff),checksum(out))
    for b in data.SIZES:
        for key in (FULL,"pseudo","independent","all"):
            k=str(b)+"/"+key+"/marginal"
            print(k,*[estimates["methods"][k]["results"][m]["value"] for m in ("micro","macro","ask")])
    return out


def verify():
    design=check()
    fixed=read(WEIGHTS)
    dev=read(path("dev"))
    assert fixed["design"]==dev["plan"]==design
    assert dev["part"]=="dev" and not dev["synthetic"]
    assert fixed["dev"]==dev["columns"]==receipt("dev")
    assert len(fixed["dev"])==24
    assert dev["provenance"]==checksum(fixed["params"])
    assert KEY in dev["labels"] and len(dev["labels"])==104
    for b in data.SIZES:
        p=fixed["params"][str(b)]
        assert set(p)==set(SPECS)
        for sol in p.values():
            assert len(sol["held"])==N and sol["full"]["n"]==2270
            assert sum(x["n"] for x in sol["held"])==2270*(N-1)
            for item in [sol["full"],*sol["held"]]:
                assert item["residual"]<1.e-5 and np.isfinite(item["coeff"]).all()
                assert len(item["coeff"])==len(sol["features"])+4
    return dict(protocol=design, params=identity(WEIGHTS), development=identity(path("dev")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("register","verify","smoke","check","dev","test"))
    a=parser.parse_args().action
    if a=="smoke":
        res=compute("dev",fake=True)
        assert len(res["labels"])==104 and len(res["differences"])==22
        assert res["estimates"]["summary"]["ask"]["n"]==91
    elif a in ("register","check","verify"):
        print(dict(register=register,check=check,verify=verify)[a]())
    else:
        compute(a)
        if a=="dev":
            print(verify())

