"""Test whether extra supervision for an unchosen reply predicts another action.

Score the paired set and the single-decision task separately, retaining all
original rows in the latter. Report mode compatibility on the paired set
alongside the actual decisions. Evaluation targets never enter decoding.
"""
import argparse
from itertools import product
import numpy as np

from drsi import follow_eval as ev, sharc_eval
from . import follow_cells as c, follow_decode as f, sharc as d
from . import sharc_stats as s, sharc_policy as old
from .engine import checksum
from .seal import commit

BOOT=20000
FLIPS=99999
SEED=267014
CONTROLS=("observed/single","observed/other","relinked/paired")
TESTS=tuple((f"{b}/observed/paired",f"{b}/{v}") for b,v in product(d.SIZES,CONTROLS))
DIAG=("direct","coupled","separate")


def mock(part,rng):
    texts,n,order,eligible=ev.inputs(part)
    return ev.unfold(part,rng.normal(size=(len(texts),4)),rng.normal(size=(3*len(eligible),3)))


def original(part,b,t,rng):
    for arm in DIAG:
        texts,slots,_=sharc_eval.inputs(part,arm,"ordinary")
        if rng is None:
            logits,cost,hashes=sharc_eval.columns(b,part,arm,t,"ordinary")
            budget=dict(cost=cost,receipt=hashes)
        else:
            logits=rng.normal(size=(len(texts),24))
            budget={}
        yield arm,old.decide(arm,logits,slots),budget


def explain(active,labels,pairs,tables,can):
    # Restrict to genuine, uniquely labeled pairs only after all decisions.
    ix=np.cumsum(active)-1
    i,j=ix[pairs].T
    assert np.all(active[pairs]) and (i>=0).all()
    assert np.array_equal(can[i],can[j])
    y=labels[pairs]
    candidate=(y<3).all(1)
    ind=np.minimum(y,2)
    agree=can[i,ind[:,0],ind[:,1]] & candidate
    stable=y[:,0]==y[:,1]
    asks=(y==2).sum(1)==1
    out={}
    for label,mask in {"all":np.ones(len(i),bool),"stable":stable,"change":~stable,"ask":asks}.items():
        info=dict(total=int(mask.sum()),outside=int((mask&~candidate).sum()),
                  attainable=int((agree&mask).sum()),alone=int((mask&(can[i].sum((1,2))==1)).sum()))
        for k,q in tables.items():
            np.testing.assert_array_equal(q[i],q[j])
            valid=mask&candidate
            p=q[i,ind[:,0],ind[:,1]]
            hit=(q[i].reshape(len(i),9).argmax(1)==(3*ind[:,0]+ind[:,1]))&candidate
            if k!="naive":assert not (hit&~agree).any()
            info[k]=dict(correct=int((hit&mask).sum()),
                         nll=float(-np.log(p[valid]).mean()) if valid.any() else None)
        out[label]=info
    return out


def predict(part,fake):
    rows=d.records(part)
    y=np.array([r.outcome for r in rows])
    side=np.array([x.observed() if x.history else 0 for x in d.public(part)])
    pairs=np.asarray(d.siblings(rows)[0],dtype=int)
    assert (side[pairs]==[0,1]).all()
    rng=np.random.default_rng(SEED) if fake else None
    pred={}
    bills={}
    notes={}
    def insert(name,value):
        assert value.shape==(len(rows),2)
        assert np.array_equal(value[pairs[:,0]],value[pairs[:,1]])
        chosen=value[np.arange(len(rows)),side]
        pred.setdefault(name,[]).append(chosen)
        return chosen
    for b,t in product(d.SIZES,d.TRIALS):
        batch={}
        for arm in c.ARMS:
            key=f"{b}/{t}/{arm}"
            if fake:
                batch[arm]=mock(part,rng)
                bills[key]={}
            else:
                batch[arm],bills[key]=ev.columns(b,arm,t,part)
        for arm,other in (c.ARMS,c.ARMS[::-1]):
            key=f"{b}/{t}/{arm}"
            head,tail,mask=batch[arm]
            assert np.array_equal(mask,batch[other][2])
            actions,tables,can=f.decode(head,tail,batch[other][1],mask)
            record=explain(mask,y,pairs,tables,can)
            notes[key]=record
            for tag,z in actions.items():
                chosen=insert(f"{b}/{arm}/{tag}",z)
                if tag in tables:
                    assert np.sum((chosen[pairs]==y[pairs]).all(1))==record["all"][tag]["correct"]
        for arm,z,cost in original(part,b,t,rng):
            bills[f"{b}/{t}/{arm}"]=cost
            insert(f"{b}/previous/{arm}",z)
    assert len(notes)==12 and len(pred)==38 and len(bills)==30
    return rows,{k:np.asarray(u) for k,u in pred.items()},notes,bills


def contrasts(rows,pred,draws,flips):
    num,den=s.scores(rows,pred)
    n=len(den["all"])
    index=list(pred)
    z=np.random.default_rng(SEED+7).multinomial(n,np.full(n,1./n),size=draws)
    pts=s.measures(num,den,np.ones((1,n)))
    dist=s.measures(num,den,z)
    docs=[]
    draws_all=[]
    for seq,(a,b) in enumerate(TESTS):
        i,j=index.index(a),index.index(b)
        keep=den["all"]>0
        raw=(num["all"][:,i]-num["all"][:,j])[keep]
        p,nz,reps=s.signflip(raw,flips,SEED+300+seq)
        constant=len(raw)<2 or np.ptp(raw/den["all"][keep])<1.e-10
        doc=dict(left=a,right=b,p=1. if constant else p,raw=p,nonzero=nz,reps=reps,
                 constant=bool(constant),estimates={})
        for metric in s.NAMES:
            delta=float(pts[metric][0,i]-pts[metric][0,j])
            y=dist[metric][:,i]-dist[metric][:,j]
            doc["estimates"][metric]=dict(delta=delta if np.isfinite(delta) else None,**s.bounds(y))
            if metric in ("all","micro"):
                draws_all.append((seq,metric,y,delta))
        docs.append(doc)
    # Simultaneously cover both outcomes in the predeclared six contrasts.
    mat=np.column_stack([v-u for j,metric,v,u in draws_all])
    ok=np.isfinite(mat).all(1)
    assert ok.mean()>=.95
    scale=mat[ok].std(0,ddof=1)
    z=np.divide(abs(mat[ok]),scale,out=np.zeros_like(mat[ok]),where=scale>1.e-10)
    limit=float(np.quantile(z.max(1),.95))
    for j,(idx,key,v,u) in enumerate(draws_all):
        zi=docs[idx]["estimates"][key]
        radius=limit*scale[j]
        zi.update(sim=[u-radius,u+radius] if scale[j]>1.e-10 else None)
    for e,q in zip(docs,s.holm([a["p"] for a in docs]),strict=True):
        low=e["estimates"]["all"]["sim"]
        single=e["estimates"]["micro"]["sim"]
        passed=bool(q<.05 and low and low[0]>0. and single and single[0]>=-.01)
        e.update(q=q,passed=passed)
    return dict(rows=docs,valid=int(ok.sum()),critical=limit,pass_all=all(r["passed"] for r in docs))


def report(part):
    return c.ROOT/f"{part}-scores.json"


def compute(part,fake=False):
    from . import follow_plan as plan
    assert part in ("dev","test") and (not fake or part=="dev")
    if fake:stamp=checksum(plan.design())
    elif part=="dev":
        stamp=plan.verify()
        plan.before()
    else:stamp=plan.gate()
    rows,pred,notes,bills=predict(part,fake)
    draws=200 if fake else BOOT
    flips=500 if fake else FLIPS
    scores=s.analyze(rows,pred,n=draws,flips=flips,seed=SEED)
    difference=contrasts(rows,pred,draws,flips)
    rec=dict(protocol=stamp,part=part,fake=fake,distributions=notes,costs=bills,
             predictions={k:checksum(v.tolist()) for k,v in pred.items()},scores=scores,
             comparison=difference)
    if not fake:commit(report(part),rec)
    print("replay",part,fake,len(notes),len(pred),len(bills),difference["pass_all"],checksum(rec))
    for row in difference["rows"]:
        print(row["left"],row["right"],row["estimates"]["all"]["delta"],row["q"],row["passed"])
    return rec


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test","mock"))
    z=p.parse_args()
    compute("dev" if z.part=="mock" else z.part,z.part=="mock")
