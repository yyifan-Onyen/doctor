"""Prespecified diagnostic for association at the output of a fitted reader.

Model calls and the six primary contrasts are untouched. The probability
components come from the very same visible string for both decisions.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from drsi import sharc_eval as ev
from . import sharc as data, sharc_policy as policy, sharc_plan as plan
from . import sharc_stats as stats, sharc_results as report
from . import branch_regret as math
from .engine import identity,checksum
from .seal import read,commit

BASE=data.ROOT/"association"
LOG=BASE/"protocol.json"
ARMS=("coupled","shuffled")
POLICIES=("nominal","product","half","robust")
TARGET="ordinary"
DRAWS=20000
RNG=517610


def design():
    return dict(task="Hold fixed all singleton masses, joint total and margins. Vary only joint association.",
                date="2026-12-28",parent=plan.check(),source=identity(__file__),proof=identity(math.__file__),
                decisions=identity(report.__file__),grouping=identity(stats.__file__),
                sets=["all","ask","stable","changed"],arms=list(ARMS),methods=list(POLICIES),
                tolerance=math.TOL,seed=RNG,draws=DRAWS,subset=TARGET,
                rule="For each complete pair, count strict certificates, E changes in predictions, "
                     "E gains and E losses for the nominal utility decision versus product, "
                     "half and full minimax regret decisions. E is the mean over the 3 runs. "
                     "The utility combines fixed singleton quantities with the joint entry. "
                     "Compute the minimum over the 16 deterministic predictions. Resolve ties "
                     "by the common row-major order. Half uses mixtures of weight 0.5, full 1. "
                     "A strict certificate means that every other decision has a worst-case "
                     "advantage < -tol. It protects no statement about ground truth.",
                uncertainty="Descriptive two-sided 95% source intervals, conditional on fits. "
                     "Shared source weights over all cells, pointwise. No new primary tests. "
                     "Return NA rather than imputing a constant for a missing subgroup.",
                anchor="All exact paired histories for each size and each trained arm separately. "
                     "Show both the true and shuffled arms, including null results. "
                     "Also retain subgroup results in the numerical archive.")


def verify():
    assert design()==read(LOG)
    return checksum(read(LOG))


def register():
    assert not LOG.exists() and not (data.ROOT/"scores"/"test").exists()
    # Added before the first supervised run. Cannot retroactively register.
    assert not list((data.ROOT/"lora"/"logs").glob("*/begun.json"))
    assert not list((data.ROOT/"scores").rglob("done.json"))
    commit(LOG,design())
    return verify()


def predictions(part,b,trial,arm,ij,dummy=False):
    texts,slots,actual=ev.inputs(part,arm,TARGET)
    assert len(texts)==actual
    if dummy:
        key=RNG+b*4096+trial*3+ARMS.index(arm)
        logits=np.random.default_rng(key).normal(size=(len(texts),24))*2.
        sig="synthetic"
    else:
        logits,_,sig=ev.columns(b,part,arm,trial,TARGET)
    order=np.array([s[0][0] for s in slots],dtype=int)
    assert all(s[0][0]==s[-1][0] for s in slots)
    assert np.array_equal(order[ij[:,0]],order[ij[:,1]])
    idx=order[ij[:,0]]
    p=policy.bounded_softmax(logits[idx])
    joint=p[:,8:].reshape(len(idx),4,4)
    reward=p[:,:4,None]+p[:,None,4:8]
    out=math.analyze(joint,reward)
    observed=np.array([t.observed() if t.history else 0 for t in data.public(part)])
    assert (observed[ij]==[0,1]).all()
    stamps={}
    for key,name in (("nominal",arm),("product",arm+"-independent")):
        z=policy.decide(name,logits,slots)
        assert np.array_equal(z[ij[:,0]],z[ij[:,1]])
        z=z[np.arange(len(slots)),observed]
        code=4*z[ij[:,0]]+z[ij[:,1]]
        if key=="nominal":
            assert np.array_equal(code,out[key])
        out[key]=code
        stamps[name]=z
    assert not (out["strict"]&(out["nominal"]!=out["product"])).any()
    return out,sig,stamps


def score_one(report,gold):
    pred=report["nominal"]
    success=pred==gold
    info={name:report[name] for name in ("strict","universal","radius","minimum","regret")}
    info["half_stable"]=report["radius"]>=.5
    info["correct_strict"]=report["strict"]&success
    info["wrong_strict"]=report["strict"]&~success
    info["nominal"]=success
    for alt in POLICIES[1:]:
        other=report[alt]
        own=other==gold
        switch=other!=pred
        gain=success&~own
        loss=~success&own
        info[alt]=own
        info[alt+"_exchange"]=switch
        info[alt+"_gain"]=gain
        info[alt+"_loss"]=loss
        info[alt+"_difference"]=gain.astype(float)-loss
        assert not ((gain|loss)&~switch).any()
        assert not (switch&report["strict"]).any()
    return info


def boot(loc,values,reps):
    """All columns use the same draws, with no artificial rows for empty groups."""
    names=list(values)
    matrix=np.column_stack([values[k] for k in names])
    point=matrix.mean(0)
    sizes=np.bincount(loc)
    sums=np.zeros((len(sizes),matrix.shape[1]),float)
    np.add.at(sums,loc,matrix)
    draws=[]
    for i in range(0,len(reps),500):
        groups=reps[i:i+500,:len(sizes)]
        den=groups@sizes
        keep=den>0
        draws.append((groups[keep]@sums)/den[keep,None])
    x=np.vstack(draws)
    assert len(x)>0
    lo,hi=np.percentile(x,[2.5,97.5],axis=0)
    results={k:dict(mean=float(point[j]),low=float(lo[j]),high=float(hi[j]),
                    total=float(matrix[:,j].sum()))for j,k in enumerate(names)}
    return dict(pairs=int(sizes.sum()),groups=int((sizes>0).sum()),peak=int(sizes.max()),
                draws=len(x),results=results)


def compute(part,dummy=False):
    assert not dummy or part=="dev"
    if not dummy:
        key=verify()
        archive=read(report.file(part))
        assert archive["part"]==part and not archive["sanity"]
        if part=="test":
            from .sharc_lock import verify as sealed
            sealed()
    rows=data.records(part)
    ij=np.array(data.siblings(rows)[0],dtype=int)
    clusters=stats.groups(rows)
    assert np.array_equal(clusters[ij[:,0]],clusters[ij[:,1]])
    labels=np.array([x.outcome for x in rows])[ij]
    gold=4*labels[:,0]+labels[:,1]
    different=labels[:,0]!=labels[:,1]
    loc=clusters[ij[:,0]]
    k=int(clusters.max())+1
    rng=np.random.default_rng(RNG)
    draws=rng.multinomial(k,np.full(k,1./k),size=256 if dummy else DRAWS)
    masks=dict(all=np.ones(len(gold),dtype=bool),ask=(labels==2).sum(1)==1,
               stable=~different,changed=different)
    out={}
    hashes={}
    for b,arm in product(data.SIZES,ARMS):
        names={arm:[],arm+"-independent":[]}
        lines=[]
        for t in data.TRIALS:
            pred,sig,z=predictions(part,b,t,arm,ij,dummy)
            index=report.index(b,arm,t,TARGET)
            if not dummy:
                assert sig==archive["receipt"][index]["columns"]
            for tag in names:
                names[tag].append(z[tag])
            hashes[index]=dict(inputs=sig,predictions=checksum({k:v.tolist() for k,v in pred.items()}))
            lines.append(score_one(pred,gold))
        setup=f"{b}/{arm}"
        out[setup]={}
        if not dummy:
            for tag,v in names.items():
                assert checksum(np.array(v).tolist())==archive["signals"][f"{b}/{tag}/{TARGET}"]
        for sub,m in masks.items():
            if not m.any():
                out[setup][sub]=None
                continue
            observations={k:np.stack([x[k] for x in lines])[:,m].astype(float)for k in lines[0]}
            table={k:v.mean(0)for k,v in observations.items()}
            summary=boot(loc[m],table,draws)
            summary["seeds"]={k:v.mean(1).tolist()for k,v in observations.items()}
            assert np.isclose(summary["results"]["nominal"]["total"],table["nominal"].sum())
            if not dummy:
                for tag,n in ((arm,"nominal"),(arm+"-independent","product")):
                    fixed=archive["all"]["methods"][f"{b}/{tag}/{TARGET}"]["results"]
                    metric="change" if sub=="changed" else sub
                    assert np.isclose(fixed[metric]["value"],table[n].mean())
            out[setup][sub]=summary
            if sub in ("all","ask"):
                print(part,setup,sub,int(m.sum()),*[round(100*table[k].mean(),3)
                      for k in ("strict","nominal","product_exchange","product_difference","robust_difference")])
    result=dict(registry="synthetic" if dummy else key,part=part,inputs=hashes,summary=out)
    if not dummy:
        commit(BASE/f"{part}.json",result)
    return result


def test():
    a=compute("dev",True)
    assert len(a["inputs"])==12
    for tag,row in a["summary"].items():
        assert row["all"]["pairs"]==283 and row["ask"]["pairs"]==91
        for v in row.values():
            s={k:x["mean"]for k,x in v["results"].items()}
            assert np.isclose(s["strict"],s["correct_strict"]+s["wrong_strict"])
            assert s["strict"]<=s["universal"]<=1.
            assert s["minimum"]<=s["regret"]+math.TOL
            for alt in POLICIES[1:]:
                assert abs(s[alt+"_difference"]-(s["nominal"]-s[alt]))<math.TOL
                assert s[alt+"_exchange"]<=1.-s["strict"]+math.TOL
    print("Checked all decision views",checksum(a))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd",choices=("dev","test","check","register","verify"))
    arg=parser.parse_args().cmd
    if arg=="check":
        test()
    elif arg=="register":
        print(register())
    elif arg=="verify":
        print(verify())
    else:
        print(checksum(compute(arg)))

