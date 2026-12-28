"""Fixed, secondary decision experiment with withheld contexts.

Input signals at deployment require no labels, groups or page structure.
Every contextual model is fitted only to development labels using ordinary
per-example log loss. The earlier registered system is retained separately.
"""
import argparse
from itertools import product

import numpy as np

from . import context_views as view
from . import sharc as data
from . import sharc_calibration as previous
from . import sharc_lock as barrier
from . import sharc_results as primary
from . import sharc_stats as stats
from .engine import checksum, identity
from .seal import commit, read

ROOT=data.ROOT/"context"
MODEL=ROOT/"dev-model.json"
SOURCE=ROOT/"plan.json"
LOCK=ROOT/"lock.json"
REF="tabular"
FOCUS="context/allow"
RULES=("free","allow","macro")
BASELINES=("context/free","context/macro","pooled/allow","split/allow",
           "fixed/allow","vary/allow","removed/allow","mean/allow","separate/allow",
           "pseudo/allow","direct/allow","all/allow","tabular/free","tabular/allow")


def destination(part):
    assert part in ("dev","test")
    return ROOT/(part+".json")


def spec():
    rows=data.records("dev")
    folds=previous.folds(rows)
    return dict(upstream=previous.check(), support=view.counters().tolist(), ridge=view.RIDGE,
                methods=view.MODELS, rules=RULES, headline="8/"+FOCUS, alternatives=BASELINES,
                features=identity(view.__file__), pipeline=identity(__file__),
                stats=identity(stats.__file__), columns=identity(view.ev.__file__),
                seeds=data.TRIALS, folds=checksum(folds.tolist()), official=primary.registry(),
                observed="Original ShARC training and development labels, structure, lightweight results, "
                "earlier protocols and calibration design seen. Counts of labels by public context observed. "
                "No ShARC model adaptation or neural scores when this study was specified.",
                hypothesis="Can response sensitivity measured with the rule removed improve prediction? "
                "Use a common, single-turn score distribution for the two replies and a signed contrast. "
                "Learn extra terms from the two prescribed ablations. Evaluate public turn micro and macro, "
                "both actions on question switches, and rate of exceptions to training support.",
                exposure="A final secondary system uses nine adapters with all three views. "
                "Each fit uses all development labels or the other source folds. Training frequencies "
                "supply a separate support restriction. A shifted decision rule subtracts log frequencies "
                "to target balanced accuracy. Report raw, restricted and shifted results separately.",
                caution="Same historical limitations as earlier protocol. This is additional supervision and "
                "input cost. Cluster bootstrap intervals are descriptive and conditional on fitted systems. "
                "Neither this study nor its extra baselines can change the original six tests.")


def before():
    assert not barrier.TARGET.exists() and not (data.ROOT/"scores"/"test").exists()


def register():
    before()
    assert not SOURCE.exists() and not MODEL.exists() and not LOCK.exists()
    assert not (data.ROOT/"scores").exists()
    for b,t,m in product(data.SIZES,data.TRIALS,view.t.code.ARMS):
        assert all(not p.exists() for p in barrier.paths(b,t,m))
    commit(SOURCE,spec())
    return confirm()


def confirm():
    sig=checksum(spec())
    assert checksum(read(SOURCE))==sig
    return sig


def follow():
    parent=previous.verify()
    signature=confirm()
    trained=read(MODEL)
    report=read(destination("dev"))
    assert report["plan"]==trained["plan"]==signature
    assert not report["fake"] and report["part"]=="dev" and report["weights"]==checksum(trained)
    assert report["columns"]==trained["columns"] and len(report["columns"])==72
    registry=read(primary.file("dev"))
    assert not registry["sanity"]
    assert all(registry["receipt"][k]["columns"]==v for k,v in report["columns"].items())
    assert "8/"+FOCUS in report["labels"] and len(report["labels"])==2*(3*(len(view.MODELS)+1)+1)
    assert all(set(trained["sizes"][str(b)])==set(view.MODELS)for b in data.SIZES)
    return dict(spec=signature,prior=parent,weights=identity(MODEL),report=identity(destination("dev")))


def pin(new=False):
    if new:
        before()
        assert not LOCK.exists()
        commit(LOCK,follow())
    assert checksum(read(LOCK))==checksum(follow())
    return checksum(read(LOCK))


def previous_logits(b,part,fold,rows,fake):
    f=view.t.Features.build(b,part,fake=fake)
    params=previous.fitset(f,rows) if fake else read(previous.WEIGHTS)["params"][str(b)]
    labels,scores=previous.readset(f,params,fold)
    values=scores[previous.FULL]
    if not fake:
        ref=read(previous.path(part))
        key=f"{b}/{previous.FULL}/marginal"
        assert not ref["synthetic"] and ref["labels"][key]==checksum([values.argmax(1).tolist()])
        assert ref["labels"][key]==checksum(labels[previous.FULL+"/marginal"].tolist())
    return values


def support_audit(rows,allow,pred):
    y=np.array([x.outcome for x in rows])
    ids=np.arange(len(y))
    seen=allow[ids,y]
    keys=sorted(pred)
    states={}
    for label in ("empty","background","dialogue"):
        loc=np.asarray([("dialogue" if q.turn.history else "background" if q.turn.scenario.strip()
                         else "empty")==label for q in rows])
        states[label]=dict(n=int(loc.sum()),outside=int((loc&~seen).sum()),
                          counts=np.bincount(y[loc],minlength=4).tolist(),
                          hits={k:int((loc&(pred[k][0]==y)).sum())for k in keys})
    movements={}
    for m in (*view.MODELS,REF):
        free=pred[m+"/free"][0]
        projected=pred[m+"/allow"][0]
        assert np.all((free!=projected)==~allow[ids,free])
        win=(free!=y)&(projected==y)
        loss=(free==y)&(projected!=y)
        assert np.all(~loss|~seen)
        movements[m]=dict(repairs=int(win.sum()),regressions=int(loss.sum()),
                          changed=int((free!=projected).sum()))
    return dict(states=states,changes=movements,outside=int((~seen).sum()))


def differences(rows,pred,n):
    numer,den=stats.scores(rows,pred)
    g=len(den["micro"])
    rng=np.random.default_rng(previous.plan.SEED)
    boot=stats.measures(numer,den,rng.multinomial(g,np.full(g,1/g),size=n))
    point=stats.measures(numer,den,np.ones((1,g)))
    out={}
    for b,method in product(data.SIZES,BASELINES):
        a=f"{b}/{FOCUS}"
        z=f"{b}/{method}"
        i,j=map(list(pred).index,(a,z))
        contrast={}
        for name in stats.NAMES:
            d=point[name][0,i]-point[name][0,j]
            contrast[name]=dict(value=float(d) if np.isfinite(d) else None,
                                **stats.bounds(boot[name][:,i]-boot[name][:,j]))
        out[z]=contrast
    return out


def compute(part,fake=False):
    assert part in ("dev","test") and (part=="dev" or not fake)
    stamp=checksum(spec()) if fake else confirm()
    if part=="test":
        barrier.verify()
        pin()
    elif not fake:
        before()
    rows=data.records(part)
    n=128 if fake else previous.plan.BOOT
    fold=previous.folds(rows)if part=="dev"else None
    solution=read(MODEL)if part=="test"else dict(plan=stamp,sizes={},columns={})
    pred={}
    audits={}
    registry={}
    costs={}
    pairs=np.asarray(data.siblings(rows)[0])
    for b in data.SIZES:
        bank=view.Bank.read(b,part,fake)
        registry.update(bank.receipts)
        if part=="dev":
            solution["sizes"][str(b)]=view.solve(bank,rows)
            solution["columns"].update(bank.receipts)
        scores=view.logits(bank,solution["sizes"][str(b)],fold)
        scores[REF]=previous_logits(b,part,fold,rows,fake)
        outputs={"prior":bank.majority[None]}
        for m,raw in scores.items():
            if m!=REF:
                costs[f"{b}/{m}"]=bank.cost(m,b)
            policies=view.project(raw,bank.support)
            for tag,j in zip(RULES,policies,strict=True):
                outputs[f"{m}/{tag}"]=j[None]
        for rule in RULES:
            mean=outputs["mean/"+rule][0]
            assert (mean[pairs[:,0]]==mean[pairs[:,1]]).all()
        audits[str(b)]=support_audit(rows,bank.support,outputs)
        pred.update({f"{b}/{k}":v for k,v in outputs.items()})
        if not fake:
            assert checksum(outputs[REF+"/free"].tolist())==read(previous.path(part))["labels"][f"{b}/related/marginal"]
    assert len(registry)==72
    if not fake:
        orig=read(primary.file(part))
        assert not orig["sanity"]
        assert all(orig["receipt"][k]["columns"]==v for k,v in registry.items())
    results=stats.analyze(rows,pred,n=n)
    comparison=differences(rows,pred,n)
    labels={k:checksum(a.tolist())for k,a in pred.items()}
    record=dict(part=part,fake=fake,plan=stamp,columns=registry,weights=checksum(solution),
                labels=labels,estimates=results,subgroups=audits,costs=costs,differences=comparison)
    if not fake:
        if part=="dev":commit(MODEL,solution)
        commit(destination(part),record)
    print(part,fake,"columns",len(registry),"methods",len(pred),"differences",len(comparison),checksum(record))
    for b in data.SIZES:
        print("Stratum exceptions",b,audits[str(b)]["outside"])
        for name in (FOCUS,"context/free","context/macro","pooled/allow","pseudo/allow","tabular/free"):
            label=f"{b}/{name}"
            z=results["methods"][label]["results"]
            print(label,*(z[k]["value"]for k in ("micro","macro","ask")))
    return record


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("dev","test","simulation","register","check","seal","pinned"))
    label=ap.parse_args().task
    if label in ("dev","test"):compute(label)
    elif label=="simulation":compute("dev",True)
    else:print({"register":register,"check":confirm,"seal":lambda:pin(True),"pinned":pin}[label]())

