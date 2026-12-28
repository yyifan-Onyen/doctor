"""Locked contrasts for spending additional inference to preview a question."""
from argparse import ArgumentParser

import numpy as np

from . import ahead as a
from . import ahead_plan as plan
from . import context_study as previous
from . import sharc_stats as stats
from . import sharc as d
from .engine import checksum
from .seal import commit, read


def report_stats(rows, values):
    what = np.array([r.outcome for r in rows]) == a.ASK
    out = {}
    for name,signals in values.items():
        ok = np.isfinite(signals["gain"])
        item = {}
        for label, choose in (("all",ok), ("ask",ok&what), ("stop",ok&~what)):
            n = int(choose.sum())
            item[label] = dict(n=n, nonzero=int((signals["gain"][choose]>1.e-10).sum()),
                               means={k:(float(np.mean(x[choose])) if n else None)
                                      for k,x in signals.items()})
        out[name] = item
    return out


def infer(rows, outputs, estimates):
    y = np.asarray([r.outcome for r in rows])
    g = stats.groups(rows)
    ids = np.array(d.siblings(rows)[0])
    ask = ids[(y[ids]==a.ASK).sum(1)==1]
    assert np.array_equal(g[ask[:,0]],g[ask[:,1]])

    def success(label):
        pred = outputs[label][0]
        loc = pred == y
        return {"micro":(loc,g),"ask-stop":((pred==a.ASK)==(y==a.ASK),g),
                "ask":(loc[ask].all(1),g[ask[:,0]])}

    pairs = {}
    for b in d.SIZES:
        m = f"{b}/{a.REFERENCE}"
        for base in a.COMPARISONS:
            q = f"{b}/{base}"
            for name,(ok,cluster) in success(m).items():
                old = success(q)[name][0]
                delta = ok.astype(float)-old.astype(float)
                pairs[q+"/"+name] = delta,cluster
                assert np.isclose(delta.mean(),estimates[m]["results"][name]["value"] -
                                  estimates[q]["results"][name]["value"])
    assert len(pairs)==24
    return a.words.inference(pairs)


def compute(part, fake=False):
    assert part in ("dev","test") and (not fake or part=="dev")
    signature = checksum(plan.spec()) if fake else plan.permitted(part)
    if not fake and part=="dev":
        plan.open_dev()
        previous.pin()
    rows = d.records(part)
    fold = a.view.old.folds(rows) if part=="dev" else None
    fits = read(plan.MODEL) if part=="test" else dict(plan=signature,sizes={},receipts={})
    report = dict(part=part,run=signature,fake=fake,receipts={},signals={},costs={},changes={})
    pred = {}
    for b in d.SIZES:
        k = str(b)
        bank = a.view.Bank.read(b,part,fake)
        features,diag,receipt = a.extra(b,part,fake)
        registered = dict(context=bank.receipts,ahead=receipt)
        report["receipts"][k] = registered
        report["signals"][k] = report_stats(rows,diag)
        report["costs"][k] = bank.cost("context",b)
        if part=="dev":
            fits["sizes"][k] = a.learn(bank,features,rows,fold)
            fits["receipts"][k] = registered
        sol = fits["sizes"][k]
        responses = a.apply(bank,features,sol,fold)
        if not fake:
            baseline = read(previous.destination(part))
            assert not baseline["fake"] and baseline["part"]==part
            assert all(baseline["columns"][name]==value for name,value in bank.receipts.items())
            assert checksum(responses["context"].tolist()) == baseline["labels"][k+"/"+previous.FOCUS]
            assert checksum(sol["context"]) == checksum(read(previous.MODEL)["sizes"][k]["context"])
        y = np.asarray([r.outcome for r in rows])
        focal = responses[a.REFERENCE][0]
        report["changes"][k] = {}
        for name,z in responses.items():
            old = z[0]
            report["changes"][k][name] = dict(
                moved=int((focal!=old).sum()), wins=int(((focal==y)&(old!=y)).sum()),
                losses=int(((focal!=y)&(old==y)).sum()))
            pred[f"{b}/{name}"] = z
    estimates = stats.analyze(rows,pred,n=100 if fake else a.words.SAMPLES)
    joint = infer(rows,pred,estimates["methods"])
    report.update(weights=checksum(fits),scores=estimates,joint=joint,
                  labels={k:checksum(v.tolist()) for k,v in pred.items()})
    if not fake:
        if part=="dev":
            commit(plan.MODEL,fits)
        commit(plan.report(part),report)
    print(part, fake, len(pred), len(joint["contrasts"]), checksum(report))
    for label,row in estimates["methods"].items():
        print(label, *(round(row["results"][k]["value"],5) for k in ("micro","macro","ask-stop","ask")))
    return report


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("part",choices=("simulation","dev","test"))
    arg = parser.parse_args().part
    compute("dev",True) if arg=="simulation" else compute(arg)
