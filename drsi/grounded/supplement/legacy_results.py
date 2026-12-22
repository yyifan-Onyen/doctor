"""Compute common-case paired contrasts for corrected free-form reruns of legacy models."""
from collections import defaultdict
from statistics import mean
from ..results import estimate,write_csv
from ..study import ROOT,read


def vector(e):
    return dict(total=e["score"],elicitation=sum(e["dimensions"][:2]),response=sum(e["dimensions"][2:]))

def group(es):
    return {e["id"]:e for e in es}

def compare(a,b,metric):
    if set(a)!=set(b): raise ValueError("Legacy task assignments differ")
    fam=defaultdict(list)
    for key,e in a.items():
        other=b[key]
        if e["score"] is not None and other["score"] is not None:
            fam[e["family"]].append(vector(e)[metric]-vector(other)[metric])
    return dict(common=sum(map(len,fam.values())),families=len(fam),**estimate(mean(v) for v in fam.values()))

def main():
    original=ROOT/"runs/doctor-interview-v1"
    follow=ROOT/"runs/doctor-ablations-v1"
    corrected=ROOT/"runs/doctor-b256-parity/legacy-rerun"
    means=[]
    paired=[]
    for split,oldsplit in (("original","test"),("confirmation","confirm")):
        methods={p.stem:group(read(p)) for p in (corrected/split).glob("*.json")}
        if len(methods)!=16: raise ValueError(f"Incomplete corrected historical audit {split}: {len(methods)}")
        for arm,es in methods.items():
            paths=[follow/oldsplit/(arm+".json")]
            if oldsplit=="test": paths.append(original/"test"/(arm+".json"))
            if arm.startswith("seed-"):
                paths.append(follow/"seed-check"/oldsplit/(arm.removeprefix("seed-")+".json"))
            prev=next((p for p in paths if p.exists()),None)
            old=group(read(prev)) if prev else None
            for metric in ("total","elicitation","response"):
                fam=defaultdict(list)
                for e in es.values():
                    if e["score"] is not None: fam[e["family"]].append(vector(e)[metric])
                means.append(dict(split=split,arm=arm,metric=metric,assigned=len(es),scored=sum(map(len,fam.values())),
                                  **estimate(mean(v) for v in fam.values())))
                if old:
                    paired.append(dict(split=split,a=arm,b="original-backend-same-model",metric=metric,**compare(es,old,metric)))
                if arm!="raw":
                    paired.append(dict(split=split,a=arm,b="corrected-raw",metric=metric,**compare(es,methods["raw"],metric)))
                if arm in ("r2","r3-resample"):
                    paired.append(dict(split=split,a=arm,b="corrected-r1",metric=metric,**compare(es,methods["r1"],metric)))
    write_csv("historical_corrected.csv",means)
    write_csv("historical_pairs.csv",paired)

if __name__=="__main__":
    main()
