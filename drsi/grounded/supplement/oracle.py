"""Measure interpretation with the exact same two target disclosures supplied to each policy."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from ..rollout import decide
from ..study import DATA,OUT,CHECKPOINT,SEEDS,filehash,immutable,read,save
from ..results import estimate,write_csv


def register():
    immutable(OUT/"oracle-protocol.json",dict(parent=filehash(OUT/"protocol.json"),implementation=filehash(Path(__file__)),
        registered="After the first seed's early development check, before R2 collection or formal testing.",
        question="Does the interpretation change at fixed evidence, independently of improved questioning?",
        intervention="Supply the target reason question and then the target subsequent-behavior question on every case in every arm; patients give the same answers to each policy.",
        outcomes="Exact form score and both-worlds-full proportion on all 432 test cases; paired 24-activity intervals, averaging over the three seeds.",
        arms=["raw","on-r1","on-r2","on-r3","static-r3","verified-r3"]))

def run():
    cs=read(DATA/"test.json")
    by_seed={}
    for arm in ("raw","on-r1","on-r2","on-r3","static-r3","verified-r3"):
        variants=["raw"] if arm=="raw" else [f"s{s}-{arm}" for s in SEEDS]
        values=[]
        for name in variants:
            path=OUT/"fixed-evidence"/(name+".json")
            if not path.exists():
                adapter=None if name=="raw" else read(CHECKPOINT/(name+".json"))["adapter"]
                es=[]
                for i in range(0,len(cs),128):
                    es+=decide(cs[i:i+128],adapter,mode="oracle")
                save(path,es)
            records=read(path)
            if [r["id"] for r in records]!=[c["id"] for c in cs]: raise ValueError("Incomplete assignment")
            fam=defaultdict(list)
            for i in range(0,len(cs),2):
                pair=[]
                for c,e in zip(cs[i:i+2],records[i:i+2]):
                    if e["questions"]!=[2*c["target"],2*c["target"]+1]: raise ValueError("Unequal public evidence")
                    pair.append(e["decision_score"])
                fam[cs[i]["family"]].append((mean(pair),100*all(v==10 for v in pair)))
            m={f:[mean(t[k] for t in vs) for k in range(2)] for f,vs in fam.items()}
            by_seed[name]=m
            values.append(m)
        by_seed[arm]={f:[mean(v[f][k] for v in values) for k in range(2)] for f in values[0]}
    rows=[]
    for name,v in by_seed.items():
        for k,metric in enumerate(("structured","twins")):
            rows.append(dict(arm=name,reference="absolute",metric=metric,**estimate(x[k] for x in v.values())))
            if name in ("on-r3","static-r3","verified-r3"):
                for ref in ("raw","on-r1","on-r3"):
                    if ref!=name:
                        rows.append(dict(arm=name,reference=ref,metric=metric,**estimate(v[f][k]-by_seed[ref][f][k] for f in v)))
    write_csv("fixed_evidence.csv",rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("register","run"))
    stage=p.parse_args().stage
    register()
    if stage=="run":
        import os
        from ...launch import workers
        os.environ["DRSI_WORKER_MODULE"]="drsi.grounded.worker"
        with workers(): run()
