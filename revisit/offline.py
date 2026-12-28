"""CPU verification entry point in the exported Last Question bundle.

Use Python 3.11 or later. This script does not access model files, network
services, system GPUs, private identifiers or project-specific directories.
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
from statistics import mean
import sys


def verify(folder):
    lines=(folder/"SHA256SUMS").read_text().splitlines()
    files=[]
    for line in lines:
        digest,member=line.split("  ",1)
        dest=(folder/member).resolve()
        assert folder in dest.parents and dest.is_file() and dest not in files
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest,member
        files.append(dest)
    assert len(files)>20
    print("Verified",len(files),"file hashes.",flush=True)


def rerun(b,part,train):
    from evidence import record,engine,search,measure,policy,local_vote as lv,seal
    from evidence.make import load
    item=engine.fetch("report-"+str(b))
    subjects=load(part)
    record.identity_check(subjects)
    turns=[record.public(z) for z in subjects]
    views=policy.read_columns(b,turns,part)
    end=engine.cached(b,part,"end")
    allpred={}
    bank=search.Bank(b)
    print("\nReplaying the two ranking rules,",b,"B",flush=True)
    for label in ("paired","hidden","single"):
        for t in (search.SEEDS if label!="single" else [None]):
            tag=label if t is None else f"{label}-{t}"
            result=search.learn(bank,t,label=="paired") if t is not None else search.one_shot(bank)
            assert engine.checksum(result)==engine.checksum(item["search"][tag]),tag
            choices=[policy.render(q,v,result["config"]) for q,v in zip(turns,views,strict=True)]
            allpred[tag]=measure.summarize(subjects,choices,end)
            print(f'{tag:12s} {result["feedback"]:6,d} scores    views {result["config"]}',flush=True)
    del bank
    if train:
        # The estimator seeds each fit from its trial, independently of
        # other ablations. Only the two reported window designs are needed.
        lv.DESIGNS={d:lv.DESIGNS[d] for d in ("constant","conditional")}
        lv.fit(b)
    fit=lv.Cases.init(b,"fit")
    held=lv.Cases.init(b,part)
    features=lv.Features.build(held,fit)
    metrics=("joint","full","unsupported","hit","post_unsupported")
    def examine(method,rec,seed):
        if method.startswith("local/"):
            spec=rec["fit"]
            if train:
                path=lv.filename(b,spec["design"],spec["goal"],seed)
                candidate=seal.saved[path]
                for f in ("design","goal","sample","seed","size","accepted","ledger"):
                    assert spec[f]==candidate[f],(method,seed,f)
                spec=candidate
            pred,calls,ties=features.predict(spec)
            if spec["accepted"]:
                assert engine.checksum(pred)==rec["actions"]
            else:
                pred=held.reference()
                assert engine.checksum(pred)==rec["actions"]
        else:
            pred=[record.LETTERS.index(a) if a in record.LETTERS else -1 for a in rec["letters"]]
            tag=method if seed is None else f"{method}-{seed}"
            if tag in allpred:
                assert pred==allpred[tag]["decisions"]
        score=measure.summarize(subjects,pred,end)
        for m in metrics:
            assert math.isclose(rec["means"][m],score["means"][m],abs_tol=1.e-12),(method,m)
        assert "".join(str(g["joint"]) for g in score["groups"])==rec["joint"]
        return score["means"]
    print("\nMethod                             Four     Full    Unsp.     Turn    Final",flush=True)
    for method in item["display"]:
        entries=item["trials"][method]
        seeds=search.SEEDS if len(entries)==3 else (None,)
        rows=[examine(method,row,t) for row,t in zip(entries,seeds,strict=True)]
        print(f"{method:31s}"+ "".join(f"{100*mean(q[k] for q in rows):9.3f}" for k in metrics),flush=True)
    print("Final is the rate of unsupported closures after the standard continuation.")
    verified={}
    for key in metrics:
        got=measure.compare(allpred,"paired","hidden",key)
        for k,v in item["comparison"][key].items():
            if isinstance(v,list):
                assert len(v)==len(got[k]) and all(abs(a-b)<1.e-11 for a,b in zip(v,got[k],strict=True))
            else:
                assert abs(got[k]-v)<1.e-11,(b,k,v,got[k])
        verified[key]=got
    return verified


def main():
    if not __debug__:
        raise SystemExit("Please run with assertions enabled.")
    parser=argparse.ArgumentParser()
    parser.add_argument("--refit",action="store_true",help="Refit window readers and recheck all feedback receipts.")
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    verify(root)
    sys.path.insert(0,str(root))
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[k]="1"
    from evidence import engine,measure,search
    label=engine.fetch("scope")
    part=label["split"]
    print("Split",part,"with",label["n"],"source interviews.",flush=True)
    allsizes=[rerun(b,part,args.refit) for b in search.SIZES]
    p=measure.holm([z["joint"]["p"] for z in allsizes])
    for b,sub,adjusted in zip(search.SIZES,allsizes,p,strict=True):
        v=sub["joint"]
        eligible=[adjusted<.05 and v["delta"]>0,sub["full"]["delta"]>0,sub["unsupported"]["upper"]<=.01]
        assert abs(adjusted-label["holm"][str(b)])<1.e-12
        print(f'\n{b}B joint difference {v["delta"]*100:+.4f} pp  '
              f'95% interval [{v["lo"]*100:.4f}, {v["hi"]*100:.4f}]  Holm p={adjusted:.6f}')
        print(f'Full difference {sub["full"]["delta"]*100:+.4f} pp  '
              f'Unsupported upper endpoint {sub["unsupported"]["upper"]*100:.4f} pp')
        print("Exploratory checks" if part=="dev" else "Evaluation checks",
              dict(zip(("positive adjusted test","positive full gap","within risk margin"),eligible,strict=True)))
    print("\nOffline reconstruction passed.",flush=True)


if __name__=="__main__":
    main()
