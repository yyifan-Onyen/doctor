"""Convert just the numpy integer rank when writing the registered audit.

All decisions, readers, calculations and inference are identical. The source
equality check is run before either report. The original remains untouched.
"""
import argparse
from inspect import getsource

from . import cascade_envelope as protocol
from .cascade_envelope import (ALPHA, REFERENCE, ROOT, SIZES, TERMINAL, bounded, checksum,
                      identity, inference, monitor, names, np, prior, seal, terminal)


def check():
    doc=protocol.version()
    before=getsource(protocol.report)
    assert before.count("rank=rank,")==1
    assert before.replace("rank=rank,","rank=int(rank),")==getsource(report)
    seal.commit(ROOT/"rank-writer.json",dict(registration=doc,record=identity(__file__),
                change="Cast the stored rank from numpy.int64 to a native int for JSON."))
    return doc


def report(b,part,full,stamp):
    if part=="test":
        assert all(seal.finished(size) for size in SIZES)
    table,keys=monitor(b,part,full)
    chain=terminal(b,part)
    target=np.asarray(chain[TERMINAL]["values"]["six"])
    assert (target<=table[REFERENCE]).all()
    results={}
    for name,first in table.items():
        assert np.isfinite(first).all() and 0<=first.min()<=first.max()<=1
        d=first-target
        results[name]=dict(score=float(first.mean()),gap=float(d.mean()),upper=bounded.upper(d,ALPHA),
              diff=checksum(d.tolist()),more=int((d>1e-12).sum()),less=int((d< -1e-12).sum()))
    best=max(z["score"] for z in results.values())
    bound=max(z["upper"] for z in results.values())
    winners=sorted(k for k,z in results.items() if best-z["score"]<1e-12)
    rank=1+sum(z["score"]>table[REFERENCE].mean()+1e-12 for z in results.values())
    drive=sorted(k for k,z in results.items() if bound-z["upper"]<1e-12)
    naive=bounded.upper(1-target,ALPHA)
    assert bound<=naive+1e-12
    contrasts={name:inference(target-table[name]) for name in
               (prior.REFERENCE,"grpo","paired","hidden","key_numbers","cascade/full-single","cascade/full-linked")}
    stats=dict(alpha=ALPHA,board=results,source=checksum(keys),n=len(keys),readers=len(results),
               first=results[REFERENCE]["score"],six=float(target.mean()),winner=winners,highest=best,rank=int(rank),
               gap=best-float(target.mean()),upper=bound,driver=drive,ceiling=naive,
               closing=chain,paired=contrasts,part=part,b=b,plan=stamp)
    location=ROOT/part/f"{b}.json"
    if part=="test":
        seal.commit(location,stats)
    else:
        from .engine import atomic
        atomic(location,stats)
    print(part,b,len(table),rank,winners[:3],drive[:3],*(round(100*stats[k],3)
         for k in ["first","six","highest","gap","upper","ceiling"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("register","dev","test"))
    p.add_argument("--extended",action="store_true")
    args=p.parse_args()
    stamp=check()
    print(stamp,len(names()),flush=True)
    if args.part!="register":
        for b in SIZES:
            report(b,args.part,args.part=="test" or args.extended,stamp)
