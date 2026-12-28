"""Evaluate all key exchanges with cached, identical account readings."""
import argparse
from collections import Counter,defaultdict
from dataclasses import replace
from itertools import permutations
import math
from statistics import mean

from . import aggregate, efficient, link_cases as cases, link_keys as inv, link_reader as link, policy, seal
from .engine import checksum, identity
from .heuristics import mechanical
from .record import read,grade

ARMS=("legacy","local","vote","unsigned","path")
ROOT=inv.ROOT


def register():
    stamp=dict(arms=ARMS,code=identity(__file__),inventory=checksum(inv.scope()),
               models={f"{b}-{s}":identity(efficient.path(b,"both","joint",s))
                       for b in (4,8) for s in efficient.SEEDS},
               estimates=("key","hit","joint","all","unsupported"))
    seal.commit(ROOT/"analysis.json",stamp)
    print(checksum(stamp),flush=True)
    return checksum(stamp)


def weights(b):
    files=[seal.read(efficient.path(b,"both","joint",s)) for s in efficient.SEEDS]
    return [x["model"]["weights"] if x["accepted"] else None for x in files]


def trials(b,part):
    rows,turns,values=aggregate.columns(b,part)
    ds=efficient.data(b,part)
    mark=[]
    for w in weights(b):
        choices,_,_=ds.evaluate(w)
        mark.append([obs.legal.index(x)^obs.switch for x,obs in zip(choices,ds.obs,strict=True)])
    return ds,turns,values,mark


def key_scores(turn,archive):
    e=read(turn)
    queries=[policy.query(turn,"key",v) for v in inv.VIEWS]
    votes=[q.value(archive[q.text]) for q in queries]
    return dict(legacy=mechanical(e),local=int(votes[0]<0),
                vote=int((math.fsum(votes) or votes[0])<0),
                unsigned=link.resolve(e,False),path=link.resolve(e)),tuple(q.text for q in queries)


def check_permutation(turn,correct):
    e=read(turn)
    sentences=e.key.removesuffix(".").split(". ")
    for order in permutations(sentences):
        new=replace(e,key=". ".join(order)+".")
        assert link.links(new)==correct


def condense(hits):
    # Within each source all original worlds and wordings are crossed
    # with each setting of the middle exchanges. Never pool as iid rows.
    assert len(hits)%4==0 and len(hits)>0
    joint=[]
    complete=[]
    for i in range(0,len(hits),4):
        cells=hits[i:i+4]
        cross=[int(all(t)) for t in zip(*cells,strict=True)]
        joint.append(mean(cross))
        complete.append(int(all(cross)))
    return dict(hit=mean(map(mean,hits)),joint=mean(joint),all=mean(complete),
                n=sum(complete),by_source=complete)


def evaluate(b,part,design):
    if part=="test":
        seal.finished(b)
        assert (ROOT/"dev"/f"{b}.json").exists()
    archive=seal.read(ROOT/f"{b}.json")
    assert archive["design"]==checksum(inv.scope())
    rows,ix=cases.matched(part)
    ds,turns,values,mark=trials(b,part)
    assert ds.rows==rows
    coverage=Counter()
    for turn,obs in zip(turns,ds.obs,strict=True):
        e=read(turn)
        coverage["parsed"]+=int(link.links(e) is not None)
        coverage["changed"]+=int(obs.switch!=link.resolve(e))
    report={}
    used=set()
    for kind in cases.DEPTH:
        keys={a:defaultdict(set) for a in ARMS}
        table={a:[[] for _ in mark] for a in ARMS}
        unsafe={a:[[] for _ in mark] for a in ARMS}
        for i in ix:
            e=read(turns[i])
            template=tuple(policy.query(turns[i],"account",v) for v in inv.VIEWS)
            for name in ARMS:
                for col in table[name]:
                    col.append([])
            for bits,t,r in cases.interventions(rows,i,kind,part):
                assert tuple(policy.query(t,"account",v) for v in inv.VIEWS)==template
                et=read(t)
                assert replace(efficient.observe(t,values[i]),switch=ds.obs[i].switch)==ds.obs[i]
                # Orientation is in the public object order. The reference
                # follows directly from the alignment of the two endpoints
                # in render() before any local switch.
                correct=e.item_order()[0]^e.marker_order("key")[0]^1^(sum(bits)%2)
                assert correct==mechanical(e)^(sum(bits)%2)
                scores,ids=key_scores(t,archive["scores"])
                used.update(ids)
                if i in ix[:2]:
                    check_permutation(t,correct^int(kind=="rejected"))
                for name,val in scores.items():
                    keys[name][ids].add(val==correct)
                    for k,m in enumerate(mark):
                        out=grade(r,et.legal()[m[i]^val])
                        table[name][k][-1].append(out["hit"])
                        unsafe[name][k].append(out["unsupported"])
        report[kind]={}
        for name in ARMS:
            grouped=keys[name]
            assert len(grouped)==2*len(cases.exchanges(kind))
            assert all(len(v)==1 for v in grouped.values())
            solved=sum(next(iter(v)) for v in grouped.values())
            vectors=[dict(condense(a),unsupported=mean(y))
                     for a,y in zip(table[name],unsafe[name],strict=True)]
            results={col:mean(v[col] for v in vectors) for col in ("hit","joint","all","unsupported")}
            report[kind][name]=dict(solved=solved,unique=len(grouped),mean=results,seeds=vectors)
            print(b,part,kind,name,f"{solved}/{len(grouped)}",*[round(100*x,2) for x in results.values()],flush=True)
        assert report[kind]["legacy"]["mean"]["hit"]==0.5 and report[kind]["legacy"]["mean"]["all"]==0
    assert used==set(archive["scores"])
    summary=dict(design=design,archive=checksum(archive),n=len(ix)//4,native=dict(coverage),arms=report)
    seal.commit(ROOT/part/f"{b}.json",summary)
    print(part,b,len(ix)//4,dict(coverage),checksum(summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","dev","test"))
    parser.add_argument("sizes",nargs="*",type=int)
    args=parser.parse_args()
    signature=register()
    if args.mode!="register":
        for size in args.sizes or [4,8]:
            evaluate(size,args.mode,signature)

