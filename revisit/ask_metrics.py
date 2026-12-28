"""Question fidelity at a fixed denominator and when a decision is required.

The lexical metrics make no claim about equivalence, relevance or safety.
They do not reproduce the conditional BLEU evaluation on the old server.
"""
import argparse
from collections import defaultdict, Counter
from functools import lru_cache
import re
import unicodedata

import numpy as np

from drsi import ask_eval as serve
from . import ask_words as design, sharc as d, sharc_plan as plan, sharc_results as reference
from . import sharc_stats as stats
from .engine import checksum
from .seal import commit, read

ACTIONS=("base","checklist","direct","separate","coupled","shuffled")
CONTROLS=("direct","separate","shuffled")
SAMPLES=20000
RNG=174933


@lru_cache(maxsize=25000)
def tokens(s):
    return tuple(re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold()))


def compare(yp,yt):
    # Count words with multiplicity. Punctuation is not a semantic test.
    if not yt:
        return 0.,0.
    hits=sum((Counter(yp)&Counter(yt)).values())
    return float(yp==yt),2.*hits/(len(yp)+len(yt))


def overlaps(part,raw):
    rows=d.records(part)
    expected=[i for i,r in enumerate(rows) if r.outcome==2]
    ys=[tokens(rows[i].question) for i in expected]
    assert len(expected)>0
    history=np.asarray([bool(r.turn.history) for r in rows])
    turns=defaultdict(list)
    for i,r in enumerate(rows):
        if r.outcome==2:
            turns[r.turn].append(i)
    stored={tokens(y) for _,y in design.supervised()}
    count=Counter(ys)
    bank=dict(requested=len(ys),empty_reference=ys.count(()),with_history=int(history[expected].sum()),unique=len(count),
              seen=sum(y in stored for y in ys),conflicts=sum(len({tokens(rows[i].question) for i in ix})>1 for ix in turns.values()))
    w=np.array([1./count[y] for y in ys])
    assert np.isclose(w.sum(),len(count))
    values={}
    output={}
    for arm in design.ARMS:
        z=raw[arm]
        assert len(z)==len(rows)
        rec=[z[i] for i in expected]
        pred=[tokens(x["text"]) if x["finish"]=="stop" else () for x in rec]
        scores=np.asarray([compare(x,y) for x,y in zip(pred,ys,strict=True)])
        repeats=np.asarray([bool(q) and any(tokens(p)==q for p,_ in rows[i].turn.history)
                             for i,q in zip(expected,pred,strict=True)])
        a=np.ones((len(rows),2))
        a[expected]=scores
        values[arm]=a
        out={}
        for subset,ix in [("all",np.ones(len(pred),bool)),("history",history[expected]),("initial",~history[expected])]:
            assert ix.any()
            out[subset]=dict(n=int(ix.sum()),exact=float(scores[ix,0].mean()),f=float(scores[ix,1].mean()),
                          repeats=int(repeats[ix].sum()),empty=sum(not q for q,j in zip(pred,ix,strict=True) if j))
        out["weighted"]=np.average(scores,axis=0,weights=w).tolist()
        out["cut"]=sum(z["finish"]=="length" for z in rec)
        out["words"]=float(np.mean([len(q) for q in pred]))
        output[arm]=out
    return dict(labels=bank,writers=output), values


def paired(rows,z,quality,pairs):
    """Each pair gets one vote. Average duplicate wording references within branch."""
    eq=defaultdict(list)
    for i,r in enumerate(rows):
        eq[r.turn].append(i)
    assert z.shape[1]==len(rows) and quality.shape==(len(rows),2)
    matrix=[]
    for i,j in pairs:
        term=np.ones((len(z),3))
        for k in (i,j):
            idx=eq[rows[k].turn]
            target=rows[k].outcome
            assert all(rows[x].outcome==target for x in idx)
            side=z[:,idx]
            assert np.all(side==side[:,:1])
            term[:,0]*=(side[:,0]==target)
            term[:,1:]*=quality[idx].mean(0)
        term[:,1:]*=term[:,0:1]
        matrix.append(term)
    value=np.stack(matrix,axis=0)
    assert np.all(value[:,:,1]<=value[:,:,2]+1.e-12)
    assert np.all(value[:,:,2]<=value[:,:,0]+1.e-12)
    return value


def summarize(rows,z,quality,pairs):
    y=np.asarray([r.outcome for r in rows])
    q=y==2
    yes=z[:,q]==2
    turn=(z==y)
    table=np.stack([turn,turn*quality[:,0],turn*quality[:,1]],axis=-1)
    pair=paired(rows,z,quality,pairs)
    def brief(t):
        mean=t.mean((0,1))
        return dict(decision=float(mean[0]),exact=float(mean[1]),f=float(mean[2]),seeds=t.mean(0).tolist())
    out=dict(turn=brief(table.transpose(1,0,2)),paired=brief(pair),predicted=(z==2).sum(1).tolist(),
             correct_questions=yes.sum(1).tolist(),recall=yes.mean(1).tolist(),
             selected=[float(quality[q,1][m].mean()) if m.any() else None for m in yes],
             gated=(yes*quality[q,1]).mean(1).tolist())
    # The conditional score can exclude most eligible turns.
    assert all(abs(c*(v or 0.)-u)<1.e-10 for c,v,u in zip(out["recall"],out["selected"],out["gated"],strict=True))
    return out,pair.mean(1)


def split(phase):
    rows=d.records(phase)
    group=stats.groups(rows)
    pair=[(i,j) for i,j in d.siblings(rows)[0] if (rows[i].outcome==2)!=(rows[j].outcome==2)]
    assert pair and all(group[i]==group[j] for i,j in pair)
    return rows,group,np.asarray(pair,dtype=int)


def inference(mat):
    """Centered cluster bootstrap over two sizes for each declared family."""
    names=list(mat)
    groups=sorted(set(int(c) for c in np.concatenate([x[1] for x in mat.values()])))
    ix={g:i for i,g in enumerate(groups)}
    sizes=[]
    totals=[]
    for name in names:
        delta,g=mat[name]
        assert len(delta)==len(g) and len(g)>0
        k=[ix[int(t)] for t in g]
        sizes.append(np.bincount(k,minlength=len(groups)))
        totals.append(np.bincount(k,weights=delta,minlength=len(groups)))
    n=np.asarray(sizes,dtype=float).T
    v=np.asarray(totals).T
    val=v.sum(0)/n.sum(0)
    assert np.allclose(val,[mat[key][0].mean() for key in names])
    rng=np.random.default_rng(RNG)
    pieces=[]
    skipped=0
    for i in range(0,SAMPLES,500):
        k=len(groups)
        weights=rng.multinomial(k,np.full(k,1./k),size=min(500,SAMPLES-i))
        count=weights@n
        keep=count.min(1)>0
        pieces.append((weights[keep]@v)/count[keep])
        skipped+=int((~keep).sum())
    draws=np.vstack(pieces)
    assert len(draws)+skipped==SAMPLES
    sd=draws.std(0,ddof=1)
    use=sd>1.e-10
    cutoff=0.
    if use.any():
        scaled=np.abs((draws[:,use]-val[use])/sd[use])
        cutoff=float(np.quantile(scaled.max(1),.95,method="higher"))
    out=dict(removed=skipped,groups=len(groups),cutoff=cutoff,contrasts={})
    for j,name in enumerate(names):
        interval=np.clip(val[j]+np.array([-1.,1.])*sd[j]*cutoff,-1,1).tolist() if use[j] else None
        out["contrasts"][name]=dict(n=int(n[:,j].sum()),contributing=int((n[:,j]>0).sum()),
                         mean=float(val[j]),interval=interval,sd=float(sd[j]))
    return out


def compute(part,dummy=False,with_decisions=True):
    assert not dummy or part=="dev"
    rows,groups,ij=split(part)
    pi=groups[ij[:,0]]
    where=np.array([i for i,r in enumerate(rows) if r.outcome==2])
    late=np.array([i for i in where if rows[i].turn.history])
    decisions={}
    if with_decisions:
        decisions,action_log=reference.ballots(part,fake=dummy)
        if not dummy:
            assert checksum(action_log)==checksum(read(reference.file(part))["receipt"])
    output={}
    raw=[]
    tests_choice={}
    tests_words={}
    for b in d.SIZES:
        results={}
        work={}
        for arm in design.ARMS:
            if dummy:
                results[arm]=[dict(finish="stop",text=(r.question if i%3 else "Do you agree?") if arm=="write"
                                    else "Are you ready?") for i,r in enumerate(rows)]
            else:
                results[arm],work[arm]=serve.columns(b,part,arm)
        stats_w,values=overlaps(part,results)
        full=values["write"]
        for alt in ("frozen","no-rule","blank","reversed"):
            selected=where if alt in ("frozen","no-rule") else late
            tests_words[str(b)+"/"+alt]=((full-values[alt])[selected,1],groups[selected])
        report={}
        if with_decisions:
            combined={}
            for m in ACTIONS:
                z=decisions[f"{b}/{m}/ordinary"]
                a,totals=summarize(rows,z,full,ij)
                assert np.allclose(totals[:,0].mean(),((z[:,ij]==np.asarray([r.outcome for r in rows])[ij]).all(-1)).mean())
                report[m]=a
                combined[m]=totals
                raw.append((m,b,checksum(z.tolist())))
                if not dummy:
                    print(b,m,round(100*a["paired"]["decision"],3),round(100*a["paired"]["f"],3),flush=True)
            if not dummy:
                from . import sharc_calibration as ca, sharc_tables as st
                f=st.Features.build(b,part)
                solutions=read(ca.WEIGHTS)
                z,_=ca.readset(f,solutions["params"][str(b)],ca.folds(rows) if part=="dev" else None)
                source=read(ca.path(part))
                for key in ("related/marginal","pseudo/marginal"):
                    assert checksum(z[key].tolist())==source["labels"][str(b)+"/"+key]
                    item,_=summarize(rows,z[key],full,ij)
                    report[key]=item
                    raw.append((key,b,checksum(z[key].tolist())))
            for m in CONTROLS:
                tests_choice[f"{b}/{m}"]=((combined["coupled"]-combined[m])[:,2],pi)
        output[str(b)]=dict(draft=stats_w,actions=report,cost=work)
    info=dict(part=part,n=len(rows),pairs=len(ij),questions=inference(tests_words),
              choice=inference(tests_choice) if with_decisions else None,arms=output,policies=raw)
    return info


def test():
    assert compare(tokens("No, NOT here!"),tokens("NO not HERe"))==(1.,1.)
    assert compare(tokens("a a b"),tokens("A b b"))==(0.,2./3.)
    assert compare((),tokens("Did you?"))==(0.,0.)
    x=compute("dev",dummy=True)
    assert x["n"]==2270 and x["pairs"]==91
    assert len(x["questions"]["contrasts"])==8 and len(x["choice"]["contrasts"])==6
    assert set(x["arms"])=={"4","8"}
    print("Validated",x["pairs"],x["arms"]["4"]["draft"]["labels"],flush=True)


def report(part,stage):
    final=stage=="gated"
    out=compute(part,with_decisions=final)
    from .ask_plan import verify, test_entry
    digest=verify() if part=="dev" else test_entry()
    obj=dict(data=out,plan=digest)
    commit(design.ROOT/"result"/f"{stage}-{part}.json",obj)
    print("Score",part,stage,checksum(obj))
    for b in d.SIZES:
        print(b,out["arms"][str(b)]["draft"]["writers"]["write"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("check","dev","test"))
    p.add_argument("--stage",choices=("gated","writer"),default="gated")
    a=p.parse_args()
    if a.part=="check":test()
    else:report(a.part,a.stage)
