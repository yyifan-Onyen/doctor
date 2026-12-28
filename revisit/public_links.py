"""Audit which relations survive deleting all source labels and shuffling.

The training-only replay has a separate counter. Do not substitute it for the
costs of any of the original runs. None of these functions is used by a policy.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product
import random

from .engine import RUN, checksum, identity
from .fusion import localize
from .make import load
from .policy import ORIGIN, changes, read_columns, render
from .record import grade, public, read
from .search import SEEDS, SIZES, Outcomes, flat, learn, one_shot
from .seal import commit, read as logged

TRAIN=("fit","screen","confirm")
ROOT=RUN/"public-links"


@dataclass(frozen=True)
class Cluster:
    source:tuple
    opposite:object
    restatement:object

    def contrast(self,t):
        assert t in self.source
        return int(t!=self.source[0] and self.restatement!=self.source[0])


def name(t):
    return checksum(asdict(t))


def match(a,b):
    u,v=read(a),read(b)
    x,y=localize(a.opening,a.response),localize(b.opening,b.response)
    unchanged=(u.key==v.key,u.account==v.account)
    opposite=sum(unchanged)==1
    same=not any(unchanged) and x.key_flip==y.key_flip and x.who_flip!=y.who_flip
    return opposite,same


def cluster(texts):
    groups=defaultdict(list)
    for t in texts:
        groups[t.opening].append(t)
    out={}
    for g in groups.values():
        assert len(set(g))==len(g)==4
        group=tuple(sorted(g,key=name))
        for a in group:
            v=[(b,match(a,b)) for b in group if a!=b]
            opposite,=[b for b,c in v if c[0]]
            same,=[b for b,c in v if c[1]]
            assert opposite!=same
            out[a]=Cluster(group,opposite,same)
    assert all(out[x.opposite].opposite==t and out[x.restatement].restatement==t for t,x in out.items())
    return out


def reconstruct(split):
    data=load(split)
    turns=list(map(public,data))
    public_pool=turns.copy()
    random.Random(8142).shuffle(public_pool)
    links=cluster(public_pool)
    assert links==cluster(list(reversed(public_pool)))
    assert len(turns)==len(links)
    # Reference relationships are used only AFTER the reconstruction.
    idx={t:k for k,t in enumerate(turns)}
    for t,q in links.items():
        r=data[idx[t]]
        assert all(data[idx[p]]["source"]==r["source"] for p in q.source)
        o,s=[data[idx[p]] for p in (q.opposite,q.restatement)]
        assert o["variant"]==r["variant"] and o["world"]!=r["world"]
        assert s["variant"]!=r["variant"] and s["world"]==r["world"]
        assert q.contrast(t)==(data[idx[q.source[0]]]["world"]^r["world"])
    names={name(t):[name(q.opposite),name(q.restatement)] for t,q in links.items()}
    summary=dict(n=len(links),groups=len(set(a.opening for a in links)),opposite=len(links)//2,
                 restated=len(links)//2,stamp=checksum(names))
    print(split,summary,flush=True)
    return summary,links


def interface(split):
    # The only function with access to a training reward in the replay.
    assert split in TRAIN
    bank={public(r):r for r in load(split)}

    def issue(t,move):
        return grade(bank[t],move)["hit"]

    return list(bank),issue


class Replay:
    """An independent evaluation provider for the unchanged search."""
    kind="evidence"
    origin=ORIGIN

    def __init__(self,b,cache,links,units):
        assert units in ("turn","wording","source")
        self.b=b
        self.cache=cache
        self.links=links
        self.units=units
        self.orient={}
        self.bills=Counter()
        self.tape=[]

    def edits(self,cfg):
        return changes(cfg)

    def block(self,t,q):
        if self.units=="turn":
            return (t,)
        if self.units=="wording":
            return tuple(sorted((t,q.opposite),key=name))
        return q.source

    def evaluate(self,split,groups,cfg):
        turns,score,views=self.cache[split]
        links=self.links[split]
        hits=[]
        harms=[]
        # Select an anchor by a digest of the public turn. The host, not
        # the decision about which reward to request, controls visit order.
        for g in groups:
            rows=[turns[i] for i in flat([g])]
            assert set(links[rows[0]].source)==set(rows)
            proposal={t:render(t,views[t],cfg) for t in rows}
            for t in rows:
                e=read(t)
                q=links[t]
                unit=self.block(t,q)
                if unit not in self.orient:
                    a=unit[0]
                    i=read(a).legal().index(proposal[a])
                    ok=score(a,proposal[a])
                    self.orient[unit]=i^(1-ok)
                    self.bills[split]+=1
                    self.tape.append((name(a),proposal[a],ok))
                if self.units=="source":
                    flip=q.contrast(t)
                else:
                    flip=int(t!=unit[0])
                correct=self.orient[unit]^flip
                ok=int(e.legal()[correct]==proposal[t])
                hits.append(ok)
                harms.append(int(not ok and e.actions[proposal[t]]>=2))
        return Outcomes(hits,harms)


def replay(b,links):
    x={}
    for s in TRAIN:
        turns,oracle=interface(s)
        vals=read_columns(b,turns,s)
        x[s]=(turns,oracle,dict(zip(turns,vals,strict=True)))
    records={}
    for t,paired in [*product(SEEDS,(True,False)),(None,True)]:
        mode="paired" if paired else "hidden"
        tag=f"evidence-{mode}-{t}" if t else "single"
        expect=logged(RUN/"search"/str(b)/(tag+".json"))
        row=dict(original=expect["feedback"],requests=len(expect["ledger"]),replay={})
        for u in ("turn","wording","source"):
            study=Replay(b,x,links,u)
            out=learn(study,t,paired) if t else one_shot(study)
            assert checksum(out)==checksum(expect)
            assert len(study.tape)==len(study.orient)==sum(study.bills.values())
            row["replay"][u]=dict(per_split=dict(study.bills),cost=len(study.orient),log=checksum(study.tape))
        a,c,d=[z["cost"] for z in row["replay"].values()]
        assert a==2*c==4*d and d<=1344
        row["stamp"]=checksum(expect)
        records[tag]=row
        print(b,tag,row["original"],a,c,d,row["requests"],flush=True)
    return records


def run():
    partitions={}
    links={}
    for s in (*TRAIN,"dev","test"):
        table,graph=reconstruct(s)
        partitions[s]=table
        if s in TRAIN:
            links[s]=graph
    basis={p:identity("revisit/"+p+".py") for p in ("public_links","record","search","policy","make","fusion")}
    commit(ROOT/"groups.json",dict(partitions=partitions,program=basis))
    for b in SIZES:
        commit(ROOT/f"replay-{b}.json",dict(runs=replay(b,links),program=basis))


if __name__=="__main__":
    run()
