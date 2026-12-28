"""Create crossed pairs of same-verb purposes for a development diagnostic.

A pair shares the shorn question, alternatives, and reply frame. Neither
the order of words indicating the occasion nor the candidate purpose is
associated with a unique answer. Pairing never uses reader outputs.
"""
from fractions import Fraction
from itertools import combinations
import re

from . import motive_frames, motive_text as text, seal
from .engine import checksum,identity
from .infer import key

ROOT=text.ROOT/"paired"
STOP=frozenset("a an the what of for from to at by in on with and or s find check learn read".split())


def contents(s):
    return frozenset(re.findall("[a-z]+",s.lower()))-STOP


def match(r,s):
    a,b=contents(r["goal"]),contents(s["goal"])
    return Fraction(len(a & b),max(1,len(a|b)))


def bank():
    original=seal.read(text.ROOT/"corpus.json")
    ordered=sorted(original["rows"],key=lambda r:(key("verbs",r["source"]),r["source"]))
    distinct={}
    for r in ordered:
        distinct.setdefault(r["goal"],r)
    rows=list(distinct.values())
    edges=[]
    for i,j in combinations(range(len(rows)),2):
        a,b=rows[i],rows[j]
        if a["goal"].split()[0]==b["goal"].split()[0]:
            edges.append((-match(a,b),key("breaking",i,j),i,j))
    pairs=[]
    taken=set()
    for _,__,i,j in sorted(edges):
        if i not in taken and j not in taken:
            pairs.append((i,j))
            taken.update((i,j))
    pairs.sort(key=lambda z:(key("unknown-occasion",z),z))
    out=[]
    overlap=[]
    for h,(i,j) in enumerate(pairs):
        frame=motive_frames.FRAMES[h%len(motive_frames.FRAMES)]
        overlap.append(float(match(rows[i],rows[j])))
        for u,v in [(i,j),(j,i)]:
            a,b=rows[u],rows[v]
            rec=dict(a,item="it",frame=frame,foil=b["goal"])
            assert rec["edited"] and len(list(text.variants(rec)))==8
            assert a["alternative"]!=b["alternative"]
            out.append(rec)
        cases=[e for r in out[-2:] for e in text.variants(r)]
        assert len({(e["question"],e["answer"],e["candidate"]) for e in cases})==16
        assert len({e["question"] for e in cases})==1
        assert {e["candidate"] for e in cases if e["correct"]}=={rows[i]["goal"],rows[j]["goal"]}
    assert len({r["source"] for r in out})==len(out)==86
    exc=sorted({r["source"] for r in ordered}-{r["source"] for r in out})
    return dict(rows=out,excluded=exc,overlap=overlap,source=checksum(original),code=identity(__file__),
                frames=identity(motive_frames.__file__),verbalizer=identity(text.__file__))


if __name__=="__main__":
    d=bank()
    seal.commit(ROOT/"corpus.json",d)
    print("Pairs",len(d["rows"])//2,"shared content",sum(v>0 for v in d["overlap"]),
          "excluded",d["excluded"],checksum(d))
