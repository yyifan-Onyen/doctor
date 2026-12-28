"""Split a two-link key by literal anchors, name the slots per sentence,
and compose the two signed answers. The rule has no template or source ID.
"""
from collections import Counter
from dataclasses import dataclass
import math
import re

from . import link_reader as base, policy
from .record import passages

VIEWS=("index","contrast","rename")
ARMS=("single","twice","vote","parallel","checked","atomic","hybrid","known")
CANON=(("the card","the slip"),("star","ring"),("red","blue"))
IGNORE=base.FUNCTION | set(
    "one other my both that then these item object symbol shape colour color "
    "label two one marked coloured colored used chose".split())
UNSAFE=re.compile(r"\b(no|never|not|except|without|wrong|ruled|opposite|neither|rather|instead|but)\b|n['’]t\b")


def positions(text,pair):
    if len(pair)!=2:
        return None
    spans=[list(re.finditer(r"(?<!\w)"+re.escape(x)+r"(?!\w)",text,re.I)) for x in pair]
    if not all(len(q)==1 for q in spans):
        return None
    return [q[0].start() for q in spans]


@dataclass(frozen=True)
class Atom:
    question:policy.Query
    alternate:bool
    simple:bool
    orientation:int


def atom(text,left,right,i):
    text=text.lower()
    x,y=positions(text,left),positions(text,right)
    if x is None or y is None or len(set(x+y))!=4:
        return None
    # Endpoint ranks are evaluated separately on both sides of this edge.
    a,b=int(x[0]>x[1]),int(y[0]>y[1])
    swap=a^b
    renamed=policy.replace(text,left[::1-2*a]+right[::1-2*b],CANON[i]+CANON[i+1])
    l,r=CANON[i:i+2]
    q=("Each of two things has its own distinct label, one label per thing. "
        "Read this sentence as the speaker intended. If a proposed match was "
        "discarded, use the actual match.\nSpeaker record:\n"+renamed+
        f".\nWhich label goes with {l[0]}?\nA. {r[0]}\nB. {r[1]}\n"
        "Choose A or B. Give only the letter.")
    # For parallel clauses, one mention of each type occurs per clause.
    sequence="".join("x" if p in x else "y" for p in sorted(x+y))
    alternate=sequence in ("xyxy","yxyx")
    simple=alternate and not UNSAFE.search(renamed)
    return Atom(policy.Query(q,1-2*swap),alternate,simple,swap)


def parse(e,declared=None):
    s=e.key.lower().rstrip(".")
    nodes=s.split(". ")
    if len(nodes)!=2:
        return ()
    if positions(nodes[0],e.items) is None:
        nodes.reverse()
    if positions(nodes[0],e.items) is None or positions(nodes[1],e.marks) is None:
        return ()
    if declared is None:
        words=[Counter(re.findall(r"\b[a-z]+\b",policy.replace(txt,pair,("",""))))
               for txt,pair in zip(nodes,(e.items,e.marks),strict=True)]
        joint=(set(words[0])&set(words[1]))-IGNORE
        declared=tuple(sorted(x for x in joint if all(v[x]==1 for v in words)))
    if len(declared)!=2:
        return ()
    edges=(atom(nodes[0],e.items,declared,0),atom(nodes[1],declared,e.marks,1))
    return edges if all(edges) else ()


@dataclass(frozen=True)
class Readings:
    whole:tuple
    edges:tuple
    supplied:tuple

    def requests(self):
        return {q.text for q in self.whole}|{e.question.text for e in self.edges+self.supplied}

    def predictions(self,scores):
        def sign(q):
            return q.value(scores[q.text])
        u=[sign(q) for q in self.whole]
        single=int(u[0]<0)
        twice=int((math.fsum(u[:2]) or u[0])<0)
        vote=int((math.fsum(u) or u[0])<0)
        result={"single":(single,1),"twice":(twice,2),"vote":(vote,3)}
        def combine(edges):
            a,b=edges
            return int(sign(a.question)<0)^int(sign(b.question)<0)
        assert len(self.supplied)==2
        result["known"]=(combine(self.supplied),2)
        if not self.edges:
            result.update(dict.fromkeys(("parallel","checked","atomic","hybrid"),(twice,2)))
        else:
            p,q=self.edges
            orient=p.orientation^q.orientation
            predicted=combine(self.edges)
            result.update(parallel=(orient,0),
                          checked=(orient,0) if p.simple and q.simple else (twice,2),
                          atomic=(predicted,2),hybrid=(orient,0) if p.simple and q.simple else (predicted,2))
        assert set(result)==set(ARMS)
        return result


def inspect(t,pair):
    e=passages(t.opening,t.response)
    return Readings(tuple(policy.query(t,"key",v) for v in VIEWS),
                    parse(e),parse(e,pair))

