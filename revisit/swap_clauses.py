"""Factor a first-person reference into two records and one description.

Each API call gets one public account, never the kind, source or action set.
If there is no independent reference we abstain from this extra reading.
Keep the text of the description and both clauses for every accepted parse.
"""
import re
from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Optional

from .swap_state import canon, prompt

MARKS = ("red","blue")
FAMILY = ("notes","match","tags","check")
CLAIM = re.compile(r"\b(?:the (?:one|item|thing|object|entry|record)|whichever|what I)\b",re.I)
VISIT = re.compile(r"\b(?:return\w*|went back|came back|go back|going back|revisit\w*|look\w*|check\w*|twice|again|second time|glanc\w*|review\w*|saw)\b",re.I)
SPLIT = re.compile(r"\s+(?:and|but|then|while|whereas|later|before|after)\s+|[,;:—]\s*",re.I)
FORBID = re.compile(r"\b(?:minutes|seconds|secs|hours)\b|\d+[:.]\d\d\b",re.I)


def render(text,mark,replacement):
    pat=r"\b"+re.escape(mark)+r"\b"
    assert len(re.findall(pat,text,re.I))==1
    return re.sub(pat,replacement,text,flags=re.I)


@dataclass(frozen=True)
class Decomposition:
    evidence: tuple
    mention: str
    records: str
    joined: bool

    def names(self,rev):
        out=self.records
        for key,name in zip(MARKS, ("item A", "item B")[::1-2*rev],strict=True):
            out=render(out,key,name)
        return out

    def question(self,key,rev):
        assert key in FAMILY and rev in (0,1)
        a,b=self.evidence[::1-2*rev]
        if key=="notes":
            return (f"Two records from the first visit\nA. {a}\nB. {b}\n\n"
                    f'Description of my choice\n"{self.mention}"\n\n'
                    "Which record describes the item I chose? Answer A or B only.")
        if key=="match":
            return (f'Which option matches this description?\n"{self.mention}"\n'
                    f"A. {a}\nB. {b}\nThe options name different items. "
                    "Match the conditions at the original visit. Respond with a single letter.")
        if key=="tags":
            return (f"Record of the first visit\n{self.names(rev)}\n\n"
                    f'Target\n"{self.mention}"\n\n'
                    "Which item fits the target description? Give just A or B.")
        return (f"Two different items\n{self.names(rev)}\n\n"
                f'I later said, "{self.mention}"\n\n'
                "Is item A the one I am describing? Answer A for yes or B for no. Give just the letter.")


def fragments(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+",text) if s.strip()]


def addresses(s):
    return [m.start() for m in re.finditer(r"\b(?:red|blue)\b",s,flags=re.I)]


@lru_cache(maxsize=16384)
def decompose(text) -> Optional[Decomposition]:
    if FORBID.search(text):
        return None
    chunks=fragments(text)
    locations=[j for j,s in enumerate(chunks) for m in addresses(s)]
    if len(locations)!=2:
        return None
    i,j=locations
    outside=[s for k,s in enumerate(chunks) if k not in (i,j)]
    targets=[s for s in outside if (m:=CLAIM.search(s)) and VISIT.search(s[:m.start()])
             and len(s[m.end():].split()) >= 2]
    if not targets:
        return None
    if i!=j:
        p,q=chunks[i],chunks[j]
        records=p+" "+q
    else:
        records=chunks[i]
        a,b=addresses(records)
        candidates=[m for m in SPLIT.finditer(records) if a<m.start()<b]
        if not candidates:
            return None
        # Keep the last coordinator before the second marker; this
        # handles a comma followed by a connective as one boundary.
        cut=candidates[-1]
        p,q=records[:cut.start()].strip(),records[cut.end():].strip()
    if not re.search(r"\bred\b",p,re.I) or not re.search(r"\bblue\b",q,re.I):
        return None
    left=render(p,"red","the item").strip(" ,.;:—")
    right=render(q,"blue","the item").strip(" ,.;:—")
    if min(len(left.split()),len(right.split()))<3 or left.lower()==right.lower():
        return None
    return Decomposition((left,right),targets[0],records,i==j)


def form(turn):
    return decompose(canon(turn))


def pair(turn,style):
    d=form(turn)
    return None if d is None else tuple(prompt(d.question(style,rev)) for rev in (0,1))


def audit(part):
    from . import swap_state as st
    from .engine import checksum
    from .record import public
    from collections import Counter
    assert part in st.OPEN
    rows=st.corpus(part)
    tuples=[form(public(t)) for t in rows]
    assert all(tuples[i:i+2]==tuples[i+2:i+4] for i in range(0,len(rows),4))
    print(part, "account parses",sum(x is not None for x in tuples),"out of",len(tuples),
          "joined",sum(x is not None and x.joined for x in tuples),
          Counter(t["kind"] for t,d in zip(rows,tuples) if d))
    print(len({x for x in tuples if x}),checksum([None if x is None else asdict(x) for x in tuples]))
    for style in FAMILY:
        for d in set(tuples)-{None}:
            assert d.question(style,0)!=d.question(style,1)


if __name__=="__main__":
    for part in ("fit","screen","confirm","dev"):
        audit(part)
