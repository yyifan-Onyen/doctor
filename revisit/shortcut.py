"""Attempt to falsify the task with order and surface features only."""
from .resolve import partition,public,read
from .intervention import evidence
import re

def mention_order(r):
    tags,mapping,body=partition(r)
    # Resolve the two referents with the same local link rule as the public-text pipeline.
    items=tags or r['items']
    spans=sorted((m.start(),m.end(),j) for j,n in enumerate(items) for m in re.finditer(r'(?<!\w)'+re.escape(n)+r'(?!\w)',body,re.I))
    return body.lower(),spans
def heuristic(r):
    s,spans=mention_order(r)
    if not spans:return 0
    # A single remaining referent often appears as a distractor after
    # exclusion or assignment to another speaker. This is a shortcut test.
    if len(set(t[2] for t in spans))==1: return 1-spans[0][2]
    first,last=spans[0],spans[-1]
    if re.search(r"\b(?:not|unlike|rather than|instead of|ignore|disregard|only|once|single|never|just)\b",s[first[1]:last[1]]):
        if re.search(r"\b(?:not|unlike|rather than|instead of|ignore|disregard)\b",s[first[1]:last[0]]):return first[2]
    if re.search(r"\b(?:once|single|never|didn't|did not|would|going to|said|intended|first thought|take that back|sorry|meant)\b",s[:last[0]]):return last[2]
    return first[2]
def diagnose(data):
    for fn in (heuristic,):
        ok=[fn(public(r))==r['world'] for r in data]
        gr=[all(ok[k:k+4]) for k in range(0,len(ok),4)]
        print(fn.__name__,len(data),sum(ok)/len(ok),sum(gr)/len(gr),[sum(gr[j::8]) for j in range(8)])
if __name__=='__main__':
    for name in ['fit','dev']: diagnose(read(name))
