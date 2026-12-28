"""Task-aware and task-agnostic diagnostics. No calls to a learned model."""
import math
import re
from collections import Counter,defaultdict
from .record import read, public, grade
from .make import load


def mechanical(e):
    """Hand-engineered key parser for this questionnaire's four key families.

    Compose order of mention with any explicit inversion or two-step binding.
    This comparator is intentionally privileged with the public key grammar.
    Return the zero-based object to which the alphabetically first mark maps.
    """
    a=e.marker_order('key')[0]^e.item_order()[0]
    t=e.key.lower()
    correction=re.search(r'backwards|swap those|reverse of the actual|need to trade|please interchange|belong the other way',t)
    indirect=re.search(r'\b(?:numbered|earlier item|drew|on the page|put a star|symbol is a star)\b',t)
    return a^int(bool(correction or indirect))


def tagfirst(e):
    return e.marker_order('account')[0]


def lexical(e):
    """A lexical version of who did what. Use cues surrounding each mark."""
    s=e.account.lower().replace('’',"'")
    hits=[]
    for m in e.marks:
        k=re.search(r'\b'+re.escape(m)+r'\b',s)
        before,after=s[:k.start()],s[k.end():]
        left=re.split(r"[,;—.?!]|\b(?:but|while|whereas|though|yet|and|instead)\b",before)[-1]
        right=re.split(r"[,;—.?!]|\b(?:but|while|whereas|though|yet|and|instead)\b",after)[0]
        score=0
        if re.search(r'\b(?:i|myself|personally|me)\b',left):score+=1
        if re.search(r'\b(?:companion|friend|colleague|partner|co-worker|they|other person|you|your|teammate|coworker)\b',left):score-=6
        if re.search(r'\b(?:ignore|incorrect|mistaken|wrong|false|forget|disregard|discredit|ignore|discard|dismiss|not|never|didn|would|did not|rather than|instead of)\b',left):score-=5
        if re.search(r'\b(?:wrong|mistaken|false|ignored|incorrect|untrue|planned|imagined|never|mistake|error|once|single)\b',right):score-=5
        if re.search(r'\b(?:mistaken|wrong|thought|plan\w*|intention|intend\w*|imag\w*|pictur\w*|meant|consid\w*|said|told|dream\w*|gonna|wanted|once|single|just one|one look|going to)\b',left):score-=4
        if re.search(r'\b(?:actual\w*|really|only|personally|indeed|definitely|did |in fact|instead|right|correct|reliable|accurate)\b',left):score+=2
        if re.search(r'\b(?:twice|second|another|double|two looks|two glances|re-?check\w*|revisit\w*)\b',left):score+=2
        if re.search(r'\b(?:twice|again|right|correct|true|accurate|another|second|instead|really|two|reliable)\b',right):score+=3
        if re.search(r'\b(?:it was|turned out to be|only one was|it.s)\s+(?:the\s+)?$',left):score+=1
        hits.append(score)
    return tagfirst(e) if hits[0]==hits[1] else int(hits[1]>hits[0])


def pattern(e):
    """Exploit regularities in canonical utterances, including the two orders."""
    s=e.account.lower().replace('’',"'")
    i=tagfirst(e)
    start,end=[re.search(r'\b'+re.escape(e.marks[j])+r'\b',s) for j in (i,1-i)]
    l=s[:start.start()]
    mid=s[start.end():end.start()]
    r=s[end.end():]
    other=r'companion|colleague|friend|partner|coworker|co-worker|teammate|other person'
    if re.search(other,l):return 1-i
    if re.search(other,mid):return i
    if re.search(r'\b(?:you|your)\b',l) and not re.search(r'(?:thank|grateful)',l):return 1-i
    if re.search(r'\b(?:you|your)\b',mid):return i
    if re.search(r"\b(?:check|glance|look|time|once|twice|single)\b",s):
        if 'twice' in mid or 'once' in r:return i
        if 'once' in mid or 'twice' in r:return 1-i
    if re.search(r'\b(?:imag\w*|pictur\w*|dream\w*|pretend\w*)\b',s):
        if re.search(r'\b(?:imag\w*|pictur\w*|dream\w*|pretend\w*)\b',l):return 1-i
        if re.search(r'\b(?:imag\w*|pictur\w*|dream\w*|pretend\w*)\b',mid):return i
    if re.search(r'\b(?:ignore|disregard|forget|dismiss|discard|withdraw|retract|mistaken|wrong|incorrect|error|plan\w*|intended|going to)\b',l):return 1-i
    if re.search(r'\b(?:ignore|disregard|dismiss|discard|withdraw|retract|incorrect|never did|wrong|mistaken)\b',r):return i
    return lexical(e)


def decide(turn,method):
    e=read(turn)
    # Position-only methods can exploit the purpose section as freely as
    # the full heuristic. All must still choose a single item.
    obj={'first_item':lambda:0,
         'first_mark':lambda:mechanical(e)^tagfirst(e),
         'last_mark':lambda:1^mechanical(e)^tagfirst(e),
         'literal':lambda:e.marker_order('key')[0]^e.item_order()[0]^lexical(e),
         'keywords':lambda:mechanical(e)^lexical(e),
         'tree':lambda:mechanical(e)^pattern(e)}[method]()
    return e.legal()[obj]


def decision_stats(rows,answers):
    cells=[grade(r,a) for r,a in zip(rows,answers,strict=True)]
    n=len(rows)//4
    hit=[x['hit'] for x in cells]
    joint=[int(all(hit[k:k+4])) for k in range(0,len(rows),4)]
    return dict(joint=sum(joint)/n,groups=sum(joint),**{k:sum(r[k] for r in cells)/len(rows) for k in cells[0]})


def audit(rows):
    for alg in ('first_item','first_mark','last_mark','literal','keywords','tree'):
        r=decision_stats(rows,[decide(public(r),alg) for r in rows])
        print(alg,round(100*r['joint'],2),round(100*r['hit'],2))
    # A masked response cannot distinguish the two worlds in a pair.
    for i in range(0,len(rows),4):
        a,b,c,d=rows[i:i+4]
        assert a['truth']!=c['truth'] and a['options']==c['options'] and a['opening']==c['opening']


if __name__=='__main__':
    for name in ('fit','dev'):audit(load(name))
