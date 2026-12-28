"""Assemble balanced interviews without consulting the response policy.

The final holdout gets disjoint writers, seed phrases and markup templates.
Near-duplicates refer to the content fields and report, excluding the visible
questionnaire syntax. Use audit(), never predictions, to count available text.
"""
import hashlib
import itertools
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from .infer import OUT,key
from .audit_more import normal, singles, inspect_events
from .curate import norm
from .review import A, source
from .second import TRAIN, DEV, TEST, four, check

RESULTS = OUT/'second'
QUEUE = [('fit',320),('screen',256),('confirm',768),('dev',192)]
NTEST=1024
READERS = {'q14':('32','oss'), 'q32':('14','oss'),'oss':('32','14')}
SENSITIVE = re.compile(r'\b(?:clinic\w*|health\w*|medic\w*|illness|prescri\w*|patient\w*|drugs?|injur\w*|emergency|allerg\w*|pill\w*|weapon\w*|rifle\w*|guns?|bomb\w*|poison\w*|shoot\w*|killing|ailment\w*|disease\w*|surgery|cancer|police|fire|hazard\w*|danger\w*|evacua\w*|flammable|gas leak|confidential|birthdate|password|security code|credit card)\b',re.I)
PALETTE = set(TRAIN+DEV+TEST+['orange','teal','black','indigo','crimson','lavender','lime','beige'])
BADS = {'names','item','another','unknown','name','object','people','persons','first object','second object'}
VERBS = set('check find confirm identify locate verify see learn read compare determine discover note know spot ascertain tell get look'.split())


def agrees(r):
    expected=('BLUE' if r.get('reverse') else 'RED') if 'reverse' in r else 'PASS'
    return r['finish']=='stop' and bool(re.search(r'\b'+expected+r'\W*$',r['text'],re.I))


def votes(part, author, provisional=False):
    present=[]
    for model in READERS[author]:
        path=A/f'judge{model}-{part}.jsonl'
        if not path.is_file():
            if provisional:continue
            raise FileNotFoundError(path)
        seen={}
        for r in map(json.loads,open(path)):
            assert r['id'] not in seen, (part,r['id'])
            seen[r['id']]=agrees(r)
        present.append({i for i,s in seen.items() if s})
    if not present and provisional:return None
    return set.intersection(*present)


def sanitize(fields):
    c,x,p,y,q=[re.sub(r'\s+',' ',s.strip().lower().replace('’',"'")) for s in fields]
    z=' '.join((c,x,p,y,q))
    if not c.startswith(('the ','a ','an ')) or not (x.startswith('the ') and y.startswith('the ')):return None
    if not all(re.fullmatch(r"[a-z][a-z '-]*[a-z]",s) and 1<len(s.split())<=10 and norm(s) and norm(s) not in BADS for s in (c,x,p,y,q)):return None
    if norm(x)==norm(y) or norm(p)==norm(q) or x in y or y in x:return None
    if SENSITIVE.search(z) or set(normal(z).split()) & PALETTE:return None
    if any(s.split()[0] not in VERBS for s in (p,q)):return None
    if any(y in s or x in s for s in [p,q]):return None
    if any(s in z for s in ('seat number',' to the the ',' the the ','a place connected',' i was at ','the the ','example','xxx','tbd','foo bar')):return None
    if re.search(r'\b(he|she|we|him|his|their|her|you|your|im|they)\b',z):return None
    return [c,x,p,y,q]


def usable_events(part,author,provisional=False):
    allowed=votes(part,author,provisional)
    for d in inspect_events(part):
        if allowed is not None and d['id'] not in allowed: continue
        f=sanitize(d['fields'])
        if f: yield dict(id=d['id'],fields=f,writer=author,part=part)


# For these predicates, evidence has to name an act of looking, returning
# to something, or checking. "I returned the red one" is not such an act.
VISIT = re.compile(r'\b(?:double[- ]?check\w*|re-?check\w*|check\w*|look\w*|saw|glanc\w*|revisit\w*|view\w*|back (?:to|at|and|for|over)|return\w* to|return (?:visit|was)|went over|review\w*|inspected|second time|twice)\b',re.I)
REJECT = re.compile(r"\b(?:speaker|interview\w*|told me to|asked|asked me to|rephr\w+|quote\w*|colou?rs?|separate item|markings?|task|paraphras\w*|instruction\w*|clarify|helpful|marker|again again|return\w* (?:it|the|that) (?:red|blue)|wording|returned (?:it|the)(?:\b(?!\s+visit))|turn(?:ed)? in|gave back|brought back|first thing|second thing|first (?:one|item)|second (?:one|item))\b",re.I)
EXTRA = re.compile(r"\b(?:blue|red)\s+(?!(?:one|first|second|object|item|thing|earlier|later|again|twice|once|only|instead|or|and|but|rather|after|back|while|because|just|is|was|for|the|to|as|by|since|before|really|did|had|would|when|myself|this|that|at|with|so|though|then|in|there|right|on|not|a|actually|got|more|never|you|we|I|not|which|whereas|isn|can|wasn|no|turned|gave|last|without|exactly|it|happened|ended|unlike|was|didn|yet|even|alone|still|got|only|itself|came|from|each|received|noted|got|there|next|belongs|finally|really|also|once|too|several|makes|afterward|only|at|one|ones)\b)[a-z]+",re.I)
INDICATORS = (r'\b(twice|two|double\w*|second|another)\b',r'\b(colleague\w*|friend\w*|workmate\w*|partner\w*|coworker\w*|co-worker\w*|teammate\w*)\b',r'\b(plan\w*|mean\w*|intend\w*|consider\w*|wanted|going|thought|idea|gonna|supposed|would)\b',r'\b(wrong|misspok\w*|mistak\w*|error|incorrect\w*|confus\w*|mix\w*|meant|said|retract\w*|take back|told|withdraw\w*)\b',r'\b(note\w*|wrote|record\w*|account\w*)\b',r'\b(imagin\w*|pictur\w*|mind|thought|dream\w*|head|pretend\w*)\b',r'\b(companion\w*|friend\w*|partner\w*|they|other person|someone else|colleague\w*)\b',r'\b(you|your|youre)\b')


def filter_voice(r):
    text=r['text'].strip()
    t=text.lower().replace('’',"'")
    if not 11<=len(t.split())<=42 or SENSITIVE.search(t) or REJECT.search(t):return False
    if re.search(r'\b(?:pause|hesitation|aside|tone|chuckles)\b[.!:]|\b(?:the|a) note i (?:returned|went|came|gave|brought)\b',t):return False
    if not VISIT.search(t) or EXTRA.search(t) or not re.search(INDICATORS[r['kind']],t):return False
    if (set(normal(t).split()) & PALETTE)-{'red','blue'}:return False
    if not re.match('[a-z]',t) or t[-1] in ',-—:;' or '...' in text:return False
    if re.search(r"\b(?:red|blue)(?:'s|s|-)\b",t):return False
    return True


def usable_voices(part,author,provisional=False):
    allowed=votes(part,author,provisional)
    for r in singles(part):
        if allowed is not None and r['id'] not in allowed:continue
        if not filter_voice(r): continue
        r['first']=re.search(r'\b(red|blue)\b',r['text'],re.I)[1].lower()
        yield r


def grams(text,n):
    w=normal(text).split()
    return set(zip(*(w[k:] for k in range(n))))


class Similarity:
    """Exact inverted-index Jaccard filter. Empty strings never pass."""
    def __init__(self):
        self.by=defaultdict(list)
        self.size=[]

    def close(self,x,threshold):
        if not x:return True
        tally=Counter(j for t in x for j in self.by.get(t,[]))
        return any(common>=threshold*(len(x)+self.size[j]-common) for j,common in tally.items())

    def add(self,x):
        for t in x:self.by[t].append(len(self.size))
        self.size.append(len(x))


def eventgrams(fields):
    return set(w for s in fields for w in norm(s).split() if w not in VERBS)


def content(r):
    return grams(r['text'].replace('’',"'"),3)


def signatures(r):
    c,x,p,y,q=map(norm,r['fields'])
    return (('id',r['id']),('c',c),('xy',*sorted([x,y])),('pq',*sorted([p,q])))


def select_events(pool,prior=None):
    seen=set()
    idx=Similarity()
    for r in prior or ():
        seen.update(signatures(r))
        idx.add(eventgrams(r['fields']))
    for line in open('drsi/grounded/scenes.tsv'):
        if not line.strip():continue
        z=line.strip().split('\t')
        seen.add(('c',norm(z[1])))
    for r in sorted(pool,key=lambda z:key('eventorder',z['id'])):
        sig=signatures(r)
        g=eventgrams(r['fields'])
        if seen.intersection(sig) or idx.close(g,.65): continue
        seen.update(sig)
        idx.add(g)
        yield r


def pool_stats():
    for part,a in [('q14-events','q14'),('q32-events','q32'),('sites','oss'),('sites2','oss')]:
        if not (A/(part+'.jsonl')).exists():continue
        e=list(usable_events(part,a,True))
        print(part,len(e),len(list(select_events(e))))
    for part,a in [('q14','q14'),('aux14','q14'),('rev14','q14'),('q32','q32'),('forward','oss'),('revoss','oss'),('oss','oss')]:
        if not (A/(part+'-clauses.jsonl')).exists(): continue
        u=list(usable_voices(part+'-clauses',a,True))
        print(part,len(u),[sum(t['kind']==k for t in u) for k in range(8)])


if __name__=='__main__':pool_stats()
