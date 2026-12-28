"""Freeze interviews from independently screened source and utterance pools."""
import argparse
import hashlib
import itertools
import json
import re
from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path
from .assembly import (
    RESULTS, QUEUE, NTEST, A, Similarity, content, select_events,
    usable_events, usable_voices, normal, key, four, check,
)

SEEN = (('q14-clauses','q14'),('aux14-clauses','q14'),('q32-clauses','q32'),('rev14-clauses','q14'),('reverse32-clauses','q32'))
HELD = (('forward-clauses','oss'),('revoss-clauses','oss'),('reverseoss-clauses','oss'),('primaryoss-clauses','oss'))
PREFERRED = ('red','red','blue','blue','red','red','red','blue')
SPLITS = QUEUE+[('test',NTEST)]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path,data):
    blob=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in data).encode()
    if path.exists(): assert path.read_bytes()==blob, path
    else:
        tmp=path.with_suffix('.part')
        tmp.write_bytes(blob)
        tmp.rename(path)
    return digest(blob)


def preference(item):
    s=item['text'].lower()
    filler=sum(t in s for t in ('thanks','thank you','haha','grateful','help','untangl','embarrass','confusion','sorry','remember','laugh','pause','let me','somehow','sort of','maybe','probably','i think','guess','if that','i believe'))
    filler+=int(bool(re.search(r"\b(?:you|just like|both|finally|had to|apparently|seemed|twice again|so much|feel|felt|seems|gotta|exactly|honestly|certainly|definitely|really really|close look|mistakenly|initially|originally|unfortunately|throughout|obviously|stare\w*|angry|strange|deep|hope|nervous|satisfied|nothing else|unlike|wonder|choice|why|though|kind of|sort of|all along|somewhat)\b",s)))
    filler+=int(len(s.split())>26)+int(s.count('.')>2)+int(bool(re.search(r'\s[\-—–]\s|[;:]',s)))
    punctuation=sum(s.count(c) for c in "!?—–")
    return (filler, int(punctuation>1),abs(len(s.split())-20)//6,key('preference',item['id']))


def sources():
    train=list(usable_events('q14-events','q14'))
    chosen=list(select_events(train))
    take=sum(n for name,n in QUEUE)
    assert len(chosen)>=take,len(chosen)
    chosen=chosen[:take]
    shift=list(usable_events('sites','oss'))+list(usable_events('sites2','oss'))
    extra=list(select_events(shift,chosen))
    assert len(extra)>=NTEST,len(extra)
    return chosen+extra[:NTEST]


@lru_cache(maxsize=12)
def approved_direct(part,writer):
    extraneous=re.compile(r"\b(?:marks?|marking\w*|unname\w*|named|unlabel\w*|label\w*|edit\w*|explain\w*|reason\w*|different (?:items?|things?)|separate|revealing|sentence|details?|embarrass\w*|identif\w*|referr\w*|wording|conflict\w*|evidence|highlight\w*|purpose|description|because|choose|selected|recorded|statement|purposefully|anything else|reference|refers?|no other|mentioning names)\b",re.I)
    return tuple(d for d in usable_voices(part,writer) if not extraneous.search(d['text']))


def voicebank(parts,archive,used):
    bank=defaultdict(list)
    seen=set()
    for part,writer in parts:
        for d in approved_direct(part,writer):
            tokens=normal(d['text'].replace('’',"'")).split()
            if not all(tokens.count(t)==1 for t in ('red','blue')):continue
            # Explicitly prohibit reuse even between ablations of the corpus.
            fingerprint=normal(d['text'])
            if d['id'] in used or fingerprint in seen:continue
            if archive.close(content(d),.57): continue
            if part in ('q14-clauses','aux14-clauses','q32-clauses','forward-clauses','primaryoss-clauses') and d['first']!=PREFERRED[d['kind']]:continue
            if part in ('rev14-clauses','revoss-clauses','reverse32-clauses','reverseoss-clauses') and d['first']==PREFERRED[d['kind']]: continue
            seen.add(fingerprint)
            bank[d['kind'],d['first']].append(d | dict(writer=writer))
    for k in bank: bank[k].sort(key=preference,reverse=True)
    return bank


def nth(i):
    # Eight meanings in equal counts every 64 episodes. Full interaction
    # of meanings, key challenge and purpose availability every 128.
    return (i//16+i%4+2*(i//4%4))%8


def verify(data):
    check(data)
    groups=data[::4]
    assert len({r['source'] for r in groups})==len(groups)
    assert len({r['voice'] for i,r in enumerate(data) if i%4<2})==len(groups)*2
    for name,n in [('level',4),('status',4),('kind',8)]:
        counts=Counter(r[name] for r in groups)
        assert len(counts)==n and max(counts.values())==min(counts.values()),counts
    for i in range(0,len(data),4):
        a,b,c,d=data[i:i+4]
        pieces=lambda z: {s.split('. ',1)[0]:s.split('. ',1)[1] for s in z['response'].splitlines()}
        for v,w in ((a,c),(b,d)):
            # Exactly one passage is intervened on. Never touch purpose evidence.
            x,y=pieces(v),pieces(w)
            assert x.get('First looks')==y.get('First looks')
            assert (x['Key']==y['Key'])!=(x['Account']==y['Account'])
            assert v['voice']==w['voice']
        assert a['voice']!=b['voice']
        assert (a['truth']%2,c['truth']%2)==(0,1)


def load(split,folder=RESULTS):
    raw=(folder/f'{split}.jsonl').read_bytes()
    manifest=json.loads((folder/'manifest.json').read_bytes())
    assert manifest[split]['rows']==digest(raw)
    return list(map(json.loads,raw.splitlines()))


if __name__=='__main__':
    from .corpus import assemble
    print(assemble())
