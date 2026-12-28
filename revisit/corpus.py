"""Produce the formal mixed corpus and its construction audit in one pass."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
import re
from pathlib import Path
from .assembly import A,RESULTS,QUEUE,NTEST,Similarity,content,key,normal,votes,four
from .make import SEEN, HELD, digest, save, preference, sources, voicebank, nth, verify
from .implicit import D,E,eligible
from .circumstance import supplementary
from .clocks import eligible_clock
from .numwords import collect
from .additions import candidates
from .spacing import fixed as normalize_spaces
from .held_time import candidates as elapsed
from .record import identity_check,public,read
from .heuristics import mechanical
from .policy import query,AXES

DIRECT=(0,1,3,5)
INDIRECT=(8,9,10,11)
KINDS=DIRECT+INDIRECT


def mix(idx):
    return KINDS[nth(idx)]


FAMILIES={'fit':{0,12,13}, 'screen':{1,4,14,15,16,17},'confirm':{2,5,18,19,20},'dev':{3,21,22,23}}


def family_id(d):
    if 'family' in d:return d['family']
    return next(i for i,z in enumerate(D if d['kind']==10 else E) if z[0] in d['source'] and z[1] in d['source'])


@lru_cache(maxsize=2)
def approved_quotes(writer):
    author='q14' if writer=='14' else writer
    approved=votes('indirect'+writer,author)
    alt='oss' if writer=='oss' else '32'
    clocks=votes('clock'+alt,'oss' if alt=='oss' else 'q32')
    keep=(d for d in eligible(writer) if d['kind']!=9 and d['id'] in approved)
    timing=(d for d in eligible_clock(alt) if d['id'] in clocks)
    checked=votes('scene'+writer,author)
    added=(d for d in supplementary(writer) if d['id'] in checked)
    confirmed=votes('number'+writer,author)
    dedicated=(d for d in collect(writer) if d['id'] in confirmed)
    extra=[]
    if writer=='14':
        extra_ok=votes('additions','q32')
        extra=[d for d in candidates() if d['id'] in extra_ok]
    else:
        extra_ok=votes('spacing','oss')
        extra=[d for d in normalize_spaces() if d['id'] in extra_ok]
        elapsed_ok=votes('elapsed','oss')
        extra.extend(d for d in elapsed() if d['id'] in elapsed_ok)
    return tuple(itertools.chain(keep,timing,added,dedicated,extra))


def indirectbank(writer,prior,part):
    groups=defaultdict(lambda:defaultdict(list))
    roles=defaultdict(lambda:defaultdict(list))
    seen=set()
    for d in approved_quotes(writer):
        # A possessive or unevenly quoted marker would move an apostrophe
        # between lexical tokens when the two names are exchanged.
        tokens=normal(d['text'].replace('’',"'")).split()
        if not all(tokens.count(t)==1 for t in ('red','blue')):continue
        if d['kind']<=9:
            # Three middle phases have their own source sentence families.
            if d.get('phase',('test' if writer=='oss' else 'fit'))!=part:continue
            if d['kind']==8:
                # Value comparison must identify a duration, not an order.
                t=d['text'].lower()
                if 'seconds' not in t:continue
                if re.findall(r'\b(?:shorter|longer)\b',t)!=[('shorter','longer')[d['choice']]]:continue
                if re.search(r"\b(?:sooner|will|later|earlier|before|afterwards|angry|annoyed|sad|nervous|upset|regret\w*|confus\w*|forced|would|couldn.t|should|didn.t|plan\w*|want\w* to)\b",t):continue
        # Exclude remnants of the editing instructions or introduced rationales.
        if re.search(r"\b(?:rule|wording|selected|mention\w*|statements?|indicat\w*|colour|color|reasons?|explain\w*|why|purpose|because|stated|name of|choosing|reveal\w*|supposed|didn.t pick|however|although|embarrassed|kept to|but I did not|repeated the same|explicit\w*|according to|chose|stick to|sticking to)\b",d['text'],re.I):continue
        if d['kind']==8 and not re.search(r"\b(?:long\w*|less|more|short\w*|least|most|brief\w*|few\w*)\b",d['text'],re.I):continue
        if prior.close(content(d),.57):continue
        if d['kind'] in (10,11):
            family=family_id(d)
            if part!='test' and family not in FAMILIES[part]:continue
            if normal(d['text']) in seen:continue
            seen.add(normal(d['text']))
            roles[d['kind'],family,d['choice']][d['first']].append(d)
        else:
            groups[d['latent']][d['first']].append(d)
    # Context families deliberately reuse the same three propositions.
    # Match opposite orders of the exact same latent facts, even if their
    # independent author draws come from different repetitions.
    for sig,items in roles.items():
        for v in items.values():v.sort(key=lambda x:key('pair-order',x['id']))
        for x,y in zip(items['red'],items['blue']):
            assert x['kind']==y['kind'] and x['choice']==y['choice'] and family_id(x)==family_id(y)
            assert sorted(t.strip() for t in x['source'].split('.') if t.strip())==sorted(t.strip() for t in y['source'].split('.') if t.strip())
            latent=key('matched-facts',x['id'],y['id'])
            for r in (x,y):
                groups[latent][r['first']].append(r | dict(latent=latent,origin=r['latent'],family=sig[1]))
    bank=defaultdict(list)
    for latent,g in groups.items():
        if len(g)!=2:continue
        options=list(itertools.product(g['red'],g['blue']))
        options.sort(key=lambda pair:(sum(preference(d)[0] for d in pair),key('tuple',latent,pair[0]['id'])))
        a=options[0][0]
        bank[a['kind'],a['choice']].append(options)
    for k in bank:bank[k].sort(key=lambda r:key('relay',r[0][0]['latent']))
    return bank


class Reservoir:
    def __init__(self,part,prior,used):
        self.used=used
        self.direct=voicebank(HELD if part=='test' else SEEN,prior,set())
        self.implicit=indirectbank('oss' if part=='test' else '14',prior,part)
        print(part,'direct',[(k,*[len(self.direct[k,t]) for t in ('red','blue')]) for k in DIRECT],flush=True)
        print(part,'indirect',[(k,*[len(self.implicit[k,x]) for x in (0,1)]) for k in INDIRECT],flush=True)
        # Avoid correlating quality with phase. Prefer unambiguous, concise
        # candidates, then independently shuffle candidates in that tier.
        for label,v in self.direct.items():
            v.sort(key=lambda r:(preference(r)[:2],key('shuffle',label,r['id'])),reverse=True)

    def take(self,kind,side,choice):
        if kind in DIRECT:
            pair=[]
            for t in ('red','blue'):
                bag=self.direct[kind,t]
                while bag and normal(bag[-1]['text']) in self.used:bag.pop()
                if not bag:raise ValueError(('direct',kind,t))
                pair.append(bag.pop())
        else:
            bag=self.implicit[kind,choice]
            pair=None
            while bag and not pair:
                for x,y in bag.pop():
                    if x['latent'] in self.used:continue
                    if normal(x['text']) not in self.used and normal(y['text']) not in self.used:
                        pair=[x,y]
                        break
            if not pair:raise ValueError(('indirect',kind,choice))
            assert pair[0]['latent']==pair[1]['latent'] and pair[0]['choice']==choice
            self.used.add(pair[0]['latent'])
        for d in pair:
            k=normal(d['text'])
            assert k not in self.used
            self.used.add(k)
        assert [v['first'] for v in pair]==['red','blue']
        return pair[::-1] if side else pair


def check_parity(rows):
    for i in range(0,len(rows),4):
        for j in (0,1):
            a,b=[public(rows[i+j+n]) for n in (0,2)]
            for v in ('index','contrast','rename'):
                x=[query(a,axis,v) for axis in AXES]
                y=[query(b,axis,v) for axis in AXES]
                assert [q.text for q in x]==[q.text for q in y]
                assert x[0].orient*x[1].orient==-y[0].orient*y[1].orient


def prove(rows,origins):
    verify(rows)
    identity_check(rows)
    check_parity(rows)
    for i,r in enumerate(rows):
        meta=origins[i//4]['voices'][r['variant']]
        # Guard only against a rendering bug. Never reject a source based on
        # performance of a policy. This is the inverse of the published key grammar.
        e=read(public(r))
        first=e.marker_order('account')[0]
        intended=first ^ int(meta['first']=='blue')
        assert (mechanical(e)^intended)==r['world'],r['response']


def assemble(folder=RESULTS):
    events=iter(sources())
    earlier=Similarity()
    used=set()
    buf={}
    carry=[]
    for name,n in QUEUE+[('test',NTEST)]:
        for v in carry:earlier.add(content(v))
        carry=[]
        pool=Reservoir(name,earlier,used)
        counts=Counter()
        lineage=[]
        data=[]
        for i in range(n):
            event=next(events)
            kind=mix(i)
            count=counts[kind]
            counts[kind]+=1
            choice=(count+key('high',name,kind))%2
            side=(count//2+key('first',name,kind))%2
            pair=pool.take(kind,side,choice)
            carry.extend(pair)
            data.extend(four(event,pair,i,name))
            lineage.append(dict(event=event,voices=pair))
        prove(data,lineage)
        buf[name]=(data,lineage)
        print(name,n,counts,flush=True)
    assert next(events,None) is None
    folder.mkdir(parents=True,exist_ok=True)
    manifest={}
    for name,(rows,lineage) in buf.items():
        manifest[name]=dict(rows=save(folder/f'{name}.jsonl',rows),
            provenance=save(folder/f'{name}-audit.jsonl',lineage),groups=len(lineage),
            flips=Counter(x['passage'] for x in rows[::4]),
            author=Counter(v['writer'] for l in lineage for v in l['voices']),
            kind=Counter(r['kind'] for r in rows[::4]))
    manifest['files']={p:digest(Path('revisit/'+p+'.py').read_bytes()) for p in
        ('corpus','make','assembly','second','implicit','supply','clocks','numwords','additions','spacing','held_time','circumstance','audit_more','corroborate','review','counterorder','record')}
    save(folder/'manifest.json',[manifest])
    return manifest


if __name__=='__main__':print(assemble())
