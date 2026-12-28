"""A paired transfer audit on independently written paragraphs.

The author sees a version with literal object names and no menu. Its work
is never selected by a solver's accuracy. The author and the two checking
models receive neither a label, object index, source ID nor action menu.
"""
from collections import Counter
from functools import lru_cache
import itertools
import json
from pathlib import Path
import re

from . import plain, panel
from .engine import MODELS, RUN, checksum, identity
from .infer import key
from .make import load
from .record import Turn
from .seal import attest, commit, read

ROOT=RUN/'oral'
PARTS=('dev','test')
AUTHOR={'dev':'oss20','test':'mistral'}
CHECKS=('q14','oss120')
WEIGHTS={**panel.MODELS,'oss20':'gpt-oss-20b-6cee5e81','q14':'Qwen3-14B-40c06982'}
TARGETS=('rewrite','same','swap')
TRIES=2
WORDS=115
LIMIT=192
TEMPERATURE=.72


@lru_cache(None)
def inventory(who):
    if who in panel.MODELS:return identity(attest(who))
    path=ROOT/f'checkpoint-{who}.json'
    directory=MODELS[4].parent/WEIGHTS[who]
    for file,entry in read(path).items():
        p=directory/file
        assert p.stat().st_size==entry['size'] and p.stat().st_mtime_ns==entry['mtime']
    return identity(path)


@lru_cache(None)
def cohort(part):
    assert part in PARTS
    rows=load(part)
    indices=panel.cohort(rows,part)
    assert all(x%4==j%4 for j,x in enumerate(indices))
    paragraphs=plain.dataset(part)
    return [paragraphs[i] for i in indices],indices


def reply(x):
    return ' '.join((x.memory+' '+x.purpose).split())


def author_request(form):
    a,b=form.inventory()
    return (
        "Return only the speaker's new reply. Rewrite their reply as one short paragraph of natural spoken "
        "English. Use first person in a conversation. Vary the phrasing and connect the thoughts. "
        "Say the object names exactly as given at least once each, including the word 'the'. "
        "Use ordinary words and sentences. Avoid headings, lists, quotes and speaker tags. "
        "Keep who did what, any hesitation or retraction, numbers and timing intact. "
        "Do not solve a puzzle for the interviewer. Distinguish what I actually did from plans or "
        "someone else's actions. Do not invent a reason. If I said I forgot a reason, keep that uncertainty. "
        "A reason I gave for my first look must stay attached to that object. "
        "Stay under 100 words.\nNames to retain: "+a+" and "+b+
        "\nOpening statement: "+form.first+"\nInterviewer: What can you tell me about those two things?"+
        "\nReply to rewrite: "+reply(form))


def attempts(part):
    forms,_=cohort(part)
    return [(author_request(f),key('natural-reply',part,i,j))
            for i,f in enumerate(forms) for j in range(TRIES)]


def qualify(f,o):
    if o['finish']!='stop':return 'truncated'
    z=' '.join(o['text'].split())
    if len(z.split())>WORDS or len(z.split())<6:return 'length'
    if any(tag in z.lower() for tag in ('<|','<think','interviewer:','speaker:','reply:','your answer:')):
        return 'extra'
    if not all(re.search(r'(?<!\w)'+re.escape(n)+r'(?!\w)',z,re.I) for n in f.inventory()):
        return 'name'
    if z.casefold()==reply(f).casefold():return 'copy'
    return 'ok'


def select(part):
    forms,ids=cohort(part)
    p=ROOT/part/f'write-{AUTHOR[part]}.jsonl'
    shots=[json.loads(k) for k in p.open()]
    inputs=attempts(part)
    assert len(shots)==len(inputs)==TRIES*len(forms)
    out=[]
    for i,f in enumerate(forms):
        block=shots[i*TRIES:(i+1)*TRIES]
        assert all(y['seed']==inputs[i*TRIES+j][1] for j,y in enumerate(block))
        reasons=[qualify(f,y) for y in block]
        j=reasons.index('ok') if 'ok' in reasons else 0
        out.append(dict(index=ids[i],draw=j,checks=reasons,valid=reasons[j]=='ok',
                        text=' '.join(block[j]['text'].split())))
    commit(ROOT/part/'selected.json',dict(inputs=checksum(inputs),outputs=identity(p),rows=out))
    print(part,'selected',sum(r['valid'] for r in out),'of',len(out),
          'groups',sum(all(x['valid'] for x in out[i:i+4]) for i in range(0,len(out),4)),
          'all proposals',Counter(z for r in out for z in r['checks']),flush=True)


def prepared(part):
    d=read(ROOT/part/'selected.json')
    assert d['inputs']==checksum(attempts(part))
    assert d['outputs']==identity(ROOT/part/f'write-{AUTHOR[part]}.jsonl')
    return d['rows']


def pairs(part):
    """Auditors are blind to the presence of paraphrase and swap controls."""
    forms,_=cohort(part)
    selected=prepared(part)
    value=('same','different','unclear')
    descriptions={
        'same': 'Both accounts imply the same personal return visit and the same information about the first reasons.',
        'different': 'They imply a different object, or a reason is changed, added, or lost.',
        'unclear': 'At least one is too ambiguous, contradictory or broken to judge.'}
    tasks=[]
    for i,f in enumerate(forms):
        for task in TARGETS:
            alt=selected[i]['text'] if task=='rewrite' else reply(forms[i^(1 if task=='same' else 2)])
            versions=(reply(f),alt)[::1-2*(key("first-or-second",part,i,task)%2)]
            order=sorted(value,key=lambda v:key('equivalence',task,part,i,v))
            query=(
               "Two reports might retell the same interview. The speaker looked at two items once each "
               "and personally went back to one. Identify the return using only what the speaker actually did "
               "and the final version of any correction. Also check any given or explicitly forgotten reason "
               "for looking at either item the first time. Allow changes in wording and order. A companion's "
               "action or an imagined action is not the speaker's own action. "
               "Is the information needed for this interview preserved?\nFirst: "+versions[0]+
               "\nSecond: "+versions[1])
            tasks.append(dict(i=i,kind=task,order=order,text=panel.options(query,[descriptions[v] for v in order]),
                              seed=key("audit",part,i,task)))
    return sorted(tasks,key=lambda r:r['seed'])


def messages(part,phase):
    if phase=='write':return attempts(part)
    assert phase=='check'
    return [(z['text'],z['seed']) for z in pairs(part)]


def ratings(part,who):
    tasks=pairs(part)
    p=ROOT/part/f'check-{who}.jsonl'
    grouped={k:[None]*len(prepared(part)) for k in TARGETS}
    for rec,line in zip(tasks,p.open(),strict=True):
        o=json.loads(line)
        assert rec['seed']==o['seed']
        v=panel.decode(o['text'],o['finish'])
        answer=rec['order']['ABC'.index(v)] if v in ('A','B','C') else 'invalid'
        grouped[rec['kind']][rec['i']]=answer
    out={k:dict(Counter(v)) for k,v in grouped.items()}
    assert not any(None in v for v in out.values())
    stamp=dict(input=checksum(tasks),record=identity(p),answers=grouped,counts=out)
    commit(ROOT/part/f'checked-{who}.json',stamp)
    print(part,who,out,flush=True)
    return grouped


def design():
    return dict(authors=AUTHOR,checks=list(CHECKS),inputs={s:checksum(attempts(s)) for s in PARTS},
         models={k:inventory(k) for k in sorted(WEIGHTS)},code={k:identity(k) for k in (
            'revisit/oral.py','drsi/oral.py','revisit/panel.py','revisit/plain.py',
            'revisit/transfer.py','revisit/record.py')},
         temperature=TEMPERATURE,tries=TRIES,limit=LIMIT,words=WORDS)


def test():
    for part in PARTS:
        forms,indices=cohort(part)
        rows=load(part)
        for j,i in enumerate(indices):
            assert rows[indices[j^1]]['truth']==rows[i]['truth']
            assert (rows[indices[j^2]]['truth']%2)!=(rows[i]['truth']%2)
            assert qualify(forms[j],{'finish':'stop','text':reply(forms[j])})=='copy'
        print(part,len(indices),'blinded control pairs per polarity',len(attempts(part)),'attempts',flush=True)


if __name__=='__main__':
    import sys
    test()
    if sys.argv[1]=='register':
        p=ROOT/'authoring.json'
        if not p.exists():assert not list(ROOT.rglob('*.jsonl'))
        commit(p,design());print('Authoring plan',checksum(design()))
