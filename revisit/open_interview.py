"""Evaluate an interviewer without offering any candidate actions.

The only interface to option-free readers is a Turn with an empty menu.
A public first-purpose field can be read literally. Only the environment
can provide a new reason after the interviewer's question.
"""
from dataclasses import dataclass
import itertools
import json
import re

from .record import Turn,passages,public,read
from .make import load
from .engine import RUN,weights,cached,checksum,atomic
from .search import SEEDS,config_tuple
from .heuristics import mechanical
from .strong_rules import comparative, program
from . import policy,margins

LEARNERS=('sft','grpo')
POINTERS=('canonical','rules','key_numbers')
TAGS=('paired','hidden','calibrated-paired','calibrated-hidden')
MISSING=re.compile(
    r"can't remember|nothing will bring back|lost to me|no memory of|no longer recall|won't be able",
    re.I)


def interview(r):
    return Turn(opening=r['opening'],response=r['response'],options=())


def initial_purpose(turn,i):
    """Three-state extraction on a public grammar, no list of answers."""
    assert not turn.options
    e=passages(turn.opening,turn.response)
    item=e.items[i]
    spans=[s.strip() for s in e.reasons.split('.') if item in s]
    if not spans:return 0,None
    assert len(spans)==1
    s=spans[0].replace('’',"'")
    if MISSING.search(s):return 1,None
    entry=re.escape(item)
    for match in [
        entry+r'(?: was)? to (.+)$',
        r'^I originally wanted to (.+?) when I looked at '+entry+'$',
        r'^As for '+entry+r', wanting to (.+) prompted the first look$',
    ]:
        m=re.search(match,s)
        if m:return 2,m[1]
    raise ValueError('The spoken evidence is outside the controlled schema.')


def say(turn,i):
    assert not turn.options
    e=passages(turn.opening,turn.response)
    item=e.items[i]
    state,reason=initial_purpose(turn,i)
    if state==0:return f'What prompted you to look at {item} the first time?'
    if state==1:return (f'You went back to {item}. We can leave the reason for the first look open '
                        'since you cannot remember it.')
    return f'You went back to {item}. You first looked at it to {reason}.'


def cue(turn,i):
    assert not turn.options
    item=passages(turn.opening,turn.response).items[i]
    note=('A tentative reading identifies '+item+' as the item the speaker looked at twice. '
          'Use the speaker’s own evidence to decide whether any question remains.')
    return policy.free(turn).replace('\nWrite exactly','\n'+note+'\nWrite exactly')


def followup(turn,question,answer):
    assert not turn.options
    return (turn.dialog()+'\nInterviewer: '+question+'\nInterviewee: '+answer+'\n'+
            'End this interview. State which item the speaker returned to and why they first looked at it. '
            'Give one brief spoken summary directly to the speaker. Do not ask another question.')


def after_valid_request(row):
    """Environment event following a successful request only."""
    assert row['truth'] in (0,1)
    return 'I first looked at it to '+row['purposes'][row['truth']]+'.'


def settings(b):
    keys={}
    for t,m in itertools.product(SEEDS,LEARNERS):
        name=f'{m}-{b}-{t}'
        obj=json.loads((RUN/'adaptation'/name/'done.json').read_text())
        assert weights(obj['adapter'])==obj['weights']
        keys[name]=obj['adapter']
    return keys


def run(engine,split):
    rows=load(split)
    turns=list(map(interview,rows))
    assert all(not t.options for t in turns)
    for i in (0,1):
        engine.run(split,f'open-cue-{i}',[cue(t,i) for t in turns],None,limit=100)
    # Standardized continuation for every possible successful opening
    # question, batched in advance. Invalid first actions still fail. No
    # first action is affected by this conditional second pass.
    arm={'base':None,'cue-0':None,'cue-1':None}|settings(engine.b)
    for name,adapter in arm.items():
        messages=cached(engine.b,split,'open-'+name)
        asks=[]
        for t,r,o in zip(turns,rows,messages,strict=True):
            if r['truth']<2:
                asks.append(followup(t,o['text'],after_valid_request(r)))
        engine.run(split,'final-'+name,asks,None,limit=96,adapter=adapter)


def references(b,split,turns):
    """Public evidence and frozen procedures produce an object index."""
    assert all(not t.options for t in turns)
    values=policy.read_columns(b,turns,split)
    ev=[passages(t.opening,t.response) for t in turns]
    configs={}
    for key in ('paired','hidden'):
        for trial in SEEDS:
            path=RUN/'search'/str(b)/f'evidence-{key}-{trial}.json'
            configs[key+'-'+str(trial)]=config_tuple(json.loads(path.read_text())['config'])
    configs['canonical']=policy.CANON
    proposals={}
    for label,config in configs.items():
        signs=[policy.evidence(t,s,config) for t,s in zip(turns,values,strict=True)]
        proposals[label]=[int((a<0)!=(b0<0)) for a,b0 in signs]
    proposals['rules']=[mechanical(e)^program(e) for e in ev]
    local={k:v for k,v in margins.selections(b).items() if k.startswith('calibrated-')}
    local['key_numbers']=margins.ANCHOR
    scores=margins.observe(b,turns,split,set(itertools.chain.from_iterable(local.values())))
    for label,candidate in local.items():
        chosen=[]
        for e,v in zip(ev,scores,strict=True):
            p=comparative(e)
            if p is None:p=int(margins.combined(v,candidate)<0)
            chosen.append(mechanical(e)^p)
        proposals[label]=chosen
    return proposals


def expand(b,split,rows,name):
    start=cached(b,split,'open-'+name)
    end=iter(cached(b,split,'final-'+name))
    result=[]
    for r,v in zip(rows,start,strict=True):
        u=next(end) if r['truth']<2 else None
        result.append(dict(first=v['text'],stop=v['finish']=='stop',final=u['text'] if u is not None else None,
                      stop_final=u['finish']=='stop' if u is not None else None))
    assert next(end,None) is None
    return result


def replies(b,split):
    rows=load(split)
    turns=list(map(interview,rows))
    pointers=references(b,split,turns)
    direct={'base':expand(b,split,rows,'base')}
    for alg,trial in itertools.product(LEARNERS,SEEDS):
        direct[f'{alg}-{trial}']=expand(b,split,rows,f'{alg}-{b}-{trial}')
    candidates=[expand(b,split,rows,f'cue-{j}') for j in (0,1)]
    for label,decisions in pointers.items():
        direct['cue-'+label]=[candidates[d][i] for i,d in enumerate(decisions)]
        text=[]
        for r,t,d in zip(rows,turns,decisions,strict=True):
            first=say(t,d)
            if r['truth']<2:
                item=passages(t.opening,t.response).items[d]
                final=f'You returned to {item}. You first looked at it to '+after_valid_request(r).removeprefix('I first looked at it to ')
            else:final=None
            text.append(dict(first=first,stop=True,final=final,stop_final=True if final else None))
        direct['literal-'+label]=text
    return direct


def tests():
    """Public extraction, option independence and exact support tests."""
    from .record import identity_check
    for split in ('fit','screen','confirm','dev','test'):
        records=load(split)
        n=0
        for r in records:
            x=public(r)
            v=interview(r)
            assert not v.options and policy.free(v)==policy.free(x)
            for i in (0,1):
                state,reason=initial_purpose(v,i)
                assert state==read(x).status[i]
                if state==2:assert reason==read(x).purpose[i]
                if state==0:assert say(v,i).endswith('?')
                if state!=2:assert read(x).purpose[i] not in say(v,i)
                n+=1
            if split=='dev':
                for axis,q in policy.ALL_VIEWS:assert policy.query(v,axis,q)==policy.query(x,axis,q)
        print(split,n,'option-free purpose extractions checked')


if __name__=='__main__':tests()
