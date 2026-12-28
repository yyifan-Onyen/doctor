"""Apply the frozen account readers to dialogues without a legend.

The evaluated policy interface exposes a single opening, one unsegmented
reply, and the public option strings. No structural evaluation labels or
original color marks are passed to this interface.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import itertools
import json
import re
from statistics import mean

from .engine import RUN,weights,atomic,cached,choose,column
from .make import load
from .record import Turn,LETTERS,grade,exposed_items,passages
from . import plain,policy,margins
from .strong_rules import program,comparative
from .heuristics import decision_stats
from .search import SEEDS
from .open_interview import settings


@dataclass(frozen=True)
class Field:
    names:tuple
    index:tuple
    goals:tuple

    def get(self,i,code):
        return self.index.index(i+code*2)


def visible(form):
    return Turn(form.first,(form.memory+' '+form.purpose).strip(),form.options)


@lru_cache(maxsize=10000)
def choices(turn):
    names=exposed_items(turn.opening)
    reference=[]
    ids=[-1]*6
    for i,n in enumerate(names):
        matches=[j for j,v in enumerate(turn.options) if n in v]
        assert len(matches)==3
        for j in matches:
            v=turn.options[j]
            if v.startswith('Ask '):ids[j]=i
            elif 'not recalled' in v:ids[j]=i+2
            else:
                ids[j]=i+4
                reference.append(v.split('First look was to ',1)[1].removesuffix('.'))
    assert sorted(ids)==list(range(6))
    return Field(names,tuple(ids),tuple(reference))


def standard(turn):
    return f'Speaker: {turn.opening}\nInterviewer: What can you tell me about those two things?\nSpeaker: {turn.response}'


def resolve(turn,role):
    names=exposed_items(turn.opening)
    if role=='target':
        return (standard(turn)+'\nWhich item did the speaker personally look at a second time? '
                'Apply any corrections. Ignore rejected statements, thoughts and other people’s checks.'
                f'\nA. {names[0]}\nB. {names[1]}\nReply with A or B.')
    assert role in (0,1)
    return ('Read the account. The purpose is not the duration, time, order or circumstances of a look. '
            'Only reasons the person gives for the original action count. Distinguish missing evidence from an explicit '
            'inability to remember.\n'+standard(turn)+f'\nWhat is known about the reason for the FIRST look at {names[role]}?'
            '\nA. The speaker has not given this reason and may be able to supply it.'
            '\nB. The speaker explicitly says this reason cannot be recalled.'
            '\nC. The speaker has supplied the reason for this item.'
            '\nGive only the letter.')


def literal(t):
    e=choices(t)
    states=[]
    for i,name in enumerate(e.names):
        pieces=[s for s in re.split(r'[.!?]',t.response) if name in s]
        yes=any(e.goals[i] in s for s in pieces)
        unavailable=any(re.search(r'\b(?:lost to me|no memory|no longer recall|won.t be able|can.t remember|nothing will bring back)\b',s,re.I) for s in pieces)
        states.append(2 if yes else int(unavailable))
    return states


def local(t):
    # A span substitution over the entire public text, including any
    # reference to an initial purpose. No gold sentence boundary is used.
    names=exposed_items(t.opening)
    surface=policy.replace(t.response,names,('blue','red'))
    assert all(k in surface for k in ('red','blue'))
    return Turn(t.opening,'Key. blue red\nAccount. '+surface,())


def menu(t):
    return (policy.GOAL+'\n\n'+standard(t)+'\nObjects: '+' | '.join(exposed_items(t.opening))+
            '\n\nDecisions\n'+t.menu()+'\n\nReply with a single letter from A to F.')


def collect(engine,part,inputs):
    tag=part+'-plain'
    for name,weights_path in {'base':None}|settings(engine.b).items():
        engine.run(tag,name,[menu(t) for t in inputs],LETTERS,adapter=weights_path)
    engine.run(tag,'checklist',[menu(t).replace(policy.GOAL,policy.GOAL+' '+policy.CHECKLIST) for t in inputs],LETTERS)
    engine.run(tag,'target',[resolve(t,'target') for t in inputs])
    for i in (0,1):engine.run(tag,f'purpose-{i}',[resolve(t,i) for t in inputs],'ABC')
    selected=margins.selections(engine.b)
    need=set(margins.ANCHOR)|set(itertools.chain.from_iterable(selected.values()))
    markers=list(map(local,inputs))
    margins.generate(engine,tag,markers,need)
    # The one-turn free control never receives a menu.
    engine.run(tag,'speak',[policy.free(Turn(t.opening,t.response,())) for t in inputs],None,limit=100)


def predictions(b,part,inputs):
    tag=part+'-plain'
    variants={'base':'base','checklist':'checklist'}
    for alg,t in itertools.product(['sft','grpo'],SEEDS):
        variants[f'{alg}-{t}']=f'{alg}-{b}-{t}'
    for trial in SEEDS:
        name=f'ppo-{b}-{trial}'
        if column(b,tag,name).is_file():variants[f'ppo-{trial}']=name
    out={label:[LETTERS.index(r['text']) for r in cached(b,tag,src)] for label,src in variants.items()}
    targets={'target':[choose(v['score']) for v in cached(b,tag,'target')]}
    raw=[cached(b,tag,'purpose-'+str(i)) for i in (0,1)]
    bytext=[[choose(c[i]['score']) for c in raw] for i in range(len(inputs))]
    byliteral=[literal(t) for t in inputs]
    selected=margins.selections(b)
    need=set(margins.ANCHOR)|set(itertools.chain.from_iterable(selected.values()))
    markers=list(map(local,inputs))
    ev=[passages(x.opening,x.response) for x in markers]
    targets['rules']=[program(e) for e in ev]
    views=margins.observe(b,markers,tag,need)
    for label,c in [('local',(0,)),('numbers',margins.ANCHOR),('symmetric',margins.ANCHOR),*selected.items()]:
        if label.startswith('uncertified'):continue
        calc=label.startswith(('numbers','calibrated'))
        indices=[]
        for e,x in zip(ev,views,strict=True):
            k=comparative(e) if calc else None
            indices.append(int(margins.combined(x,c)<0) if k is None else k)
        targets[label]=indices
    for label,y in targets.items():
        for method,available in [('reader',bytext),('literal',byliteral)]:
            out[f'{method}-{label}']=[choices(t).get(s,z[s]) for t,s,z in zip(inputs,y,available,strict=True)]
    return out


def report(b,part):
    if part=='test':
        from .seal import finished
        finished(b)
    data=load(part)
    turns=list(map(visible,plain.dataset(part)))
    result=predictions(b,part,turns)
    dest=RUN/'analysis'/(part+'-plain')/str(b)
    metrics={}
    for k,y in result.items():
        v=decision_stats(data,y)
        metrics[k]=v
        groups=[]
        scores=[grade(r,p) for r,p in zip(data,y,strict=True)]
        for j in range(0,len(y),4):
            rows=scores[j:j+4]
            g={a:mean(z[a] for z in rows) for a in rows[0]}
            groups.append(g|dict(joint=int(g['hit']==1),source=data[j]['source'],kind=data[j]['kind']))
        atomic(dest/(k+'.json'),dict(means=v,decisions=y,groups=groups))
        print(b,part,k,v['groups'],round(v['hit'],4))
    atomic(dest/'summary.json',metrics)


def run(engine,part):
    data=plain.dataset(part)
    collect(engine,part,list(map(visible,data)))
    if part=='dev':report(engine.b,part)


def tests():
    for name in ('fit','dev','test'):
        rows=load(name)
        data=plain.dataset(name)
        for r,f in zip(rows,data,strict=True):
            t=visible(f)
            no=Turn(t.opening,t.response,())
            assert standard(t)==f.body().strip()
            assert local(no)==local(t)
            assert resolve(no,'target')==resolve(t,'target')
            assert all(resolve(no,i)==resolve(t,i) for i in (0,1))
            assert list(choices(t).index)==r['ids']
            # Remove the entire option inventory before applying the model
            # queries, never before the public output renderer.
            for j in [0,1,2,5,14]:
                q=margins.reader(local(no),j)
                assert 'Key. blue red' not in q.text
        print(name,len(data),'unmarked transcripts and no-menu independence checked.')


if __name__=='__main__':tests()
