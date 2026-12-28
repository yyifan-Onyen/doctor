"""Recover a correspondence lexicon from logged final-action rewards.

Only public input and one binary outcome per fitting interview reach
the learner. No internal component labels are computed during fitting.
A repeated normalized key may become an in-context demonstration even
if that entire type of key is absent during evaluation.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import itertools
import json
import math
import random
from statistics import mean

import numpy as np

from . import policy,experts
from .aggregate import optimize,direction,VIEWS
from .engine import RUN,cached,checksum,identity
from .fusion import localize
from .infer import key
from .make import load
from .measure import summarize
from .record import read,public,grade
from .search import SEEDS
from .strong_rules import comparative

ROOT=RUN/'induction'
STYLE=('bare','demonstrated','placebo','notes')
FAMILIES=('account','numeric','signals')
TARGETS=('turn','source')
QUERIES=(
    ('What is the final mark on the card?', 'red', 'blue'),
    ('Which object was blue in the final assignment?', 'the slip', 'the card'),
    ('Which complete assignment did the speaker mean?',
         'red on the card and blue on the slip', 'blue on the card and red on the slip'))
EXPLANATION='induce-evidence'


def tags():
    return [(m,j,'induce-'+m+'-'+str(j)) for m in STYLE for j in range(2 if m=='notes' else 3)]


def filename(b):
    return ROOT/f'{b}.json'


def inputs(b,split,turns):
    return policy.read_columns(b,turns,split,[('account',v) for v in VIEWS])


def meanmargin(row):
    vals=[row['account',v] for v in VIEWS]
    return math.fsum(vals)/len(vals) or math.copysign(1e-12,vals[0])


def coo(t):
    return localize(t.opening,t.response)


def observe(b):
    rows=load('fit')
    turns=list(map(public,rows))
    cols=inputs(b,'fit',turns)
    stats=[]
    calls=[]
    for r,t,c in zip(rows,turns,cols,strict=True):
        m=meanmargin(c)
        xy=coo(t)
        action=read(t).legal()[xy.key_flip^int(m<0)]
        reward=grade(r,action)['hit']
        calls.append((action,reward))
        stats.append((2*reward-1)*abs(m))
    return turns,cols,stats,calls


def induction(turns,cols,signals):
    totals=defaultdict(list)
    local=defaultdict(list)
    for t,v in zip(turns,signals,strict=True):
        totals[coo(t).key].append(v)
        local[t.opening,coo(t).key].append(v)
    dictionary={}
    for name,v in sorted(totals.items()):
        assert len(v)>8 and abs(math.fsum(v))>1e-10
        dictionary[name]=dict(mass=mean(v),direction=int(mean(v)<0.),frequency=len(v))
    target=[]
    for t,c,s in zip(turns,cols,signals,strict=True):
        # Do not use this speaker's own testimony to label its key.
        k=coo(t).key
        remaining=math.fsum(totals[k])-math.fsum(local[t.opening,k])
        assert abs(remaining)>1e-10
        direction_of_action=np.sign(s)*np.sign(meanmargin(c))
        target.append(direction_of_action*np.sign(remaining))
    return dictionary,np.asarray(target)


def features(t,c,family):
    a=[c['account',v] for v in VIEWS]
    if family=='account':return a
    e=read(t)
    numeric=comparative(e)
    if numeric is not None:a=[direction(numeric)]*len(a)
    if family=='signals':a.extend(direction(z) for z in experts.observe(e))
    return a


def fit(b):
    from .seal import commit
    rows,cols,stats,calls=observe(b)
    dictionary,target=induction(rows,cols,stats)
    assert len(dictionary)>=4 and len({v['direction'] for v in dictionary.values()})==2
    methods={}
    for family in FAMILIES:
        X=np.array([features(t,c,family) for t,c in zip(rows,cols,strict=True)])*target[:,None]
        for seed in SEEDS:
            # The outer sampler supplies the same list to both estimators.
            rand=np.random.default_rng(key('induce',seed))
            subset=rand.choice(len(X)//4,size=256,replace=False)
            index=(4*subset[:,None]+np.arange(4)).ravel()
            for joint in (False,True):
                ids=index if joint else rand.permutation(index)
                method=f'{family}-{TARGETS[int(joint)]}-{seed}'
                methods[method]=optimize(X[ids],joint,.001)|dict(selection=checksum(sorted(index.tolist())))
    # The negative control swaps half the signs of each class while
    # maintaining both class counts. The demonstrations themselves agree.
    shuffled={name:v['direction'] for name,v in dictionary.items()}
    assert Counter(shuffled.values())=={0:4,1:4}
    for truth in (0,1):
        group=[k for k,v in dictionary.items() if v['direction']==truth]
        for name in random.Random(key('scrambled',truth)).sample(group,2):
            shuffled[name]^=1
    doc=dict(size=b,source='fit',feedback=len(calls),receipt=checksum(calls),dictionary=dictionary,
             placebo=shuffled,targets=checksum(target.tolist()),weights=methods,implementation=identity(__file__))
    assert len(calls)==1280
    commit(filename(b),doc)
    print(b,'recovered',len(dictionary),'templates, smallest absolute mean',
          min(abs(x['mass']) for x in dictionary.values()),flush=True)


@lru_cache(None)
def learned(b):
    doc=json.loads(filename(b).read_text())
    assert doc['size']==b and doc['implementation']==identity(__file__)
    return doc


def note(t):
    return ("Someone used two different marks to keep track of two different items. "
            "Explain the final correspondence using only this statement. If there is a correction or an intermediate "
            "symbol, trace what happens to each mark. Use at most two short sentences.\n"+coo(t).key)


@lru_cache(None)
def header(b,style,j):
    learner=learned(b)
    dictionary=learner['dictionary']
    question,left,right=QUERIES[j]
    swap=int(j==1)
    choices=[left,right][::1-2*swap]
    text=['Read each independent statement using the speaker’s final intended meaning.',
          'A hypothetical change need not actually have happened.',
          question,'A. '+choices[0],'B. '+choices[1]]
    if style!='bare':
        order=sorted(dictionary)
        random.Random(key('demonstrations',j)).shuffle(order)
        for k in order:
            y=learner['placebo'][k] if style=='placebo' else dictionary[k]['direction']
            text.append('Statement: '+k+'\nAnswer: '+'AB'[y^swap])
    text.append('Now answer one new question. Output only A or B.')
    return '\n'.join(text),swap


def query(b,t,style,j,notes=''):
    prompt,reverse=header(b,style,j)
    xy=coo(t)
    basis=prompt+'\nStatement: '+xy.key
    if style=='notes' and notes:
        basis+='\nPreliminary interpretation to verify: '+notes
    basis+='\n'+QUERIES[j][0]+'\nAnswer:'
    return policy.Query(basis,1-2*(xy.key_flip^reverse))


def prepare(engine,split):
    turns=list(map(public,load(split)))
    b=engine.b
    learner=learned(b)
    unseen={coo(t).key for t in turns}
    assert not unseen.intersection(learner['dictionary'])
    notes=engine.run(split,EXPLANATION,[note(t) for t in turns],None,limit=128)
    for style,j,tag in tags():
        qs=[query(b,t,style,j,r['text']).text for t,r in zip(turns,notes,strict=True)]
        engine.run(split,tag,qs)


def predictions(b,split,turns):
    account=inputs(b,split,turns)
    learner=learned(b)
    notes=cached(b,split,EXPLANATION)
    marks=defaultdict(list)
    for style,j,tag in tags():
        raw=cached(b,split,tag)
        marks[style].append([query(b,t,style,j,r['text']).value(p['score']) for t,r,p in zip(turns,notes,raw,strict=True)])
    legal=[read(t).legal() for t in turns]
    vectors={}
    for family in FAMILIES:
        X=np.array([features(t,c,family) for t,c in zip(turns,account,strict=True)])
        vectors[family+'-fixed']=np.array([math.fsum(row[:3]) or row[0] for row in X])
        for objective,trial in itertools.product(TARGETS,SEEDS):
            name=f'{family}-{objective}-{trial}'
            scores=X@np.array(learner['weights'][name]['weights'])
            vectors[name]=np.where(abs(scores)>1e-12,scores,X[:,0])
    for mode,readings in marks.items():
        z=np.array([math.fsum(block) or block[0] for block in zip(*readings,strict=True)])
        assert (z!=0).all()
        for branch,v in vectors.items():
            assert (v!=0).all()
            yield mode,branch,z,[i[int(a*c<0)] for i,a,c in zip(legal,z,v,strict=True)]


def report(b,split):
    from .seal import commit,finished
    from .heuristics import mechanical
    if split=='test':assert finished(b)
    rows=load(split)
    turns=list(map(public,rows))
    post=cached(b,split,'end')
    archive={}
    mapping={}
    info=defaultdict(dict)
    for mode,branch,scores,decisions in predictions(b,split,turns):
        signature=checksum(decisions)
        if signature not in archive:
            archive[signature]=summarize(rows,decisions,post)
            assert archive[signature]['means']['flips_item']==1
        mapping[mode+'/'+branch]=signature
        if not info[mode]:
            for t,s in zip(turns,scores,strict=True):
                normal=coo(t)
                recovered=int(s<0)^normal.key_flip
                truth=mechanical(read(t))^normal.key_flip
                result=[recovered,truth]
                assert info[mode].setdefault(normal.key,result)==result
    doc=dict(keys=mapping,table=archive,templates=info)
    commit(ROOT/split/f'{b}.json',doc)
    for style in STYLE:
        def keyscore(branch):return archive[mapping[style+'/'+branch]]['means']['joint']
        print(b,split,style,'template hits',sum(i==j for i,j in info[style].values()),'of',len(info[style]),
              'raw',round(100*keyscore('account-fixed'),2),
              'source',*[round(100*mean(keyscore(f'{f}-source-{t}') for t in SEEDS),2) for f in FAMILIES])


def tests(b):
    # Audit after the learner has been serialized. No component truth is
    # exposed by the training interface.
    from .heuristics import mechanical
    t,cols,values,outputs=observe(b)
    tab,y=induction(t,cols,values)
    assert tab==learned(b)['dictionary']
    good=[]
    for h,a in zip(t,y,strict=True):
        e=read(h)
        g=tab[coo(h).key]['direction']^coo(h).key_flip
        good.append(g==mechanical(e))
    print('agreement with audited key',sum(good),len(good))
    assert max(abs(a) for a in y)==1
    for s,j,tag in tags():
        examples=header(b,s,j)[0]
        assert len(examples)<4900
    print('max header',max(len(header(b,s,j)[0]) for s,j,tag in tags()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('fit','check','dev','test'))
    p.add_argument('sizes',nargs='*',type=int,default=[4,8])
    a=p.parse_args()
    for b in a.sizes:
        if a.task=='fit':fit(b)
        elif a.task=='check':tests(b)
        else:report(b,a.task)
