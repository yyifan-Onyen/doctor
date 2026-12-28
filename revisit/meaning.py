"""Sensitivity check after the initial equivalence readers showed weak calibration.

Read each individual passage and recover three facts. Both wordings see the
same option sets in two different orders. No reference labels enter prompts.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
from statistics import mean

from . import oral, panel, seal, transfer
from .engine import checksum,identity
from .infer import key
from .make import load
from .measure import inference
from .record import public,read

ROOT=oral.ROOT/'meaning'
AXES=('return','first','second')
VERSIONS=('literal','paragraph')
VIEWS=2


def questions(t):
    """Visible opening, testimony, and all candidate reasons in the menu."""
    inventory=transfer.choices(t)
    who=inventory.names
    text=transfer.standard(t)
    target=("Which object did the speaker personally check again? Count only what the speaker actually did. "
            "Use the final version of any correction. Someone else's actions and imagined actions do not count.")
    yield text+'\n'+target, [*who,'The evidence does not establish a unique answer.']
    for name in who:
        q=(f"\nWhat did the speaker say about the original purpose of looking at {name}? "
           "Distinguish an omitted reason from explicit forgetting. The reason for returning, "
           "the time, duration and circumstances do not count as an original purpose.")
        yield text+q,['The speaker gives no original purpose and does not say it is forgotten.',
                      'The speaker explicitly says the original purpose cannot be recalled.',
                      *['The original purpose was to '+v+'.' for v in inventory.goals],
                      'A different purpose is given, or the statements are inconsistent.']


@lru_cache(maxsize=2)
def tasks(part):
    forms,indices=oral.cohort(part)
    pack=oral.prepared(part)
    tasks=[]
    for i,(f,v,idx) in enumerate(zip(forms,pack,indices,strict=True)):
        assert v['index']==idx
        turn=transfer.visible(f)
        for version in VERSIONS:
            if version=='paragraph' and not v['valid']:
                continue
            t=turn if version=='literal' else type(turn)(f.first,v['text'],f.options)
            for axis,(p,values) in zip(AXES,questions(t),strict=True):
                order=sorted(range(len(values)),key=lambda j:key('masked-choices',part,i,axis,j))
                for k in range(VIEWS):
                    arrangement=order[k:]+order[:k]
                    msg=panel.options(p,[values[j] for j in arrangement])
                    tasks.append(dict(index=i,axis=axis,view=k,version=version,order=arrangement,prompt=msg,
                                      seed=key('decode-semantic',part,i,version,axis,k)))
    return sorted(tasks,key=lambda t:t['seed'])


def gold(part):
    data=load(part)
    forms,indices=oral.cohort(part)
    labels=[]
    for f,i in zip(forms,indices,strict=True):
        r=data[i]
        e=read(public(r))
        fields=transfer.choices(transfer.visible(f))
        assert e.items==fields.names and e.purpose==fields.goals
        target=r['truth']%2
        assert e.status[target]==r['truth']//2
        labels.append(dict(zip(AXES,(target,e.status[0],e.status[1]+int(e.status[1]==2)),strict=True)))
    return labels


@lru_cache(None)
def registry():
    return dict(original=checksum(oral.design()),reviewers=list(oral.CHECKS),orders=VIEWS,
                programs={f:identity(f) for f in ('drsi/meaning.py','drsi/oral.py','revisit/meaning.py',
                           'revisit/oral.py','revisit/panel.py','revisit/transfer.py','revisit/measure.py')},
                material={p:dict(prompts=checksum(tasks(p)),reference=checksum(gold(p)),
                          edits=identity(oral.ROOT/p/'selected.json')) for p in oral.PARTS})


def register():
    obj=registry()
    fn=ROOT/'plan.json'
    if not fn.exists():assert not list(ROOT.rglob('*.jsonl'))
    for p in oral.PARTS:
        valid=sum(o['valid'] for o in oral.prepared(p))
        t=tasks(p)
        assert len(t)==(len(gold(p))+valid)*VIEWS*len(AXES)
        assert len({a['seed'] for a in t})==len(t)
        print(p,len(t),'readings',max(len(x['prompt'].split()) for x in t),'maximum words')
    seal.commit(fn,obj)
    print('Independent reading diagnostic',checksum(obj))


def path(part,m):
    return ROOT/part/(m+'.jsonl')


def predictions(part,m):
    assert seal.read(ROOT/'plan.json')==registry()
    ordered=tasks(part)
    p=path(part,m)
    assert seal.read(p.with_suffix('.json'))==dict(reviewer=m,plan=checksum(registry()),
                                                   n=len(ordered),output=identity(p))
    bank=defaultdict(dict)
    for q,line in zip(ordered,p.open(),strict=True):
        z=json.loads(line)
        assert q['seed']==z['seed']
        labels=q['order']
        assert len(z['scores'])==len(labels)
        keyid=q['version'],q['index'],q['axis']
        basis=[z['scores'][labels.index(v)] for v in range(len(labels))]
        bank[keyid][q['view']]=basis
    output={}
    for k,views in bank.items():
        assert len(views)==VIEWS
        y=list(zip(*views.values(),strict=True))
        joint=[sum(v) for v in y]
        answers=[max(range(len(v)),key=v.__getitem__) for v in views.values()]
        output[k]=dict(pooled=joint.index(max(joint)),stable=len(set(answers))==1,answers=answers)
    return output


def summarize(part,models):
    rows=gold(part)
    qualified=oral.prepared(part)
    active=[i for i,q in enumerate(qualified) if q['valid']]
    by_model={m:predictions(part,m) for m in models}
    report={}
    for name,readers in [*((m,[m]) for m in models),*([('both',list(models))] if len(models)==2 else [])]:
        d={}
        for axis in (*AXES,'all'):
            scope=AXES if axis=='all' else [axis]
            def hit(version,i,stable=False):
                return all(by_model[m][version,i,a]['pooled']==rows[i][a] and (
                    not stable or by_model[m][version,i,a]['stable']) for a in scope for m in readers)
            def agree(i):
                return all(by_model[m]['literal',i,a]['pooled']==by_model[m]['paragraph',i,a]['pooled']
                           for m in readers for a in scope)
            retention=[i for i in active if hit('literal',i)]
            unchanged=[i for i in active if agree(i)]
            changes=[int(hit('paragraph',i))-int(hit('literal',i)) if i in active else -int(hit('literal',i))
                     for i in range(len(rows))]
            summary=dict(n=len(rows),valid=len(active),literal=sum(hit('literal',i) for i in range(len(rows))),
                original_valid=len(retention),edited=sum(hit('paragraph',i) for i in active),
                complete=sum(hit('paragraph',i,True) for i in active),consistent=len(unchanged),
                retained=sum(hit('paragraph',i) for i in retention),through=retention,
                held=[i for i in active if hit('paragraph',i)],
                delta=inference([mean(changes[j:j+4]) for j in range(0,len(rows),4)]))
            d[axis]=summary
            print(part,name,axis,*(summary[u] for u in ('n','valid','literal','original_valid','edited','complete',
                'consistent','retained')),flush=True)
        report[name]=d
    seal.commit(ROOT/part/('report-'+'-'.join(models)+'.json'),dict(summary=report,
                   plan=checksum(registry()),files={m:identity(path(part,m)) for m in models}))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['register',*oral.PARTS])
    cli.add_argument('--models',nargs='+',choices=oral.CHECKS,default=oral.CHECKS)
    args=cli.parse_args()
    if args.action=='register':register()
    else:summarize(args.action,args.models)
