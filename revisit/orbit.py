"""Independent wording and mark interventions for a frozen policy.

The 16 records for a source consist of four blocks in the original
(world, wording) order. Block 0 must be a byte-identical reproduction
of the public prompt and reference of the existing quartet.
"""
from collections import Counter,defaultdict
import hashlib
import itertools
import json
from math import fsum
from statistics import mean
from .record import LETTERS,grade,public,read
from .policy import replace,query,read_columns,render,generate as make_queries,menu
from .make import load
from .engine import RUN,atomic,cached,checksum,column
from .heuristics import mechanical
from .strong_rules import answer
from .search import SEEDS,config_tuple

MASK=('kind','level','status')
BLOCKS=((0,0),(1,0),(0,1),(1,1))


def swap(s,marks,x):
    return replace(s,marks,marks[::-1]) if x else s


def extend(group):
    a,b,c,d=group
    assert [z['world'] for z in group]==[0,0,1,1]
    assert [z['variant'] for z in group]==[0,1,0,1]
    e=[read(public(r)) for r in (a,b)]
    assert e[0].marks==e[1].marks
    marks=e[0].marks
    for cross,both in BLOCKS:
        for h,i in itertools.product(range(2),repeat=2):
            k=i^cross
            keybit=both^(h if a['passage']==0 else 0)
            accountbit=both^(h if a['passage']==1 else 0)
            key=swap(e[i].key,marks,keybit)
            account=swap(e[k].account,marks,accountbit)
            lines={'Key':key,'Account':account,'First looks':e[i].reasons}
            original=group[2*h+i]
            response='\n'.join(s.split('. ',1)[0]+'. '+lines[s.split('. ',1)[0]] for s in original['response'].splitlines())
            r=original|dict(response=response,voice=group[k]['voice'],cross=cross,complement=both,
                            keybit=keybit,accountbit=accountbit,wording=k)
            assert keybit^accountbit==r['truth']%2
            if not (cross or both):assert all(original[f]==r[f] for f in original)
            yield r


def structure(r):
    e=read(public(r))
    return (r['opening'],tuple(r['options']),e.key,e.reasons,e.marks,e.marker_order('account'),
            r['response'].split('. ',1)[0],r['passage'],tuple(r[f] for f in MASK))


def dataset(split):
    rows=load(split)
    allrows=[]
    for i in range(0,len(rows),4):
        data=list(extend(rows[i:i+4]))
        assert len({q['response'] for q in data})==16
        pairs=defaultdict(list)
        for r in data:
            pairs[structure(r)].append(r['truth']%2)
            assert r['truth'] in [r['ids'][k] for k in read(public(r)).legal()]
        assert len(pairs)==8 and all(sorted(v)==[0,1] for v in pairs.values())
        allrows.extend(data)
    return allrows


def hidden(r):
    e=read(public(r))
    return mechanical(e)^e.marker_order('account')[0]^r['truth']%2


def shortcut_stats():
    first={}
    report={}
    for split in ('fit','screen','confirm','dev','test'):
        original=load(split)[::4]
        z={}
        for fields in (('kind',),('level','status'),('kind','level'),('kind','status'),MASK):
            table=defaultdict(Counter)
            for row in original:table[tuple(row[f] for f in fields)][hidden(row)]+=1
            if split=='fit':first[fields]={k:int(v[1]>v[0]) for k,v in table.items()}
            from_fit=sum(v[first[fields][k]] for k,v in table.items())/len(original)
            z['+'.join(fields)]=dict(groups=len(table),oracle=sum(max(v.values()) for v in table.values())/len(original),
                                      fit_transfer=from_fit)
        assert z['kind+level+status']['oracle']==1
        assert z['kind']['oracle']==.5
        data=dataset(split)
        z['expanded']=dict(n=len(data),sha256=checksum(data))
        report[split]=z
        print(split,z['kind+level+status'],z['expanded'],flush=True)
    destination=RUN/'diagnostics'/'positions.json'
    if destination.exists():assert json.loads(destination.read_text())==report
    else:atomic(destination,report)


def prepare(engine,split):
    from . import margins
    tag=split+'-orbit'
    turns=list(map(public,dataset(split)))
    make_queries(engine,turns,tag)
    needed=set(itertools.chain.from_iterable(margins.selections(engine.b).values()))
    margins.generate(engine,tag,turns,needed)
    engine.run(tag,'base',[menu(t) for t in turns],LETTERS)
    engine.run(tag,'checklist',[menu(t,'checklist') for t in turns],LETTERS)
    for alg,trial in itertools.product(('sft','grpo'),SEEDS):
        name=f'{alg}-{engine.b}-{trial}'
        d=json.loads((RUN/'adaptation'/name/'done.json').read_text())
        engine.run(tag,name,[menu(t) for t in turns],LETTERS,adapter=d['adapter'])


def actions(b,split,rows):
    from . import fixed,margins
    tag=split+'-orbit'
    turns=list(map(public,rows))
    values=read_columns(b,turns,tag)
    result={}
    for name in ('base','checklist',*(f'{m}-{b}-{t}' for m,t in itertools.product(('sft','grpo'),SEEDS))):
        result[name]=[LETTERS.index(x['text']) for x in cached(b,tag,name)]
    for trial in SEEDS:
        name=f'ppo-{b}-{trial}'
        if column(b,tag,name).is_file():
            result[name]=[LETTERS.index(x['text']) for x in cached(b,tag,name)]
    result['rules']=[answer(t) for t in turns]
    for name,config in fixed.CONFIGS.items():result[name]=[render(t,z,config) for t,z in zip(turns,values,strict=True)]
    for name,rule in [('key_reader',False),('key_numbers',True)]:
        result[name]=[fixed.combined(t,v,rule) for t,v in zip(turns,values,strict=True)]
    for m,t in itertools.product(('paired','hidden'),SEEDS):
        conf=json.loads((RUN/'search'/str(b)/f'evidence-{m}-{t}.json').read_text())['config']
        cfg=config_tuple(conf)
        result[f'{m}-{t}']=[render(tn,z,cfg) for tn,z in zip(turns,values,strict=True)]
    result.update(margins.apply(b,tag,turns))
    from . import duel
    duel.add_to(result,b,tag,turns)
    return result


def summary(rows,decisions):
    sources=[]
    assert len(rows)==len(decisions) and len(rows)%16==0
    for i in range(0,len(rows),16):
        subset=rows[i:i+16]
        y=decisions[i:i+16]
        g=[grade(r,k) for r,k in zip(subset,y,strict=True)]
        good=[w['hit'] for w in g]
        obj=[r['ids'][k]%2 if k>=0 else None for r,k in zip(subset,y,strict=True)]
        pairs=[int(all(good[j:j+4])) for j in range(0,16,4)]
        data={(r['variant'],r['wording'],r['keybit'],r['accountbit']):f for r,f in zip(subset,obj,strict=True)}
        assert len(data)==16
        allkeys=list(data)
        valid=lambda f:f is not None
        flip=int(all(valid(f) and valid(data[v,w,1-a,c]) and valid(data[v,w,a,1-c])
                     and f!=data[v,w,1-a,c] and f!=data[v,w,a,1-c] for (v,w,a,c),f in data.items()))
        unchanged=int(all(valid(f) and f==data[v,w,1-a,1-c] for (v,w,a,c),f in data.items()))
        sources.append(dict(source=subset[0]['source'],kind=subset[0]['kind'],level=subset[0]['level'],
                     joint=pairs[0],crossed=pairs[1],renamed=pairs[2],both=pairs[3],all16=min(pairs),
                     hit=mean(good),unsupported=mean(x['unsupported'] for x in g),
                     responsive=flip,stable=unchanged,only_aligned=pairs[0]-min(pairs)))
    fields=set(sources[0])-{'source','kind','level'}
    return dict(groups=sources,means={k:mean(z[k] for z in sources) for k in sorted(fields)})


def report(b,split):
    if split=='test':
        from .seal import finished
        finished(b)
    rows=dataset(split)
    result={}
    dest=RUN/'analysis'/(split+'-orbit')/str(b)
    for m,y in actions(b,split,rows).items():
        obj=summary(rows,y)
        if m in ('canonical','symmetric','key_reader','key_numbers','rules') or m.startswith(('calibrated','uncertified','neural-','factor-','fused')):
            assert obj['means']['responsive']==obj['means']['stable']==1,m
        atomic(dest/(m+'.json'),obj)
        result[m]=obj['means']
        print(m,*[round(100*obj['means'][k],2) for k in ('joint','crossed','all16','responsive','stable')],flush=True)
    atomic(dest/'summary.json',result)


if __name__=='__main__':shortcut_stats()
