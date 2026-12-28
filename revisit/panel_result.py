"""Audit agreement and report response scores under two independent readings."""
from collections import Counter,defaultdict
from statistics import mean
import argparse
import itertools
import json

from .engine import atomic,checksum
from .make import load
from .measure import inference
from .panel import MODELS,RESPONSE,NONRANDOM,TRIALS,PANEL,inspect,agreement


def label_check(items):
    data={r['code']:r for r in items}
    assert data
    a,b=[[r['labels'][m] for r in data.values()] for m in MODELS]
    result=agreement(a,b)
    for m,c in zip(MODELS,(a,b),strict=True):
        tab=dict(Counter(c))
        result[m]=dict(counts=tab,unparsed=tab.get('?',0)/len(c))
    return result


def binary(items):
    result=label_check(items)
    for m in MODELS:
        result[m]['correct']=mean(z['labels'][m]==z['expected'] for z in items)
        result[m]['expected']=dict(Counter(z['expected'] for z in items))
    result['both_correct']=mean(all(z['labels'][m]==z['expected'] for m in MODELS) for z in items)
    return result


def calibrate():
    records=inspect('fit','calibration')
    kinds=sorted({v['label'] for v in records})
    return {'all':binary(records)}|{q:binary([z for z in records if z['label']==q]) for q in kinds}


def sources(split):
    records=inspect(split,'source')
    data=load(split)
    readings=[z for z in records if z['task']=='read']
    natural=[z for z in records if z['task']=='plausible']
    assert [z['index'] for z in readings]==[z['index'] for z in natural]==list(range(len(data)))
    report=dict(read=binary(readings),plausibility=label_check(natural))
    report['by_kind']={str(k):binary([z for z in readings if data[z['index']]['kind']==k])
                       for k in sorted(set(r['kind'] for r in data))}
    valid=[]
    for i in range(0,len(data),4):
        row=dict(source=data[i]['source'])
        block=readings[i:i+4]
        plaus=natural[i:i+4]
        for m in MODELS:
            row['read_'+m]=int(all(z['labels'][m]==z['expected'] for z in block))
            row['coherent_'+m]=int(all(z['labels'][m] in ('A','B') for z in plaus))
        row['read']=int(all(row['read_'+m] for m in MODELS))
        row['coherent']=int(all(row['coherent_'+m] for m in MODELS))
        row['both']=row['read']*row['coherent']
        valid.append(row)
    report['joint']={k:mean(v[k] for v in valid) for k in valid[0] if k!='source'}
    report['by_source']=valid
    return report


def counted(rows,method,trial,by_method):
    pending=by_method[method,trial]
    positions=sorted(i for i,task in pending if task=='first')
    assert len(positions)%4==0
    sources=[]
    for j in range(0,len(positions),4):
        block=positions[j:j+4]
        assert block==list(range(block[0],block[0]+4)) and block[0]%4==0
        values=defaultdict(list)
        for i in block:
            first=pending[i,'first']
            final=pending.get((i,'final'))
            assert bool(final)==(rows[i]['truth']<2)
            pair=[]
            full=[]
            for m in MODELS:
                valid=int(first['normal'] and first['labels'][m]=='A')
                end=valid if not final else int(valid and final['normal'] and final['labels'][m]=='A')
                values['ok_'+m].append(valid)
                values['end_'+m].append(end)
                pair.append(valid)
                full.append(end)
            values['ok'].append(int(all(pair)))
            values['end'].append(int(all(full)))
            values['normal'].append(int(first['normal']))
        source=dict(source=rows[block[0]]['source'])
        for key,z in values.items():
            source[key]=mean(z)
            source['joint_'+key]=int(all(z))
        sources.append(source)
    return sources


def score(rows,by_method):
    results={}
    for method in RESPONSE:
        runs=[counted(rows,method,t,by_method) for t in ([None] if method in NONRANDOM else TRIALS)]
        combined=[]
        for block in zip(*runs,strict=True):
            assert all(y['source']==block[0]['source'] for y in block)
            values={k:mean(y[k] for y in block) for k in block[0] if k!='source'}
            combined.append(values|dict(source=block[0]['source']))
        results[method]=dict(n=len(combined),trials=len(runs),groups=combined,
             joint_by_seed=[mean(z['joint_ok'] for z in run) for run in runs],
             full_by_seed=[mean(z['joint_end'] for z in run) for run in runs],
             means={k:mean(z[k] for z in combined) for k in combined[0] if k!='source'})
    return results


def read_replies(split):
    data=load(split)
    items=inspect(split,'review')
    results={k:label_check([v for v in items if v['task']==k]) for k in ['first','final']}
    for b in (4,8):
        cases=defaultdict(dict)
        for v in items:
            if v['b']!=b:continue
            x=cases[v['method'],v['trial']]
            assert (v['index'],v['task']) not in x
            x[v['index'],v['task']]=v
        summary=score(data,cases)
        results[str(b)]=summary
        stats={}
        for a,z in [('cue-paired','cue-hidden'),('cue-key_numbers','base'),
                    ('cue-calibrated-paired','cue-key_numbers'),('literal-key_numbers','cue-key_numbers')]:
            for key in ('joint_ok','joint_end','ok','end'):
                pairs=list(zip(summary[a]['groups'],summary[z]['groups'],strict=True))
                assert all(x['source']==y['source'] for x,y in pairs)
                stats[f'{a}-{z}-{key}']=inference([x[key]-y[key] for x,y in pairs])
        results[str(b)+'-differences']=stats
    return results


def report(split):
    if split=='test':
        from .seal import finished
        for b in (4,8):finished(b)
    control=calibrate()
    reliability=sources(split)
    outcomes=read_replies(split)
    for k,value in [('calibration',control),('source-audit',reliability),('interview',outcomes)]:
        atomic(PANEL/split/(k+'.json'),value)
    print('Calibration',control['all'])
    print('Sources',reliability['joint'])
    for b in ('4','8'):
        for m,d in outcomes[b].items():
            print(b,m,*[round(100*d['means'][k],1) for k in ('ok','end','joint_ok','joint_end')])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['dev','test'])
    report(p.parse_args().split)
