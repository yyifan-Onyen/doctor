"""Secondary check for readers that copy the selected option beyond the token cap."""
import argparse
from collections import Counter,defaultdict
import json
from statistics import mean
import re

from . import panel,oral,seal
from .engine import checksum,identity,RUN
from .measure import inference

ROOT=RUN/'option-audit'


def option_copy(prompt,text,stop):
    """Only a literal matching option can be rescued. Keep strict grades separate."""
    v=panel.decode(text,stop)
    if v!='?':return v
    choices=re.findall(r'^([A-D])\. ([^\n]+)$',prompt,flags=re.M)
    assert 2<=len(choices)<=4 and len(dict(choices))==len(choices)
    answer=text.strip()
    echo=[k for k,w in choices if (k+'. '+w==answer and stop=='stop') or
            (stop=='length' and len(answer)>=15 and (k+'. '+w).startswith(answer))]
    return echo[0] if len(echo)==1 else '?'


def doc():
    return dict(protocol='Strict and exact prefixes',minimum=15,
                programs={k:identity('revisit/'+k+'.py') for k in ('panel','oral','option_audit')},
                paragraphs=checksum(oral.design()))


def register():
    seal.commit(ROOT/'agreement.json',doc())
    print('option audit',checksum(doc()))


def checks():
    q=panel.options('A description.', ['A complete affirmative answer.','Completely incorrect.','Uncertain.'])
    assert option_copy(q,'A','stop')=='A'
    assert option_copy(q,'A. A complete affirmative','length')=='A'
    assert option_copy(q,'A. A complete affirmative','stop')=='?'
    assert option_copy(q,'C. Uncertain.','stop')=='C'
    assert option_copy(q,'B. Completely incorrect. And','length')=='?'
    assert option_copy(q,'B. A complete affirmative','length')=='?'
    assert option_copy(q,'A or B','stop')=='?'
    assert option_copy(q,'A. A complete','length')=='?'
    assert option_copy(q,'C','length')=='?'


def outcomes(part,who):
    base=oral.ratings(part,who)
    raw=oral.ROOT/part/f'check-{who}.jsonl'
    versions={}
    for kind in oral.TARGETS:
        versions[kind]=[None]*len(base[kind])
    rescued=0
    for task,line in zip(oral.pairs(part),raw.open(),strict=True):
        r=json.loads(line)
        y=option_copy(task['text'],r['text'],r['finish'])
        pred='invalid' if y not in ('A','B','C') else task['order']['ABC'.index(y)]
        i,k=task['i'],task['kind']
        old=base[k][i]
        versions[k][i]=pred
        if pred!=old:
            assert old=='invalid'
            rescued+=1
    assert all(None not in v for v in versions.values())
    report={}
    for style,rows in [('strict',base),('copied',versions)]:
        raw_scores=[(int(l=='same')+int(r=='different'))/2
                    for l,r in zip(rows['same'],rows['swap'],strict=True)]
        scores=[mean(raw_scores[i:i+4]) for i in range(0,len(raw_scores),4)]
        report[style]=dict(confusion={k:dict(Counter(v)) for k,v in rows.items()},
                           balanced=inference(scores),both=mean(x==1 for x in raw_scores))
    print('paired controls',part,who,rescued,report['copied']['confusion'],
          [(k,round(v['balanced']['delta'],3)) for k,v in report.items()])
    seal.commit(ROOT/part/('paragraphs-'+who+'.json'),dict(rows=versions,report=report,
            primary=identity(str(raw)),plan=checksum(doc())))


def inspect(part,phase):
    if phase=='calibration':assert part=='dev'
    if part=='test':
        for b in (4,8):assert seal.finished(b)
    inputs,lookup=panel.design(part,phase)
    raw=panel.inspect(part,phase)
    vals=defaultdict(dict)
    for m in panel.MODELS:
        path=panel.PANEL/part/phase/m/'judgments.jsonl'
        for z in map(json.loads,path.open()):
            vals[m][z['id']]=option_copy(inputs[z['id']],z['text'],z['stop'])
    rows=[]
    groups=defaultdict(list)
    for q in raw:
        change={k:vals[k][q['code']] for k in vals}
        assert all(r in (change[k],'?') for k,r in q['labels'].items())
        row=q|dict(alternate=change)
        rows.append(row)
        key=(q['task'],q.get('label'),q.get('b'),q.get('method'))
        groups['.'.join(str(x) for x in key if x is not None)].append(row)
    metrics={}
    for k,cluster in groups.items():
        both={}
        for ver in ('labels','alternate'):
            tab={m:dict(Counter(q[ver][m] for q in cluster)) for m in vals}
            good=mean(all(q[ver][m]==q.get('expected','A') for m in vals) for q in cluster)
            both[ver]=dict(tab=tab,agree_expected_or_A=good)
        metrics[k]=both
        if phase!='review':print(part,k,both)
    seal.commit(ROOT/part/(phase+'.json'),dict(program=checksum(doc()),primary=checksum(raw),
                                                 rows=rows,metrics=metrics))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['register','paragraphs','panel'])
    p.add_argument('--part',choices=oral.PARTS,nargs='+',default=oral.PARTS)
    p.add_argument('--readers',choices=oral.CHECKS,nargs='+',default=oral.CHECKS)
    args=p.parse_args()
    checks()
    if args.action=='register':register()
    else:
        assert seal.read(ROOT/'agreement.json')==doc()
        for split in args.part:
            if args.action=='paragraphs':
                for m in args.readers:outcomes(split,m)
            else:
                if split=='dev':inspect(split,'calibration')
                for phase in ('source','review'):inspect(split,phase)
