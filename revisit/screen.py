"""Check the task before model fitting. No evaluation on the test split."""
import json
from .engine import RUN,atomic,identity,checksum
from .assembly import RESULTS
from .make import load
from .record import public
from .heuristics import decide,decision_stats
from .strong_rules import answer


def experiment(name):
    data=load(name)
    turns=[public(d) for d in data]
    methods={s:[decide(t,s) for t in turns] for s in ('first_item','first_mark','last_mark','literal','keywords','tree')}
    methods['program']=[answer(t) for t in turns]
    report={}
    for label,pred in methods.items():
        scores=decision_stats(data,pred)
        for mode in ('direct','indirect'):
            keep=[i for i,r in enumerate(data) if (mode=='direct')==(r['kind']<8)]
            scores[mode]=decision_stats([data[i] for i in keep],[pred[i] for i in keep])['joint']
        report[label]=scores
        print(name,label,*[round(scores[q],4) for q in ('joint','hit','direct','indirect')])
    return report


def main():
    scores={s:experiment(s) for s in ('fit','dev')}
    ceiling=max(d['joint'] for d in scores['dev'].values())
    result={'scores':scores,'threshold':.95,'allow_fitting':ceiling<.95,
            'fingerprint':identity(str(RESULTS/'manifest.json')),
            'code':{f:identity('revisit/'+f+'.py') for f in ('screen','heuristics','strong_rules','record')}}
    dest=RUN/('entry.json' if ceiling<.95 else 'reassess.json')
    if dest.exists():assert checksum(json.loads(dest.read_text()))==checksum(result)
    else:atomic(dest,result)
    if ceiling>=.95:raise SystemExit('High surface ceiling. Reassess before any training.')
    print('Task cleared for learning.')


if __name__=='__main__':main()
