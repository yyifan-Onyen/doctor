"""Characterize source reuse independently of the policies.

An author prompt may recur while all setting and object strings are new.
Control for this by recording exact reuse, word overlap and a paired
cluster resample over broad topic prompts, with their actual multiplicity.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import itertools
import json
import re
import numpy as np

from .assembly import A, source, norm, eventgrams, content, grams
from .engine import RUN, identity, checksum
from .make import load, SPLITS, RESULTS
from .sources import DOMAINS
from .seal import commit
from .search import SEEDS

HERE = RUN/'lineage'


class Near:
    def __init__(self):
        self.size=[]
        self.index=defaultdict(list)

    def add(self, s):
        assert s
        for w in s:
            self.index[w].append(len(self.size))
        self.size.append(len(s))

    def highest(self, s):
        matches=Counter(i for w in s for i in self.index.get(w,()))
        return max((m / (self.size[i]+len(s)-m) for i,m in matches.items()), default=0.)


def stripped(v):
    s=re.sub(r'\b(?:red|blue)\b','mark',v['text'].lower())
    s=re.sub(r'\d+(?::\d+)?','number',s)
    return grams(s.replace('’',"'"),3)


@lru_cache(maxsize=1)
def prompts():
    joint={}
    for part in ['q14-events','sites','sites2']:
        table={}
        for row in source(part):
            assert row['seed'] not in table
            anchor=row['anchor']
            topic=max((v for v in DOMAINS if anchor.startswith(v+(' ' if part=='sites' else '-'))),key=len)
            table[row['seed']] = (anchor,topic)
        joint[part]=table
    return joint


def origin(s):
    fp=RESULTS/f'{s}-audit.jsonl'
    log=json.loads((RESULTS/'manifest.json').read_text())
    assert identity(str(fp)) == log[s]['provenance']
    return list(map(json.loads, fp.open()))


def summaries(items):
    out={}
    for key in ('anchor','topic','part'):
        c=Counter(t[key] for t in items)
        out[key]=dict(unique=len(c),largest=max(c.values()))
        if key=='part':
            out[key]['n']=dict(c)
    for key in ('new','novel_pair','new_items','new_purposes','new_voice_structure','new_fit'):
        out[key]=sum(t[key] for t in items)
    for key in ('event','voice','unlexicalized'):
        v=np.array([t[key] for t in items])
        out[key]=dict(max=float(v.max()), quantiles=np.quantile(v,[.5,.9,.99]).tolist(),
                      ge_057=int((v>=.57).sum()), equals_one=int((v==1).sum()))
    return out


def describe():
    prompt_bank=prompts()
    topics=set()
    seen_anchors=set()
    fit=set()
    event,voice,simplified=Near(),Near(),Near()
    seen_items=set()
    seen_goals=set()
    seen_assign=set()
    profile={}
    for s,n in SPLITS:
        docs=origin(s)
        instances=[]
        rows=load(s)[::4]
        assert len(docs)==n==len(rows)
        for obj,row in zip(docs,rows,strict=True):
            e=obj['event']
            assert e['id']==row['source']
            tag,topic=prompt_bank[e['part']][e['id']]
            _,a,b,c,d=map(norm,e['fields'])
            v=obj['voices']
            sim_event=event.highest(eventgrams(e['fields']))
            sim_voice=max(voice.highest(content(x)) for x in v)
            sim_strip=max(simplified.highest(stripped(x)) for x in v)
            assert sim_event<.65 and sim_voice<.57
            instances.append(dict(source=e['id'],anchor=tag,topic=topic,part=e['part'],
                new=tag not in seen_anchors,new_fit=tag not in fit,
                new_items=not seen_items.intersection({a,c}),new_purposes=not seen_goals.intersection({b,d}),
                novel_pair=not seen_assign.intersection({(a,b),(c,d)}),
                event=sim_event,voice=sim_voice,unlexicalized=sim_strip,new_voice_structure=sim_strip<.57))
        for obj in docs:
            e=obj['event']
            _,a,b,c,d=map(norm,e['fields'])
            event.add(eventgrams(e['fields']))
            seen_items.update((a,c))
            seen_goals.update((b,d))
            seen_assign.update(((a,b),(c,d)))
            for v in obj['voices']:
                voice.add(content(v))
                simplified.add(stripped(v))
        assert len({t['anchor'] for t in instances})==n
        seen_anchors.update(t['anchor'] for t in instances)
        if s=='fit':fit=seen_anchors.copy()
        topics.update(t['topic'] for t in instances)
        profile[s]=summaries(instances)
        commit(HERE/f'{s}.json',instances)
        p=profile[s]
        print(s,n,'distinct topic',p['topic']['unique'],'new tags',p['new'],'new object both',p['new_items'],
              'new goals both',p['new_purposes'],'new assignments',p['novel_pair'],
              'normalized same',p['unlexicalized']['equals_one'],'normalized near',p['unlexicalized']['ge_057'])
    commit(HERE/'overlap.json',profile)


def resample(d,topics,draws=10000):
    x=np.asarray(d,float)
    unique,idx=np.unique(topics,return_inverse=True)
    assert x.shape==idx.shape and len(unique)>1
    n=len(unique)
    sums=np.bincount(idx,weights=x)
    mass=np.bincount(idx)
    assert abs(x.mean()-sums.sum()/mass.sum())<1e-11
    rng=np.random.default_rng(9145)
    trials=[]
    over=0
    for j in range(0,draws,500):
        shape=(min(500,draws-j),n)
        pick=rng.integers(n,size=shape)
        trials.extend(sums[pick].sum(axis=1)/mass[pick].sum(axis=1))
        permutations=rng.choice([-1.,1.],size=shape)@sums/mass.sum()
        over+=np.sum(abs(permutations)>=abs(x.mean())-1e-14)
    low,high,upper=np.quantile(trials,[.025,.975,.95]).tolist()
    return dict(n_clusters=n,n_sources=len(x),delta=float(x.mean()),p=float(1+over)/(1+draws),
                lower=low,upper=high,upper95=upper,topic_mean=float(np.mean(sums/mass)))


def sensitivity(b,s):
    if s=='test':
        from .seal import finished
        finished(b)
    from .measure import inference
    docs=json.loads((HERE/f'{s}.json').read_bytes())
    topics=[x['topic'] for x in docs]
    folder=RUN/'analysis'/s/str(b)
    def extract(method,metric):
        data=[]
        for t in SEEDS:
            x=json.loads((folder/f'{method}-{t}.json').read_text())['groups']
            assert [r['source'] for r in x]==[d['source'] for d in docs]
            data.append([v[metric] for v in x])
        return np.array(data)
    results={}
    for metric in ('joint','hit','unsupported','full'):
        m=extract('paired',metric)-extract('hidden',metric)
        d=m.mean(axis=0)
        overall=resample(d,topics)
        metrics={}
        for ft in ('new','new_fit','new_items','new_purposes','novel_pair','new_voice_structure'):
            keep=[v[ft] for v in docs]
            if sum(keep)>1:
                metrics[ft]=inference(d[keep],safety=metric=='unsupported')
        results[metric]=dict(topics=overall,subsets=metrics)
        print(b,s,metric,overall['n_clusters'],*[round(100*overall[x],2) for x in
              ('delta','lower','upper')],'new anchor',metrics['new']['n'], round(100*metrics['new']['delta'],2))
    commit(HERE/f'by-topic-{s}-{b}.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['dev','test'])
    a=p.parse_args()
    if a.split:
        for size in (4,8):sensitivity(size,a.split)
    else:describe()
