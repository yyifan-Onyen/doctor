"""Feedback-limited search. Selection and external certification are separate."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import random
from .record import public,grade,LETTERS
from .infer import key
from .make import load
from .policy import ORIGIN,LOCAL,CANON,SYMMETRIC,AXES,changes,render,read_columns,menu,prompt_change
from .engine import RUN,atomic,checksum

SEEDS=(27,37,47)
SIZES=(4,8)
LIMIT=32768


def config_tuple(cfg):
    return tuple(tuple(x) for x in cfg)


def flat(groups):
    return [4*j+q for j in groups for q in range(4)]


def joint(scores):
    assert len(scores)%4==0
    return [int(all(scores[i:i+4])) for i in range(0,len(scores),4)]


def count_changes(before,after):
    assert len(before)==len(after) and before
    fixes=sum(int(x<y) for x,y in zip(before,after))
    breaks=sum(int(x>y) for x,y in zip(before,after))
    return dict(n=len(before),fixes=fixes,breaks=breaks,net=fixes-breaks)


def best_key(d):
    return d['net']/d['n'],-d['breaks']/d['n']


@dataclass
class Outcomes:
    hit:list
    harm:list

    def prepend(self,other):
        return Outcomes(other.hit+self.hit,other.harm+self.harm)


def rankinfo(before,after,paired):
    # Returning a single projected score is important. An unpaired ranker
    # cannot use the other members, case identifier, or order as a tiebreak.
    if paired:return count_changes(joint(before.hit),joint(after.hit))
    return count_changes(before.hit,after.hit)


def eligible(before,after):
    # Common, external provenance check. Return just one eligibility bit.
    return sum(any(before.hit[i+k]<after.hit[i+k] for k in range(4))
               for i in range(0,len(before.hit),4))>=2


def audit(before,after):
    x=rankinfo(before,after,True)
    harm=sum(after.harm)-sum(before.harm)
    n=x['n']
    accepted=(192*x['net']>=4*n and 192*x['breaks']<=5*n and 100*harm<=4*n)
    return x|dict(unsupported_delta=harm/(4*n),accepted=accepted)


class Bank:
    """The ranker receives binary feedback only for charged evaluations."""
    def __init__(self,b,kind='evidence',engine=None):
        self.b=b
        self.kind=kind
        self.engine=engine
        self.episodes={s:load(s) for s in ('fit','screen','confirm')}
        self.turns={s:[public(r) for r in data] for s,data in self.episodes.items()}
        self.values={s:read_columns(b,t,s) for s,t in self.turns.items()} if kind=='evidence' else {}
        self.origin=ORIGIN if kind=='evidence' else ((),)
        self.remember={}

    def edits(self,cfg):
        if self.kind=='evidence':return changes(cfg)
        return [('p'+str(i),(tuple(sorted(cfg[0]+(i,))),)) for i in range(12) if i not in cfg[0]]

    def evaluate(self,split,groups,cfg):
        idx=flat(groups)
        if self.kind=='evidence':
            actions=[render(self.turns[split][j],self.values[split][j],cfg) for j in idx]
        else:
            # Deduplicate deterministic work across seeds. Matching is
            # by exact prompt, without access to the label or the score.
            extra=' '.join(prompt_change(k) for k in cfg[0])
            wanted=[j for j in idx if (split,j,cfg) not in self.remember]
            if wanted:
                texts=[menu(self.turns[split][j],'base',extra) for j in wanted]
                tag='sentence-'+checksum([cfg,wanted])[:16]
                results=self.engine.run(split,tag,texts,LETTERS)
                for j,r in zip(wanted,results,strict=True):self.remember[split,j,cfg]=r['text']
            actions=[self.remember[split,j,cfg] for j in idx]
        results=[grade(self.episodes[split][i],a) for i,a in zip(idx,actions,strict=True)]
        return Outcomes([v['hit'] for v in results],[v['unsupported'] for v in results])


class Budget:
    def __init__(self,bank):
        self.bank=bank
        self.feedback=0
        self.calls=[]
    def ask(self,phase,split,groups,cfg):
        self.feedback+=4*len(groups)
        assert self.feedback<=LIMIT
        result=self.bank.evaluate(split,groups,cfg)
        self.calls.append(dict(phase=phase,split=split,groups=groups,cfg=cfg,feedback=4*len(groups),
                               receipt=checksum([groups,cfg,result.hit,result.harm])))
        return result


def pick(x,indices):
    idx=flat(indices)
    return Outcomes([x.hit[i] for i in idx],[x.harm[i] for i in idx])


def randomization(seed,step,n_edits):
    rng=random.Random(key('fitorder',seed,step))
    groups=rng.sample(range(320),320)
    order=random.Random(key('changeorder',seed,step)).sample(range(n_edits),n_edits)
    # Balanced incomplete blocks. Each source gets exactly three candidate
    # readings. Every edit has either floor(768/M) or ceil(768/M) sources.
    blocks=[[] for _ in order]
    for n in range(256*3):blocks[order[n%n_edits]].append(n//3)
    assert sum(map(len,blocks))==768 and all(len(set(b))==len(b) for b in blocks)
    return groups[:256],groups[256:],order,blocks


def learn(bank,seed,paired):
    cfg=bank.origin
    pay=Budget(bank)
    rounds=[]
    streak=0
    for j in range(4):
        start=pay.feedback
        edits=bank.edits(cfg)
        fit,replay,order,blocks=randomization(seed,j,len(edits))
        base=pay.ask('discover','fit',fit,cfg)
        records=[]
        for i in order:
            label,new=edits[i]
            indices=blocks[i]
            before=pick(base,indices)
            after=pay.ask('discover','fit',[fit[k] for k in indices],new)
            records.append(dict(label=label,cfg=new,eligible=eligible(before,after),
                                score=rankinfo(before,after,paired)))
        assert pay.feedback-start==4096
        candidates=[d for d in records if d['eligible']]
        candidates.sort(key=lambda d:best_key(d['score']),reverse=True)
        result=dict(round=j+1,origin=cfg,edits=records,ranking=[d['label'] for d in candidates[:4]],
                    proposed=None,accepted=False)
        if candidates:
            screen=list(range(j*64,(j+1)*64))
            old_r=pay.ask('replay','fit',replay,cfg)
            old_s=pay.ask('screen','screen',screen,cfg)
            old=old_s.prepend(old_r)
            scores=[]
            for d in candidates[:4]:
                new_r=pay.ask('replay','fit',replay,d['cfg'])
                new_s=pay.ask('screen','screen',screen,d['cfg'])
                scores.append(dict(label=d['label'],cfg=d['cfg'],score=rankinfo(old,new_s.prepend(new_r),paired)))
            champion=max(scores,key=lambda d:best_key(d['score']))
            candidate=champion['cfg']
            confirm=list(range(192*j,192*(j+1)))
            before=pay.ask('confirm','confirm',confirm,cfg)
            after=pay.ask('confirm','confirm',confirm,candidate)
            cert=audit(before,after)
            result.update(screen=scores,proposed=champion['label'],audit=cert,accepted=cert['accepted'])
            if cert['accepted']:cfg=candidate
        result.update(end=cfg,feedback=pay.feedback-start)
        assert result['feedback']<=8192
        rounds.append(result)
        streak=0 if result['accepted'] else streak+1
        if streak>=3:break
    return dict(size=bank.b,mode=bank.kind,paired=paired,seed=seed,config=cfg,rounds=rounds,
                feedback=pay.feedback,ledger=pay.calls)


def one_shot(bank):
    assert bank.kind=='evidence'
    p=Budget(bank)
    pool=[c for _,c in changes(ORIGIN)]+[LOCAL,CANON,SYMMETRIC]
    assert len(set(pool))==len(pool)==15
    def compare(phase,split,n,pool):
        groups=list(range(n))
        old=p.ask(phase,split,groups,ORIGIN)
        info=[]
        for cfg in pool:
            new=p.ask(phase,split,groups,cfg)
            info.append(dict(cfg=cfg,score=rankinfo(old,new,True),eligible=eligible(old,new)))
        return sorted(info,key=lambda x:(x['eligible'],*best_key(x['score'])),reverse=True)
    first=compare('discover','fit',320,pool)
    second=compare('screen','screen',256,[x['cfg'] for x in first[:5]])
    cfg=second[0]['cfg']
    confirm=list(range(768))
    check=audit(p.ask('confirm','confirm',confirm,ORIGIN),p.ask('confirm','confirm',confirm,cfg))
    assert p.feedback==LIMIT
    return dict(size=bank.b,mode='single',paired=True,seed=None,config=cfg if check['accepted'] else ORIGIN,
                initial=first,screen=second,audit=check,feedback=p.feedback,ledger=p.calls)


def save(bank):
    b=bank.b
    where=RUN/'search'/str(b)
    paths=[]
    for seed in SEEDS:
        pair=[]
        for paired in ([True,False] if bank.kind=='evidence' else [True]):
            tag='paired' if paired else 'hidden'
            r=learn(bank,seed,paired)
            pair.append([q for q in r['ledger'][:13] if q['phase']=='discover'])
            p=where/f'{bank.kind}-{tag}-{seed}.json'
            paths.append((p,r))
        if len(pair)==2:assert len(pair[0])==13 and pair[0]==pair[1]
    if bank.kind=='evidence':
        paths.append((where/'single.json',one_shot(bank)))
    for p,r in paths:
        if p.exists():assert checksum(json.loads(p.read_text()))==checksum(r)
        else:atomic(p,r)
        print(p.name,r['feedback'],r['config'])


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('b',type=int,choices=SIZES)
    arg=a.parse_args()
    save(Bank(arg.b))
