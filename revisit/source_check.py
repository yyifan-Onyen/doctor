"""Post-selection source audit by an additional local reader.

Separately permute reasoning targets and inputs. This audit has no ability
to change the cohort or fit any decision rule. Some everyday goals can be
satisfied by either item, so distinguish ambiguity from direct contradiction.
"""
from collections import Counter,defaultdict
import os,random,re
from .author2 import Writer,hardware
from .assembly import A,QUEUE,NTEST,key
from .make import sources
from .review import source


def items():
    records=iter(sources())
    for phase,n in QUEUE+[('test',NTEST)]:
        for i in range(n):
            d=next(records)
            c,x,p,y,q=d['fields']
            for rep in range(2):
                k=key('triage',d['id'])
                inv=(k//2+rep)%2
                rev=k%2
                a,b=(x,y)[::1-2*rev]
                u,v=(p,q)[::1-2*(inv^rev)]
                yield dict(id=d['id'],phase=phase,rep=rep,expected='BA' if inv else 'AB',
                        seed=key('third',d['id'],rep),prompt=f"""Check the plausibility of a fictional memory set at {c}.
Two things the speaker saw, in order, were (1) {a} and (2) {b}.
Here are the two reasons, each used once, in a possibly different order.
A. To {u}.
B. To {v}.
Which assignment makes ordinary sense? If both assignments work, say BOTH. If there is no plausible full assignment or the wording makes no sense, say NONE. Otherwise say AB for reason A followed by reason B, or BA for reason B followed by reason A. Give a brief justification and finish on a new line with exactly AB, BA, BOTH or NONE.""")


class Reviewer(Writer):
    def __init__(self):
        from vllm import LLM
        from transformers import AutoTokenizer
        hardware(4)
        path=os.environ['R']+'/models/gpt-oss-120b-b5c939de'
        self.oss=True
        self.tok=AutoTokenizer.from_pretrained(path)
        self.llm=LLM(model=path,dtype='bfloat16',max_model_len=768,max_num_seqs=128,
             gpu_memory_utilization=.94,disable_log_stats=True,generation_config='vllm',seed=398)


def report():
    results=defaultdict(lambda:defaultdict(list))
    for z in source('reason-120'):
        m=re.search(r'\b(AB|BA|BOTH|NONE)\W*$',z['text'].upper())
        if not m or z['finish']!='stop':label='invalid'
        elif m[1] in ('BOTH','NONE'):label=m[1]
        else:label='match' if m[1]==z['expected'] else 'swap'
        results[z['phase']][z['id']].append(label)
    for phase,groups in results.items():
        assert all(len(b)==2 for b in groups.values())
        print(phase,len(groups),Counter(tuple(sorted(b)) for b in groups.values()))


if __name__=='__main__':
    if not (A/'reason-120.jsonl').exists():
        prompt_list=list(items())
        Reviewer().write('reason-120',prompt_list,86,0)
    report()
