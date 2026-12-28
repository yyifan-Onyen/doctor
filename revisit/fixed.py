"""Baselines that require only public inputs and a frozen model."""
from collections import Counter,defaultdict
from heapq import nlargest
from math import log
import re
from .record import public,LETTERS,read,grade
from .engine import RUN,cached,checksum
from .make import load
from .policy import menu,first_pass,summarize,query,generate,free,read_columns,render,AXES,ORIGIN,LOCAL,CANON,SYMMETRIC
from .heuristics import mechanical,decide,decision_stats
from .strong_rules import answer,comparative

DIRECT=('base','raw','blank','checklist','double')
CONFIGS={'whole':ORIGIN,'local':LOCAL,'canonical':CANON,'symmetric':SYMMETRIC}


class BM25:
    def __init__(self,documents,examples):
        self.docs=examples
        self.postings=defaultdict(list)
        counts={i:Counter(self.tokenize(text)) for i,text in documents.items()}
        mean=sum(sum(x.values()) for x in counts.values())/len(counts)
        df=Counter(t for c in counts.values() for t in c)
        for i,c in counts.items():
            z=1.2*(.25+.75*sum(c.values())/mean)
            for t,n in c.items():
                self.postings[t].append((i,log(1+(len(counts)-df[t]+.5)/(df[t]+.5))*2.2*n/(n+z)))

    @staticmethod
    def tokenize(text):
        return re.findall(r'\b\w+\b',text.lower())

    def get(self,text,n=2):
        scores=defaultdict(float)
        for w in sorted(set(self.tokenize(text))):
            for i,r in self.postings.get(w,()):scores[i]+=r
        return '\n\n'.join(self.docs[i] for i in nlargest(n,scores,key=lambda j:(scores[j],-j)))


def retrieval(b,trial):
    from drsi.last_question import sample_pool
    rows=load('fit')
    correct={i:y for i,y,z in sample_pool(rows,cached(b,'fit','base'),trial,128) if z}
    examples={}
    documents={}
    for i,letter in correct.items():
        turn=public(rows[i])
        documents[i]=turn.dialog()
        examples[i]=turn.dialog()+'\nSuccessful decision: '+turn.options[LETTERS.index(letter)]
    return BM25(documents,examples)


def pre(
    engine,split,turns,alg='base',note='',path=None,tag=None,
):
    if alg=='double':
        notes=engine.run(split,'note',[first_pass(t) for t in turns],None,limit=80)
        prompts=[menu(t,alg,'A preliminary reading follows. Check it against the record.\n'+
                   (o['text'] if o['finish']=='stop' else '[incomplete]')) for t,o in zip(turns,notes,strict=True)]
    elif alg=='bm25':
        bank=retrieval(engine.b,int(note))
        prompts=[menu(t,'base','Two examples from other interviews follow.\n'+bank.get(t.dialog())) for t in turns]
    else:
        prompts=[menu(t,alg,note) for t in turns]
    return engine.run(split,tag or alg,prompts,LETTERS,adapter=path)


def combined(turn,values,fix_numbers=False):
    # Additional comparator with full knowledge of the public key grammar.
    # A numeral reading is used only for a stated comparison.
    from .policy import evidence
    e=read(turn)
    numeric=comparative(e) if fix_numbers else None
    person=numeric if numeric is not None else int(evidence(turn,values,SYMMETRIC)[1]<0)
    return e.legal()[mechanical(e)^person]


def fixed_methods(b,rows,split):
    turns=[public(r) for r in rows]
    values=read_columns(b,turns,split)
    predictions={tag:[LETTERS.index(v['text']) for v in cached(b,split,tag)] for tag in DIRECT}
    predictions['rules']=[answer(t) for t in turns]
    for name,config in CONFIGS.items():
        predictions[name]=[render(t,s,config) for t,s in zip(turns,values)]
    for name,rule in [('key_reader',False),('key_numbers',True)]:
        predictions[name]=[combined(t,s,rule) for t,s in zip(turns,values)]
    return predictions


def prepare(engine,split):
    data=load(split)
    turns=[public(r) for r in data]
    if split=='dev':
        for name in DIRECT:pre(engine,split,turns,name)
    elif split=='fit':
        pre(engine,split,turns)
    generate(engine,turns,split)
    if split=='dev':
        for name,answers in fixed_methods(engine.b,data,split).items():
            print('dev',engine.b,name,decision_stats(data,answers),flush=True)


def post(engine,split,turns,adapter=None,tag='end'):
    # Generate a standardized outcome for each potential first question.
    # At evaluation only the answer to the chosen question is used.
    prompts=[]
    for t in turns:
        e=read(t)
        for j,item in enumerate(e.items):
            q=f'Why did you first look at {item}?'
            w=("I cannot remember why, even now." if e.status[j]==1 else
               f'I first looked at it to {e.purpose[j]}.')
            prompts.append(summarize(t,q,w))
    return engine.run(split,tag,prompts,LETTERS,adapter=adapter)


def completions(data,answers,post_answers):
    assert len(post_answers)==2*len(data)
    outcomes=[]
    for i,(r,y) in enumerate(zip(data,answers,strict=True)):
        action=grade(r,y)
        a=r['ids'][y] if 0<=y<6 else -1
        if a in (0,1):
            final=r['ids'][LETTERS.index(post_answers[i*2+a]['text'])]
        else:final=a
        target=r['truth']%2
        expected=target+4 if r['truth']<2 else r['truth']
        final_ok=int(final==expected)
        oracle=r['ids'][LETTERS.index(post_answers[i*2+target]['text'])]
        outcomes.append(action|dict(final=final_ok,closed=int(action['hit'] and final_ok),
                        post_unsupported=int(final>=2 and final!=expected),
                        oracle=int(oracle==expected) if r['truth']<2 else None))
    return outcomes
