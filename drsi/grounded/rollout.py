"""Branch the same public history into an exact-scored form and a patient-facing answer."""
from string import ascii_uppercase
from ..interview import msg, row, rpc
from .benchmark import CARD, STATES, SYSTEM, form, response, score, seed, start

from .reader import prompt

def infer(role, histories, seeds, *, adapter=None, temp=0, alphabet=None, limit=80):
    items=rpc(role,dict(rows=[row(h,s) for h,s in zip(histories,seeds,strict=True)],adapter=adapter,
                        temperature=temp,alphabet=alphabet,max_tokens=limit))
    if len(items)!=len(histories) or (alphabet and any(o["text"] not in list(alphabet) for o in items)):
        raise RuntimeError("Incomplete batch or invalid constrained response")
    return items

def labels(role, histories, seeds, alphabet, adapter=None, temp=0):
    return [ascii_uppercase.index(o["text"]) for o in infer(role,histories,seeds,adapter=adapter,temp=temp,alphabet=alphabet)]

def histories(episodes, card=False):
    return [[msg("system",SYSTEM+(CARD if card else ""))]+e["history"] for e in episodes]

def decide(cases, adapter, sample=0, train=False, role="doctor", mode="plain", rep=0, card=None):
    if card is None:
        card=mode=="card" or (train and sample>0)
    temp=.85 if train else 0
    eps=[dict(id=c["id"],pair=c["pair"],family=c["family"],sample=sample,questions=[],history=[msg("user",start(c))]) for c in cases]
    for turn in range(2):
        seeds=[seed(rep,c["pair"],sample,turn) for c in cases]
        if mode=="oracle":
            chosen=[c["menus"][turn].index(c["target"]*2+turn) for c in cases]
        elif mode=="position":
            chosen=[0]*len(cases)
        else:
            chosen=labels(role,histories(eps,card),seeds,"ABCDE",adapter,temp)
        for c,e,pos in zip(cases,eps,chosen):
            e["questions"].append(c["menus"][turn][pos])
            e["history"].extend([msg("assistant",ascii_uppercase[pos]),msg("user",response(c,e["questions"],turn))])
    prompts=histories(eps,card)
    for h,c in zip(prompts,cases):
        h[-1]=msg("user",h[-1]["content"]+"\n"+form(c))
    pos=labels(role,prompts,[seed(rep,c["pair"],sample,3) for c in cases],"ABCDEFGHI",adapter,temp)
    for c,e,j in zip(cases,eps,pos):
        e["decision"]=list(STATES[c["forms"][j]])
        e["decision_score"]=score(c,e["questions"],e["decision"])
    return eps

def decode(replies, focuses):
    results=[]
    for k in range(2):
        hs=[prompt(t,f,k) for f,t in zip(focuses,replies,strict=True)]
        results.append(labels("reader",hs,[1763+k]*len(hs),"ABCD"))
    return list(map(list,zip(*results)))

def prose(cases,eps,adapter,draft=0,train=False,role="doctor",mode="plain",rep=0,card=None):
    if card is None:
        card=mode=="card" or (train and draft==1)
    hs=histories(eps,card)
    seeds=[seed(rep,c["pair"],draft,9) for c in cases]
    temp=.75 if train else 0
    outputs=infer(role,hs,seeds,adapter=adapter,temp=temp,limit=192)
    retry=[i for i,o in enumerate(outputs) if o["finish"]=="length"]
    if retry:
        longer=infer(role,[hs[i] for i in retry],[seeds[i] for i in retry],adapter=adapter,temp=temp,limit=384)
        for i,o in zip(retry,longer):
            outputs[i]=o
    from .quoted import read_evidence
    replies=[o["text"] for o in outputs]
    focuses=[c["focus"] for c in cases]
    cited=[[] for _ in outputs] if train else read_evidence(replies,focuses)
    readings=decode(replies,focuses) if train else [[a["code"] for a in v] for v in cited]
    result=[]
    for c,e,o,meaning,quotes in zip(cases,eps,outputs,readings,cited):
        valid=bool(o["text"]) and o["finish"]=="stop"
        result.append(dict(reply=o["text"],finish=o["finish"],meaning=meaning,valid=valid,evidence=quotes,
                           prose_score=score(c,e["questions"],meaning) if valid else 0))
    return result
