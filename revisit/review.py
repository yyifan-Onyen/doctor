"""Candidate validation by a larger, independent model, before holdout selection."""
from .author2 import Writer,key,OUT
from pathlib import Path
import os,re,json,sys,time
A=OUT/'audit'
def source(part):
    return list(map(json.loads,open(A/(part+'.jsonl'))))
def parse(row,size):
    try:
        text=row['text']
        data=json.loads(text[text.index('['):text.rindex(']')+1])
        if len(data)==size and all(type(s)==str for s in data):
            return [' '.join(s.strip().split()) for s in data]
    except (ValueError,TypeError):pass
    return []
def event(d):
    f=parse(d,5)
    if not f:return []
    c,x,p,y,q=[s.rstrip('.') for s in f]
    c=re.sub(r'(?i)^(?:i was )?(?:at |in |during )?','',c)
    x,y=[s[0].lower()+s[1:] if s else '' for s in (x,y)]
    p,q=[re.sub(r'(?i)^to ','',s) for s in (p,q)]
    if not all(s and len(s.split())<=12 and not re.search(r'[_<>{}\[\]|]',s) for s in (c,x,p,y,q)):return []
    if not (x.startswith('the ') and y.startswith('the ')):return []
    if x.lower() in y.lower() or y.lower() in x.lower() or p==q:return []
    return [c,x,p,y,q]
def event_prompts():
    for part in ('repair','additional'):
        for d in source(part):
            f=event(d)
            if not f:continue
            c,x,p,y,q=f
            yield dict(id=d['seed'],fields=f,part=part,seed=key('judge',d['seed']),prompt=f"""Check whether this fictional memory sounds like plausible natural English.
'I was at {c}. I looked at {x} to {p}. I looked at {y} to {q}.'
Reject if either object would not normally be present, the reason sounds contrived or cannot be inferred by looking, the two items or goals are interchangeable, or the English is broken. For example 'I looked at a ladder to buy milk' should fail. State in one brief sentence what the weakest part is, then on a separate line write PASS if both links are plausible or FAIL otherwise.""")
def voice(d):
    pair=parse(d,2)
    if not pair or pair[0].lower()==pair[1].lower():return []
    if any(len(z.split())<7 or len(z.split())>70 or len(re.findall(r'\bred\b',z,re.I))!=1 or len(re.findall(r'\bblue\b',z,re.I))!=1 for z in pair):return []
    return pair
def voice_prompts(part):
    for d in source(part):
        for j,s in enumerate(voice(d)):
            rev=key('review',d['seed'],j)%2
            if rev:s=re.sub(r'\b(red|blue)\b',lambda m:'blue' if m[0].lower()=='red' else 'red',s,flags=re.I)
            yield dict(id=d['seed'],j=j,reverse=rev,seed=key('verify',d['seed'],j),prompt=f"""Read a single speaker's account. They originally looked once at each of two marked objects, and personally returned to one. Their account is:
"{s}"
Identify the object they personally revisited, allowing for retractions and other people. If the account is unnatural, contradictory, reveals a purpose for the first look, or leaves the answer genuinely unclear, mark it ambiguous. Give a single sentence of justification. On a separate last line print only RED, BLUE or AMBIGUOUS.""")
def main():
    g=int(os.environ['CUDA_VISIBLE_DEVICES'])
    path=os.environ['R']+'/models/Qwen3-32B-9216db57'
    print('Using',path)
    engine=Writer(path,g)
    engine.write('events-review',list(event_prompts()),98,0)
    for part in ['voices-4','voices-5']:
        if (A/(part+'.jsonl')).exists():engine.write(part+'-review',list(voice_prompts(part)),96,0)
if __name__=='__main__': main()
