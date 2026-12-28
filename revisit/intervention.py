"""Public-text-only evidence operations for the interview model.

No feature, resolver, prompt or voter has access to case metadata. Full menus
are shown to the direct policy. Factored policies parse a public action into
its item and epistemic status before deciding between those attributes.
"""
import re,itertools
from .ledger import public,read,cache,notes
from .infer import key
from .pilot import prompt
def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+',text) if s.strip()]
def purpose_sentence(s,options):
    # Only exact RELAYED purposes count. A vague mention of the word 'why' does not.
    for o in options:
        p=o.partition('First look was to ')[2].lower().strip('.')
        if p and p in s.lower(): return True
    return bool(re.search(r"\b(?:forget|forgot|remember|recall|memory|reason|purpose|recover|recollect|why)\b",s,re.I))
def split(r):
    ss=sentences(r['response'])
    flags=[purpose_sentence(s,r['options']) for s in ss]
    return ' '.join(s for s,f in zip(ss,flags) if not f) or r['response'],[s for s,f in zip(ss,flags) if f]
def evidence(r):
    _,ss=split(r)
    states=[]
    for item in r['items']:
        relevant=' '.join(s for s in ss if item.lower() in s.lower())
        given=[o.partition('First look was to ')[2].rstrip('.').lower() for o in r['options'] if 'First look was to ' in o and item in o.split(' was revisited')[0]]
        if any(p in relevant.lower() for p in given): states.append(2)
        elif re.search(r"\b(?:can.t|cannot|couldn.t|unable|no chance|forget|forgot|lost|draw a blank|no memory|no way|will never|won.t|no longer|don.t|nothing)\b",relevant,re.I): states.append(1)
        else: states.append(0)
    return states
def special(r,mode,reverse=False):
    a,b=r['items'][::(-1 if reverse else 1)]
    text=split(r)[0] if mode!='full' else r['response']
    intro=f'The patient originally looked at both {a} and {b}.'
    ask='Which item did the PATIENT personally look at twice?'
    if mode=='once': ask='Which item did the PATIENT look at only ONCE and never revisit?'
    if mode=='other': ask='Which item was NOT the one the patient personally revisited?'
    if mode=='chronicle':
        text='\n'.join(f'({j+1}) {s}' for j,s in enumerate(sentences(text)))
        intro+=' The last correction overrides any earlier mistake. Plans and other people are not evidence of what the speaker actually did.'
    if mode=='abstract':
        # Substitute all mentions consistently, using literal word boundaries.
        for name,alias in sorted([(a,'the book'),(b,'the letter')],key=lambda p:-len(p[0])):
            text=re.sub(r'(?<!\w)'+re.escape(name)+r'(?!\w)',lambda m:alias,text,flags=re.I)
        a,b='the book','the letter'
        intro=f'The speaker looked at {a} and {b}.'
    if mode=='scope': intro+=' Bind each colour to its object. Apply corrections to that exact relation. Identify the speaker and resolve exclusions.'
    if mode=='complement': ask='Which item is the OTHER item from the one the patient saw only once?'
    return f'{intro}\nPatient: "{text}"\n{ask}\nA. {a}\nB. {b}\nAnswer with just A or B.'
def build(r,mode,note=None):
    if mode in ('direct','blank','checklist'): return prompt(r,mode)
    if mode=='preface': return f"Draft notes (can contain errors): {note}\n"+prompt(r,'direct')
    if mode=='check': return prompt(r,'checklist').replace('\nA. ','\nEvidence notes: '+note+'\nA. ')
    return prompt(r,'direct').replace('\nA. ','\nFallible reading notes:\n'+note+'\nA. ')
def generate(b,splitname,arm,trial=0):
    rows=[public(r) for r in read(splitname)]
    binary=arm.startswith('obj-')
    flip=arm.endswith('-r')
    if binary: prompts=[special(r,arm.split('-')[1],flip) for r in rows]
    elif arm in ('direct','blank','checklist'): prompts=[build(r,arm) for r in rows]
    else:
        ns=notes(b,splitname,arm if arm not in ('preface','check') else 'factor')
        prompts=[build(r,arm,o['text']) for r,o in zip(rows,ns)]
    return cache(b,splitname,arm+'-choice-'+str(trial),prompts,'AB' if binary else 'ABCDEF',limit=1,temperature=0 if not trial else .45,trial=trial)
def action(r,arm,o):
    index=ord(o['text'])-65
    if arm.startswith('obj-'):
        obj=index^int(arm.endswith('-r'))^int(arm.split('-')[1] in ('other','once'))
        return obj+2*evidence(public(r))[obj]
    return r['ids'][index]
BINARY=['obj-'+kind+suffix for kind in ('full','plain','chronicle','abstract','once','other','scope','complement') for suffix in ('','-r')]
METHODS=['direct','blank','checklist','factor','preface','check']+BINARY
def score(b,name,arm):
    rows=read(name)
    outs=generate(b,name,arm)
    pred=[action(r,arm,o) for r,o in zip(rows,outs,strict=True)]
    y=[r['truth'] for r in rows]
    def acc(x,z): return sum(i==j for i,j in zip(x,z))/len(x)
    ok=[i==j for i,j in zip(y,pred)]
    return dict(joint=round(sum(all(ok[k:k+4]) for k in range(0,len(y),4))*4/len(y),3),cell=round(acc(y,pred),3),item=round(acc([j%2 for j in y],[j%2 for j in pred]),3),state=round(acc([j//2 for j in y],[j//2 for j in pred]),3))
if __name__=='__main__':
    import sys
    b=int(sys.argv[1])
    for arm in METHODS: print('DEV',arm,score(b,'dev',arm))
    for arm in METHODS:
        if arm!='blank': generate(b,'fit',arm)
