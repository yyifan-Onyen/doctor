"""Evidence isolation ablations for development only. Generate all notes before scoring."""
from .intervention import special,split,public,read,action
from .ledger import cache
from .probes import OPS
import time,sys
QUERIES={
    'contrast':'For each item in turn, explain whether the speaker personally saw it twice or only once. Check who performed each action. Reject any earlier account that was withdrawn. End by naming only the item the speaker revisited.',
    'eliminate':'Which item did the speaker personally see ONCE? Find it by following any corrections and resolving what each mark refers to. The remaining item was seen TWICE. State both results explicitly.',
    'normalize':'Restate the final facts only. Delete all retracted claims. Replace pronouns and marks by object names, and label the person who acted. Describe how often each object was looked at by the speaker.',
    'bind':'Write the correspondence between markers and items AFTER all corrections. Which marker, if any, did the speaker NOT return to? Use those correspondences to determine the name of the revisited object. Never guess from the order of mention.',
    'verify':'The speaker saw each object at least once, and returned to exactly one. Work out both possible accounts. Compare each to the final evidence. Which account survives? Answer with the exact name of the object seen again.',
    'quote':'Extract the shortest verbatim clause that fixes the repeat visit. Include any clauses that identify the referent and any later corrections. Do not choose an action.',
}
def extract(r,mode):
    a,b=r['items']
    text=split(r)[0]
    return f"I looked at {a} and {b}.\nMy account: {text}\n{QUERIES[mode]} Keep the analysis under 95 words."
def second(r,n,mode):
    text=special(r,'plain')
    return text.replace('Which item did','Notes from an earlier reading (may be wrong): '+n+'\nWhich item did')
def views(b,name,mode,trial=0):
    records=read(name)
    rows=[public(x) for x in records]
    notes=cache(b,name,f'iso-{mode}-{trial}',[extract(r,mode) for r in rows],limit=164,temperature=0 if trial==0 else .8,trial=trial)
    return cache(b,name,f'iso-{mode}-choice-{trial}',[second(r,x['text'],mode) for r,x in zip(rows,notes)],'AB',1,trial=trial)
def run(b):
    for mode in QUERIES:
        for name in ('dev','fit'):
            for trial in (0,27,37,47):
                outs=views(b,name,mode,trial)
                if name=='dev':
                    rows=read(name)
                    ok=[action(r,'obj-plain',o)==r['truth'] for r,o in zip(rows,outs)]
                    print(b,name,mode,trial,sum(ok)/len(ok),sum(all(ok[i:i+4]) for i in range(0,len(ok),4))/128)
if __name__=='__main__':run(int(sys.argv[1]))
