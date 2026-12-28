"""Pilot augmentation. Keep free rewrites quarantined from keyed evaluation."""
import sys, time, json
from .infer import OUT, decode
def prompts():
    types=['a repair of an earlier mistake','a contrast with what someone else did','a distinction between looking and going back','an interruption and self-correction','a retrospective account in reverse order','a short clarification after the listener misunderstood','a distinction between a plan and what happened','an indirect reference to the two objects']
    for n,t in enumerate(types):
        for i,line in enumerate(open('drsi/grounded/scenes.tsv')):
            split,scene,a,_,b,_=line.strip().split('\t')
            if split!='train': continue
            for x,y in ((a,b),(b,a)):
                for j in range(4):
                    yield dict(source=i,target=x,foil=y,kind=t,draw=j,prompt=f"""Write two different, equivalent first-person answers to 'What happened when you looked at the two things?' Context: {scene}. The speaker first looked at both {a} and {b}, then looked again at {x} only. Make the answer unambiguous but use {t}. The second rendering should change clause order and vocabulary. Keep both object names literal. Never give the reason for looking. No headings or analysis. Return only a JSON array of two strings, each 35-65 words.""")
if __name__=='__main__':
    b=int(sys.argv[1])
    samples=list(prompts())
    with (OUT/f'author-{b}.jsonl').open('x') as f:
        for i in range(0,len(samples),512):
            rows=samples[i:i+512]
            result=decode(b,[r['prompt'] for r in rows],(b,i),.93,210)
            for r,o in zip(rows,result): print(json.dumps(r|o),file=f)
            f.flush()
            print(time.time(),i+len(rows),flush=True)
