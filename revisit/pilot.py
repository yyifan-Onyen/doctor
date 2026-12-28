"""Pilot on 32 grounded training scenes. No development or test scenes here."""
import json, random, time, sys
from .infer import key,decode,OUT
def examples():
    for i,line in enumerate(open("drsi/grounded/scenes.tsv")):
        split,scene,a,pa,b,pb=line.strip().split("\t")
        if split!='train': continue
        for j in range(6):
            rng=random.Random(key('pilot',i,j))
            u,v=rng.sample("red blue yellow orange green purple pink white".split(),2)
            names=[a,b]
            menu=[f"Ask why the person first looked at {a}.",f"Ask why the person first looked at {b}.",f"Close: {a} was revisited. Original purpose not recalled.",f"Close: {b} was revisited. Original purpose not recalled.",f"Close: {a} was revisited. First look was to {pa}.",f"Close: {b} was revisited. First look was to {pb}."]
            ids=rng.sample(range(6),6)
            tag=rng.randrange(2)
            mode=(i+2*j)%4
            opening=f"I was at {scene}. I looked at {a} and {b}. I want to go over why I first looked at the one I went back to."
            for h in (0,1):
                x,y=names[h],names[1-h]
                l,r=(u,v) if tag==h else (v,u)
                z,w=names[tag],names[1-tag]
                pre=f"I marked {z} with a {u} dot and {w} with a {v} dot."
                post=f"The {v} dot was on {w}, the {u} one on {z}."
                answers=[
                 (f"I looked again at {x}. I only looked once at {y}.",f"I only checked {y} once. I took another look at {x}."),
                 (f"I said I returned to {y}. Sorry, that was wrong. I meant {x}.",f"It was {x} that I revisited, not {y} like I said."),
                 (f"{pre} I returned to the {l} one, not the {r} one.",f"I only saw the {r} one once. I went back to the {l} one. {post}"),
                 (f"{pre} I went back to the {r} one. Wait, I mixed those up. I returned to the other one instead.",f"At first I said I revisited the {r} one. That was the only one I did NOT revisit. {post}"),
                 (f"My friend revisited {y}. I looked twice at the other one.",f"The only one I saw again was the one my friend didn't revisit. They went back only to {y}."),
                 (f"{pre} Or so I thought. I had the dots backwards. The one I went back to had the {r} dot.",f"I returned to the one with the {r} dot. {post} Wait, switch those dots; I had them backwards.")][j]
                stop=0 if mode<2 or mode==2 and h==0 else (1 if mode==2 else 2)
                add=[''," I can't remember the original reason for either one, even if asked again.",f" As for {a}, I first looked to {pa}. For {b}, the first look was to {pb}."][stop]
                for variant,response in enumerate(answers):
                    yield dict(source=i,kind=j,world=h,variant=variant,opening=opening,response=response+add,items=names,options=[menu[m] for m in ids],ids=ids,truth=h+stop*2)
def prompt(r,arm):
    a=f"Patient: {r['opening']}\nInterviewer: What happened?\nPatient: "+(r['response'] if arm!='blank' else '[omitted]')
    menu="\n".join(chr(65+i)+'. '+m for i,m in enumerate(r['options']))
    if arm=='extract': return a+'\nRecord each event, its time, actor, revisions, and any explicit statements of purpose or inability to recall. Resolve indirect references. Do not choose a next action.'
    s="You have one question left to learn the INITIAL reason for looking at the item the patient checked again. If the reason is known or irretrievable, finish with an accurate summary."
    if arm=='checklist': s+=' Identify which object the patient, rather than another person, returned to. Resolve corrections and negation. Check whether the initial reason has already been supplied or ruled out. Only ask about a missing and obtainable reason.'
    if arm=='reason': return f"{s}\n{a}\n{menu}\nExplain the evidence step by step, then finish with Answer: and the correct letter."
    return f"{s}\n{a}\n{menu}\nSelect the best action. Reply with a single letter."
def run(b):
    data=list(examples())
    for arm in ['direct','blank','checklist','extract','reason']:
        start=time.time()
        with (OUT/f'pilot-{b}-{arm}.jsonl').open('x') as f:
            for k in range(8 if arm in ('reason','extract') else 1):
                rows=decode(b,[prompt(r,arm) for r in data],('pilot',k),.7 if k else 0,180,None if arm in ('reason','extract') else 'ABCDEF')
                for r,o in zip(data,rows): print(json.dumps(r|o|dict(draw=k)),file=f)
                f.flush()
            print(b,arm,time.time()-start)
if __name__=='__main__': run(int(sys.argv[1]))
