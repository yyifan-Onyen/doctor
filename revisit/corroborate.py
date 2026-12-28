"""Second reading and recovery of five-slot accounts.

Only event text, not eventual questionnaire inputs or scores, is visible
to these readers. Each reading receives a separately randomized colour key.
"""
import json
import os
import re
import sys
from .author2 import Writer, key
from .audit_more import inspect_clauses, inspect_events, singles
from .review import A, source, event
from .settings import prompts


def recovered():
    for r in source('places'):
        m = re.search(r"I was at (.+?)\. I looked at (the .+?) to (.+?)\. I looked at (the .+?) to (.+?)\.", r['text'], re.I)
        if m:
            z = r | {'text': json.dumps(m.groups())}
            if event(z):
                yield z


def expand():
    for d in prompts():
        k = d['anchor']
        yield dict(anchor=k, seed=key('newsites',k),prompt=f"""Write a fictional first-person recollection about a {k}. Each object is a sign, printed item or display. The two objects supply two different pieces of information. Both should make sense at this particular place. For example, at a theater someone might read the seat row from a ticket and check the start time on a poster. Do not use those examples. Pick a specific, everyday location. Do not use personal names, medical topics, or explanations.
Return only one English line using exactly this pattern and no markup:
I was at [location including article]. I looked at the [specific object] to [find or check a particular detail]. I looked at the [other specific object] to [learn another detail].""")


def parse_story(part):
    for row in source(part):
        m=re.search(r"I was at (.+?)\. I looked at (the .+?) to (.+?)\. I looked at (the .+?) to (.+?)\.",row['text'],re.I)
        if m:
            r=row | {'text':json.dumps(m.groups())}
            if event(r): yield r


def export(name, rows):
    p=A/(name+'.jsonl')
    txt=''.join(json.dumps(i)+'\n' for i in rows)
    if p.exists(): assert p.read_text()==txt
    else:
        tmp=p.with_suffix('.partial')
        tmp.write_text(txt)
        tmp.rename(p)


def other_read(part):
    for row in inspect_events(part):
        c,x,p,y,q=row['fields']
        yield row | dict(seed=key('otherlink',row['id']),prompt=f"""Read a synthetic account of something ordinary.
"When I was at {c}, I looked at {y} to {q}. I also looked at {x} to {p}."
Are the two objects distinct? Can they plausibly give that information in that setting? If the language makes little sense or an object could not plausibly serve its own purpose, choose FAIL. Allow unusual but sensible details. Give a short justification. End with a separate line of just PASS or FAIL.""")


def run(engine, model, part, style):
    if part.endswith('clauses'):
        stream=inspect_clauses(part,style)
    else:
        stream=inspect_events(part) if not style else other_read(part)
    engine.write('judge'+model+'-'+part,list(stream),96,0)


def main():
    if sys.argv[1]=='recover':
        export('sites',recovered())
        return
    models={'14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57','oss':'gpt-oss-20b-6cee5e81'}
    g=int(os.environ['CUDA_VISIBLE_DEVICES'])
    model=sys.argv[1]
    engine=Writer(os.environ['R']+'/models/'+models[model],g)
    for arg in sys.argv[2:]:
        if arg=='expand':
            engine.write('expanded', list(expand()), 105, .95)
            export('sites2',parse_story('expanded'))
        else:
            name,style=arg.split(':')
            assert (A/(name+'.jsonl')).exists(), name
            run(engine,model,name,int(style))
if __name__=='__main__':main()
