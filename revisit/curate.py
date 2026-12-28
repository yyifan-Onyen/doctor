"""Lexical decontamination and plausibility screening of synthetic event metadata."""
import re,random,json,sys,time
from .infer import key,decode,OUT
def norm(s):
    s=re.sub(r'[^a-z0-9 ]','',s.lower())
    return ' '.join(w.removesuffix('s') for w in s.split() if w not in ('the','a','an','to','of','in','for','at','my','i','me','local','new','annual','community'))
def parse(row):
    for line in row['text'].splitlines():
        f=[re.sub(' +',' ',s.strip().strip('.').lower()) for s in line.strip().split('\t')]
        if len(f)!=5: continue
        c,x,p,y,q=f
        if not c.startswith(('a ','an ')) or not x.startswith('the ') or not y.startswith('the '): continue
        if not all(re.fullmatch("[a-z][a-z '\\-]*[a-z]",s) for s in f):continue
        if any(not 2<=len(t.split())<=n for t,n in zip(f,[7,6,12,6,12])):continue
        if norm(x)==norm(y) or norm(p)==norm(q) or not all(norm(s) for s in f):continue
        if x in y or y in x: continue
        if any(t.startswith(('to ','is ','the ','i ','you ','she ','they ','he ')) for t in [p,q]):continue
        if any(t in ' '.join(f) for t in ['hospital','medic','health','clinic','drug','weapon','patient','shoot','rifle','gun ','kill','surgery']):continue
        yield f
def candidates():
    existing=set()
    for s in open('drsi/grounded/scenes.tsv'):
        split,c,x,p,y,q=s.strip().split('\t')
        existing.add(norm(c))
    items={}
    for b in [4,8]:
        path=OUT/f'events-{b}.jsonl'
        assert sum(1 for _ in open(path))==6336
        for i,row in enumerate(map(json.loads,open(path))):
            for parts in parse(row):
                c,x,p,y,q=parts
                if norm(c) in existing: continue
                s=key('source',c,x,p,y,q)
                items.setdefault(s,dict(id=s,fields=parts,author=b,line=i))
    result=[]
    counts={}
    for s,d in sorted(items.items()):
        c=norm(d['fields'][0])
        if counts.get(c,0)>=7: continue
        result.append(d)
        counts[c]=counts.get(c,0)+1
    return result
def check(d):
    c,x,p,y,q=d['fields']
    return f"""Check these two proposed event details for an English-language dialogue.
Setting: {c}.
1. I looked at {x} to {p}.
2. I looked at {y} to {q}.
Are both objects plausible and different, are both reasons sensible and distinct, and is the English usable as written? Give a brief explanation and end on a line with only VALID if all conditions hold or INVALID otherwise."""
def main(b):
    data=candidates()
    print(len(data),len(set(norm(d['fields'][0]) for d in data)))
    with (OUT/f'checks-{b}.jsonl').open('x') as f:
        for j in range(0,len(data),384):
            rows=data[j:j+384]
            ans=decode(b,[check(d) for d in rows],('check',j),0,164)
            for d,a in zip(rows,ans):
                valid=bool(re.search(r'\bVALID\W*$',a['text'],flags=re.I)) and a['finish']=='stop'
                print(json.dumps(d|a|dict(valid=valid)),file=f)
            f.flush()
            print(time.time(),j+len(ans))
if __name__=='__main__': main(int(sys.argv[1]))
