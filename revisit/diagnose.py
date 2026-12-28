"""Pilot audits including a literal, training-vocabulary heuristic."""
from .pilot import examples
from .infer import OUT
import re,json,collections
def direct_rule(items,text,menu):
    # Match a return verb and then the nearest explicit object. Fallback: last mention.
    t=text.lower()
    hits=sorted((m.start(),j) for j,x in enumerate(items) for m in re.finditer(re.escape(x.lower()),t))
    focus=hits[-1][1] if hits else 0
    for v in re.finditer(r'looked again at|another look at|returned to|revisited|went back to|looked twice at',t):
        cand=[j for p,j in hits if v.end()<=p<v.end()+10]
        if cand: focus=cand[0]
    m=items[focus]
    if re.search(r"can.t remember|cannot remember|no memory|unable to recall|don't recall",t):
        prefix=f"Close: {m} was revisited. Original"
    elif any(s.partition('look was to ')[2].rstrip('.') in t for s in menu if 'look was to ' in s):
        prefix=f"Close: {m} was revisited. First"
    else: prefix=f"Ask why the person first looked at {m}."
    return next(i for i,s in enumerate(menu) if s.startswith(prefix))
def report(data,choices):
    hits=[r['ids'][j]==r['truth'] if j is not None else False for r,j in zip(data,choices,strict=True)]
    out=[all(hits[i:i+4]) for i in range(0,len(data),4)]
    return dict(cell=sum(hits),groups=sum(out),by_type=[sum(out[i::6]) for i in range(6)],n=len(out))
def run():
    data=list(examples())
    print('literal',report(data,[direct_rule(r['items'],r['response'],r['options']) for r in data]))
    for i in range(0,len(data),4):
        q=data[i:i+4]
        assert len({(r['opening'],tuple(r['options'])) for r in q})==1
        assert q[0]['truth']==q[1]['truth']!=q[2]['truth']==q[3]['truth']
    for b in [4,8]:
        for f in sorted(OUT.glob(f'pilot-{b}-*.jsonl')):
            if f.stem.split('-')[-1] not in ('blank','direct','checklist'): continue
            print(f.stem,report(data,[ord(r['text'])-65 for r in map(json.loads,open(f))]))
        for f in sorted(OUT.glob(f'probe-{b}-*.jsonl')):
            ch=[ord(r['choice']['text'])-65 for r in map(json.loads,open(f)) if r['draw']==0]
            if len(ch)==len(data): print(f.stem,report(data,ch))
if __name__=='__main__':run()
