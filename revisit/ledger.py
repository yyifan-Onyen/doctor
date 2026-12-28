"""Generate fixed, label-blind notes. No classifier target or control flow is here."""
from .infer import OUT,key,decode
from .probes import aid
import json,sys,time,hashlib,os
def read(split):
    return list(map(json.loads,(OUT/f'{split}.jsonl').read_text().splitlines()))
def public(raw):
    return {k:raw[k] for k in ('opening','response','items','options')}
def logs(b,split):
    f=OUT/f'views-{b}'/split
    f.mkdir(parents=True,exist_ok=True)
    return f
def cache(b,split,name,prompts,alphabet=None,limit=146,temperature=0,trial=0,adapter=None):
    dest=logs(b,split)/f'{name}.jsonl'
    checksum=hashlib.sha256(json.dumps((b,prompts,alphabet,limit,temperature,trial,adapter)).encode()).hexdigest()
    stamp=dest.with_suffix('.sha256')
    if stamp.exists(): assert stamp.read_text()==checksum, name
    else: stamp.write_text(checksum)
    if not dest.exists():
        tmp=dest.with_suffix('.incomplete')
        n=0
        if tmp.exists():
            n=sum(1 for _ in open(tmp))
            assert n%512==0 or n==len(prompts)
        with tmp.open('a') as f:
            for i in range(n,len(prompts),512):
                mark=time.time()
                batch=prompts[i:i+512]
                outs=decode(b,batch,(trial,i),temperature,limit,alphabet,adapter)
                elapsed=time.time()-mark
                for o in outs: print(json.dumps(o|dict(seconds=elapsed/len(batch))),file=f)
                f.flush()
        tmp.rename(dest)
        print(time.time(),b,split,name,flush=True)
    outputs=list(map(json.loads,open(dest)))
    assert len(outputs)==len(prompts)
    return outputs
def notes(b,split,kind='factor',trial=0):
    prompts=[aid(public(r),kind) for r in read(split)]
    return cache(b,split,f'{kind}-{trial}',prompts,limit=168,temperature=.65 if trial else 0,trial=trial)
if __name__=='__main__':
    b=int(sys.argv[1])
    for split in ['dev','fit','screen','confirm']:notes(b,split)
    for name in ['reverse','hypothesis','cards','trace','quote','revision','slot','timeline','neutral']:
        for split in ['dev','fit']:notes(b,split,name)
