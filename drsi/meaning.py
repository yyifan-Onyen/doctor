"""A blinded fact recovery check on the two wordings. No joint inputs."""
import argparse
import json
import math
import time
from .oral import Runner
from .scope import validate
from revisit import meaning as study
from revisit.engine import checksum,identity
from revisit.seal import commit,read


def apply(worker,part):
    from vllm import SamplingParams
    p=study.path(part,worker.name)
    p.parent.mkdir(exist_ok=True,parents=True)
    req=study.tasks(part)
    if not p.exists():
        tmp=p.with_suffix('.part')
        start=sum(1 for _ in tmp.open()) if tmp.exists() else 0
        assert start==len(req) or start%256==0
        ids=[worker.tok.encode(c,add_special_tokens=False) for c in 'ABCDE']
        assert all(len(x)==1 for x in ids)
        ids=[x[0] for x in ids]
        with tmp.open('a') as f:
            for j in range(start,len(req),256):
                block=req[j:j+256]
                prompts=[dict(prompt_token_ids=worker.tokens(r['prompt'])) for r in block]
                assert all(len(d['prompt_token_ids'])<1536 for d in prompts)
                specs=[SamplingParams(max_tokens=1,temperature=0.,logprobs=5,logprob_token_ids=ids,
                                      seed=q['seed']) for q in block]
                tic=time.monotonic()
                replies=worker.engine.generate(prompts,specs,use_tqdm=False)
                dt=time.monotonic()-tic
                for q,o in zip(block,replies,strict=True):
                    scores=[float(o.outputs[0].logprobs[0][v].logprob) for v in ids[:len(q['order'])]]
                    assert all(map(math.isfinite,scores))
                    out=dict(scores=scores,seed=q['seed'],seconds=dt/len(block),input=len(o.prompt_token_ids))
                    print(json.dumps(out),file=f)
                f.flush()
                print(worker.name,part,j+len(block),len(req),round(dt,2),flush=True)
        assert sum(1 for _ in tmp.open())==len(req)
        tmp.rename(p)
    commit(p.with_suffix('.json'),dict(reviewer=worker.name,plan=checksum(study.registry()),
                                      n=len(req),output=identity(p)))
    study.summarize(part,[worker.name])


if __name__=='__main__':
    validate()
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=study.oral.CHECKS)
    p.add_argument('--finish-equivalence',action='store_true')
    opt=p.parse_args()
    assert read(study.ROOT/'plan.json')==study.registry()
    reader=Runner(opt.model)
    if opt.finish_equivalence:
        from .oral import apply as pairs
        for part in study.oral.PARTS:pairs(reader,part,'check')
    for part in study.oral.PARTS:apply(reader,part)
