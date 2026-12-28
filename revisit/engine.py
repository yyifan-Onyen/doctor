"""Single-board local inference with immutable, prompt-addressed columns."""
import hashlib
import json
import math
import os
from pathlib import Path
import time
from functools import lru_cache
from drsi import chat
from .infer import key,OUT
from .author2 import hardware

RAID=Path(os.environ['R'])
RUN=RAID/'runs'/'scope27'
WEIGHTS=RAID/'checkpoints'/'scope27'
MODELS={4:RAID/'models'/'Qwen3-4B-1cfa9a72',8:RAID/'models'/'Qwen3-8B-b968826d'}


def checksum(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=1024)
def identity(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix('.partial')
    part.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    part.rename(path)


def prompt(text):
    return chat.prompt([dict(role='user',content=text)])


def weights(adapter):
    if adapter is None:return 'base'
    return [identity(str(Path(adapter)/name)) for name in ['adapter_model.safetensors','adapter_config.json']]


def safe(value):
    return value and all(c.isalnum() or c in '_-.' for c in value) and value not in ('.','..')


def column(b,split,tag):
    assert b in MODELS and safe(split) and safe(tag)
    return RUN/'columns'/str(b)/split/(tag+'.jsonl')


def cached(b,split,tag):
    with column(b,split,tag).open() as f: return list(map(json.loads,f))


def choose(scores):
    return max(range(len(scores)),key=scores.__getitem__)


class Engine:
    def __init__(self,b,window=2048):
        from transformers import AutoTokenizer
        from vllm import LLM
        assert b in (4,8)
        hardware({4:4,8:5}[b])
        self.b=b
        self.model=str(MODELS[b])
        assert os.environ['DRSI_QWEN']==self.model
        self.tok=AutoTokenizer.from_pretrained(self.model)
        chat.check(self.tok,[dict(role='user',content="Which?")])
        self.window=window
        self.llm=LLM(model=self.model,max_model_len=window,max_num_seqs=384,dtype='bfloat16',
               gpu_memory_utilization=.87,enable_lora=True,max_lora_rank=32,
               disable_log_stats=True,generation_config='vllm',seed=771)
        self.adapters={}

    @lru_cache(maxsize=32)
    def ids(self,alphabet):
        ids=[self.tok.encode(c,add_special_tokens=False) for c in alphabet]
        assert all(len(x)==1 for x in ids)
        return [x[0] for x in ids]

    def gen(self,batch,alphabet=None,limit=80,temp=0,adapter=None):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        if adapter and str(adapter) not in self.adapters:
            self.adapters[str(adapter)]=LoRARequest(str(adapter),len(self.adapters)+1,str(adapter))
        args=dict(temperature=temp,max_tokens=limit,top_p=1.)
        if alphabet:
            assert temp==0
            ids=self.ids(alphabet)
            # Obtain exact candidate-token log likelihoods, irrespective of
            # whether they would appear in the unconstrained top k.
            args.update(max_tokens=1,logprobs=len(ids),logprob_token_ids=ids)
        text=[prompt(p) for p,s in batch]
        params=[SamplingParams(seed=s,**args) for p,s in batch]
        t=time.time()
        outputs=self.llm.generate(text,params,lora_request=self.adapters.get(str(adapter)),use_tqdm=False)
        secs=(time.time()-t)/len(batch)
        for out in outputs:
            z=out.outputs[0]
            data=dict(input=len(out.prompt_token_ids),output=len(z.token_ids),seconds=secs)
            if alphabet:
                score=[float(z.logprobs[0][idx].logprob) for idx in ids]
                assert len(score)==len(alphabet) and all(map(math.isfinite,score))
                yield data|dict(score=score,text=alphabet[choose(score)],finish='menu')
            else:
                clean=z.text.strip()
                if '<think>' in clean or '</think>' in clean:clean=''
                yield data|dict(text=clean,finish=z.finish_reason)

    def run(self,split,tag,prompts,alphabet='AB',adapter=None,limit=80,temp=0,trial=0):
        path=column(self.b,split,tag)
        path.parent.mkdir(parents=True,exist_ok=True)
        if split.startswith('test'):
            from .seal import authorize
            authorize(self.b,split,tag,adapter)
        meta=path.with_suffix('.json')
        params=dict(model=self.model,alphabet=alphabet,limit=1 if alphabet else limit,
                    temperature=temp,trial=trial,adapter=weights(adapter),digest=checksum(prompts),
                    renderer=identity('drsi/chat.py'),engine=identity('revisit/engine.py'),n=len(prompts),
                    unique=len(set(prompts)) if temp==0 else len(prompts))
        if meta.exists():assert json.loads(meta.read_text())==params,(path,'frozen column differs')
        else:atomic(meta,params)
        if path.exists():
            data=cached(self.b,split,tag)
            assert len(data)==len(prompts)
            return data
        pending=path.with_suffix('.part')
        start=time.time()
        old=list(map(json.loads,pending.open())) if pending.exists() else []
        n=len(old)
        assert 0<=n<=len(prompts)
        # Tie identical deterministic queries by exact string. This insulates
        # the parity property from differences between GPU batch shapes. No
        # IDs, hidden fields, or membership in an evaluation pair are used.
        seen={p:r for p,r in zip(prompts,old)} if temp==0 else {}
        with pending.open('a') as f:
            for i in range(n,len(prompts),512):
                texts=prompts[i:i+512]
                if temp:
                    batch=[(p,key('inference',trial,j)) for j,p in enumerate(texts,i)]
                    result=self.gen(batch,alphabet,limit,temp,adapter)
                else:
                    batch=[(p,key('inference',trial,p)) for p in dict.fromkeys(texts) if p not in seen]
                    if batch:
                        for (p,_),x in zip(batch,self.gen(batch,alphabet,limit,temp,adapter),strict=True):
                            seen[p]=x
                    result=[seen[p] for p in texts]
                emitted=set()
                fresh={p for p,s in batch}
                for p,x in zip(texts,result,strict=True):
                    x=x | dict(memoized=bool(not temp and (p in emitted or p not in fresh)))
                    emitted.add(p)
                    print(json.dumps(x,ensure_ascii=False),file=f)
                f.flush()
        assert sum(1 for _ in pending.open())==len(prompts)
        pending.rename(path)
        print(self.b,split,tag,len(prompts),round(time.time()-start,2),flush=True)
        return cached(self.b,split,tag)
