"""Alternate author and model readers for the paragraph challenge."""
import argparse
import json
import os
import time

from .scope import validate
from revisit import oral
from revisit.author2 import hardware
from revisit.engine import MODELS,checksum
from revisit.panel import Judge
from revisit.seal import commit,read


class Runner(Judge):
    def __init__(self,name):
        from vllm import LLM
        from transformers import AutoTokenizer
        hardware(int(os.environ['CUDA_VISIBLE_DEVICES']))
        self.name=name
        self.mistral=name=='mistral'
        path=MODELS[4].parent/oral.WEIGHTS[name]
        if name=='oss120':
            super().__init__(name)
            return
        options={}
        if self.mistral:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
            self.tok=MistralTokenizer.from_file(str(path/'tekken.json'))
            options=dict(tokenizer_mode='mistral',config_format='mistral',load_format='mistral',
                         limit_mm_per_prompt={'image':0})
        else:
            self.tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        self.engine=LLM(model=str(path),**options,dtype='bfloat16',max_model_len=1536,
            max_num_seqs=128,gpu_memory_utilization=dict(oss20=.46,q14=.52,mistral=.67)[name],
            disable_log_stats=True,generation_config='vllm',seed=518)

    def tokens(self,prompt):
        if self.name!='q14':return super().tokens(prompt)
        return self.tok.encode(self.tok.apply_chat_template([dict(role='user',content=prompt)],
                   add_generation_prompt=True,enable_thinking=False,tokenize=False),add_special_tokens=False)


def apply(worker,part,phase):
    from vllm import SamplingParams
    tasks=oral.messages(part,phase)
    write=phase=='write'
    name=worker.name
    assert name==oral.AUTHOR[part] if write else name in oral.CHECKS
    dest=oral.ROOT/part/f'{phase}-{name}.jsonl'
    temp=oral.TEMPERATURE if write else 0.
    cap=oral.LIMIT if write else 12
    commit(dest.with_suffix('.json'),dict(plan=checksum(oral.design()),worker=name,count=len(tasks),
          phase=phase,part=part,temperature=temp,limit=cap,prompts=checksum(tasks)))
    if not dest.exists():
        tmp=dest.with_suffix('.part')
        n=sum(1 for _ in tmp.open()) if tmp.exists() else 0
        assert n%256==0 or n==len(tasks)
        with tmp.open('a') as file:
            for j in range(n,len(tasks),256):
                section=tasks[j:j+256]
                prompts=[dict(prompt_token_ids=worker.tokens(x)) for x,_ in section]
                assert all(len(d['prompt_token_ids'])+cap<=1536 for d in prompts)
                params=[SamplingParams(temperature=temp,seed=k,max_tokens=cap) for x,k in section]
                tic=time.time()
                result=worker.engine.generate(prompts,params,use_tqdm=False)
                dt=time.time()-tic
                for (_,k),item in zip(section,result,strict=True):
                    z=item.outputs[0]
                    rec=dict(seed=k,text=z.text.strip(),finish=z.finish_reason,input=len(item.prompt_token_ids),
                             output=len(z.token_ids),seconds=dt/len(result))
                    print(json.dumps(rec),file=file)
                print(part,name,len(result)+j,len(tasks),round(dt,1),flush=True)
                file.flush()
        assert sum(1 for _ in tmp.open())==len(tasks)
        tmp.rename(dest)
    if write:oral.select(part)
    else:oral.ratings(part,name)


if __name__=='__main__':
    validate()
    parser=argparse.ArgumentParser()
    parser.add_argument('worker',choices=oral.WEIGHTS)
    parser.add_argument('parts',nargs='+',choices=oral.PARTS)
    args=parser.parse_args()
    assert read(oral.ROOT/'authoring.json')==oral.design()
    model=Runner(args.worker)
    for split in args.parts:
        apply(model,split,'check' if args.worker in oral.CHECKS else 'write')
