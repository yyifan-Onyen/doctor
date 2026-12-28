"""Authoring independent synthetic events with a local model.

No patient material. The backend returns just the final answer. Event editing
gets no access to any outcome, classifier decision or test label.
"""
import sys,os,subprocess,time,json,re,math
from pathlib import Path
from .infer import key,OUT
from .ledger import read
from .sources import topics
from .curate import norm

def hardware(g):
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(g) and g in (4,5)
    uuid=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip().lower()
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==uuid.removeprefix('gpu-')
    print(uuid)
class Writer:
    def __init__(self,model,g):
        hardware(g)
        from vllm import LLM
        from transformers import AutoTokenizer
        self.oss='gpt-oss' in model
        self.tok=AutoTokenizer.from_pretrained(model)
        self.llm=LLM(model=model,max_model_len=2048,max_num_seqs=256,dtype='bfloat16',gpu_memory_utilization=.88,disable_log_stats=True,generation_config='vllm',seed=317)
    def batch(self,items,limit,temp):
        from vllm import SamplingParams
        args=dict(reasoning_effort='low') if self.oss else dict(enable_thinking=False)
        texts=[self.tok.apply_chat_template([dict(role='user',content=r['prompt'])],tokenize=False,add_generation_prompt=True,**args) for r in items]
        if self.oss:texts=[p+"<|channel|>final<|message|>" for p in texts]
        params=[SamplingParams(seed=r['seed'],max_tokens=limit,temperature=temp) for r in items]
        out=self.llm.generate(texts,params,use_tqdm=False)
        for x in out:
            s=x.outputs[0]
            text=s.text.strip()
            if '<|channel|>' in text or '<think>' in text:text=''
            yield dict(text=text,finish=s.finish_reason,tokens=len(s.token_ids),prompt_tokens=len(x.prompt_token_ids))
    def write(self,job,items,limit,temp,chunk=512):
        here=OUT/'audit'
        here.mkdir(exist_ok=True)
        path=here/f'{job}.jsonl'
        if path.exists():
            prev=list(map(json.loads,open(path)))
            assert len(prev)==len(items) and all(d['seed']==r['seed'] and d['prompt']==r['prompt'] for d,r in zip(prev,items))
            return
        tmp=path.with_suffix('.partial')
        n=sum(1 for _ in open(tmp)) if tmp.exists() else 0
        with tmp.open('a') as f:
            for i in range(n,len(items),chunk):
                mark=time.time()
                data=items[i:i+chunk]
                results=list(self.batch(data,limit,temp))
                elapsed=time.time()-mark
                for r,o in zip(data,results,strict=True): print(json.dumps(r|o|dict(seconds=elapsed/len(results))),file=f)
                f.flush()
                print(job,i+len(data),round(elapsed,2),results[0]['text'][:180].replace('\n',' '))
        tmp.rename(path)
def edit_prompts():
    for split in ('fit','screen','confirm','dev','internal'):
        for d in read(split+'.events'):
            c,x,p,y,q=d['fields']
            yield dict(id=d['id'],split=split,seed=key('edit2',d['id']),prompt=f"""Edit a fictional everyday memory for idiomatic English and plausibility. Its topic is "{c}". I looked at {x} to {p}. I looked at {y} to {q}.
Keep the topic, but replace any unsuitable item or purpose. Make both items tangible, distinct things people can look at, with short different names beginning with "the". Each reason should be something one could find out by looking at it. Use concise bare infinitives such as "find my seat number". No names, medical content or abstractions. Return only a JSON array of exactly five short strings. In order: an ordinary specific setting with an article that works after "I was at", the first item, its purpose without "to", the second item, its different purpose without "to".""")
def new_settings():
    for j,c in enumerate(topics()):
        yield dict(anchor=c,seed=key('fresh',j),prompt=f"""Please write an original everyday episode, loosely related to {c}. Invent a very specific setting and two concrete things in it that a person could look at, each for a different practical reason. Propose plausible reasons a person would have for looking at the objects. No personal names, medical content, danger or abstract items.
Return only a JSON array of five short strings in this order. (1) a specific location or occasion with article, suitable after "I was at", (2) first item starting with "the", (3) reason for looking at this item as a bare infinitive verb phrase WITHOUT "to", (4) distinct second item starting with "the", (5) different reason as a bare infinitive phrase. Make the setting unique. Use fewer than ten words per field.""")
def report_prompts():
    styles=['a direct statement of the repeat and the single look','a self-correction in which an initial claim of revisiting B is explicitly withdrawn','two distinct colour stickers that you use to refer to the items indirectly','an explicit correction of which colour you went back to','a companion who checked B again, unlike you','a colour key whose assignment was accidentally reported in reverse, then explicitly corrected','a plan to revisit B that you abandoned','contrasting yourself with someone else using marks on the items']
    tones=['hesitant and conversational','plain and matter-of-fact','informal, with a brief aside','a correction after a misunderstanding','an account in reverse chronological order','quietly reflective']
    for i in range(4096):
        yield dict(id=i,kind=i%8,seed=key('report',i),prompt=f"""Write two different ways of saying the same thing in a spoken interview. I initially looked at both ITEM_A and ITEM_B. Later I personally looked at ITEM_A one more time and did not look at ITEM_B again. Make both accounts unambiguous using {styles[i%8]}. Make the first {tones[(i//8)%len(tones)]} and the second a natural paraphrase with different word order. Keep the exact placeholders ITEM_A and ITEM_B in both accounts. Where necessary use the words red and blue for the colours. The placeholders stand for full noun phrases with their own articles. Do NOT say why I looked. Use about 35 words per version, first person. Output ONLY a JSON array of two strings.""")
def main():
    g=int(os.environ['CUDA_VISIBLE_DEVICES'])
    model=os.environ['R']+'/models/gpt-oss-20b-6cee5e81'
    engine=Writer(model,g)
    engine.write('repair',list(edit_prompts()),155,.55)
    engine.write('additional',list(new_settings()),165,.92)
    engine.write('reports',list(report_prompts()),225,.88)
    from .voices import phrases
    engine.write('voices-4',list(phrases(4,8192)),164,.95)
if __name__=='__main__':main()
