"""Additional GPT-OSS assessments. Never save decoded intermediate text."""
import argparse
import os
import re
import time
from types import SimpleNamespace

from revisit import standard_input as t, seal
from revisit.engine import MODELS

plan, j = t.plan, t.j


def fields(text, alphabet, mode, finish):
    assert mode in plan.MODES
    if finish!="stop":
        return "?","limit" if finish=="length" else "not_stopped"
    if mode=="normal":
        if text.count(j.MARKER)!=1:
            return "?","no_final"
        text=text.split(j.MARKER,1)[1]
    text=text.strip().removesuffix("<|return|>").strip().upper()
    m=re.fullmatch(r"\W*(["+alphabet+r"])\W*",text)
    return (m[1],"parsed") if m else ("?","invalid")


def tokens(tok,prompt,mode):
    text=tok.apply_chat_template([dict(role="user",content=prompt)],tokenize=False,
                                 add_generation_prompt=True,reasoning_effort="low")
    final=tok.encode(j.MARKER,add_special_tokens=False)
    ids=tok.encode(text,add_special_tokens=False)
    assert j.MARKER not in text
    if mode=="prefill":
        ids=ids+final
    assert len(ids)+plan.LIMIT<=1536,len(ids)
    return ids


def check(memory=False):
    from transformers import AutoTokenizer
    path=MODELS[4].parent / t.panel.MODELS[j.MODEL]
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    original=SimpleNamespace(mistral=False,tok=tok)
    for text,alphabet,mode,reason,expected in (
            ("C","ABCD","normal","stop","?"),(j.MARKER+" E <|return|>","ABCDE","normal","stop","E"),
            (j.MARKER+"C","ABC","normal","length","?"),("D.","ABC","prefill","stop","?"),
            ("A or B","ABCDE","prefill","stop","?"),(j.MARKER+" D","ABCD","normal","stop","D"),
            (j.MARKER+"A"+j.MARKER+"B","ABCDE","normal","stop","?"),
            ("C.","ABC","prefill","stop","C")):
        assert fields(text,alphabet,mode,reason)[0]==expected
    for s,p in ([t.CLOSE] if memory else t.SECTIONS):
        prompts=t.prompts(s,p)
        high=0
        for r in prompts:
            raw=tokens(tok,r["text"],"normal")
            high=max(high,len(raw))
            if s=="names":
                before=tokens(tok,r["text"],"prefill")
                assert before==t.panel.Judge.tokens(original,r["text"])
            else:
                assert raw+tok.encode(j.MARKER,add_special_tokens=False)==t.panel.Judge.tokens(original,r["text"])
        print(s,p,len(prompts),high,flush=True)


def run(worker,s,p,mode,board):
    from vllm import SamplingParams
    for items,tag,path in t.segments(s,p,mode):
        if path.exists():
            t.validate(items,tag,seal.read(path))
            continue
        inputs=[dict(prompt_token_ids=tokens(worker.tok,r["text"],mode)) for r in items]
        opts=[SamplingParams(temperature=0.,max_tokens=plan.LIMIT,seed=r["seed"],
                             skip_special_tokens=False) for r in items]
        tic=time.monotonic()
        responses=worker.engine.generate(inputs,opts,use_tqdm=False)
        delta=time.monotonic()-tic
        output=[]
        for x,u,g in zip(items,inputs,responses,strict=True):
            a=g.outputs[0]
            assert list(g.prompt_token_ids)==list(u["prompt_token_ids"])
            val,why=fields(worker.tok.decode(a.token_ids,skip_special_tokens=False),x["alphabet"],mode,a.finish_reason)
            if x["alphabet"]=="ABCD":
                assert j.decode(worker.tok,a.token_ids,a.finish_reason,mode)==(val,why)
            output.append(dict(id=x["code"],answer=val,status=why,length=len(a.token_ids),input=len(g.prompt_token_ids)))
        doc=dict(meta=tag,card=board,choices=output,time=delta)
        t.validate(items,tag,doc)
        seal.commit(path,doc)
        print(s,p,mode,tag["start"]+len(items),len(t.prompts(s,p)),round(delta,3),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("what",nargs="+",choices=("check","check-memory","opening","spoken","memory"))
    args=p.parse_args().what
    if args in (["check"],["check-memory"]):
        check(args[0]=="check-memory")
        return
    seal.authorize_panel(j.MODEL,("source","review"))
    print("Sealed",t.verify(),flush=True)
    board=int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert board in (4,5)
    jobs=[]
    for choice in args:
        if choice=="memory":
            print("Frames",t.memory(True),flush=True)
            jobs.append(t.CLOSE)
        elif choice=="spoken":
            jobs.extend(v for v in t.SECTIONS if v[0] in ("prose","spoken","wording","semantics"))
        else:
            assert choice=="opening"
            jobs.extend(v for v in t.SECTIONS if v[0] in ("control","names"))
    assert len(jobs)==len(set(jobs))
    worker=t.panel.Judge(j.MODEL)
    for s,p in jobs:
        for m in t.modes(s):
            run(worker,s,p,m,board)
            t.results(s,p,m)


if __name__=="__main__":
    main()
