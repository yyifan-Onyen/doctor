"""A second, lexically varied writing bank with the original readers frozen.

The first writer repeatedly copied the two source clauses. Here it writes
one edge at a time, from a relation table and an independent style cue.
Distinct surface frames are used at most once; no Cartesian expansion.
"""
import argparse
from collections import Counter
import itertools
import os
from pathlib import Path
import re
import time

from drsi import chat
from . import link_author as data, link_transfer as study, link_panel as check, panel, seal
from .engine import MODELS, checksum, identity, prompt
from .infer import key

ROOT=data.ROOT/"separate"
CUES=(
    "at first glance", "there was no doubt", "as it turned out", "in contrast",
    "belonged", "the other way round", "in that order", "respectively",
    "rather than", "not", "ruled out", "instead",
    "nearly", "corrected", "nobody would mistake", "opposite",
)
STYLES=("Start with an aside about my notes.","Use a relative clause.",
        "Describe a choice I briefly considered but did not make.","State which pairings were impossible.",
        "Describe one match and infer the other by elimination.","Put the two subjects together, then the two matches.",
        "Use two balanced clauses.","Write a simple recollection in everyday language.")
SEED=60913
BATCH=12
LIMIT=62


def prompts():
    for side,style,cue,a in itertools.product((0,1),range(len(STYLES)),range(len(CUES)),(0,1)):
        left,right=(data.ITEMS,data.SHAPES) if side==0 else (data.SHAPES,data.COLORS)
        order=key("row-order",side,style,cue,a)%2
        facts=", ".join(f"({left[j]}, {right[j^a]})" for j in (order,1-order))
        subject=("I marked two different items with two different symbols, one per item." if side==0 else
                 "I coloured two symbols with two different colours, one per symbol.")
        phrases=" and ".join("'"+w+"'" for w in left+right)
        request=(f"{subject} The two final matches are {facts}. Make this table sound like a "
                 "natural spoken line from a personal recollection in a notebook. Write one English "
                 f"sentence containing {phrases}, each phrase exactly once. Preserve the intended "
                 f"final matches. Include the expression '{CUES[cue]}'. {STYLES[style]} "
                 "Do not use other objects, symbols or colours. No quotation marks, lists or "
                 "headings. End with a period. Use no more than 30 words.")
        yield dict(side=side,style=style,cue=cue,a=a,prompt=request)


def valid(row,answer):
    s=" ".join(answer["text"].split())
    if answer["limit"]:
        return None,"truncated"
    if not s.endswith(".") or s.count(".")!=1 or re.search(r"[?!<>]",s) or not s[0].isalpha() or len(s.split())>38:
        return None,"form"
    words=row["side"]
    required=(data.ITEMS if not words else data.COLORS)+data.SHAPES
    for w in data.SLOTS:
        if len(re.findall(r"(?<!\w)"+re.escape(w)+r"(?!\w)",s,re.I))!=int(w in required):
            return None,"mentions"
    if not words and any(len(re.findall(r"\b"+w+r"\b",s,re.I))!=1 for w in ("ticket","map")):
        return None,"mentions"
    if words and re.search(r"\b(?:ticket|map)\b",s,re.I):
        return None,"mentions"
    return s,"ok"


def frame(s):
    x=s.lower()
    for group,tag in zip((data.ITEMS,data.SHAPES,data.COLORS),("itemslot","shapeslot","tintslot"),strict=True):
        for value in group:
            x=re.sub(r"\b"+value+r"\b",tag,x)
    return " ".join(re.findall(r"\w+",x))


def make(answers):
    # All formal and duplication checks precede any verifier or inference.
    seen=[set(),set()]
    count=[Counter(),Counter()]
    ink=[[],[]]
    for i,(request,answer) in enumerate(zip(prompts(),answers,strict=True)):
        k=request["side"]
        s,status=valid(request,answer)
        if s is None:
            count[k][status]+=1
            continue
        signature=frame(s)
        if signature in seen[k]:
            count[k]["duplicate"]+=1
            continue
        seen[k].add(signature)
        ink[k].append(dict(id=i,sentence=s,bit=request["a"],style=request["style"],cue=request["cue"]))
        count[k]["kept"]+=1
    for k in range(2):
        ink[k].sort(key=lambda t:(key("separate-pair",k,t["id"]),t["id"]))
    pairs=[]
    for i,(x,y) in enumerate(zip(*ink)):
        reverse=key("separate-order",i)%2
        s=" ".join([x["sentence"],y["sentence"]][::1-2*reverse])
        r=dict(a=x["bit"],b=y["bit"],key=s,style=x["style"],raw=i,
               left=x["id"],right=y["id"],reverse=reverse)
        assert data.extract(r,s)==("ok",s)
        surfaces=[data.transform(s,*choice) for choice in study.BITS]
        assert len(set(surfaces))==4
        assert all(Counter(t.lower().split())==Counter(s.lower().split()) or
                   Counter(re.findall(r"\w+|[^\w\s]",t.lower()))==Counter(re.findall(r"\w+|[^\w\s]",s.lower()))
                   for t in surfaces)
        assert len(study.expressions(r))==4
        pairs.append(r)
    assert all(len({r[k] for r in pairs})==len(pairs) for k in ("left","right"))
    return dict(rows=pairs,counts=[dict(x) for x in count],unused=[len(v)-len(pairs) for v in ink])


def spec():
    return dict(rules=checksum(study.specification()),registered=identity(study.FOLDER/"procedure.json"),
                procedure=identity(__file__),author=data.MODEL.name,seed=SEED,
                batch=BATCH,limit=LIMIT,temperature=1.,top_p=.96,
                prompts=checksum(list(prompts())),device="4 or 5",judging=checksum(check.specification()),
                goal="same atomic vs twice comparison, every frame used at most once")


def register():
    assert checksum(study.specification())==checksum(seal.read(study.FOLDER/"procedure.json"))
    stamp=spec()
    seal.commit(ROOT/"procedure.json",stamp)
    print("Separate writer",checksum(stamp),len(list(prompts())),flush=True)


def write():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from .author2 import hardware
    hardware(int(os.environ["CUDA_VISIBLE_DEVICES"]))
    if (ROOT/"raw.json").exists():
        return
    doc=seal.read(data.ROOT/"writer-weights.json")
    for f,v in doc.items():
        st=(data.MODEL/f).stat()
        assert (st.st_size,st.st_mtime_ns)==(v["size"],v["mtime"])
    tok=AutoTokenizer.from_pretrained(data.MODEL,padding_side="left")
    chat.check(tok,[dict(role="user",content="A question")])
    net=AutoModelForCausalLM.from_pretrained(data.MODEL,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    tasks=[prompt(x["prompt"]) for x in prompts()]
    torch.manual_seed(SEED)
    answers=[]
    tic=time.monotonic()
    with torch.inference_mode():
        for j in range(0,len(tasks),BATCH):
            x=tok(tasks[j:j+BATCH],add_special_tokens=False,padding=True,return_tensors="pt").to("cuda:0")
            out=net.generate(**x,max_new_tokens=LIMIT,do_sample=True,temperature=1.,top_p=.96,top_k=0,
                             pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            for seq in out[:,x.input_ids.shape[1]:].tolist():
                end=seq.index(tok.eos_token_id) if tok.eos_token_id in seq else len(seq)
                answers.append(dict(text=tok.decode(seq[:end],skip_special_tokens=False),tokens=end,limit=end==len(seq)))
            if j%(BATCH*4)==0:
                print(len(answers),round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated(),flush=True)
    seal.commit(ROOT/"raw.json",dict(answers=answers,design=checksum(spec()),seconds=time.monotonic()-tic))


def corpus():
    doc=seal.read(ROOT/"raw.json")
    assert doc["design"]==checksum(spec())
    out=make(doc["answers"])
    seal.commit(ROOT/"corpus.json",out)
    print("Distinct sentences",out["counts"],out["unused"],len(out["rows"]),checksum(out))


def read(b,board):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from .author2 import hardware
    hardware({4:4,8:5}[board])
    seal.attest(b)
    rows=seal.read(ROOT/"corpus.json")["rows"]
    texts=study.prompts(rows)
    path=ROOT/f"reader-{b}.json"
    if path.exists():
        assert seal.read(path)["prompts"]==checksum(texts)
        return
    tok=AutoTokenizer.from_pretrained(MODELS[b],padding_side="left")
    chat.check(tok,[dict(role="user",content=texts[0])])
    ids=[tok.encode(x,add_special_tokens=False) for x in "AB"]
    assert list(map(len,ids))==[1,1]
    net=AutoModelForCausalLM.from_pretrained(MODELS[b],dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    scores={}
    start=time.monotonic()
    with torch.inference_mode():
        for j in range(0,len(texts),study.BATCH):
            chunk=texts[j:j+study.BATCH]
            inputs=tok(list(map(prompt,chunk)),padding=True,add_special_tokens=False,return_tensors="pt").to("cuda:0")
            out=net(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,[x[0] for x in ids]].float()
            assert torch.isfinite(out).all()
            scores.update(zip(chunk,out.tolist(),strict=True))
    assert list(scores)==texts
    result=dict(design=checksum(spec()),model=b,board=board,prompts=checksum(texts),
                scores=scores,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    seal.commit(path,result)
    print(b,len(scores),result["seconds"],result["peak"],checksum(result),flush=True)


def judge(board):
    from .author2 import hardware
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from vllm import LLM,SamplingParams
    hardware({4:4,8:5}[board])
    seal.attest(check.NAME)
    rows=seal.read(ROOT/"corpus.json")["rows"]
    identifiers=check.order(rows)
    path=ROOT/"audit.json"
    if path.exists():
        assert seal.read(path)["prompts"]==checksum(identifiers)
        return
    model=Path(os.environ["R"])/"models"/panel.MODELS[check.NAME]
    j=panel.Judge.__new__(panel.Judge)
    j.tok=MistralTokenizer.from_file(str(model/"tekken.json"))
    j.mistral=True
    inputs=[dict(prompt_token_ids=j.tokens(p)) for p in identifiers]
    assert max(len(d["prompt_token_ids"]) for d in inputs)+check.LIMIT<=512
    net=LLM(model=str(model),tokenizer_mode="mistral",config_format="mistral",load_format="mistral",
            limit_mm_per_prompt={"image":0},dtype="bfloat16",max_model_len=512,max_num_seqs=64,
            gpu_memory_utilization=.66,enforce_eager=True,generation_config="vllm",disable_log_stats=True,seed=921)
    tic=time.monotonic()
    outs=net.generate(inputs,SamplingParams(temperature=0,max_tokens=check.LIMIT),use_tqdm=False)
    answers={}
    for p,result in zip(identifiers,outs,strict=True):
        z=result.outputs[0]
        answers[p]=dict(text=z.text,finish=z.finish_reason,tokens=len(z.token_ids))
    seal.commit(path,dict(seconds=time.monotonic()-tic,design=checksum(check.specification()),
                          prompts=checksum(identifiers),answers=answers))


def review(rows):
    archive=seal.read(ROOT/"audit.json")
    assert archive["prompts"]==checksum(check.order(rows)) and archive["design"]==checksum(check.specification())
    ans=archive["answers"]
    controls=[[] for _ in range(2)]
    for p,i,j,y in check.checks():
        controls[j].append(int(check.decode(ans[p],j)==y))
    accept=[]
    counts=Counter()
    for r in rows:
        agree=[]
        for p,k,x,j in check.tests(r):
            truth=(r["a"] if k==0 else r["b"])^x
            actual=check.decode(ans[p],j)
            counts["match" if actual==truth else "invalid" if actual==-1 else
                   "uncertain" if actual==2 else "different"]+=1
            agree.append(actual==truth)
        assert len(agree)==8
        accept.append(int(all(agree)))
    return dict(checks=controls,approved=accept,scores=dict(counts))


def report(audited):
    rows=seal.read(ROOT/"corpus.json")["rows"]
    audit=review(rows) if audited else None
    out={}
    for b in (4,8):
        reader=seal.read(ROOT/f"reader-{b}.json")
        assert reader["design"]==checksum(spec()) and reader["prompts"]==checksum(study.prompts(rows))
        results=[study.evaluate(r,reader["scores"]) for r in rows]
        summary={"all":study.summarize(results)}
        if audit:
            summary["checked"]=study.summarize([r for r,v in zip(results,audit["approved"],strict=True) if v])
        out[str(b)]=dict(summary=summary,results=results)
        for part,s in summary.items():
            print(b,part,s["n"],s.get("detected",0),*[v["complete"] for v in s.get("totals",{}).values()],
                  s.get("changes"),s.get("atomic"),flush=True)
    seal.commit(ROOT/("audited.json" if audited else "all.json"),
                dict(design=checksum(spec()),audit=audit,results=out))
    if audit:
        print("Audit",*[sum(x) for x in audit["checks"]],audit["scores"],sum(audit["approved"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("register","write","corpus","run","judge","report","audited"))
    p.add_argument("board",type=int,choices=(4,8),nargs="?")
    p.add_argument("size",type=int,choices=(4,8),nargs="?")
    a=p.parse_args()
    register()
    if a.command=="write":
        write()
    elif a.command=="corpus":
        corpus()
    elif a.command=="run":
        read(a.size,a.board)
    elif a.command=="judge":
        judge(a.board)
    elif a.command in ("report","audited"):
        report(a.command=="audited")
