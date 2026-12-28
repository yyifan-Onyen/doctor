"""A two-factor check on replies with an unseen description of the purpose.

No question about the label or source is given to the models. Each policy
receives the question, the reply, and one purpose to verify. All evidence
comes from a synthetic development bank, with one situation per source.
"""
import argparse
import math
from statistics import mean
import time
from types import SimpleNamespace

from drsi import chat
from . import closing, motive_text as corpus, seal
from .engine import MODELS, checksum, identity, prompt

ROOT=corpus.ROOT
AXES=("time","motive","joint")
METHODS=("time","quote","motive","direct","direct2","separate","separate4","literal4")
BATCH=10


def ask(question,answer,candidate,axis,reverse):
    if axis=="time":
        return closing.mini(SimpleNamespace(question=question,reply=answer),reverse)
    if axis=="motive":
        task=("Check only the content of a recalled purpose. Ignore whether it was the "
              "initial occasion or the later one. A faithful paraphrase counts.")
        claim="The speaker gives this purpose for at least one occasion."
    else:
        assert axis=="joint"
        task=("Check the reason for the INITIAL look. A recalled motive for a later return "
              "does not establish this. A faithful paraphrase of the right reason counts.")
        claim="The speaker confirms this as the purpose of the initial look."
    alt=("The reply supports this.","The reply does not establish this.")[::1-2*reverse]
    return (f"{task}\nInterviewer: {question}\nSpeaker: {answer}\nProposed purpose: to {candidate}.\n"
            f"Statement: {claim}\nA. {alt[0]}\nB. {alt[1]}\nReply only A or B.")


def asks(d):
    return {axis:tuple(ask(d["question"],d["answer"],d["candidate"],axis,j) for j in (0,1)) for axis in AXES}


def prompts(rows):
    return sorted({s for r in rows for d in corpus.variants(r) for pair in asks(d).values() for s in pair})


def read(d,scores):
    qs=asks(d)
    def decode(axis):
        x,y=[scores[v] for v in qs[axis]]
        a,b=math.tanh((x[0]-x[1])/2),math.tanh((y[1]-y[0])/2)
        return a>=0,a+b>0 or (a+b==0 and a>=0)
    first,time_ok=decode("time")
    meaning,motive_ok=decode("motive")
    local,joint_ok=decode("joint")
    literal=d["candidate"] in d["answer"]
    return dict(time=time_ok,quote=time_ok and literal,motive=motive_ok,
                direct=local,direct2=joint_ok,separate=first and meaning,
                separate4=time_ok and motive_ok,literal4=time_ok and (literal or motive_ok))


def sample(d,p):
    jobs=list(corpus.variants(d))
    decisions=[read(r,p) for r in jobs]
    result={}
    for k in METHODS:
        correct=[int(v[k]==r["correct"]) for v,r in zip(decisions,jobs,strict=True)]
        one=[m for m,r in zip(correct,jobs,strict=True) if not r["distractor"]]
        assert len(one)==4
        extra=[m for m,r in zip(correct,jobs,strict=True) if r["distractor"]]
        result[k]=dict(exact=int(all(one[:2])),rephrased=int(all(one[2:])),valid=int(all(one)),
                       foils=int(all(extra)),all=int(all(correct)),hit=mean(correct),
                       unsupported=1-mean(m for m,r in zip(correct,jobs,strict=True) if not r["correct"]))
    return result


def definition():
    from . import motive_panel
    return dict(writer=checksum(corpus.spec()),code={s:identity("revisit/"+s+".py") for s in
                ("motive","motive_text","motive_panel","closing","engine","record","panel")},
                methods=METHODS,batch=BATCH,axes=AXES,
                primary=("quote","direct2","separate"),audit=checksum(motive_panel.design()),
                denominator="all form-valid sources then strict confirmation, and unedited goal count",
                criterion="one question per eligible dev source, all eight entailment questions correct")


def register():
    entry=definition()
    seal.commit(ROOT/"procedure.json",entry)
    print("Motive protocol",checksum(entry),flush=True)


def run(b,board):
    from .author2 import hardware
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    hardware({4:4,8:5}[board])
    seal.attest(b)
    register()
    dataset=seal.read(ROOT/"corpus.json")
    questions=prompts(dataset["rows"])
    path=ROOT/f"reader-{b}.json"
    if path.exists():
        assert seal.read(path)["inputs"]==checksum(questions)
        return
    tok=AutoTokenizer.from_pretrained(MODELS[b],padding_side="left")
    chat.check(tok,[dict(role="user",content=questions[0])])
    idx=[tok.encode(k,add_special_tokens=False) for k in "AB"]
    assert list(map(len,idx))==[1,1]
    net=AutoModelForCausalLM.from_pretrained(MODELS[b],dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    scores={}
    tic=time.monotonic()
    with torch.inference_mode():
        for j in range(0,len(questions),BATCH):
            chunk=questions[j:j+BATCH]
            inputs=tok(list(map(prompt,chunk)),add_special_tokens=False,padding=True,return_tensors="pt").to("cuda:0")
            y=net(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,[v[0] for v in idx]].float()
            assert torch.isfinite(y).all()
            scores.update(zip(chunk,y.tolist(),strict=True))
            if j%500==0:
                print(j,len(questions),round(time.monotonic()-tic,1),flush=True)
    assert list(scores)==questions
    result=dict(inputs=checksum(questions),source=checksum(dataset),design=checksum(definition()),
                b=b,board=board,scores=scores,seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    seal.commit(path,result)
    print(b,len(scores),result["seconds"],result["peak"],checksum(result))


def aggregate(records):
    if not records:
        return {"n":0}
    return dict(n=len(records),means={name:{k:mean(s[name][k] for s in records) for k in records[0][name]}
                                     for name in METHODS})


def report(audited):
    from . import motive_panel
    register()
    data=seal.read(ROOT/"corpus.json")
    rows=data["rows"]
    selected=dict(all=list(range(len(rows))),changed=[j for j,r in enumerate(rows) if r["edited"]])
    if audited:
        judged=motive_panel.review(rows)
        selected["verified"]=[i for i,x in enumerate(judged["passages"]) if x["passed"]]
        print("Verified",len(selected["verified"]),len(rows),judged["control"],judged["counts"])
    result={}
    for b in (4,8):
        raw=seal.read(ROOT/f"reader-{b}.json")
        assert raw["design"]==checksum(definition()) and raw["source"]==checksum(data)
        assert raw["inputs"]==checksum(prompts(rows))
        results=[sample(d,raw["scores"]) for d in rows]
        agg={}
        for part,ix in selected.items():
            agg[part]=z=aggregate([results[i] for i in ix])
            for method,values in z.get("means",{}).items():
                print(b,part,len(ix),method,*[round(100*x,2) for x in values.values()])
        result[str(b)]=dict(records=results,summary=agg)
    seal.commit(ROOT/("audited.json" if audited else "report.json"),
                dict(results=result,design=checksum(definition()),ids=selected,corpus=checksum(data),
                     review=judged if audited else None))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("register","run","judge","report","audited"))
    p.add_argument("board",type=int,choices=(4,8),nargs="?")
    p.add_argument("size",type=int,choices=(4,8),nargs="?")
    a=p.parse_args()
    if a.phase=="register":register()
    elif a.phase=="run":run(a.size,a.board)
    elif a.phase=="judge":
        from . import motive_panel
        register()
        motive_panel.judge(a.board)
    else:report(a.phase=="audited")
