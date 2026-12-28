"""Blind design for interpreting two independently paraphrased links."""
import argparse
import itertools
from statistics import mean
import time

from drsi import chat
from . import link_author as src, link_join as method, link_panel as judge, seal
from .engine import checksum,identity,prompt,MODELS

FOLDER=src.ROOT
BATCH=12
BITS=tuple(itertools.product((0,1),repeat=2))


def specification():
    return dict(author=checksum(src.design()),judge=checksum(judge.specification()),
                code={f:identity("revisit/"+f+".py") for f in ("link_author","link_join","link_panel","link_transfer",
                                                            "link_reader","policy","record","engine")},
                arms=method.ARMS,primary=["atomic","twice"],bits=BITS,batch=BATCH,
                control="both strict order checks",unit="one unique written key",sizes=[4,8],
                endpoint="all four middle exchanges, before and after filtering")


def register():
    stamp=specification()
    seal.commit(FOLDER/"procedure.json",stamp)
    print("Procedure",checksum(stamp),flush=True)


def expressions(row):
    r=[]
    for u,v in BITS:
        key=src.transform(row["key"],u,v)
        turn=src.turn(key)
        q=method.inspect(turn,src.SHAPES)
        r.append(q)
    # Normalizing each edge independently removes all middle exchanges.
    assert len({tuple(e.question.text for e in q.supplied) for q in r})==1
    assert len({tuple(e.question.text for e in q.edges) for q in r})==1
    return r


def prompts(rows):
    return sorted({p for r in rows for q in expressions(r) for p in q.requests()})


def run(b,board):
    from .author2 import hardware
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    hardware({4:4,8:5}[board])
    assert b in MODELS
    seal.attest(b)
    register()
    data=seal.read(FOLDER/"corpus.json")
    texts=prompts(data["rows"])
    path=FOLDER/f"reader-{b}.json"
    if path.exists():
        assert seal.read(path)["prompts"]==checksum(texts)
        return
    model=MODELS[b]
    tok=AutoTokenizer.from_pretrained(model,padding_side="left")
    chat.check(tok,[dict(role="user",content=texts[0])])
    ids=[tok.encode(x,add_special_tokens=False) for x in "AB"]
    assert list(map(len,ids))==[1,1]
    net=AutoModelForCausalLM.from_pretrained(model,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    scores={}
    start=time.monotonic()
    with torch.inference_mode():
        for j in range(0,len(texts),BATCH):
            chunk=texts[j:j+BATCH]
            inputs=tok(list(map(prompt,chunk)),padding=True,add_special_tokens=False,return_tensors="pt").to("cuda:0")
            out=net(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,[x[0] for x in ids]].float()
            assert torch.isfinite(out).all()
            scores.update(zip(chunk,out.tolist(),strict=True))
    assert list(scores)==texts
    result=dict(design=checksum(specification()),model=b,board=board,prompts=checksum(texts),
                scores=scores,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    seal.commit(path,result)
    print(b,len(scores),result["seconds"],result["peak"],checksum(result),flush=True)


def evaluate(row,scores):
    exp=expressions(row)
    predictions=[q.predictions(scores) for q in exp]
    y=[row["a"]^row["b"]^u^v for u,v in BITS]
    conditions={}
    for name in method.ARMS:
        values=[z[name] for z in predictions]
        correct=[int(a==t) for (a,_),t in zip(values,y,strict=True)]
        conditions[name]=dict(correct=correct,hit=mean(correct),complete=int(all(correct)),calls=mean(v[1] for v in values))
    for name in ("known","atomic","hybrid"):
        if name=="known" or exp[0].edges:
            assert conditions[name]["hit"]==conditions[name]["complete"]
    # This secondary diagnostic uses the public shape vocabulary, even
    # if a model using blind link extraction could miss the middle terms.
    rights=[]
    for (u,v),q in zip(BITS,exp,strict=True):
        m=[int(a.question.value(scores[a.question.text])<0) for a in q.supplied]
        rights.append((int(m[0]==row["a"]^u),int(m[1]==row["b"]^v)))
    assert len(set(rights))==1
    both=int(all(rights[0]))
    assert conditions["known"]["complete"]==int(sum(rights[0])!=1)
    return dict(raw=row["raw"],style=row["style"],detected=int(bool(exp[0].edges)),
                atoms=rights[0],both=both,trial=conditions)


def summarize(results):
    if not results:
        return {"n":0}
    out={}
    for name in method.ARMS:
        out[name]={k:sum(r["trial"][name][k] for r in results) for k in ("complete","hit","calls")}
    valid=[r for r in results if r["both"]]
    comp={name:sum(1-r["trial"][name]["complete"] for r in valid) for name in ("single","twice","vote")}
    a,b=specification()["primary"]
    fixes=sum(r["trial"][a]["complete"]>r["trial"][b]["complete"] for r in results)
    breaks=sum(r["trial"][a]["complete"]<r["trial"][b]["complete"] for r in results)
    return dict(n=len(results),detected=sum(x["detected"] for x in results),totals=out,
                atomic=dict(both=len(valid),neither=sum(int(not any(r["atoms"])) for r in results),
                            composed_failures=comp),changes=[fixes,breaks])


def report(audited):
    register()
    rows=seal.read(FOLDER/"corpus.json")["rows"]
    audit=judge.review(rows) if audited else None
    out={}
    for b in (4,8):
        reader=seal.read(FOLDER/f"reader-{b}.json")
        assert reader["design"]==checksum(specification()) and reader["prompts"]==checksum(prompts(rows))
        results=[evaluate(r,reader["scores"]) for r in rows]
        summary={"all":summarize(results)}
        if audited:
            summary["checked"]=summarize([r for r,v in zip(results,audit["approved"],strict=True) if v])
        out[str(b)]=dict(summary=summary,results=results)
        for part,s in summary.items():
            print(b,part,s["n"],s.get("detected",0),*[v["complete"] for v in s.get("totals",{}).values()],
                  s.get("changes"),s.get("atomic"),flush=True)
    seal.commit(FOLDER/("audited.json" if audited else "all.json"),
                dict(design=checksum(specification()),audit=audit,results=out))
    if audit:
        print("Audit",*[sum(x) for x in audit["checks"]],audit["scores"],sum(audit["approved"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("register","run","judge","report","audited"))
    p.add_argument("board",type=int,choices=(4,8),nargs="?")
    p.add_argument("size",type=int,choices=(4,8),nargs="?")
    a=p.parse_args()
    if a.mode=="register":
        register()
    elif a.mode=="run":
        run(a.size,a.board)
    elif a.mode=="judge":
        register()
        judge.run(a.board)
    else:
        report(a.mode=="audited")

