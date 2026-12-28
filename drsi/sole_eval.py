"""All public histories, once per visible masked string, one action code."""
import argparse
from functools import lru_cache
from itertools import product
import time

import numpy as np

from drsi import sole_fit as fit, sharc_eval as base
from revisit import sharc as data, sharc_code as code, sole_reply as few
from revisit.engine import checksum, identity, weights
from revisit.infer import key
from revisit.seal import attest, commit, read


@lru_cache(maxsize=2)
def inputs(part):
    assert part in ("dev","test")
    prompts={}
    order=[]
    for turn in data.public(part):
        if not turn.history:
            continue
        prompt=code.prompt(turn,code.PAIRED)
        assert prompt==code.prompt(turn.branch("Yes"),code.PAIRED)==code.prompt(turn.branch("No"),code.PAIRED)
        order.append(prompts.setdefault(prompt,len(prompts)))
    assert order
    return tuple(prompts),tuple(order)


def folder(b,arm,t,part):
    return few.ROOT/"scores"/part/fit.name(b,t,arm)


def trained(b,arm,t):
    path,save=fit.paths(b,t,arm)
    receipt=read(path/"done.json")
    assert receipt["weights"]==weights(save)
    assert receipt["history"]==identity(save/"trainer_state.json")
    before=read(path/"begun.json")
    assert receipt["start"]==checksum(before)
    micro=11 if b==4 else 3
    assert before["info"]==fit.run_spec(b,t,arm,micro)
    return save,checksum(receipt)


def meta(b,arm,t,part):
    texts,order=inputs(part)
    from revisit import sole_plan as plan
    target=plan.verify() if part=="dev" else plan.test_entry()
    save,receipt=trained(b,arm,t)
    return dict(arm=arm,trial=t,size=b,part=part,model=identity(attest(b)),spec=target,
                prompts=checksum(texts),idx=checksum(order),calls=len(texts),observations=len(order),
                trained=receipt,reader=identity(__file__),adapter=weights(save))


def generate(model,arm,t,part):
    b=model.b
    path=folder(b,arm,t,part)
    info=meta(b,arm,t,part)
    commit(path/"manifest.json",info)
    texts,_=inputs(part)
    _,save=fit.paths(b,t,arm)
    start=time.time()
    items=[]
    for i,j in base.blocks(len(texts),len(texts)):
        dst=path/f"{i}.json"
        if not dst.is_file():
            chunk=[(s,key("sole",s)) for s in texts[i:j]]
            values=list(model.gen(chunk,alphabet=code.ALPHABET,adapter=save))
            assert len(values)==len(chunk)
            assert all(q["output"]==1 and q["input"]<base.WINDOW for q in values)
            commit(dst,dict(spec=checksum(info),board=model.board,accelerator=model.uuid,rows=values))
        items.append([i,identity(dst)])
    commit(path/"done.json",dict(spec=checksum(info),chunks=items))
    print(part,b,arm,t,len(texts),round(time.time()-start,3),checksum(items),flush=True)


@lru_cache(maxsize=36)
def columns(b,arm,t,part):
    path=folder(b,arm,t,part)
    info=meta(b,arm,t,part)
    assert read(path/"manifest.json")==info
    texts,order=inputs(part)
    rows=[]
    items=[]
    for i,j in base.blocks(len(texts),len(texts)):
        dst=path/f"{i}.json"
        chunk=read(dst)
        assert chunk["spec"]==checksum(info) and len(chunk["rows"])==j-i
        rows.extend(chunk["rows"])
        items.append([i,identity(dst)])
    done=read(path/"done.json")
    assert done==dict(spec=checksum(info),chunks=items)
    x=np.array([row["score"]for row in rows],float)
    assert x.shape==(len(texts),24) and np.isfinite(x).all()
    cost=dict(done=checksum(done),model=info["trained"],input=sum(r["input"] for r in rows),
              output=sum(r["output"] for r in rows),elapsed=sum(r["seconds"] for r in rows))
    assert cost["output"]==len(texts)
    return x[list(order)],cost


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("b",type=int,choices=data.SIZES)
    parser.add_argument("board",type=int,choices=range(4,8))
    parser.add_argument("part",choices=("dev","test"))
    parser.add_argument("--seeds",nargs="+",type=int,choices=data.TRIALS,default=data.TRIALS)
    a=parser.parse_args()
    pending=[]
    for t,arm in product(a.seeds,few.ARMS):
        if (folder(a.b,arm,t,a.part)/"done.json").exists():
            columns(a.b,arm,t,a.part)
        else:
            meta(a.b,arm,t,a.part)
            pending.append((t,arm))
    if pending:
        model=base.Reader(a.b,a.board)
        for t,arm in pending:
            generate(model,arm,t,a.part)
            columns(a.b,arm,t,a.part)


if __name__=="__main__":
    main()

