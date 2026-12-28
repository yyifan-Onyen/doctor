"""Generate without restrictions on the words in the question."""
import argparse
import time

from . import ask_sft as learn, sharc_eval as rules
from revisit import ask_words as design, sharc as data
from revisit.engine import checksum, identity, weights
from revisit.infer import key
from revisit.seal import attest, commit, read


def location(b,part,arm):
    assert b in data.SIZES and part in ("dev","test") and arm in design.ARMS
    return design.ROOT/"predictions"/part/str(b)/arm


def authority(part):
    from revisit import ask_plan as auth
    if part=="dev":
        return auth.verify()
    assert part=="test"
    return auth.test_entry()


def adapter(b,arm):
    if arm=="frozen":
        return None
    from revisit.ask_plan import verify
    _,logs,path=learn.paths(b)
    done=read(logs/"done.json")
    started=read(logs/"begun.json")
    assert started["plan"]==verify() and started["tokens"]==checksum(learn.tokens(b))
    assert done["start"]==checksum(started) and weights(path)==done["weights"]
    assert identity(path/"trainer_state.json")==done["history"]
    assert started["board"] in (4,5,6,7)
    return path


def spec(b,part,arm):
    auth=authority(part)
    location(b,part,arm)
    prompts,slots=design.prompts(part,arm)
    path=adapter(b,arm)
    card=dict(b=b,part=part,arm=arm,adapter=weights(path),plan=auth,model=identity(attest(b)),
              size=len(prompts),order=checksum(slots),prompts=checksum(prompts))
    return prompts,slots,path,card


def blocks(n):
    for i in range(0,n,512):
        yield i,min(n,i+512)


def rows_ok(got):
    for row in got:
        assert 0<row["output"]<=design.LIMIT and 0<row["input"]<=rules.WINDOW-design.LIMIT
        assert row["finish"] in ("stop","length")
        assert type(row["text"]) is str and row["seconds"]>=0


def generate(model,part,arm):
    b=model.b
    prompts,slots,path,record=spec(b,part,arm)
    target=location(b,part,arm)
    commit(target/"manifest.json",record)
    start=time.monotonic()
    item=[]
    for i,j in blocks(len(prompts)):
        dest=target/f"{i}.json"
        if not dest.exists():
            batch=[(s,key("write",s)) for s in prompts[i:j]]
            results=list(model.gen(batch,limit=design.LIMIT,adapter=path,temp=0))
            assert len(results)==len(batch)
            rows_ok(results)
            commit(dest,dict(plan=checksum(record),board=model.board,uuid=model.uuid,
                         memory=model.memory,rows=results))
        item.append([i,identity(dest)])
        print("Wrote",b,part,arm,j,len(prompts),round(time.monotonic()-start,2),flush=True)
    commit(target/"done.json",dict(plan=checksum(record),chunks=item))
    assert len(columns(b,part,arm)[0])==len(slots)


def columns(b,part,arm):
    texts,slots,_,record=spec(b,part,arm)
    base=location(b,part,arm)
    assert read(base/"manifest.json")==record
    spec_id=checksum(record)
    chunks,all_rows=[],[]
    for i,j in blocks(len(texts)):
        dest=base/f"{i}.json"
        slot=read(dest)
        assert slot["plan"]==spec_id and slot["board"] in (4,5,6,7)
        assert len(slot["uuid"])>=32 and slot["memory"]==.86
        assert len(slot["rows"])==j-i
        rows_ok(slot["rows"])
        all_rows+=slot["rows"]
        chunks.append([i,identity(dest)])
    final=read(base/"done.json")
    assert final==dict(plan=spec_id,chunks=chunks)
    cost={k:sum(x[k] for x in all_rows) for k in ("seconds","input","output")}
    return [all_rows[i] for i in slots],dict(receipt=checksum(final),unique=len(texts),all=len(slots),**cost)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    p.add_argument("size",type=int,choices=data.SIZES)
    p.add_argument("board",type=int,choices=(4,5,6,7))
    p.add_argument("--arms",nargs="+",choices=design.ARMS,default=design.ARMS)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    print(authority(args.part),flush=True)
    for a in args.arms:
        print(spec(args.size,args.part,a)[-1],flush=True)
    if not args.check:
        net=rules.Reader(args.size,args.board)
        for a in args.arms:
            generate(net,args.part,a)
