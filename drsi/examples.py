"""Score only the frozen system in the separate local-demonstration study."""

import argparse
import itertools
import time

from .scope import validate
from revisit import pair_examples as study
from revisit.engine import Engine, identity
from revisit.infer import key
from revisit.seal import commit, read


def predict(engine,part,method,seed):
    b=engine.b
    path=study.filename(b,part,method,seed)
    tag,texts=study.batch(b,part,method,seed)
    if path.exists():
        d=read(path)
        assert d["tag"]==tag and len(d["results"])==len(texts)
        return
    result=[]
    begin=time.monotonic()
    for i in range(0,len(texts),384):
        items=[(t,key("inference",0,t)) for t in texts[i:i+384]]
        result.extend(engine.gen(items,"AB"))
    secs=time.monotonic()-begin
    assert len(result)==len(texts)
    assert max(x["input"] for x in result)<engine.window
    assert all(x["finish"]=="menu" and x["output"]==1 for x in result)
    commit(path,dict(tag=tag,results=result,seconds=secs))
    print(part,b,method,seed,len(texts),sum(x["input"] for x in result),round(secs,2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    p.add_argument("parts",nargs="+",choices=("dev","test"))
    a=p.parse_args()
    validate()
    engine=None
    for part in a.parts:
        spec=study.verify(a.size,part)
        for method,seed in itertools.product(study.ARMS,study.SEEDS):
            if engine is None:
                engine=Engine(a.size,window=2048)
            predict(engine,part,method,seed)
        stamps={f"{m}-{s}":identity(study.filename(a.size,part,m,s))
                for m,s in itertools.product(study.ARMS,study.SEEDS)}
        commit(study.ROOT/f"{part}-{a.size}.json",dict(spec=spec,outputs=stamps))
        print(part,a.size,"complete",flush=True)


if __name__=="__main__":
    main()

