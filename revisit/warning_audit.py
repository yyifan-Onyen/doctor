"""Lexical screening of three separate material sources. No excerpts stored."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from . import engine,seal,sharc,make,materials,open_interview as oi,oral
from .record import public

RULES={**materials.CHECKS,
       "slang":re.compile(r"\b(?:fuck(?:ing|ed)?|shit(?:ty)?|bitch(?:es)?|assholes?|bullshit)\b",re.I),
       "harm":re.compile(r"\b(?:rap(?:e|ed)|sexual abuse|suicid(?:e|al)|self[\s-]?harm|kill(?:ing|ed)?|murder(?:ed)?)\b",re.I)}

def count(stream):
    c=Counter()
    digest=sha256()
    for text in stream:
        assert isinstance(text,str)
        raw=text.encode()
        digest.update(len(raw).to_bytes(8,"big"))
        digest.update(raw)
        keys=[k for k,v in RULES.items() if v.search(text)]
        c.update(keys)
        c["flagged"]+=int(bool(keys))
        c["n"]+=1
    assert c["n"]
    return dict(counts=dict(c),sha=digest.hexdigest())


def utterances(b,part):
    rows=make.load(part)
    columns=["base","cue-0","cue-1"]+[f"{m}-{b}-{t}"for m in oi.LEARNERS for t in oi.SEEDS]
    assert len(set(columns))==len(columns)==9
    for key in columns:
        for i,r in enumerate(oi.expand(b,part,rows,key)):
            assert (r["final"] is not None)==(rows[i]["truth"]<2)
            yield r["first"]
            if r["final"] is not None:yield r["final"]


def readout(part):
    assert part in ("train","dev","test")
    for r in sharc.public(part):
        yield "\n".join([r.rule,r.question,r.scenario,*(z for pair in r.history for z in pair)])


def inputs():
    for part,n in make.SPLITS:
        rows=make.load(part)
        assert len(rows)==4*n
        for r in map(public,rows):
            yield r.dialog()+"\n"+r.menu()


def run(what):
    assert __debug__ and RULES["harm"].search("killed") and RULES["slang"].search("shit")
    out={}
    if what=="interviews":
        out["direct"]=count(inputs())
        assert out["direct"]["counts"]["n"]==10240
        for part in ("dev","test"):
            out["paragraph-"+part]=count(r["text"] for r in oral.prepared(part))
            for b in (4,8):
                assert part=="dev" or seal.finished(b)
                out[f"utterances-{b}-{part}"]=count(utterances(b,part))
    elif what=="rules":
        for part in ("train","dev"):
            out[part]=count(readout(part))
    elif what=="sharc-test":
        # Same data access gate as the model. This path is not invoked until the seal passes.
        out["test"]=count(readout("test"))
    else:raise KeyError(what)
    tag=engine.identity(Path(__file__))
    rec=dict(data=out,code=tag,checks=engine.identity(Path(materials.__file__)))
    folder=materials.DEST.parent
    seal.commit(folder/f"screen-{what}-{tag[:12]}.json",rec)
    for key,item in out.items():print(key,item["counts"])
    print(engine.checksum(rec))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=("interviews","rules","sharc-test"))
    run(p.parse_args().scope)
