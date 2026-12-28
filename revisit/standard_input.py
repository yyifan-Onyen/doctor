"""Prompt inventory and reader seal for the ordinary-channel measurements."""
import argparse
from functools import lru_cache

from . import standard_plan as plan
from . import exit_spoken, meaning, oral, panel, seal
from .engine import checksum, identity
from .infer import key

j = plan.j
ROOT = plan.ROOT / "measured"
PANEL = ("names", "prose", "wording", "semantics", "spoken")
PARTS = ("dev", "test")
CLOSE = ("memory", "new")
SECTIONS = (("control", "dev"),) + tuple((k, p) for k in PANEL for p in PARTS)
FILES = ("revisit/standard_plan.py", "revisit/standard_input.py",
         "drsi/standard_read.py", "drsi/standard_read.sh",
         "revisit/exit_spoken.py", "revisit/oral.py", "revisit/meaning.py",
         "revisit/panel.py", "revisit/judge_mode.py", "revisit/recall_frames.py")


def query(text, code, alphabet="ABCD", seed=None):
    return dict(text=text, code=code, alphabet=alphabet,
                seed=key("rating",checksum(text)) if seed is None else seed)


def remainder(part):
    rows = j.load(part)
    scheduled = set(panel.cohort(rows,part))
    assert scheduled == {m["item"] for m in j.population(part)[1]}
    ids = [i for i in range(len(rows)) if i not in scheduled]
    assert len(ids) == 4 * (160 if part=="dev" else 896)
    assert len({rows[i]["source"] for i in ids}) == len(ids)//4
    for first in range(0,len(ids),4):
        v = ids[first:first+4]
        assert len({rows[i]["source"] for i in v}) == 1
    return ids


@lru_cache(maxsize=16)
def prompts(section, part):
    assert (section,part) in (*SECTIONS,CLOSE)
    if section=="names":
        rows = j.load(part)
        out=[]
        for i in remainder(part):
            q,_ = panel.read_task(rows[i])
            for h,text in enumerate((q, j.reverse(q))):
                assert j.reverse(j.reverse(text))==text
                out.append(query(text,f"{i}/{h}"))
    elif section=="semantics":
        out=[query(r["prompt"],str(i),"ABCDE"[:len(r["order"])],r["seed"])
             for i,r in enumerate(meaning.tasks(part))]
    elif section=="wording":
        out=[query(r["text"],str(i),"ABC",r["seed"]) for i,r in enumerate(oral.pairs(part))]
    elif section=="memory":
        xs,ids,_=plan.base.f.validation_rows(plan.base.verify(),j.MODEL)
        out = [query(x,k,"ABCDE",622) for x,k in zip(xs,ids,strict=True)]
    else:
        if section=="control":
            texts,_=panel.design("dev","calibration")
        elif section=="prose":
            texts,refs=panel.design(part,"source")
            # All factual items are addressed by names and the preceding
            # study. Re-use those results, avoiding extra draws.
            texts={r["code"]:texts[r["code"]] for r in refs if r["task"]=="plausible"}
        else:
            assert section=="spoken"
            texts,_=panel.design(part,"review")
            other,_=exit_spoken.plan(part)
            for h,q in other.items():
                assert texts.setdefault(h,q)==q
        order=sorted(texts,key=lambda h:(key("ordinary-judging",section,part,h),h))
        out=[query(texts[h],h) for h in order]
    assert out and len(out)==len({r["code"] for r in out})
    for r in out:
        assert r["alphabet"] in ("ABC","ABCD","ABCDE")
        assert r["text"] and j.MARKER not in r["text"]
    return out


def modes(section):
    return plan.MODES if section=="names" else ("normal",)


def inventory(section,part):
    deck=prompts(section,part)
    return dict(n=len(deck),sha=checksum(deck),modes=list(modes(section)))


def design():
    return dict(plan=plan.verify(),program={f:identity(f) for f in FILES},
                materials={f"{s}/{p}":inventory(s,p) for s,p in SECTIONS},
                memory="Freeze separately after the original writer and before its ordinary ratings",
                control="Same cap in the opening comparison, low effort, no extra requests on parse failure.")


@lru_cache(None)
def verify():
    d=design()
    assert seal.read(ROOT/"index.json")==d
    return checksum(d)


def register():
    assert not ROOT.exists()
    doc=design()
    seal.commit(ROOT/"index.json",doc)
    for k,r in doc["materials"].items():
        print(k,r["n"])
    return verify()


def memory(write=False):
    doc=dict(parent=verify(),inventory=inventory(*CLOSE),
             sample=checksum(plan.base.f.check_sample(plan.base.verify())))
    file=ROOT/"memory.json"
    if write and not file.exists():
        assert not (ROOT/"memory").exists()
        seal.commit(file,doc)
    assert seal.read(file)==doc
    return checksum(doc)


def segments(section,part,mode):
    assert mode in modes(section)
    mark=memory() if section=="memory" else verify()
    data=prompts(section,part)
    for i in range(0,len(data),plan.CHUNK):
        xs=data[i:i+plan.CHUNK]
        desc=dict(section=section,part=part,condition=mode,n=len(xs),digest=checksum(xs),start=i,reader=mark)
        path=ROOT/section/part/mode/f"{i:06d}.json"
        yield xs,desc,path


def validate(items,tag,row):
    assert row["meta"]==tag and row["time"]>0 and row["card"] in (4,5)
    assert len(row["choices"])==len(items)==tag["n"]
    for t,v in zip(items,row["choices"],strict=True):
        assert t["code"]==v["id"] and v["answer"] in tuple(t["alphabet"]+"?")
        assert (v["answer"]!="?")==(v["status"]=="parsed")
        assert 0 < v["length"] <= plan.LIMIT and 0 < v["input"] <= 1536-plan.LIMIT
        assert set(v)=={"id","input","length","status","answer"}


def results(section,part,mode="normal"):
    data={}
    history=[]
    elapsed=0.
    for xs,tag,path in segments(section,part,mode):
        r=seal.read(path)
        validate(xs,tag,r)
        elapsed+=r["time"]
        history.append(checksum(r))
        for v in r["choices"]:
            assert v["id"] not in data
            data[v["id"]]=v
    assert len(data)==len(prompts(section,part))
    return data,dict(elapsed=elapsed,receipts=history,rows=len(data))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=("register","verify","memory"))
    cmd=p.parse_args().action
    print(dict(register=register,verify=verify,memory=lambda:memory(True))[cmd]())
