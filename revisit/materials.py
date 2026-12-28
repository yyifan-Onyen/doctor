"""Trace automatic filters to the exact components used in the five splits.

The denominator is every component sent to both model checks in a pool
that supplied an accepted component. It excludes failed raw candidates
that were never submitted and previous pilots. No inspection of held model
scores or optional human responses. Output has no free text.
"""
from collections import Counter,defaultdict
from pathlib import Path
from importlib.metadata import version
import json
import re
import argparse

from . import assembly as a, make, engine, seal, record


DEST=engine.RUN/"materials"/"selected-components.json"
CHECKS={
    "email":re.compile(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b"),
    "url":re.compile(r"(?i)(?:https?://|www\.)\S+"),
    "phone":re.compile(r"(?<!\w)(?:\+?\d[\s().-]*){9,14}\d(?!\w)"),
    "address":re.compile(r"(?i)\b\d{1,5} +[a-z]+(?: +[a-z]+)? +(?:street|road|lane|drive|boulevard|avenue)\b"),
    "id":re.compile(r"(?i)\b(?:MRN|SSN|medical record number|social security)\s*[#:=-]?\s*\d+"),
}
POOLS=("prior","test")
TYPES=("event","account")
WRITERS=("14","32","oss")
MODELS=("Qwen3-4B","Qwen3-8B","Qwen3-14B","Qwen3-32B","gpt-oss-20b","gpt-oss-120b","Mistral-Small-3.2-24B")


def check_models():
    out={}
    for name in MODELS:
        root,=(engine.RAID/"models").glob(f"{name}-????????")
        src=root/"LICENSE"
        if src.exists():
            assert "Apache License" in src.read_text()[:200] and "Version 2.0" in src.read_text()[:200]
        else:
            src=root/"README.md"
            assert "license: apache-2.0" in src.read_text()[:2000].lower()
        out[name]=dict(revision=root.name[-8:],card=src.name,hash=engine.identity(src))
    return out


def filters(paths,source,category,part,writer,used):
    author="q"+writer if writer!="oss" else writer
    reader=a.READERS[author]
    decisions=[]
    ended=[]
    for who in reader:
        name=a.A/f"judge{who}-{part}.jsonl"
        paths[name.name]=engine.identity(name)
        seen={}
        for line in name.open():
            v=json.loads(line)
            assert v["id"] not in seen
            assert ("reverse" in v)==(category=="account")
            seen[v["id"]]=v
        decisions.append({j for j,r in seen.items() if a.agrees(r)})
        ended.append(set(seen))
    assert ended[0]==ended[1], (part,len(ended[0]),len(ended[1]))
    accepted=decisions[0]&decisions[1]
    assert used<=accepted,(part,len(used-accepted))
    assert source==("test" if writer=="oss" else "prior")
    return dict(source=source,category=category,writer=writer,part=part,reader=reader,
                both=len(accepted),first=len(decisions[0]),second=len(decisions[1]),
                only_one=len(decisions[0]^decisions[1]),neither=len(ended[0]-(decisions[0]|decisions[1])),
                n=len(ended[0]),kept=len(used))


def summarize():
    assert __debug__
    selected=defaultdict(set)
    counts=Counter()
    files={}
    inventory={}
    assert list(make.SPLITS)==[("fit",320),("screen",256),("confirm",768),("dev",192),("test",1024)]
    risk=Counter()
    roles=Counter()
    distinct={}
    for split,n in make.SPLITS:
        src="test" if split=="test" else "prior"
        name=make.RESULTS/f"{split}-audit.jsonl"
        files[name.name]=engine.identity(name)
        files[split+".jsonl"]=engine.identity(make.RESULTS/(split+".jsonl"))
        audit=list(map(json.loads,name.open()))
        rows=make.load(split)
        assert len(audit)==n and len(rows)==4*n
        prompts=set()
        for j,g in enumerate(audit):
            assert len(g["voices"])==2
            for category,ent in [("event",g["event"]),*(("account",u)for u in g["voices"])]:
                writer=ent["writer"].removeprefix("q")
                assert writer in WRITERS
                ids=selected[src,category,ent["part"],writer]
                assert ent["id"] not in ids,(split,category,ent["part"],ent["id"])
                ids.add(ent["id"])
                counts[split,category,writer]+=1
                roles[src,category,writer]+=1
        for turn in map(record.public,rows):
            text=turn.dialog()+"\n"+turn.menu()
            assert text not in prompts
            prompts.add(text)
            for kind,rule in CHECKS.items():
                risk[kind]+=int(bool(rule.search(text)))
        distinct[split]=len(prompts)
        inventory[split]={kind:{k:counts[split,kind,k]for k in WRITERS} for kind in TYPES}
    records=[filters(files,*key,vals)for key,vals in sorted(selected.items())]
    results=[]
    for src in POOLS:
        for category in TYPES:
            for writer in WRITERS:
                subs=[z for z in records if z["source"]==src and z["category"]==category and z["writer"]==writer]
                if not subs:continue
                keys=("n","first","second","both","only_one","neither","kept")
                vals={k:sum(u[k]for u in subs) for k in keys}
                assert vals["both"]+vals["only_one"]+vals["neither"]==vals["n"]
                assert vals["first"]+vals["second"]==2*vals["both"]+vals["only_one"]
                assert vals["kept"]==roles[src,category,writer]
                assert len(set(tuple(x["reader"])for x in subs))==1
                results.append(dict(source=src,category=category,writer=writer,readers=subs[0]["reader"],**vals))
    assert sum(z["kept"]for z in results)==7680 and sum(distinct.values())==10240
    for s,probes in {"email":"contact@example.org","url":"https://example.org/",
                     "phone":"(555) 010-2828","address":"33 Fictional Avenue","id":"MRN: 123456"}.items():
        assert CHECKS[s].search(probes)
    libs=("numpy","scipy","torch","transformers","peft","trl","vllm")
    return dict(rows=distinct,flags=dict(risk),counts=results,by_split=inventory,records=records,
                files=files,models=check_models(),versions={k:version(k) for k in libs},
                code=engine.identity(Path(__file__)))


def display(result):
    print(result["rows"],result["flags"])
    for z in result["counts"]:
        print(z['source'],z['category'],z['writer'],list(z["readers"]),
              *[z[k]for k in ("n","first","second","both","only_one","neither","kept")])
    print("Digest",engine.checksum(result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("audit","save","verify"))
    mode=p.parse_args().action
    rec=summarize()
    if mode=="save":seal.commit(DEST,rec)
    if mode!="audit":assert engine.checksum(seal.read(DEST))==engine.checksum(rec)
    display(rec)

