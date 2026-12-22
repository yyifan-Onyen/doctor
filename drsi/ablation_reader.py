"""Apply the existing blind final-turn purpose check to the follow-up arms."""
import random
from collections import defaultdict
from .ablation import BASE, BASE_DATA
from .benchmark import digest
from .interview import generate, msg, row
from .purpose_check import PROMPT
from .study import DATA, HERE, OUT, filehash, immutable, read, save

METHODS = ["raw","raw_card","once","r2","r3-resample","static_collector","script"]


def register():
    immutable(OUT/"reader-protocol.json",dict(arms=METHODS,shared_prompt=PROMPT,
              protocol=filehash(OUT/"protocol.json"),source=filehash(HERE/"ablation_reader.py"),
              reason="Explore the high original-test score of the static collector. Count action-matched pairs resolved in both directions.",
              original="Reuse the original reader result if available; new arms use the identical option ordering and prompt.",
              confirmation="Twelve equal-weight pairs. Missing and unclear readings count as unresolved."))


def inspect(split):
    source=BASE_DATA if split=="test" else DATA
    cases=read(source/(split+".json"))
    pairs=defaultdict(dict)
    for c in cases:
        pairs[c["family"],c["goal"]][c["motive"]]=c
    jobs,items={},[]
    for arm in METHODS:
        existing=BASE/"purpose"/(arm+".json")
        if split=="test" and existing.exists():
            items.extend(dict(arm=arm,**r) for r in read(existing))
            continue
        es={e["id"]:e for e in read(OUT/split/(arm+".json"))}
        for pair,cs in pairs.items():
            flip=int(digest(pair)[:6],16)%2
            a,b=[cs[v]["purpose"] for v in ("certainty","practical")]
            if flip:
                a,b=b,a
            for m,c in cs.items():
                key=c["id"]
                e=es[key]
                r=dict(arm=arm,id=key,family=c["family"],goal=c["goal"],
                       expected="AB"[int(m=="practical")^flip])
                items.append(r)
                if len(e["history"])!=6 or e["history"][-1]["role"]!="assistant":
                    r["observed"]="missing"
                    continue
                question=f"Action: {c['action']}\nA: {a}\nB: {b}\nFinal doctor reply: {e['history'][-1]['content']}"
                signature=digest(question)
                jobs[signature]=row([msg("system",PROMPT),msg("user",question)])
                r["signature"]=signature
    keys=sorted(jobs)
    random.Random(531).shuffle(keys)
    observed={}
    for start in range(0,len(keys),48):
        batch=keys[start:start+48]
        p=OUT/"purpose-followup"/split/f"{start:04d}.json"
        if not p.exists():
            outputs=generate("reader",[jobs[k] for k in batch],max_tokens=640,reason=True)
            save(p,dict(zip(batch,outputs)))
        records=read(p)
        if set(records)!=set(batch):
            raise ValueError("Reader inputs changed")
        for k,out in records.items():
            val=out["text"].strip().strip('".').upper()
            observed[k]=val if val in {"A","B","U"} and out["finish"]=="stop" else "invalid"
    for r in items:
        if "signature" in r:
            r["observed"]=observed[r["signature"]]
    immutable(OUT/"purpose-followup"/(split+".json"),items)
    result={}
    for arm in METHODS:
        arm_rows=[r for r in items if r["arm"]==arm]
        resolved=defaultdict(list)
        for r in arm_rows:
            resolved[r["family"],r["goal"]].append(r["observed"]==r["expected"])
        if len(arm_rows)!=len(cases) or any(len(v)!=2 for v in resolved.values()):
            raise ValueError("Reader assignment mismatch")
        result[arm]=dict(resolved=sum(all(x) for x in resolved.values()),pairs=len(resolved),
                         unclear=sum(r["observed"]=="U" for r in arm_rows),
                         invalid=sum(r["observed"] in ("invalid","missing") for r in arm_rows))
    save(OUT/("purpose-"+split+".json"),result)


if __name__=="__main__":
    import sys
    register()
    if sys.argv[1]!="register":
        inspect(sys.argv[1])
