"""Sensitivity of the original objective comparison to shared interpretations.

The only movable reference is the item revisited. Its legal operation is
always read afresh from the status of that item. No systems are refitted.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from . import regrade, seal
from .engine import RUN, checksum
from .make import load
from .record import grade, public, read
from .search import SEEDS, SIZES

ROOT = RUN / "shared-reference"
VARIANTS = ("withhold", "source", "wording")
MASKS = ((0,0),(1,1),(1,0),(0,1))
POLICIES = ("paired","hidden")
PLAN = ROOT / "plan.json"


def definition():
    files = [Path("revisit") / (x+".py") for x in
             ("interpretations","regrade","record","measure","make","panel_result","seal")]
    return dict(code=seal.digest(files), seeds=list(SEEDS), sizes=list(SIZES), arms=list(POLICIES),
                changes=list(VARIANTS), masks=[list(x) for x in MASKS],
                scope="all sources, then changes limited to sources without unanimous item recovery",
                metrics=["erase point gain in joint","confirm positive point gain",
                         "range of unsupported excess at 1 and 5 percent, no removal"])


def register():
    if not PLAN.exists():
        assert all(not any((RUN/"columns"/str(b)).glob("test*/*")) for b in SIZES)
    seal.commit(PLAN, definition())
    print(checksum(definition()),flush=True)


def columns(b, split, rows):
    d = RUN/"analysis"/split/str(b)
    out = {}
    for name,t in product(POLICIES, SEEDS):
        obs = seal.read(d/f"{name}-{t}.json")
        assert len(obs["decisions"]) == len(rows)
        assert [g["source"] for g in obs["groups"]] == [z["source"] for z in rows[::4]]
        out[name,t] = obs
    return out


def retarget(row, switch):
    e = read(public(row))
    item = (row["truth"]%2)^switch
    act = e.actions[e.legal()[item]]
    assert act%2 == item and (act==row["truth"]) == (not switch)
    return row | {"truth":act}


def contributions(rows, policies):
    result = []
    for idx in range(0,len(rows),4):
        group = rows[idx:idx+4]
        assert [(z["world"],z["variant"]) for z in group]==[(0,0),(0,1),(1,0),(1,1)]
        assert [z["truth"]%2 for z in group] == [0,0,1,1]
        item = dict(source=group[0]["source"],scores=[])
        for mask in MASKS:
            viewed = [retarget(z,mask[z["variant"]]) for z in group]
            assert [v["truth"]%2 for v in viewed]==[*mask,1-mask[0],1-mask[1]]
            joint, harm = [], []
            for b in SIZES:
                g, h = 0, 0
                for tag,t in product(POLICIES,SEEDS):
                    out = policies[b][tag,t]
                    pred = out["decisions"][idx:idx+4]
                    r = [grade(z,p) for z,p in zip(viewed,pred,strict=True)]
                    good = int(all(a["hit"] for a in r))
                    bad = sum(a["unsupported"] for a in r)
                    if not any(mask):
                        link = out["groups"][idx//4]
                        assert link["joint"]==good and link["unsupported"]*4==bad
                    sign = 1 if tag==POLICIES[0] else -1
                    g += sign*good
                    h += sign*bad
                joint.append(g)
                harm.append(h)
            item["scores"].append(dict(gain=joint,harm=harm))
        result.append(item)
    return result


def effects(group,variant,allow):
    old, *new = group["scores"]
    if not allow:
        return [(0,0)], [(0,0)]
    if variant=="withhold":
        return [tuple(old["gain"])], []
    keep = new[:1] if variant=="source" else new
    return tuple([tuple(a-b for a,b in zip(old[metric],alt[metric],strict=True))
                  for alt in keep] for metric in ("gain","harm"))


def reference_range(harm,rows,n):
    max_budget = n//20
    lower = [sorted([max([0]+[z[j] for z in choices]) for choices in rows],reverse=True)[:max_budget]
             for j in range(2)]
    upper = [sorted([max([0]+[-z[j] for z in choices]) for choices in rows],reverse=True)[:max_budget]
             for j in range(2)]
    return {str(percent):dict(changed=n*percent//100,
              counts=[[harm[j]-sum(lower[j][:n*percent//100]),
                       harm[j]+sum(upper[j][:n*percent//100])] for j in range(2)])
            for percent in (1,5)}


def assess(data, movable):
    n = len(data)
    total = lambda key:[sum(v["scores"][0][key][j] for v in data) for j in range(2)]
    benefit,harm = total("gain"),total("harm")
    assert n==len(movable)
    out = dict(n=n,eligibility=sum(movable),gain=benefit,harm=harm,change={})
    for variant in VARIANTS:
        changes,harm_moves = zip(*(effects(row,variant,keep)
                                   for row,keep in zip(data,movable,strict=True)),strict=True)
        entry = {}
        cap = n-1 if variant=="withhold" else n
        entry["erase"] = regrade.query(changes,benefit,cap)
        if variant!="withhold":
            entry["confirm"] = regrade.confirm(changes,benefit)
            entry["unsupported"] = reference_range(harm,harm_moves,n)
        entry["patterns"] = {str(k):v for k,v in Counter(map(tuple,changes)).items()}
        out["change"][variant] = entry
    return out


def report(split,panel):
    assert definition()==seal.read(PLAN)
    if split=="test":
        assert all(seal.finished(b) for b in SIZES)
    rows = load(split)
    policies = {b:columns(b,split,rows) for b in SIZES}
    data = contributions(rows, policies)
    seal.commit(ROOT/f"{split}-effects.json",data)
    if panel:
        from .panel_result import sources
        d = sources(split)["by_source"]
        assert [x["source"] for x in d]==[x["source"] for x in data]
        eligible = [not bool(x["read"]) for x in d]
    else:
        eligible = [True]*len(data)
    result = assess(data, eligible)
    for j,b in enumerate(SIZES):
        q = seal.read(RUN/"analysis"/split/str(b)/"primary.json")
        for k,m,scale in [("gain","joint",1),("harm","unsupported",4)]:
            assert abs(result[k][j]/(len(SEEDS)*len(data)*scale)-q[m]["delta"])<1e-10
    print(split,panel,len(data),sum(eligible),result["gain"],result["harm"])
    for opt,z in result["change"].items():
        print(opt,z["erase"],z.get("confirm"),z.get("unsupported"),flush=True)
    result.update(plan=checksum(definition()),effects=checksum(data),eligible=checksum(eligible))
    seal.commit(ROOT/(split+("-restricted" if panel else "")+".json"),result)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=("register","dev","test"))
    cli.add_argument("--panel",action="store_true")
    a = cli.parse_args()
    if a.split=="register":
        register()
    else:
        report(a.split,a.panel)
