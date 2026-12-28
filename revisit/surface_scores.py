"""Check printed table cells, plotted ticks and CI geometry against runs."""

import argparse
import re
from statistics import fmean

from . import main_result, seal
from .engine import RUN, checksum, identity

LABELS = {
    "Instruction":"base", "No reply":"blank","Checklist":"checklist","Two calls":"double",
    "Vote over notes":"reason_vote","Reasoning mode":"thinking","Hand program":"rules",
    "BM25":"bm25","ACE":"ace","GEPA":"gepa","Experience bank":"experience","Prompt edits":"prompt",
    "Single round":"single","SFT menu":"sft","GRPO menu":"grpo","PPO menu":"ppo",
    "SFT binary":"target-sft","GRPO binary":"target-grpo","SFT local":"fused-sft","GRPO local":"fused-grpo",
    "Starting reader":"whole","Turn search":"hidden","Linked search":"paired","Local names":"canonical",
    "Three views":"symmetric","Key and numbers":"key_numbers","Shortlist, set score":"factor-four-final",
    "Nonnegative votes":"early/both-joint","Window, turn loss":"local/constant-individual",
    "Window, set loss":"local/constant-joint","Adaptive, set loss":"local/conditional-joint",
}
SUMMARY = set(LABELS.values()) - set("blank checklist double reason_vote thinking prompt canonical symmetric factor-four-final early/both-joint local/conditional-joint".split())
COLS = ["joint","hit","full","unsupported"]
SIZES = ("4","8")
FILES = ("menu-summary","menu-detail","menu-interval","contributions")


def precise(x,y):
    assert abs(x-y) < 1e-11,(x,y)


def check_print(shown, raw, decimals):
    assert re.fullmatch(r"[+-]?\d+\.\d{"+str(decimals)+"}", shown)
    assert abs(float(shown)-100*raw) <= 0.5*10**(-decimals)+1e-10, (shown,raw)


def validate_runs(d,n):
    for b in SIZES:
        assert set(d[b])>=set(LABELS.values())
        for name,r in d[b].items():
            runs=r['runs']
            assert len(runs) in (1,3)
            for seed,vec in zip(runs,r['joint'],strict=True):
                assert len(vec)==n and set(vec)<={0,1}
                precise(fmean(vec),seed["joint"])
                assert 0<=seed["full"]<=seed["joint"]<=seed["hit"]<=1, (b,name)
                for k in COLS[1:]+["post_unsupported"]:
                    cnt=4*n*seed[k]
                    assert 0<=cnt<=4*n
                    precise(round(cnt),cnt)
            for k,x in r["average"].items():
                precise(x,fmean(z[k]for z in runs))


def cells(tex,data,summary):
    seen=set()
    count=0
    for row in tex.splitlines():
        if row.startswith("\\toprule") or not row.endswith(r"\\") or " & " not in row:continue
        label,*parts=row[:-2].split(" & ")
        k=LABELS[label]
        assert k not in seen
        seen.add(k)
        true=[]
        for b in SIZES:
            r=data[b][k]
            if summary:
                true.extend(r["average"][col] for col in COLS)
            else:
                true.extend(fmean(v) for v in r["joint"])
                true.extend(r["average"][col] for col in ("full","post_unsupported"))
        for j,(p,x) in enumerate(zip(parts,true,strict=True)):
            pattern=r"\\multicolumn\{3\}\{c\}\{(.*)\}"
            z=re.fullmatch(pattern,p)
            assert not z or (not summary and j in (0, len(data["4"][k]["runs"])+2))
            check_print(z[1]if z else p,x,2 if summary else 1)
            count+=1
        if not summary:
            for b,m in zip(SIZES,(0, len(data["4"][k]["runs"])+2),strict=True):
                assert bool(re.fullmatch(pattern,parts[m]))==(len(data[b][k]["runs"])==1)
    assert seen==(SUMMARY if summary else set(LABELS.values())), seen
    return count

def dotplot(tex, reports):
    assert tex.count("Holm $p")==2
    pvals=[z["joint"]["p"]for z in reports]
    for b,(s,z) in enumerate(zip(tex.split("{Qwen3-")[1:],reports,strict=True)):
        assert s.startswith(SIZES[b]+"B}")
        adj=min(1.,max(2*min(pvals),pvals[b]))
        assert ("Holm $p"+("<.001$" if adj<.001 else "="+format(adj,".3f")+"$")) in s
        ticks=[(float(x),int(k))for x,k in re.findall(r"at \(([.\d]+),0\.08000\) \{\$([-+\d]+)\$\}",s)]
        assert len(ticks)>=3 and sorted(ticks)==ticks
        a,t=ticks[0]
        z0,t0=ticks[-1]
        def project(x):
            return a+(z0-a)*(100*x-t)/(t0-t)
        for coord,val in ticks:assert abs(project(val/100)-coord)<2e-5
        intervals=re.findall(r"line width=1\.5pt\] \(([.\d]+),([.\d]+)\)--\(([.\d]+),([.\d]+)\)",s)
        dots=re.findall(r"\\filldraw\[(.*?)\] \(([.\d]+),([.\d]+)\) circle",s)
        labels=re.findall(r"\{\$([-+.\d]+)\\,\[([-.\d]+),\\,([-.\d]+)\]\$\}",s)
        assert len(intervals)==len(labels)==4 and len(dots)==16
        for i,k in enumerate(COLS):
            m=z[k]
            x,y,r,q=map(float,intervals[i])
            assert abs(y-(2.25-.58*i))<1e-6 and y==q
            assert abs(project(m["lo"])-x)<2e-5 and abs(project(m["hi"])-r)<2e-5
            expected=[m["delta"],*m["deltas"]]
            for j,(style,dx,dy) in enumerate(dots[4*i:4*i+4]):
                assert ("fill=white" in style)==(j!=0)
                assert abs(project(expected[j])-float(dx))<2e-5
                assert abs(y-float(dy))<.2
            for field,text in zip(("delta","lo","hi"),labels[i],strict=True):
                check_print(text,m[field],1)


def partition(tex,reports):
    rows=re.findall(r"^(27|37|47|Mean) & (.*)\\\\$",tex,re.M)
    assert len(rows)==8
    for ix,(seed,label)in enumerate(rows):
        report=reports[ix//4]
        j=ix%4
        assert seed==["27","37","47","Mean"][j]
        printed=label.replace("$","").split(" & ")
        assert len(printed)==5
        for position,col in [(0,"hit"),(3,"joint"),(4,"full")]:
            a=report[col]
            check_print(printed[position],a["delta"] if j==3 else a["deltas"][j],1)
        assert abs(sum(map(float,printed[:3]))-float(printed[3]))<.200001


def review(part):
    files={k:main_result.PAPER/(k+".tex") for k in FILES}
    texts={k:f.read_text()for k,f in files.items()}
    assert all(("held-out" if part=="test" else "development") in t.lower() for t in texts.values())
    results=main_result.SAVE/part/"numbers.json"
    doc=seal.read(results)
    assert doc["part"]==part
    d=doc["fields"]
    n=192 if part=="dev" else 1024
    validate_runs(d,n)
    reports=[seal.read(RUN/"analysis"/part/b/"primary.json") for b in SIZES]
    for b,study in zip(SIZES,reports,strict=True):
        for k in COLS:
            z=study[k]
            assert z["n"]==n and z["trials"]==[27,37,47]
            for a,c,v in zip(d[b]["paired"]["runs"],d[b]["hidden"]["runs"],z["deltas"],strict=True):
                precise(a[k]-c[k],v)
            precise(z["delta"],fmean(z["deltas"]))
    ns=cells(texts["menu-summary"],d,True)
    nd=cells(texts["menu-detail"],d,False)
    dotplot(texts["menu-interval"],reports)
    partition(texts["contributions"],reports)
    out=dict(split=part,files={k:identity(f)for k,f in files.items()},summary=ns,detail=nd,dots=32,
             intervals=8,study=identity(results),code=identity(__file__))
    dest=RUN/"paper"/"surface"/part/f"{checksum(out)}.json"
    seal.commit(dest,out)
    print(part,ns,nd,"table cells, 32 plotted points and eight paired intervals",checksum(out))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("dev","test"))
    review(parser.parse_args().part)

