"""A scorer sensitivity analysis. Only accept a full, consistent option copy.

We kept the strict pass set even when it was empty. The alternative was
specified after inspecting failures for the nine joint-author templates.
It precedes inspection of verdicts for the remaining four banks.
"""
import argparse
import re
from collections import Counter

from . import link_transfer as study, link_panel as link, link_diverse
from . import motive, motive_panel as m, motive_frames, motive_match, seal
from .engine import checksum, identity, RUN

ROOT = RUN / "option-audit" / "full-copy"
DATA = {
    "together": link.FOLDER,
    "separate": link_diverse.ROOT,
    "generated": motive.ROOT,
    "fixed": motive_frames.ROOT,
    "crossed": motive_match.ROOT,
}
LINKS = ("together", "separate")


def interpret(prompt,item,reverse,original):
    verdict=original(item,reverse)
    if verdict>=0 or item["finish"]!="stop":
        return verdict
    choices=re.findall(r"^([ABC])\. ([^\n]+)$",prompt,re.M)
    assert len(choices)==3 and {k for k,v in choices}==set("ABC")
    copied=[j for j,v in choices if f"{j}. {v}"==item["text"].strip()]
    if len(copied)!=1:
        return -1
    return original(dict(item,text=copied[0]),reverse)


def design():
    q=link.query("sample",1,0)
    for raw,stop,value in [
        ("A","stop",0),("A. "+link.LABELS[1][0],"stop",0),("B. "+link.LABELS[1][1],"stop",1),
        ("B. "+link.LABELS[1][0],"stop",-1),("A. "+link.LABELS[1][0],"length",-1),
        ("A. "+link.LABELS[1][0]+" and more","stop",-1),("C. Insufficient or conflicting information","stop",2)
    ]:
        for reverse in (0,1):
            actual=interpret(q,dict(text=raw,finish=stop),reverse,link.decode)
            assert actual==(value^reverse if value in (0,1) else value)
    return dict(scorer=identity(__file__),reference=[identity(f.__file__) for f in (link,m,study,motive)],
                source={k:identity(v/"corpus.json") for k,v in DATA.items()},
                prompt=[checksum(link.specification()),checksum(m.design())],
                rule="Strict or exact complete echo of one rendered option with a normal stop",
                units=dict(together=9,separate=142,generated=88,fixed=88,crossed=43),
                filter="all votes agree, both members when crossed",
                informed_by="joint writer strict assessment (9 sources)")


def verify(name):
    root=DATA[name]
    key=name in LINKS
    source=seal.read(root/"corpus.json")["rows"]
    a=seal.read(root/("audit.json" if key else "review.json"))
    previous=seal.read(root/"audited.json")
    if key:
        assert a["design"]==checksum(link.specification())
        assert a["prompts"]==checksum(link.order(source))
        old=previous["audit"]["approved"]
    else:
        assert a["design"]==checksum(m.design())
        assert a["inputs"]==checksum(m.prompts(source))
        old=[r["passed"] for r in previous["review"]["passages"]]
    decode=link.decode if key else m.decoded
    outcomes=Counter()

    def check(q,j,y):
        x=a["answers"][q]
        z=decode(x,j)
        v=interpret(q,x,j,decode)
        assert z<0 or z==v
        return int(z==y),int(v==y),int(z<0 and v>=0),v

    calibration=([(q,j,y) for q,_,j,y in link.checks()] if key else list(m.controls()))
    controls=[check(q,j,y) for q,j,y in calibration]
    verified=[]
    for r,flag in zip(source,old,strict=True):
        if key:
            tasks=[(q,j,r["ab"[side]]^z) for q,side,z,j in link.tests(r)]
        else:
            tasks=[(q,j,y) for q,_,j,y in m.requests(r)]
        codes=[check(q,j,y) for q,j,y in tasks]
        assert int(all(o for o,_,_,_ in codes))==flag
        assert len(codes)==(8 if key else 16)
        for z,v,full,y in codes:
            outcomes["strict"]+=z
            outcomes["correct"]+=v
            outcomes["echo"]+=full
            outcomes["unclear"]+=int(y==2)
            outcomes["invalid"]+=int(y<0)
            outcomes["total"]+=1
        verified.append(int(all(v for _,v,_,_ in codes)))

    def group(passages):
        if name=="crossed":
            return [j for j in range(len(passages)//2) if all(passages[2*j:2*j+2])]
        return [j for j,x in enumerate(passages) if x]

    cohort=group(verified)
    strict=group(old)
    assert set(strict)<=set(cohort)
    report=dict(controls=[sum(s[0] for s in controls),sum(s[1] for s in controls),len(controls)],
                counts=dict(outcomes),strict=strict,passed=cohort,parent=checksum(previous),
                questions=checksum(a),outcomes={})
    for b in ("4","8"):
        records=previous["results"][b]["results" if key else "records"]
        assert len(records)==design()["units"][name]
        if key:
            report["outcomes"][b]=study.summarize([records[j] for j in cohort])
        else:
            assert previous["groups" if name=="crossed" else "ids"]["verified"]==strict
            field="joint" if name=="crossed" else "all"
            report["outcomes"][b]={k:sum(records[j][k][field] for j in cohort) for k in records[0]}
    print(name,report["controls"],len(strict),len(cohort),report["counts"])
    return report


def report():
    spec=design()
    assert seal.read(ROOT/"procedure.json")==spec
    tables={k:verify(k) for k in DATA}
    seal.commit(ROOT/"count.json",dict(protocol=checksum(spec),tables=tables))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("register","report"))
    args=p.parse_args()
    if args.mode=="register":
        obj=design()
        seal.commit(ROOT/"procedure.json",obj)
        print("Echoes",checksum(obj))
    else:report()
