from collections import defaultdict
from statistics import mean
from ..results import estimate,write_csv
from ..study import OUT,DATA,read
from .probe import arms


def main():
    case_family={c["pair"]:c["family"] for c in read(DATA/"test.json")}
    records=[]
    references={}
    for role in ("reader","doctor"):
        anchor=read(OUT/"matching"/role/"anchors.json")
        grouped=defaultdict(list)
        for r in anchor:
            grouped[r["pair"]].append(r["expected"]==r["observed"])
        informative=sum(all(grouped[f"anchor{i}"]) for i in range(6))
        abstentions=sum(all(grouped[f"anchor{i}"]) for i in range(6,12))
        qualified=informative>=5 and abstentions==6
        methods={}
        for name,_,_ in arms():
            by_pair=defaultdict(list)
            for o in read(OUT/"matching"/role/(name+".json")):
                by_pair[o["pair"]].append(o)
            if set(by_pair)!=set(case_family): raise ValueError("One or more twin pairs missing")
            groups=defaultdict(list)
            for pair,rows in by_pair.items():
                if len(rows)!=2 or {r["order"] for r in rows}!={0,1}: raise ValueError("Order repetition missing")
                groups[case_family[pair]].append(100*all(r["eligible"] and r["expected"]==r["observed"] for r in rows))
            methods[name]={f:mean(v) for f,v in groups.items()}
        for short in ("on","static"):
            seeds=[ms for name,ms in methods.items() if name.endswith("-"+short+"-r3")]
            methods[short]={f:mean(m[f] for m in seeds) for f in seeds[0]}
        for name,ms in methods.items():
            records.append(dict(reader=role,qualified=qualified,informative_anchors=informative,abstention_anchors=abstentions,
                                arm=name,pairs=len(case_family),families=len(ms),**estimate(ms.values())))
        references[role]=methods
    write_csv("matching.csv",records)

if __name__=="__main__":
    main()
