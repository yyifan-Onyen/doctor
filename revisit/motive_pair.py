"""Separate what was recalled from which occasion it described.

Control the timing prompt by assigning two neutral names to the two
occasion mentions in *surface order*. Compare the proposed reason with
the purpose in the reply after removing the distinction between visits.
The two scores cost two forward passes, as does the joint order ensemble.
"""
import argparse
import statistics as st

from . import motive, motive_match as match, motive_text as text, motive_panel as panel, seal
from .engine import checksum,identity

ROOT=match.ROOT
BASE=tuple(motive.METHODS)
ADDED=("overlap","rename-quote","rename-old","old-anon","rename-anon","rename-preserve")
COST=dict(zip(BASE+ADDED,(2,2,2,1,2,2,4,4,1,1,2,2,2,2),strict=True))
FOCUS=("direct2","separate","rename-anon")
PREVIOUS=motive.definition
TAKE=motive.prompts


def labels(s):
    # Fail if it is impossible to apply the intervention.
    x,y=text.OCCASIONS
    if s.count(x)!=1 or s.count(y)!=1:
        return None
    later=int(s.index(x)>s.index(y))
    left,right=(x,y)[::1-2*later]
    reply=s.replace(left,"my visit to the Blue room").replace(right,"my visit to the Gold room")
    neutral=s.replace(left,"one visit").replace(right,"one visit")
    return later,reply,neutral


def timing(reply):
    return ("The speaker visited two rooms. For one of these visits the speaker remembers "
            "a purpose. For the other visit they forgot the purpose.\n"
            f"Speaker: {reply}\nWhich visit can they explain?\n"
            "A. The visit to the Blue room\nB. The visit to the Gold room\nReply only A or B.")


def meaning(s,candidate):
    return ("Compare purposes. Someone remembers trying to do one specific thing. "
            "Ignore when and where they did it. A paraphrase counts. A related but different "
            "detail does not count.\n"
            f"Person: {s}\nProposed purpose: to {candidate}.\n"
            "Is that their stated goal?\nA. Same goal\nB. Different or unsupported goal\nReply only A or B.")


def extra(d):
    s=d["answer"]
    c=d["candidate"]
    encoded=labels(s)
    if encoded is None:return ()
    flip,t,anon=encoded
    return timing(t),meaning(anon,c),meaning(s,c)


def queries(rows):
    new={p for r in rows for d in text.variants(r) for p in extra(d)}
    for r in rows:
        variants=list(text.variants(r))
        for j in (0,1,4,5):
            x,y=variants[j],variants[j+2]
            assert labels(x["answer"])[0]!=labels(y["answer"])[0]
            assert extra(x)[:2]==extra(y)[:2]
    return sorted(set(TAKE(rows))|new)


def predict(d,scores):
    base=motive.read(d,scores)
    encoded=labels(d["answer"])
    if encoded is None:
        return dict(base,**{k:False for k in ADDED})
    flip,_,_=encoded
    def yes(q):
        x,y=scores[q]
        return x>=y
    t,g,p=map(yes,extra(d))
    t=bool(t)^bool(flip)
    known=d["candidate"] in d["answer"]
    shared=bool(match.contents(d["answer"]) & match.contents(d["candidate"]))
    original=motive.asks(d)
    time=yes(original["time"][0])
    content=yes(original["motive"][0])
    return dict(base,**dict(zip(ADDED,(t and shared,t and known,t and content,time and g,
                                        t and g,t and p),strict=True)))


def evaluate(rows,scores):
    assert len(rows)==2
    cases=[v for r in rows for v in text.variants(r)]
    trial=[predict(x,scores) for x in cases]
    data={}
    for name in COST:
        guesses=[int(p[name]) for p in trial]
        ok=[int(y==x["correct"]) for x,y in zip(cases,guesses,strict=True)]
        wrong=1-st.mean(z for x,z in zip(cases,ok) if not x["correct"])
        data[name]=dict(joint=int(all(ok)),quoted=int(all(ok[:4]+ok[8:12])),
            paraphrase=int(all(ok[4:8]+ok[12:])),hit=st.mean(ok),
            missed=1-st.mean(z for x,z in zip(cases,ok) if x["correct"]),unsupported=wrong,
            wrong_goal=1-st.mean(z for x,z in zip(cases,ok) if x["first"] and x["distractor"]),
            wrong_time=1-st.mean(z for x,z in zip(cases,ok) if not x["first"] and not x["distractor"]),
            raw=guesses)
    return data


def definition():
    data=match.bank()
    assert checksum(data)==checksum(seal.read(ROOT/"corpus.json"))
    return dict(code=identity(__file__),design=checksum(PREVIOUS()),paired=checksum(data),
                prompts=checksum(queries(data["rows"])),panel=checksum(panel.design()),
                focus=FOCUS,inference=COST,
                criterion="Each pair must pass both motives x both candidates x both times x both forms",
                subsets="all pairs and both rows confirmed on sixteen blinded questions per row")


def register():
    spec=definition()
    seal.commit(ROOT/"procedure.json",spec)
    print("Purpose crossing",checksum(spec),spec["prompts"],flush=True)


def report(audited):
    data=seal.read(ROOT/"corpus.json")
    rows=data["rows"]
    groups={"all":list(range(len(rows)//2))}
    rated=None
    if audited:
        rated=panel.review(rows)
        groups["verified"]=[i for i in groups["all"] if all(u["passed"] for u in rated["passages"][2*i:2*i+2])]
        print("Checks",rated["control"],rated["counts"])
    spec=definition()
    results={}
    for b in (4,8):
        source=seal.read(ROOT/f"reader-{b}.json")
        assert source["design"]==checksum(spec) and source["inputs"]==spec["prompts"]
        assert source["source"]==checksum(data)
        rec=[evaluate(rows[k:k+2],source["scores"]) for k in range(0,len(rows),2)]
        summary={}
        for group,ii in groups.items():
            summary[group]=m={}
            if not ii:continue
            for method in COST:
                m[method]={k:st.mean(rec[j][method][k] for j in ii)
                           for k in rec[0][method] if k!="raw"}
                earlier=[rec[j]["direct2"]["joint"] for j in ii]
                now=[rec[j][method]["joint"] for j in ii]
                m[method]["changes"]=[sum(v>u for u,v in zip(earlier,now)),sum(v<u for u,v in zip(earlier,now))]
                print(b,group,len(ii),method,*[round(v*100,2) for k,v in m[method].items() if k!="changes"],
                      m[method]["changes"])
        results[str(b)]=dict(records=rec,summary=summary,source=checksum(source))
    seal.commit(ROOT/("audited.json" if audited else "report.json"),
                dict(design=checksum(spec),results=results,groups=groups,review=rated))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("register","judge","run","report","audited"))
    parser.add_argument("board",type=int,nargs="?",choices=(4,8))
    parser.add_argument("size",type=int,nargs="?",choices=(4,8))
    a=parser.parse_args()
    register()
    if a.phase=="register":return
    assert motive.ROOT==text.ROOT==ROOT.parent
    old=text.ROOT
    oldfile=panel.FILE
    try:
        # Run the archived AB engine and panel without changing their files.
        motive.ROOT=ROOT
        if a.phase=="judge": text.ROOT=ROOT
        panel.FILE=ROOT/"review.json"
        motive.prompts=queries
        motive.definition=definition
        if a.phase=="run":motive.run(a.size,a.board)
        elif a.phase=="judge":panel.judge(a.board)
        else:report(a.phase=="audited")
    finally:
        motive.ROOT=text.ROOT=old
        panel.FILE=oldfile
        motive.prompts=TAKE
        motive.definition=PREVIOUS


if __name__=="__main__":
    main()
