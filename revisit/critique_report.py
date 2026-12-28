"""Length check on the first seed, with a direct recount of action choices."""
from itertools import product
from pathlib import Path

from . import long_optimizer as opt, prompt_support as support, seal
from .engine import checksum, identity, cached, column
from .make import load
from .record import grade

PAPER=Path("docs/paper/revisit")


def tally(b,a,ticket,refs):
    t=opt.TRIAL
    stem=f"{a}-{t}"
    where=opt.HERE/str(b)
    result={}
    for short in (True,False):
        kind,tag,source=("standard","opt-"+stem,opt.source(b,a))if short else (
            "long","longopt-"+stem,where/("longopt-"+stem)/"result.json")
        obj=seal.read(source)
        current=opt.audit(b,obj,tag)
        assert current==seal.read(where/(a+"-"+kind+".json"))
        subset=refs[0 if short else 1][f"{b}-{a}-{t}"if short else f"{b}-{a}"]
        assert subset["feedback"]==current["all"]["feedback"] and subset["code"]==identity(support.__file__)
        assert int(current["index"])==int(obj["index"])
        role="reflector"if a=="ace"else "reflection"
        stats=current["roles"][role]
        assert stats["calls"]>0
        info=dict(calls=stats["calls"],cut=stats["incomplete"],generated=stats["output"],
                  all_generated=current["all"]["output"],all_in=current["all"]["input"],source=identity(source),
                  limit=opt.ROLES[role]if short else opt.CAP,grades=current["all"]["feedback"],
                  selected=subset["selected"],per_turn=subset["cell"],texts=subset["distinct"])
        result[kind]=info
        for part in ("dev","test"):
            folder=where/part
            scores=seal.read(folder/(stem+"-stats.json"))
            file=folder/(stem+".json")
            assert scores["reply"]==identity(file) and scores["meta"]["protocol"]==ticket
            rec=seal.read(file)
            assert rec["meta"]==scores["meta"]
            assert rec["meta"]["standard"]==identity(column(b,part,stem))
            assert rec["meta"]["fit"]==identity(where/("longopt-"+stem)/"result.json")
            replies=cached(b,part,stem) if short else rec["replies"]
            rows=load(part)
            hits=[grade(r,u["text"])["hit"] for r,u in zip(rows,replies,strict=True)]
            assert len(hits)==4*len(set(r["source"]for r in rows))
            n4=sum(all(hits[j:j+4])for j in range(0,len(hits),4))
            v=scores["score"]["usual"if short else "long"]
            assert n4*4/len(hits)==v["joint"] and sum(hits)/len(hits)==v["hit"]
            assert scores["contrast"]["joint"]["n"]==len(hits)//4
            info[part]=dict(n4=n4,n1=sum(hits),total=len(hits),stats=v)
    return result


def format_table(data):
    s=[r"\begin{table*}[t]\centering\small",
       r"\setlength{\tabcolsep}{2pt}",
       r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrrrrrr@{}}\toprule",
       r" & &\multicolumn{3}{c}{Private critique} &\multicolumn{2}{c}{During search} &\multicolumn{2}{c}{Screen} &\multicolumn{3}{c}{Held-out}\\",
       r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-12}",
       r"Size & Search & Limit & Capped & Calls & Grades & Tokens & Texts & Turn & One & Four & Full\\\midrule"]
    for b in [4,8]:
        for a in opt.ALGOS:
            for i,out in enumerate(data[f"{b}-{a}"].values()):
                v=out["test"]["stats"]
                cells=[f"{b}B" if a=="ace" and i==0 else "",a.upper()if i==0 else "",str(out["limit"]),
                       str(out["cut"]),str(out["calls"]),f"{out['grades']:,}",f"{out['all_generated']:,}",
                       str(out["texts"]),str(out["per_turn"]),f"{v['hit']*100:.2f}",str(out["test"]["n4"]),
                       str(round(v["full"]*1024))]
                s.append(" & ".join(cells)+r"\\")
            s.append(r"\addlinespace")
        s[-1]=r"\midrule"
    s[-1]=r"\bottomrule\end{tabular*}"
    s+=[r"\caption{The first seed (27) with short and extended critiques. Capped counts critiques reaching their token limit. Tokens counts generated tokens across all search roles. Texts and Turn follow Table~\ref{tab:prompt-support}, on the same 256 screening sources. One is the percentage correct on 4,096 held-out decisions. Four and Full count sets out of 1,024 with every decision or complete interview correct.}",
        r"\label{tab:critique}\end{table*}"]
    (PAPER/"critique-results.tex").write_text("\n".join(s)+"\n")


def main():
    ticket=opt.verify()
    refs=[seal.read(support.ROOT/(k+".json"))for k in ("standard","long")]
    data={f"{b}-{a}":tally(b,a,ticket,refs)for b,a in product([4,8],opt.ALGOS)}
    doc=dict(protocol=ticket,script=identity(__file__),support=[checksum(z)for z in refs],data=data)
    seal.commit(opt.HERE/"report"/(checksum(doc)+".json"),doc)
    format_table(data)
    print("Verified",checksum(doc))


if __name__=="__main__":main()
