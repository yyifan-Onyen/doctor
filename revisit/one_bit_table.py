"""Low-budget score, validation charges and pointwise intervals."""
import argparse
import math
from pathlib import Path

from .one_bit_study import BUDGET, OPTIONS, ROOT, SEEDS, SIZES, bit, seal, stamp

PAPER = Path("docs/paper/revisit")
LABELS = {"turn": "Diverse turns", "shuffle":"Random turns",
          "random-single":"Random source", "random-propagate":"Random + second",
          "volume-single":"Diverse source", "volume-propagate":"Diverse + second",
          "uncertain-single":"Uncertain source", "uncertain-propagate":"Uncertain + second"}
CURVES = (("turn","Diverse turns","ink!66","dotted"),
          ("volume-single","Diverse sources","sea","dashed"),
          (bit.MAIN,"Add the other wording","pine","solid"))


def load_studies(part):
    if part == "test":
        assert all(seal.finished(b) for b in SIZES)
    doc = [seal.read(ROOT / part / f"{b}.json") for b in SIZES]
    for b, x in zip(SIZES,doc,strict=True):
        assert x["study"] == stamp() and set(x["plots"]) == set(map(str,bit.PAY))
        for count, family in x["results"].items():
            for method, trials in family.items():
                assert len(trials) == len(SEEDS) and set(family) == set(OPTIONS)
                vals = x["plots"][count][method]
                assert all(s["grade_count"] == int(count) <= s["charge"] for s in trials)
                assert vals["profile"] == [s["charge"] for s in trials]
                assert vals["accept"] == sum(s["final"] for s in trials)
    return doc


def table(doc, title):
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{\qquad}rrrrrr@{}}\toprule",
        r"&\multicolumn{6}{c}{Qwen3-4B}&\multicolumn{6}{c}{Qwen3-8B}\\",
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
        "Training set" + 2*r" & Total & Pass & Raw & Joint & Full & Err." + r"\\\midrule"]
    for i, k in enumerate(OPTIONS):
        if i and i%2 == 0:
            lines.append(r"\addlinespace[2.7pt]")
        cells = [LABELS[k] if k != bit.MAIN else r"\textbf{"+LABELS[k]+"}"]
        for d in doc:
            z = d["plots"][str(BUDGET)][k]
            cells += [f'{z["total"]:.1f}', str(z["accept"]), f'{100*z["raw"]["joint"]:.2f}']
            cells.extend(f'{100*z["approved"][m]:.2f}' for m in ("joint", "full", "unsupported"))
        lines.append(" & ".join(cells)+r"\\")
    lines += [r"\bottomrule\end{tabular*}",
              r"\caption{"+title+" scores at "+str(BUDGET)+" fitting queries. Total includes both external checks. "
              "Pass counts approvals across three seeds. Raw measures joint success before approval. "
              "Joint and Full measure first decisions and completed interviews under the approval policy. "
              "Err. is the rate of unsupported closures at the first decision. Scores are percentages. "
              "Second uses the other wording with a label inferred from the same grade.}",
              r"\label{tab:bit}\end{table*}"]
    (PAPER / "bit-scores.tex").write_text("\n".join(lines)+"\n")


def figure(doc, title):
    points = [d["plots"][str(n)][k]["approved"]["joint"]*100
              for d in doc for n in bit.PAY for k, *_ in CURVES]
    lower = math.floor(min(points)-.25)
    step = 1 if 100-lower <= 6 else 2 if 100-lower <= 12 else 5
    lower = 100-math.ceil((100-lower)/step)*step
    y = lambda z: 2.04+2.85*(z-lower)/(100-lower)
    total = max(d["plots"][str(n)][bit.MAIN]["total"] for d in doc for n in bit.PAY)
    s = lambda v: 1.15*v/total
    lines = [r"\begin{figure*}[t]\centering",
             r"\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,line join=round,text=ink,font=\sffamily\footnotesize]"]

    def text(x, h, v, anchor="center", option=""):
        lines.append(rf"\node[inner sep=0pt,anchor={anchor},{option}] at ({x:.4f},{h:.4f}) {{{v}}};")

    def dot(x, h, j, color):
        options = f"line width=.75pt,draw={color},fill=white" if j < 2 else "line width=.48pt,draw=white,fill=pine"
        if j == 0:
            lines.append(rf"\draw[{options}] ({x-.052:.4f},{h-.052:.4f}) rectangle ++(.104,.104);")
        else:
            lines.append(rf"\draw[{options}] ({x:.4f},{h:.4f}) circle ({1.65+j*.36:.2f}pt);")

    def segment(left, y0, right, y1, style):
        lines.append(rf"\draw[{style}] ({left:.4f},{y0:.4f})--({right:.4f},{y1:.4f});")

    small = r"font=\sffamily\scriptsize"
    bold = r"font=\sffamily\bfseries\footnotesize"
    text(0, 5.86, r"Joint success (\%)", "west", bold)
    for j, (_, name, hue, style) in enumerate(CURVES):
        l = (3.1, 6.77, 10.8)[j]
        segment(l,5.86,l+.71,5.86,hue+",line width=.92pt,"+style)
        dot(l+.355,5.86,j,hue)
        text(l+.85,5.86,name,"west")
    for index, (b, d) in enumerate(zip(SIZES,doc,strict=True)):
        left = index*8.12
        ticks = [left+1.0+1.66*math.log2(n/16) for n in bit.PAY]
        end = ticks[-1]+.4
        text(left,5.31,f"Qwen3-{b}B","west",bold)
        focus = ticks[bit.PAY.index(BUDGET)]
        lines.append(rf"\fill[pine!7] ({focus-.42:.3f},-.12) rectangle ({focus+.42:.3f},5.05);")
        for t in range(lower,101,step):
            h = y(t)
            segment(left+.66,h,end,h,"ink!16,line width=.35pt")
            text(left+.49,h,str(t),"east",small)
        for j, (k, _, hue, style) in enumerate(CURVES):
            data = [y(100*d["plots"][str(n)][k]["approved"]["joint"]) for n in bit.PAY]
            pts = list(zip(ticks,data,strict=True))
            for (l,h),(r,i) in zip(pts,pts[1:]):
                segment(l,h,r,i,hue+",line width="+("1.35pt" if j==2 else ".85pt")+","+style)
            for l, h in pts:
                dot(l,h,j,hue)
        segment(left+.66,.45,end,.45,"ink!48,line width=.4pt")
        for u, n in zip(ticks,bit.PAY,strict=True):
            v = d["plots"][str(n)][bit.MAIN]["total"]
            y0,y1,y2 = .45,.45+s(n),.45+s(v)
            for h, h1, color in ((y0,y1,"pine"),(y1,y2,"brick!72")):
                lines.append(rf"\fill[{color}] ({u-.21:.4f},{h:.4f}) rectangle ({u+.21:.4f},{h1:.4f});")
            text(u,y2+.16,str(round(v)),option=small)
            text(u,.14,str(n),option=bold if n == BUDGET else "")
    text(0,-.52,r"Queries","west",bold)
    for x, col, label in ((1.6,"pine","Fitting"),(3.52,"brick!72","Screening and confirmation")):
        lines.append(rf"\fill[{col}] ({x},-.609) rectangle ++(.34,.178);")
        text(x+.49,-.52,label,"west")
    text(15.45,-.52,"Fitting budget (log scale)","east")
    lines.extend([r"\end{tikzpicture}",
                  r"\caption{"+title+" joint success after approval at five feedback budgets. "
                  "The solid curve uses the same queries as the dashed curve and propagates the outcome to the other "
                  "wording. Bars show the mean total number of grades for the solid curve, rounded to whole queries. "
                  "The shaded column marks the prespecified budget for this follow-up.}",
                  r"\label{fig:bit}\end{figure*}"])
    (PAPER / "bit-plot.tex").write_text("\n".join(lines)+"\n")


def main(part):
    doc = load_studies(part)
    title = "Development" if part == "dev" else "Test"
    table(doc, title)
    figure(doc, title)
    for size, d in zip(SIZES, doc, strict=True):
        for method in ("volume-single", "turn", "shuffle", "random-propagate"):
            ci = d["primary"]["approved"][method]["joint"]
            print(size, method, *(round(100*ci[z], 2) for z in ("delta", "lo", "hi")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=["dev", "test"])
    main(cli.parse_args().part)
