"""Interpretation controls from registered raw decisions, with key and episode units separate."""
import argparse
from pathlib import Path
from statistics import mean

from . import rival_result as rival, weak_read as weak
from .engine import checksum
from .seal import read

PAPER = Path("docs/paper/revisit")


def pct(v):
    return f"{100*v:.2f}"


def weak_rows(b, part):
    document = read(weak.ROOT / part / f"{b}.json")
    assert document["protocol"] == weak.registered()
    match = read(rival.dest(b, part))
    assert match["base"] == rival.basic(b, part)
    count = document["templates"]
    n = count["n"]
    result = {}
    for name in ("span-joint", "abs-joint", "words-joint", "rank-individual", "rank-joint"):
        for style in ("bare", "placebo", "given", "demonstrated"):
            ix = name + "-" + style
            records = document["results"][ix]
            assert [x["seed"] for x in records] == list(weak.SEEDS)
            def score(field, metric="joint"):
                return mean(document["outcomes"][x[field]]["scores"][metric] for x in records)
            if name == "rank-joint" and style == "demonstrated":
                orig = match["scores"]["demonstrated-queries"]
                assert [x["final"] for x in records] == orig["actions"]
                assert abs(orig["avg"]["joint"] - score("final")) < 1.e-12
            result[ix] = [str(sum(x["approved"] for x in records)),
                          pct(score("candidate")), pct(score("final")),
                          pct(score("final", "full")), pct(score("final", "unsupported"))]
            if name == "rank-joint":
                result[style] = [("--" if style == "given" else str(count[style])),
                                 *result[ix][2:]]
    for key, values in match["scores"].items():
        assert values["keys"] == n
        result[key] = [str(values["correct"])] + [
            pct(values["avg"][k]) for k in ("joint","full","unsupported")]
    for control in ("abs-joint-demonstrated", "rank-individual-demonstrated"):
        ci = document["contrasts"][control]["joint"]
        print(part, b, control, *(pct(ci[k]) for k in ("delta", "lo", "hi")))
    return result, n


def rows(title, fields, data, sequence):
    m = len(fields)
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"+"r"*(2*m)+r"@{}}\toprule",
             rf" & \multicolumn{{{m}}}{{c}}{{4B}} & \multicolumn{{{m}}}{{c}}{{8B}}\\",
             rf"\cmidrule(lr){{2-{m+1}}}\cmidrule(lr){{{m+2}-{2*m+1}}}",
             " & ".join([title,*fields,*fields])+r"\\\midrule"]
    for key, display in sequence:
        if not key:
            lines.append(r"\addlinespace[2pt]")
            continue
        values = [x[key] for x in data]
        assert all(len(v) == m for v in values)
        lines.append(" & ".join([display, *values[0], *values[1]]) + r"\\")
    return "\n".join([*lines,r"\bottomrule\end{tabular*}"])


def generate(part):
    items = [weak_rows(b,part) for b in weak.SIZES]
    panels = [item[0] for item in items]
    n = items[0][1]
    assert items[1][1] == n
    display = "Development" if part == "dev" else "Held-out"
    scores = rows("Account features, loss", ["Pass","Raw","Four","Full","Unsp."], panels,
                  [(key+"-demonstrated",val) for key,val in [
                      ("span-joint","Window + model, set"),
                      ("abs-joint","Add number presence, set"),
                      ("words-joint","Window + order, set"),
                      ("rank-individual","All three, turn"),("rank-joint","All three, set")]])
    reads = rows("Key reading", ["Keys","Four","Full","Unsp."], panels,[
        ("bare","Three questions, no examples"),
        ("placebo","Three questions, corrupted"),
        ("demonstrated","Three questions, inferred"),
        ("given","Grammar for key"),
        (None,None),
        ("bare-choose-paired","Choice, no examples"),
        ("placebo-choose-paired","Choice, corrupted"),
        ("demonstrated-choose-paired","Choice, inferred"),
        ("bare-verify-paired","Verification, no examples"),
        ("placebo-verify-paired","Verification, corrupted"),
        ("demonstrated-verify-paired","Verification, inferred"),
        ("demonstrated-verify-first",r"\quad First claim only"),
        ("demonstrated-verify-second",r"\quad Second claim only")])
    text = rf"""\begin{{table*}}[t]
\centering\small
\setlength{{\tabcolsep}}{{2pt}}
{scores}
\par\vspace{{6pt}}
{reads}
\caption{{{display} controls for learning both readings from final rewards. Above, three questions with inferred examples read the key. Pass counts approved fits out of three. Raw gives four-correct accuracy before the gate. Four, Full and Unsp.\ give four-correct, complete interview and unsupported rates after the gate, in percent. Below, we hold the last account fit fixed across key readings. Keys counts distinct descriptions correct out of {n}. Choice and verification each use two calls, except for the two indented one-call controls.}}
\label{{tab:weak-reader}}
\end{{table*}}"""
    (PAPER/"weak-results.tex").write_text(text+"\n")


def extension():
    panels = []
    for b in weak.SIZES:
        data = read(rival.dest(b,"links"))
        assert data["base"] == rival.basic(b,"links")
        out = {}
        for key, entry in data["scores"].items():
            assert sum(entry["per_key"]) == entry["whole"] <= entry["consistent"] <= 142
            assert entry["checked"] <= min(33,entry["whole"])
            out[key] = [pct(entry["accuracy"]),str(entry["consistent"]),
                        str(entry["whole"]),str(entry["checked"])]
        panels.append(out)
    stats = rows("Reading", ["One","Cons.","All","Check"], panels,[
        ("demonstrated-"+tag+"-"+variant,name+" "+label)
        for tag,name in [("choose","Choice"),("verify","Verification")]
        for variant,label in [("first","first"),("second","second"),("paired","both")]])
    tex = rf"""\begin{{table*}}[t]
\centering\small
\setlength{{\tabcolsep}}{{3pt}}
{stats}
\caption{{Two readings on generated keys. One gives percent correct across 568 variants. Cons.\ counts sets that change under either single exchange and return after both, even if wrong. All requires the intended mapping on all four variants. Both counts use 142 sets. Check restricts All to the 33 sets passing the independent model check. The two single-call rows for each task use the exact scores in its two-call row.}}
\label{{tab:rival-transfer}}
\end{{table*}}"""
    (PAPER/"weak-links.tex").write_text(tex+"\n")
    print("links", checksum(panels))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("dev","test"))
    ap.add_argument("--with-links", action="store_true")
    arg = ap.parse_args()
    generate(arg.part)
    if arg.with_links:
        extension()
