"""Compress the full follow-up record for typesetting.

The display never selects the highest observed score. Keep every comparison
named in the separate secondary family. Check the entry point by reloading
all source-relative scores, decisions and denominators from sealed files.
"""

import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import probe_results as r
from .engine import checksum, identity
from .seal import read

PAPER = Path("docs/paper/revisit")
NAMES = {
    r.PRIMARY: r"\textbf{Resolve}",
    r.BASE: "Earlier cascade",
    "fixed": "Local reader",
    "calibrated-paired": "Selected readings",
    "renderings": "Six readings",
    "resolve-vocabulary": "Output margins",
    "resolve-cues-scalars": "Margins and cues",
    "expanded-diverse-320": "Diversity",
    "expanded-random-320": "Hash order",
    "expanded-cover-320": "One per opening",
    "expanded-spread-320": "Linked mean",
    "structured": "Whole account",
    "lex-structured": "No note comparison",
    "unsigned-structured": "Ignore negation",
    "resolve-odd": "No learned cues",
    "resolve-full-structured": "1,344 bits",
    "orig-paired": "Earlier paired edits",
    "route-resolve-structured": "Cascade if direct",
}
ALLOC = dict(random="Hash", unique="Unique", diverse="Diverse",
             cover="Opening", spread="Linked", robust="Tilted")
assert list(NAMES) == [r.PRIMARY, *r.TESTS]


def audit(part):
    z = {b:read(r.path(b,part)) for b in r.SIZES}
    combined = read(r.HERE/f"comparison-{part}.json")
    assert {str(k):checksum(v) for k,v in z.items()} == combined["source"]
    assert combined["primary"] == r.correction(z,(r.BASE,))
    assert combined["subsidiary"] == r.correction(z,r.SECONDARY)
    assert not combined["primary"].keys() & combined["subsidiary"].keys()
    if part == "reserve":
        from .probe_plan import verify
        assert len(combined["subsidiary"]) == 32
        assert all(a["plan"]==verify() for a in z.values())
    assert len({a["sources"] for a in z.values()}) == 1
    for b,x in z.items():
        assert x["pipeline"] == identity(r.__file__)
        decisions = read(r.HERE/f"actions-{b}-{part}.json")
        assert x["choices"] == checksum(decisions)
        n = x["episodes"]
        assert n == len(x["categories"]) == {"dev":192, "reserve":768}[part]
        s = x["summary"]
        h = x["arrays"]
        assert h.keys() == s.keys()
        assert len(set(sum([v["versions"] for v in s.values()],[]))) == len(decisions)
        for k,item in s.items():
            for metric in r.STOP:
                scores = np.asarray(h[k][metric])
                assert scores.shape == (n,)
                assert np.isclose(scores.mean(),item["rates"][metric],atol=1.e-12,rtol=0)
                assert np.isclose(scores.mean(),np.mean([row[metric] for row in item["seeds"]]))
            if k in x["deltas"]:
                dt = np.subtract(h[r.PRIMARY]["joint"], h[k]["joint"])
                rec = x["deltas"][k]["joint"]
                assert rec["wins"] == int(np.sum(dt > 1.e-9))
                assert rec["losses"] == int(np.sum(dt < -1.e-9))
                assert np.isclose(dt.mean(), rec["delta"])
        c = s[r.PRIMARY]["counts"]
        log = x["execution"]
        assert log["n"] == n*4 == sum(log["paths"].values())
        assert log["decisions"] == checksum(decisions[r.PRIMARY])
        assert np.isclose(c["calls"] * 4*n, log["requested"])
        assert np.isclose(c["tokens"] * 4*n, log["tokens"])
        assert decisions[r.PRIMARY] == decisions["expanded-robust-320"]
        assert decisions["expanded-spread-320"] == decisions["expanded-unique-640"]
    return z, combined


def pvalue(x):
    return r"$<.001$" if x < .001 else (f"{x:.3f}".lstrip("0") if x < .9995 else "1.000")


def interval(a):
    lo, hi = (f"{100*a[k]:.2f}" for k in ("lo","hi"))
    return f"$[{lo},{hi}]$".replace("-0.00","0.00")


def line(b,k,d,tests):
    item = d["summary"][k]
    rates = item["rates"]
    counts = item["counts"]
    costs = [f"{counts['calls']:.2f}"] if counts else ["---"]
    observed = [f"{100*rates[m]:.2f}" for m in r.STOP]
    if k == r.PRIMARY:
        return costs + observed + ["---","---"]
    s = d["deltas"][k]["joint"]
    p = (tests["primary"] | tests["subsidiary"])[f"{b}/{k}"]
    return costs + observed + [f"${100*s['delta']:+.2f}$", pvalue(p)]


def panel(part,z,tests):
    label = "follow-up" if part=="reserve" else "development"
    n = z[4]["episodes"]
    lines = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrr@{}}\toprule",
        r" & \multicolumn{6}{c}{4B} & \multicolumn{6}{c}{8B}\\",
        r"\cmidrule(lr){2-7}\cmidrule(l){8-13}",
        r"Reader & Calls & Four & Full & Err & Gap & $p$ & Calls & Four & Full & Err & Gap & $p$\\\midrule",
    ]
    for k,labelname in NAMES.items():
        if k not in z[4]["summary"]:
            assert k=="orig-paired" and part=="dev"
            continue
        if k in ("fixed","resolve-vocabulary","expanded-diverse-320","structured","orig-paired"):
            lines.append(r"\addlinespace[2pt]")
        row = [labelname]
        for b in r.SIZES:
            row.extend(line(b,k,z[b],tests))
        lines.append(" & ".join(row) + r"\\")
    lines.extend([
        r"\bottomrule\end{tabular*}",
        r"\caption{Readers on the " + f"{n} {label}" + r" sources. Calls count model passes per decision, before closing. "
        r"Four and Full are percentages of sources with all four decisions and all four encounters correct, respectively. "
        r"Err is the percentage of turns ending with an unsupported assertion on the initial decision. "
        r"Gap is Resolve minus each row in points on Four. We adjust two-sided paired sign-flip tests by Holm within the two size comparisons "
        r"to the earlier cascade and separately across the remaining comparisons. "
        r"Earlier paired edits use a different generation pipeline.}",
        rf"\label{{tab:resolve-{part}}}\end{{table*}}",
    ])
    return "\n".join(lines) + "\n"


def small(part,z):
    lines = [
        r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}\toprule",
        r" & \multicolumn{4}{c}{4B} & \multicolumn{4}{c}{8B}\\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        r"Bits & 40 & 80 & 160 & 320 & 40 & 80 & 160 & 320\\\midrule",
    ]
    for name, title in [("paid","Using the whole account"), ("expanded","With the description check")]:
        lines.append(r"\multicolumn{9}{@{}l}{\emph{" + title + r"}}\\")
        for key, display in ALLOC.items():
            row = [display]
            for b in r.SIZES:
                for cost in (40,80,160,320):
                    y = np.asarray(z[b]["arrays"][f"{name}-{key}-{cost}"]["joint"])
                    assert np.isin(y,(0,1)).all()
                    row.append(str(int((1-y).sum())))
            lines.append(" & ".join(row) + r"\\")
        if name == "paid":
            lines.append(r"\addlinespace[3pt]")
    lines.extend([
        r"\bottomrule\end{tabular*}",
        r"\caption{Number of sources with at least one error out of " + str(z[4]["episodes"]) + r". "
        r"Each column repeats the same feedback for Opening, Linked and Tilted. Only the last two use the linked restatement. "
        r"Opening and Linked minimize mean loss. Tilted emphasizes high losses. "
        r"All include the arithmetic check. The bottom panel also uses signed word matching and a comparison of the two notes.}",
        rf"\label{{tab:resolve-bits-{part}}}\end{{table}}",
    ])
    return "\n".join(lines) + "\n"


def export(part,z,tests):
    # Machine-readable companion. No raw text, local file names or identifiers.
    folder = r.HERE/"reports"
    folder.mkdir(exist_ok=True)
    file = folder/f"reader-comparisons-{part}.csv"
    rows = []
    for b in r.SIZES:
        data = z[b]
        for k in sorted(data["summary"]):
            item = data["summary"][k]
            fields = dict(size=b, reader=k, n=data["episodes"],
                          variants=len(item["versions"]), **item["rates"])
            fields.update({name:item["counts"].get(name) for name in
                           ("calls","tokens","max_calls","free")})
            for m in r.STOP:
                a = data["deltas"].get(k,{}).get(m,{})
                for col in ("delta","lo","hi","upper","p","wins","losses"):
                    fields[f"{m}_{col}"] = a.get(col)
            fields["joint_adjusted"] = (tests["primary"] | tests["subsidiary"]).get(f"{b}/{k}")
            fields["family"] = "primary" if k == r.BASE else ("secondary" if k in r.SECONDARY else "")
            rows.append(fields)
    with file.open("w", newline="") as f:
        q = csv.DictWriter(f,fieldnames=list(rows[0]))
        q.writeheader()
        q.writerows(rows)
    with file.open() as f:
        again = list(csv.DictReader(f))
        assert len(again)==len(rows)
        assert len({(e["size"],e["reader"]) for e in again}) == len(again)
    print("Complete grid",len(rows),identity(file))


def report(part):
    z, tests = audit(part)
    export(part,z,tests)
    for b in r.SIZES:
        print(b, "routes",z[b]["execution"]["paths"], "primary pass",tests["prereq"][str(b)])
        d = z[b]["deltas"][r.BASE]
        print("Joint",interval(d["joint"]),d["joint"]["wins"],d["joint"]["losses"],
              "Full",interval(d["full"]), "Upper", round(100*d["unsupported"]["upper"],3))
    (PAPER / f"resolve-gap-{part}.tex").write_text(panel(part,z,tests))
    (PAPER / f"resolve-bits-{part}.tex").write_text(small(part,z))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("part",choices=("dev","reserve"))
    report(p.parse_args().part)

