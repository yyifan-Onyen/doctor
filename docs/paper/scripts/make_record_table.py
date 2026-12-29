"""Is the harness record right? One row per milestone: how often MGate counted it, how often the judge finds the evidence, turns spent on it.

  python scripts/make_record_table.py RUN                          test split -> tables/record.tex
  python scripts/make_record_table.py RUN --split dev --out FILE    trial on development data, outside the paper
  python scripts/make_record_table.py --pending

Only seed 0. "Judge" is the share of counted milestones for which the judge finds all evidence items anywhere in the dialogue.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER.parents[1]))
sys.dont_write_bytecode = True
from mgate.play import RUNS  # noqa: E402
from mgate.table import Table, fingerprint  # noqa: E402

BLOCKS = [
    ("qwen4b", "mgate", r"Qwen3-4B, \MGate{}"),
    ("qwen8b", "mgate", r"Qwen3-8B, \MGate{}"),
    ("qwen8b", "a_noverify", r"Qwen3-8B, \sys{No confirm.}"),
]
N = {"ocd": 64, "panic": 36}


def collect(run, disorder, split, pool, system, judge):
    f = RUNS / run / f"{disorder}-{split}-{pool}-{system}-s0.jsonl"
    jf = f.with_suffix(f".judge-{judge}.jsonl")
    if not f.exists() or not jf.exists():
        return None
    t = Table(disorder)
    marks = {x["persona"]: x for x in map(json.loads, jf.open())}
    out, n = {m["id"]: [0, 0, 0] for m in t.milestones}, 0
    for d in map(json.loads, f.open()):
        if d["persona"] not in marks:
            continue
        if {d["code"]["table"], marks[d["persona"]]["code"]["table"]} != {fingerprint(disorder)}:
            raise SystemExit(f"{f.name}: made with another milestone table")
        n += 1
        quotes, turns = (
            marks[d["persona"]]["milestones"]["quotes"],
            [x["info"] for x in d["turns"] if x["role"] == "T"],
        )
        for m in t.milestones:
            row = out[m["id"]]
            if m["id"] in turns[-1]["met"]:
                row[0] += 1
                row[1] += all(
                    len(quotes.get(f"{m['id']}.{e['id']}", [])) >= e.get("count", 1) for e in m["evidence"]
                )
            row[2] += sum(i["current"] == m["id"] for i in turns)
    return out, n


def table(blocks, disorder, sizes, pending=False):
    t = Table(disorder)
    rows = []
    for m in t.milestones:
        cells = []
        for b in blocks:
            c, ok, turns = b[m["id"]] if b else (0, 0, 0)
            cells += (
                [r"\textcolor{PendingRed}{--}"] * 3
                if pending
                else [str(c), f"{100 * ok / c:.0f}" if c else "--", str(turns)]
            )
        rows.append(m["title"] + " & " + " & ".join(cells) + r" \\")
    if not pending:
        tot = [[sum(b[m][k] for m in b) for k in range(3)] for b in blocks]
        rows += [
            r"\midrule",
            "All & "
            + " & ".join(f"{c} & {100 * ok / max(c, 1):.0f} & {turns}" for c, ok, turns in tot)
            + r" \\",
        ]
    names = [x[2] for x in BLOCKS][: len(blocks)]
    size = r"\TODO{number of patients}" if pending else f"{sizes} patients"
    return (
        "\\begin{table*}[t]\n\\centering\\small\\setlength{\\tabcolsep}{4pt}\n"
        + f"\\begin{{tabular}}{{@{{}}l{'ccc' * len(blocks)}@{{}}}}\n\\toprule\n"
        + " & "
        + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for n in names)
        + " \\\\\n"
        + "".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(blocks)))
        + "\n"
        + "\\textbf{Milestone}"
        + " & Counted & Judge & Turns" * len(blocks)
        + " \\\\\n\\midrule\n"
        + "\n".join(rows)
        + f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{The record of the harness against the judge ({size}). \\emph{{Counted}}: dialogues in which the harness counted the milestone as met. "
        "\\emph{Judge}: share of these in which the judge also finds the evidence (\\%). \\emph{Turns}: clinician turns with the milestone as current goal.}\n\\label{tab:record}\n\\end{table*}\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?")
    p.add_argument("--split", default="test")
    p.add_argument("--disorder", default="ocd")
    p.add_argument("--judge", default="oss")
    p.add_argument("--out", type=Path, default=PAPER / "tables/record.tex")
    p.add_argument("--pending", action="store_true")
    a = p.parse_args()
    if a.pending:
        body = table([None] * 3, a.disorder, None, True)
    else:
        if a.split != "test" and PAPER in a.out.resolve().parents:
            raise SystemExit("development results must not go into the paper; give --out a file elsewhere")
        got = [collect(a.run, a.disorder, a.split, pool, system, a.judge) for pool, system, _ in BLOCKS]
        for (pool, system, _), g in zip(BLOCKS, got):
            print(pool, system, "missing" if g is None else f"{g[1]} dialogues")
            if g and a.split == "test" and g[1] != N[a.disorder]:
                raise SystemExit("incomplete block")
        while got and got[-1] is None:
            got.pop()
        if not got or None in got:
            raise SystemExit("MGate runs of both backbones are needed")
        body = table([g[0] for g in got], a.disorder, "/".join(map(str, sorted({g[1] for g in got}))))
    a.out.write_text("% Generated by scripts/make_record_table.py. Do not edit.\n" + body)
    print("wrote", a.out)
