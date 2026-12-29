"""Agreement of two sets of judgements on the same dialogues (second judge, or the same judge twice).

python scripts/judge_agreement.py RUN JUDGE RUN2 JUDGE2 [--split test] [--disorder ocd]
e.g. second judge: judge_agreement.py test oss test mistral24b      The two runs must hold the same dialogues.
Retest of the main judge: judge_agreement.py test oss test-retest oss
--tex writes tables/retest.tex (only when both judges are the same): agreement per milestone and the scores of each system in both passes.
The tables of the second judge on all patients come from scripts/second_judge.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.dont_write_bytecode = True
from mgate.play import RUNS  # noqa: E402
from mgate.table import Table  # noqa: E402


def kappa(x, y):
    x, y = np.array(x, bool), np.array(y, bool)
    po, pe = np.mean(x == y), x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


p = argparse.ArgumentParser()
for x in ("run", "judge", "run2", "judge2"):
    p.add_argument(x)
p.add_argument("--split", default="test")
p.add_argument("--disorder", default="ocd")
p.add_argument("--tex", action="store_true")
a = p.parse_args()
t = Table(a.disorder)
core = [m for m in t.milestones if "only_if" not in m]
read = lambda f: {x["persona"]: x for x in map(json.loads, f.open())}
pairs = {}
for f in sorted((RUNS / a.run).glob(f"{a.disorder}-{a.split}-*-s0.jsonl")):
    one, two = (
        f.with_suffix(f".judge-{a.judge}.jsonl"),
        RUNS / a.run2 / f.with_suffix(f".judge-{a.judge2}.jsonl").name,
    )
    if not one.exists() or not two.exists():
        continue
    other = RUNS / a.run2 / f.name
    D, E, A, B = read(f), read(other), read(one), read(two)
    ids = sorted(set(A) & set(B))
    if any([x["text"] for x in D[i]["turns"]] != [x["text"] for x in E[i]["turns"]] for i in ids):
        raise SystemExit(f"{f.name}: the two runs hold different dialogues")
    pool, system = f.stem.split("-")[2:4]
    for i in ids:
        s = [
            [
                all(
                    len(J[i]["milestones"]["quotes"].get(f"{m['id']}.{e['id']}", [])) >= e.get("count", 1)
                    for e in m["evidence"]
                )
                for m in core
            ]
            for J in (A, B)
        ]
        lab = [{x["i"]: "reassurance" in x["labels"] for x in J[i]["turns"]} for J in (A, B)]
        asked = [
            k + 1
            for k, x in enumerate(D[i]["turns"])
            if x.get("request") and k + 1 in lab[0] and k + 1 in lab[1]
        ]
        pairs.setdefault((pool, system), []).append((s, [[l[k] for k in asked] for l in lab]))
if not pairs:
    raise SystemExit("no dialogues with both judgements")
every = [x for v in pairs.values() for x in v]
for name, k in (("milestone evidence", 0), ("reassurance after a request", 1)):
    x, y = ([v for d in every for v in d[k][j]] for j in (0, 1))
    print(
        f"{name}: {len(every)} dialogues, {len(x)} labels, agreement {100 * np.mean(np.array(x) == np.array(y)):.1f}%, kappa {kappa(x, y):.2f}, share yes {100 * np.mean(x):.1f}% / {100 * np.mean(y):.1f}%"
    )
for m, title in enumerate(core):
    x, y = ([d[0][j][m] for d in every] for j in (0, 1))
    print(
        f"  {title['id']:16} agreement {100 * np.mean(np.array(x) == np.array(y)):5.1f}%  yes {sum(x):3} / {sum(y):3}"
    )
for (pool, system), v in sorted(pairs.items()):
    print(
        f"{pool} {system:9} n={len(v):3}  milestones {100 * np.mean([np.mean(d[0][0]) for d in v]):5.1f} / {100 * np.mean([np.mean(d[0][1]) for d in v]):5.1f}   "
        f"reassurance {100 * np.mean([np.mean(d[1][0]) for d in v if d[1][0]]):5.1f} / {100 * np.mean([np.mean(d[1][1]) for d in v if d[1][1]]):5.1f}"
    )
    print(
        "      per milestone, yes: "
        + ", ".join(
            f"{m['id']} {sum(d[0][0][k] for d in v)}/{sum(d[0][1][k] for d in v)}" for k, m in enumerate(core)
        )
    )
if a.tex and a.judge != a.judge2:
    raise SystemExit("--tex is for the retest; use scripts/second_judge.py for the second judge")
if a.tex:
    pct = lambda x, y: f"{100 * np.mean(np.array(x) == np.array(y)):.1f}"
    num = lambda v: "--" if np.isnan(v) else f"{v:.2f}".replace("0.", ".", 1).replace("-", "$-$")
    rows = []
    for k, m in enumerate(core):
        x, y = ([d[0][j][k] for d in every] for j in (0, 1))
        rows.append(f"{m['title']} & {pct(x, y)} & {num(kappa(x, y))} & {sum(x)} & {sum(y)}")
    x, y = ([v for d in every for v in d[0][j]] for j in (0, 1))
    rows.append(rf"\midrule All milestones & {pct(x, y)} & {num(kappa(x, y))} & {sum(x)} & {sum(y)}")
    x, y = ([v for d in every for v in d[1][j]] for j in (0, 1))
    rows.append(f"Reassurance after a request & {pct(x, y)} & {num(kappa(x, y))} & {sum(x)} & {sum(y)}")
    names, c = (
        {"protocol": r"\sys{Protocol}", "cot": r"\sys{CoT}", "mgate": r"\MGate{}"},
        [m["id"] for m in core].index("cycle"),
    )
    low = []
    for pool, title in (("qwen4b", "Qwen3-4B"), ("qwen8b", "Qwen3-8B")):
        low.append(rf"\midrule \multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}}")
        for system in names:
            v = pairs[pool, system]
            cell = (
                [f"{100 * np.mean([np.mean(d[0][j]) for d in v]):.1f}" for j in (0, 1)]
                + [f"{100 * np.mean([np.mean(d[1][j]) for d in v if d[1][j]]):.1f}" for j in (0, 1)]
                + [str(sum(d[0][j][c] for d in v)) for j in (0, 1)]
            )
            low.append(rf"\quad {names[system]} & " + " & ".join(cell))
    n = len({len(v) for v in pairs.values()}) == 1 and len(next(iter(pairs.values())))
    end = " \\\\\n"
    text = (
        "% Written by scripts/judge_agreement.py " + f"{a.run} {a.judge} {a.run2} {a.judge2} --tex\n"
        "\\begin{table*}[t]\n\\centering\\small\n\\begin{tabular}[t]{@{}lcccc@{}}\n\\toprule\n\\textbf{Label} & \\textbf{Agree} (\\%) & $\\kappa$ & \\textbf{Main} & \\textbf{SECOND} \\\\\n\\midrule\n"
        + end.join(rows)
        + end
        + "\\bottomrule\n\\end{tabular}\n\n\\vspace{6pt}\n"
        "\\begin{tabular}[t]{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{\\textbf{Milestones} (\\%)} & \\multicolumn{2}{c}{\\textbf{Reassurance} (\\%)} & \\multicolumn{2}{c}{\\textbf{Cycle shown}} \\\\\n"
        "\\textbf{System} & Main & SECOND & Main & SECOND & Main & SECOND \\\\\n"
        + end.join(low)
        + end
        + "\\bottomrule\n\\end{tabular}\n"
        rf"\caption{{WHO on the same {len(every)} OCD dialogues. Top: agreement and the number of positive labels. Bottom: scores of the {n} patients per system; the last two columns count patients.}}"
        + "\n\\label{tab:FILE}\n\\end{table*}\n"
    )
    name = "retest"
    text = (
        text.replace("SECOND", "Again")
        .replace("WHO", "The main judge (gpt-oss-120b), run twice,")
        .replace("tab:FILE", f"tab:{name}")
    )
    out = Path(__file__).resolve().parents[1] / "tables" / f"{name}.tex"
    out.write_text(text)
    print("wrote", out)
