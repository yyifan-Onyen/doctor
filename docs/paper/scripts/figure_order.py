"""Figure of Section 4.4 and table of Appendix E: does a reward order eight plans of one patient as a blind reader does?

PYTHONPATH=. python docs/paper/scripts/figure_order.py      reads data/plan/eights-readers-clean.jsonl and the scores of plan.eights; writes figures/src/order_data.tex and tables/order.tex, then compile.sh --figures draws figures/order.pdf
"""

import json
from pathlib import Path
from statistics import mean, pstdev

from plan.eights import joined, picked, plans, together
from plan.pairs import DATA, interval

PAPER = Path(__file__).parents[1]
LINES = {"rubric:oss20b": "rubric", "links:oss20b": "ours"}  # signal: colour in order.tex
TABLE = [
    ("length", "Number of words"), ("rubric:oss20b", r"\RR{}"), ("a:oss20b", "Five ratings"), ("links:oss20b", r"\BoF{}"), None,
    ("links:oss20b-again", r"\quad second pass of the judge"), ("only breaks", r"\quad no penalty, second pass"),
    ("same-links:oss20b", r"\quad same links for all patients"), ("links:qwen4b", r"\quad Qwen3-4B as judge"), ("links:mistral", r"\quad Mistral-24B as judge"), ("corrected", r"\quad + search for mistakes"),
]
rows = [json.loads(l) for l in (DATA / "eights-readers-clean.jsonl").open()]
words = {w: [float(len(x.split())) for x in p] for w, p in plans("last").items()}


def score(name: str) -> dict[str, list[float]]:
    return words if name == "length" else joined("last", name)


def say(v: list[float], form: str, scale: float = 1) -> str:
    low, high = interval({str(i): [x] for i, x in enumerate(v)})
    return f"{form.format(scale * mean(v))} {{\\tiny[{form.format(scale * low)}, {form.format(scale * high)}]}}".replace("-", "$-$")


out = ["% 84 patients, 672 plans; written by scripts/figure_order.py"]
for name, style in LINES.items():
    s, points = score(name), []
    for place in range(8):  # each patient's eight scores in units of their own spread, so that the rewards share one axis
        v = [(x[r["readers"][0]["order"][place]] - mean(x)) / (pstdev(x) or 1) for r in rows for x in [s[r["who"]]]]
        low, high = interval({str(i): [x] for i, x in enumerate(v)})
        points.append((place + 1, mean(v), low, high))
    out.append(rf"\curve{{{style}}}{{" + ",".join(f"{p}/{m:.3f}/{a:.3f}/{b:.3f}" for p, m, a, b in points) + "}")
(PAPER / "figures/src/order_data.tex").write_text("\n".join(out) + "\n")

lines = []
for entry in TABLE:
    if entry is None:
        lines.append(r"\midrule")
        continue
    name, shown = entry
    s = score(name)
    got = [(r["model"], *picked(s[r["who"]], r["readers"][0]), together(s[r["who"]], [-r["readers"][0]["order"].index(i) for i in range(8)])) for r in rows if r["who"] in s]
    sizes = " & ".join(f"{100 * mean([g[1] for g in got if g[0] == m]):.0f}" for m in ("qwen4b", "qwen8b"))
    lines.append(f"{shown} & {say([g[1] for g in got], '{:.0f}', 100)} & {sizes} & {say([g[2] for g in got], '{:.2f}')} & {say([g[4] for g in got], '{:.2f}')} \\\\")
    print(name, len(got), lines[-1])
head = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", r"& \multicolumn{3}{c}{\textbf{Best before worst (\%)}} & \textbf{Changes} & \textbf{Rank} \\", r"\cmidrule(lr){2-4}", r"\textbf{Reward} & both & 4B & 8B & \textbf{saved} & \textbf{correlation} \\", r"\midrule"]
(PAPER / "tables/order.tex").write_text("\n".join([out[0], *head, *lines, r"\bottomrule", r"\end{tabular}"]) + "\n")
