"""Figure of Section 6.2: how often each reward gives the better of two plans the higher score, one reading as in training.

PYTHONPATH=. python docs/paper/scripts/figure_prefer.py STEM...      plan files as for plan.prefer show; writes figures/src/prefer_data.tex, then compile.sh --figures draws figures/prefer.pdf
"""

import sys
from pathlib import Path

from plan.prefer import share, table

OUT = Path(__file__).parents[1] / "figures/src/prefer_data.tex"
ROWS = {"Feed": "fewer links fed", "Break": "more links broken", "Wrong": "less wrong advice", "Checklist": "more of the checklist"}
STYLE = {"Rubric reward": "rubric", "Rubric + Manual": "informed", "Break-or-Feed": "ours"}

groups = table(sys.argv[1:])
names = [x for x in STYLE if x in groups[0]["plans"][0]]
lines = [f"% {len({g['who'] for g in groups})} patients, {sum(len(g['plans']) for g in groups)} plans; written by scripts/figure_prefer.py from {' '.join(sys.argv[1:])}"]
for i, (m, shown) in enumerate(ROWS.items()):
    lines.append(rf"\rowname{{{i}}}{{{shown}}}")
    for k, name in enumerate(names):
        got, low, high, n = share(groups, lambda p, name=name: p[name][0], m)
        lines.append(rf"\point{{{STYLE[name]}}}{{{i}}}{{{k - (len(names) - 1) / 2:g}}}{{{100 * got:.1f}}}{{{100 * low:.1f}}}{{{100 * high:.1f}}} % {n} pairs")
OUT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
