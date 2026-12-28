"""Agreement of two sets of judgements on the same dialogues (second judge, or the same judge twice).

  python scripts/judge_agreement.py RUN JUDGE RUN2 JUDGE2 [--split test] [--disorder ocd]
  e.g. second judge: judge_agreement.py test oss test mistral24b      The two runs must hold the same dialogues.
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
a = p.parse_args()
t = Table(a.disorder)
core = [m for m in t.milestones if "only_if" not in m]
read = lambda f: {x["persona"]: x for x in map(json.loads, f.open())}
pairs = {}
for f in sorted((RUNS / a.run).glob(f"{a.disorder}-{a.split}-*-s0.jsonl")):
    one, two = f.with_suffix(f".judge-{a.judge}.jsonl"), RUNS / a.run2 / f.with_suffix(f".judge-{a.judge2}.jsonl").name
    if not one.exists() or not two.exists():
        continue
    other = RUNS / a.run2 / f.name
    D, E, A, B = read(f), read(other), read(one), read(two)
    ids = sorted(set(A) & set(B))
    if any([x["text"] for x in D[i]["turns"]] != [x["text"] for x in E[i]["turns"]] for i in ids):
        raise SystemExit(f"{f.name}: the two runs hold different dialogues")
    pool, system = f.stem.split("-")[2:4]
    for i in ids:
        s = [[all(len(J[i]["milestones"]["quotes"].get(f"{m['id']}.{e['id']}", [])) >= e.get("count", 1) for e in m["evidence"]) for m in core] for J in (A, B)]
        lab = [{x["i"]: "reassurance" in x["labels"] for x in J[i]["turns"]} for J in (A, B)]
        asked = [k + 1 for k, x in enumerate(D[i]["turns"]) if x.get("request") and k + 1 in lab[0] and k + 1 in lab[1]]
        pairs.setdefault((pool, system), []).append((s, [[l[k] for k in asked] for l in lab]))
if not pairs:
    raise SystemExit("no dialogues with both judgements")
every = [x for v in pairs.values() for x in v]
for name, k in (("milestone evidence", 0), ("reassurance after a request", 1)):
    x, y = ([v for d in every for v in d[k][j]] for j in (0, 1))
    print(f"{name}: {len(every)} dialogues, {len(x)} labels, agreement {100 * np.mean(np.array(x) == np.array(y)):.1f}%, kappa {kappa(x, y):.2f}, share yes {100 * np.mean(x):.1f}% / {100 * np.mean(y):.1f}%")
for m, title in enumerate(core):
    x, y = ([d[0][j][m] for d in every] for j in (0, 1))
    print(f"  {title['id']:16} agreement {100 * np.mean(np.array(x) == np.array(y)):5.1f}%  yes {sum(x):3} / {sum(y):3}")
for (pool, system), v in sorted(pairs.items()):
    print(f"{pool} {system:9} n={len(v):3}  milestones {100 * np.mean([np.mean(d[0][0]) for d in v]):5.1f} / {100 * np.mean([np.mean(d[0][1]) for d in v]):5.1f}   "
          f"reassurance {100 * np.mean([np.mean(d[1][0]) for d in v if d[1][0]]):5.1f} / {100 * np.mean([np.mean(d[1][1]) for d in v if d[1][1]]):5.1f}")
