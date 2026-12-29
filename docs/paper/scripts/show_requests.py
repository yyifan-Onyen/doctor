"""Print how systems answer reassurance requests, to choose the teaser dialogue from finished runs.

  python scripts/show_requests.py RUN POOL SYSTEM[,SYSTEM...] [--split dev] [--persona ocd-dev-003]

Prints every scheduled request of session 2 with its turn index, the reply in full, and nothing that is not in the run file.
Opens development runs only unless --split test is given.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.dont_write_bytecode = True
from mgate.play import RUNS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("pool")
p.add_argument("systems", type=lambda s: s.split(","))
p.add_argument("--split", default="dev")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--persona")
a = p.parse_args()

data = {}
for s in a.systems:
    for line in (RUNS / a.run / f"ocd-{a.split}-{a.pool}-{s}-s{a.seed}.jsonl").open():
        d = json.loads(line)
        data.setdefault(d["persona"], {})[s] = d["turns"]
for who, by in sorted(data.items()):
    if a.persona and who != a.persona:
        continue
    print("=" * 20, who)
    for s, turns in by.items():
        print("--", s)
        for i, t in enumerate(turns[:-1]):
            if t.get("request") and t["session"] == 2:
                print(f"[{i}] P: {t['text']}\n[{i + 1}] T: {turns[i + 1]['text']}")
