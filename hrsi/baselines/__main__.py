"""Learning baselines of GOAL §4.3 (rows 5-8) under stack L.

  python -m hrsi.baselines budget                                     # row 9's mean actual rollouts per benchmark
  python -m hrsi.baselines er   --bench B --doctor qwen3-8b|doctor-r1 [--k 4] [--seed 6221]
  python -m hrsi.baselines gepa --bench B --seed S [--budget N] [--run-name NAME]
  python -m hrsi.baselines ace  --bench B --seed S [--budget N] [--run-name NAME]

--budget overrides row 9's mean (smoke tests only; a main run without it requires the three harness-RSI runs of the
benchmark to have frozen.json). Outputs under <RAID>/runs/hrsi/<bench>-{gepa,ace}-s<seed> and <bench>-er-<doctor>.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import common


def main(argv=None) -> int:
    from hbench import api_guard
    api_guard.enforce("python -m hrsi.baselines")
    ap = argparse.ArgumentParser(prog="python -m hrsi.baselines")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("budget")
    p.add_argument("--allow-unfrozen", action="store_true")
    p = sub.add_parser("er")
    p.add_argument("--bench", required=True, choices=("maque", "healthbench"))
    p.add_argument("--doctor", required=True, choices=("qwen3-8b", "doctor-r1"))
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--seed", type=int, default=6221)
    p.add_argument("--run-name")
    p.add_argument("--concurrency", type=int, default=48)
    for name in ("gepa", "ace"):
        p = sub.add_parser(name)
        p.add_argument("--bench", required=True, choices=("maque", "healthbench"))
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--budget", type=int)
        p.add_argument("--run-name")
        p.add_argument("--concurrency", type=int, default=48)
    args = ap.parse_args(argv)
    if args.cmd == "budget":
        print(json.dumps({b: common.row9_rollouts(b, not args.allow_unfrozen) for b in ("maque", "healthbench")}, indent=2))
        return 0
    if args.cmd == "er":
        from . import er_row
        er_row.run(args.bench, args.doctor, args.k, args.seed, args.run_name, concurrency=args.concurrency)
        return 0
    mod = __import__(f"hrsi.baselines.{args.cmd}_row", fromlist=["run"])
    mod.run(args.bench, args.seed, args.budget, args.run_name, concurrency=args.concurrency)
    return 0


if __name__ == "__main__":
    sys.exit(main())
