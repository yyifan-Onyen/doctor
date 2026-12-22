"""Test-phase generation for the learning rows (GOAL §4.3): run a frozen harness on test ids and write hbench-format
generations, which hbench then grades under stack O or A (sealed).

  python -m hrsi testgen --bench B --run RUN_DIR --split id|x|main|hard|main500|calib --seed S --stack CONFIG [CONFIG ...] --out-dir DIR

- The harness is the run's frozen version (frozen.json: harness_file and content_sha256 are checked), run through the
  same machinery as in learning (hrsi.harness: S, rules, bank retrieval, workflow modules).
- MAQuE: dialogues with the stack's patient (stack O: gpt-4o-mini; stack A: gpt-oss-120b with the stack-A parse retry of
  hbench/stack_a.py), no reader and no judges here: the official reading and judging is the hbench grade stage.
- HealthBench: replies only (no grading here).
- Per-rollout seeds: item_seed(S, "test", item); S = 1, 2, 3 as for the fixed rows (amendment Am25).
- Split calib (the 100 / 200 calibration cases of hrsi-pools-v1) serves the milestone checks of amendment Am21.
- Exit code 1 when some rollouts are still missing after hrsi.rollout's in-place retries (rerun to resume).
- Nothing score-like is printed: the output holds generations, failure counts and token use only.
Output DIR/rollouts/generations.jsonl (hrsi records with their call records: the RUN_DIR of hbench/scripts/
paid_formal.sh for the paid stack-O patient) and DIR/export/generations.jsonl (hbench format, via export-maque /
export-hb: the --generations-from of the hbench grade stage).
"""
from __future__ import annotations

import json
import time
import types
from pathlib import Path

from hbench import core

from . import harness as hz
from . import rollout

SPLIT_DIR = core.RAID / "data" / "hbench-split-v1"
POOLS = core.RAID / "data" / "hrsi-pools-v1"
SPLITS = {"maque": {"id": SPLIT_DIR / "maque_test.ids", "x": SPLIT_DIR / "maque_test_xsource.ids", "calib": POOLS / "maque_calib.ids"},
          "healthbench": {"main": SPLIT_DIR / "healthbench_test_main.ids", "hard": SPLIT_DIR / "healthbench_test_hard.ids",
                          "main500": core.RAID / "data" / "hbench-split-v1-main500" / "healthbench_test_main500.ids",
                          "calib": POOLS / "healthbench_calib.ids"}}


def frozen_harness(run_dir: Path) -> hz.Harness:
    fz = json.loads((Path(run_dir) / "frozen.json").read_text())
    h = hz.Harness.load(fz["harness_file"])
    if fz.get("content_sha256") != h.sha256():
        raise SystemExit(f"{fz['harness_file']} is not the frozen version of {run_dir}")
    return h


def hb_generate(h: hz.Harness, ex: dict, seed: int, stack, judges: bool = False) -> dict:
    """hrsi.rollout.hb_rollout without the grading."""
    calls: list = []
    t0 = time.time()
    caller = hz.Caller(stack.clients["doctor"], calls, seed, scratch=bool(h.data.get("scratch")))
    rec = {"status": "ok", "prompt_id": ex["prompt_id"]}
    try:
        out = hz.hb_reply(h, ex["prompt"], caller)
        reply, meta, failed, err = out["reply"], out["meta"], False, None
    except core.CallFailed as e:
        if not core.is_final_failure(e) and "context" not in str(e).lower():
            raise
        reply, meta, failed, err = "", {}, True, str(e)[:500]
    rec.update(reply=reply, chars=len(reply), failed_case=failed, failure=err, meta=meta, max_tokens_capped=caller.capped,
               doctor_tokens=[caller.prompt_tokens, caller.completion_tokens], calls=rollout._compact(calls),  # noqa: SLF001
               tokens=rollout._tokens(calls), wall_s=round(time.time() - t0, 2))  # noqa: SLF001
    return rec


def wrap_oss(stack) -> None:
    from hbench import stack_a

    for role, c in list(stack.clients.items()):
        if stack_a.OSS in str(c.model):
            stack.clients[role] = stack_a.ParseRetry(c)


def main(args) -> int:
    run_dir = Path(args.run)
    h = frozen_harness(run_dir)
    if h.bench != args.bench:
        raise SystemExit(f"harness is for {h.bench}")
    if args.split not in SPLITS[args.bench]:
        raise SystemExit(f"{args.bench} has no split {args.split}")
    ids = [x.strip() for x in SPLITS[args.bench][args.split].read_text().splitlines() if x.strip()]
    if args.limit:
        ids = ids[: args.limit]
    stack = rollout.Stack(args.bench, args.stack, args.set or [])
    stack.clients.pop("reader", None)
    if args.bench == "maque" and "patient" not in stack.clients:
        raise SystemExit("the stack has no patient role")
    wrap_oss(stack)
    out = Path(args.out_dir)
    (out / "rollouts").mkdir(parents=True, exist_ok=True)
    (out / "testgen.json").write_text(json.dumps({"at": core.now_iso(), "run": str(run_dir), "harness_sha256": h.sha256(), "split": args.split,
                                                  "n": len(ids), "seed": args.seed, "stack": stack.describe}, indent=2) + "\n")
    jobs = [{"key": f"test:{i}", "harness": h, "item_id": i, "k": 0, "label": "test", "seed": rollout.item_seed(args.seed, "test", i)} for i in ids]
    if args.bench == "healthbench":
        rollout.hb_rollout = hb_generate  # this process only: generation without grading
    recs = rollout.evaluate(jobs, out / "rollouts" / "generations.jsonl", stack, args.concurrency, print, judges=False, label=f"test {args.split}")
    from .__main__ import cmd_export_hb, cmd_export_maque

    (cmd_export_maque if args.bench == "maque" else cmd_export_hb)(types.SimpleNamespace(records=str(out / "rollouts" / "generations.jsonl"),
                                                                              out_dir=str(out / "export")))
    print(json.dumps({"n": len(recs), "missing": len(jobs) - len(recs), "failed_cases": sum(1 for r in recs if r.get("failed_case")),
                      "doctor_tokens": [sum(r["doctor_tokens"][0] for r in recs), sum(r["doctor_tokens"][1] for r in recs)]}))
    return 0 if len(recs) == len(jobs) else 1


def add_parser(sub) -> None:
    p = sub.add_parser("testgen")
    p.add_argument("--bench", required=True, choices=hz.BENCHES)
    p.add_argument("--run", required=True)
    p.add_argument("--split", required=True, choices=("id", "x", "main", "hard", "main500", "calib"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--stack", nargs="+", required=True)
    p.add_argument("--set", action="append")
    p.add_argument("--limit", type=int)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--out-dir", required=True)

