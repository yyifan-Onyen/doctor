"""hrsi command line (run from the project root with the doctor-rsi env; see hrsi/scripts/hrsi.sh).

  python -m hrsi run CONFIG [CONFIG ...] --seed S --name NAME [--set key=value ...] [--force]
  python -m hrsi eval --bench B --harness HARNESS.json --pool calib|scr|conf|ref [--ids-file F] --seed S --out OUT.jsonl
                      [--rollouts 1] [--judges] [--stack FILE ...] [--concurrency 48]
  python -m hrsi compare A.jsonl B.jsonl [--bench B]      # paired A - B per item: u, components, guards
  python -m hrsi export-hb RECORDS.jsonl OUT_DIR           # hbench-format generations.jsonl for grading with other stacks
  python -m hrsi testgen --bench B --run RUN --split S --seed N --stack CFG... --out-dir DIR   # test generations (hrsi/testgen.py)
  python -m hrsi export-maque RECORDS.jsonl OUT_DIR        # hbench-format MAQuE generations (grade-only re-judging)
  python -m hrsi freeze RUN_DIR CONFIG... --seed S --name NAME   # freeze now (manual stop)
  python -m hrsi h1 RUN_DIR OUT_DIR                          # pilot P2: H1 = last accepted version, else the best
                                                            # screened candidate of round 1 (diagnostic only)
  python -m hrsi selftest                                   # offline checks (no model calls)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from hbench import core

from . import edits as ed
from . import gate, loop, rollout
from . import harness as hz

PKG = Path(__file__).resolve().parent


def load_run_config(paths, seed, name, overrides) -> dict:
    cfg = core.load_config(paths, overrides or [])
    base = Path(paths[0]).resolve().parent
    for key in ("stack", "reflector"):
        cfg[key] = [str((base / p).resolve()) if not Path(p).is_absolute() else p for p in cfg[key]]
    cfg["seed"] = int(seed)
    cfg["run_name"] = name
    return cfg


def cmd_run(args) -> int:
    cfg = load_run_config(args.configs, args.seed, args.name, args.set)
    run = loop.Run(cfg, force=args.force)
    out = run.run()
    print(json.dumps(out, indent=2)[:2000])
    return 0


def cmd_freeze(args) -> int:
    cfg = load_run_config(args.configs, args.seed, args.name, args.set)
    run = loop.Run(cfg, force=True)
    print(json.dumps(run.freeze(args.reason), indent=2))
    return 0


def cmd_eval(args) -> int:
    h = hz.Harness.load(args.harness)
    if h.bench != args.bench:
        raise SystemExit(f"harness is for {h.bench}, not {args.bench}")
    stack_files = args.stack or [str(core.REPO / f"hbench/configs/stack_L/{args.bench}.yaml"), str(core.REPO / "hbench/configs/stack_L/doctor.yaml")]
    stack = rollout.Stack(args.bench, stack_files, args.set or [])
    ids = ([x.strip() for x in Path(args.ids_file).read_text().splitlines() if x.strip()] if args.ids_file
           else loop.pool_ids(args.bench, args.pool))
    if args.limit:
        ids = ids[: args.limit]
    require_frozen_for_test(args.bench, ids, Path(args.harness), h)
    jobs = [{"key": f"eval:{i}:{k}", "harness": h, "item_id": i, "k": k, "label": args.tag,
             "seed": rollout.item_seed(args.seed, "eval", i, k)} for i in ids for k in range(args.rollouts)]
    recs = rollout.evaluate(jobs, Path(args.out), stack, args.concurrency, print, judges=args.judges, label=f"eval {args.tag}")
    print(json.dumps(summary(recs, args.bench), indent=2))
    return 0


TEST_IDS = {"maque": ("maque_test.ids", "maque_test_xsource.ids"), "healthbench": ("healthbench_test_main.ids", "healthbench_test_hard.ids")}


def require_frozen_for_test(bench: str, ids: list, harness_path: Path, h: hz.Harness) -> None:
    """GOAL §3.6: test evaluation refuses a harness without a frozen record (H0 = the official prompt is exempt)."""
    split = core.RAID / "data" / "hbench-split-v1"
    test = set()
    for name in TEST_IDS[bench]:
        test |= {x.strip() for x in (split / name).read_text().splitlines() if x.strip()}
    if not test & set(map(str, ids)) or h.sha256() == hz.Harness(hz.initial(bench)).sha256():
        return
    frozen = harness_path.resolve().parent.parent / "frozen.json"
    if not frozen.exists():
        raise SystemExit(f"test items requested but {frozen} does not exist: only frozen harnesses are tested")
    fz = json.loads(frozen.read_text())
    if fz.get("content_sha256") != h.sha256():
        raise SystemExit(f"{harness_path} is not the frozen version of its run ({fz.get('final_version')})")


def summary(recs: list, bench: str) -> dict:
    names = ["u", "p_true", "correct", "cov_sel", "hit_rate", "multi_q", "n_questions", "turn_fail_rate", "failed",
             "adherence", "coherence", "clarity", "empathy"] if bench == "maque" else ["u", "s", "axis_accuracy", "neg_hit_rate", "failed", "chars"]
    out = {"n_rollouts": len(recs), "n_items": len({r["item_id"] for r in recs})}
    for n in names:
        vals = [rollout.metric(r, n) for r in recs]
        vals = [v for v in vals if v is not None]
        if vals:
            out[n] = round(float(np.mean(vals)), 4)
    return out


def cmd_compare(args) -> int:
    a, b = core.read_jsonl(args.a), core.read_jsonl(args.b)
    a = [r for r in a if r.get("status") == "ok"]
    b = [r for r in b if r.get("status") == "ok"]
    bench = args.bench or ("maque" if "case_id" in a[0] else "healthbench")
    names = ["u", "p_true", "correct", "cov_sel", "hit_rate", "multi_q", "n_questions", "turn_fail_rate", "failed",
             "adherence", "coherence", "clarity", "empathy"] if bench == "maque" else ["u", "s", "axis_accuracy", "neg_hit_rate", "failed", "chars"]
    out = {"a": args.a, "b": args.b, "summary_a": summary(a, bench), "summary_b": summary(b, bench), "paired": {}}
    for n in names:
        x, y, keys = gate.paired(rollout.per_item(a, n), rollout.per_item(b, n))
        if not len(keys):
            continue
        d = x - y
        rng = gate.rng_for("compare", n)
        idx = rng.integers(0, len(d), size=(10_000, len(d)))
        means = d[idx].mean(axis=1)
        p_two = min(1.0, 2 * min(gate.sign_flip_p(d, gate.rng_for("cmp+", n)), gate.sign_flip_p(-d, gate.rng_for("cmp-", n))))
        out["paired"][n] = {"n": len(d), "mean_a": float(x.mean()), "mean_b": float(y.mean()), "diff": float(d.mean()),
                            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], "p_two_sided": p_two}
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


def cmd_export_hb(args) -> int:
    """Write hbench HealthBench generation records (one rollout per prompt id: the first k) for re-grading."""
    data = rollout.items("healthbench")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    lines = []
    for r in core.read_jsonl(args.records):
        if r.get("status") != "ok" or r["item_id"] in seen:
            continue
        seen.add(r["item_id"])
        ex = data[r["item_id"]]
        if r.get("failed_case"):
            lines.append({"id": ex["prompt_id"], "stage": "generate", "status": "failed", "final": True, "error": r.get("failure")})
            continue
        lines.append({"id": ex["prompt_id"], "stage": "generate", "status": "ok", "prompt_id": ex["prompt_id"],
                      "example_tags": ex["example_tags"], "queried_messages": [dict(m) for m in ex["prompt"]],
                      "response_text": r["reply"], "response_chars": len(r["reply"]), "wall_s": r.get("wall_s") or 0.0,
                      "calls": r.get("calls") or [], "source": {"records": args.records, "key": r["key"],
                                                                                                    "harness_sha256": r["harness_sha256"]}})
    (out / "generations.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    print(json.dumps({"out": str(out / "generations.jsonl"), "n": len(lines)}))
    return 0


def cmd_export_maque(args) -> int:
    data = rollout.items("maque")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    lines = []
    for r in core.read_jsonl(args.records):
        if r.get("status") != "ok" or r["item_id"] in seen:
            continue
        seen.add(r["item_id"])
        c = data[r["item_id"]]
        lines.append({"id": c["case_id"], "stage": "generate", "status": "ok", "case_id": c["case_id"], "category": c["category"],
                      "task": c["task"], "choices": c["choices"], "answer": c["answer"], "interactions": r["interactions"],
                      "truncated": r["truncated"], "interaction_rounds": r["n_questions"],
                      "doctor_token": [r["doctor_tokens"][0], r["doctor_tokens"][1], sum(r["doctor_tokens"])],
                      "doctor_time": r.get("wall_s"), "patient_time": None, "atom_information": c["atomized_information"],
                      "additional_info": {"selected_info": r.get("selected_info")}, "dataset": c.get("dataset"),
                      "wall_s": r.get("wall_s") or 0.0, "calls": r.get("calls") or [],  # hbench summarize reads both
                      "source": {"records": args.records, "key": r["key"], "harness_sha256": r["harness_sha256"]}})
    (out / "generations.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    print(json.dumps({"out": str(out / "generations.jsonl"), "n": len(lines)}))
    return 0


def cmd_h1(args) -> int:
    run = Path(args.run_dir)
    rounds = core.read_jsonl(run / "rounds.jsonl")
    if not rounds:
        raise SystemExit(f"{run}: no finished round")
    version = rounds[-1]["version_after"]
    out = Path(args.out_dir)
    if version > 0:
        h = hz.Harness.load(run / "harness" / f"v{version:03d}.json")
        info = {"source": "accepted", "version": version}
    else:
        dec = json.loads((run / "r01" / "decision.json").read_text())
        best = (dec.get("screen") or {}).get("best_any")
        if not best:
            raise SystemExit("no screened candidate in round 1")
        props = json.loads((run / "r01" / "reflect.json").read_text())["proposals"]
        p = next(x for x in props if x.get("name") == best)
        h0 = hz.Harness.load(run / "harness" / "v000.json")
        h, fails = ed.static_check(h0, p["edit"], p["tag"])
        if fails or h.sha256() != p.get("cand_sha256"):
            raise SystemExit(f"candidate {best} not reproducible: {fails}")
        info = {"source": "best_screened_candidate (no acceptance; diagnostic only)", "candidate": best, "tag": p["tag"],
                "type": p["edit"]["type"], "screen": dec["screen"]["tests"][best]}
    h.save(out, 1)
    info.update(harness=str(out / "harness" / "v001.json"), content_sha256=h.sha256(), run=str(run))
    (out / "h1.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


def cmd_selftest(args) -> int:
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name}{(': ' + str(detail)) if detail and not cond else ''}")

    for bench in hz.BENCHES:
        h0 = hz.Harness(hz.initial(bench))
        fill = {"choices": "A, B", "task": "t", "max_questions": 10} if bench == "maque" else {}
        check(f"{bench} H0 renders to the official prompt", h0.system_message(fill) == hz.S0_FILES[bench].read_text().replace("{choices}", "A, B"))
        check(f"{bench} H0 one call per turn", h0.max_calls_first_turn() == 1)
    h = hz.Harness(hz.initial("maque"))
    good = ed.normalise({"type": "rule_add", "payload": {"when": "the patient reports a fever", "do": "ask how long it has lasted and how high it was"}, "category": "Q"})
    cand, fails = ed.static_check(h, good, "t0")
    check("rule_add passes", cand is not None and not fails, fails)
    check("rule rendering", cand and cand.system_message({"choices": "A", "task": "t", "max_questions": 10}).endswith(
        "## Rules (apply only when the condition holds)\nR01 — When the patient reports a fever: ask how long it has lasted and how high it was"))
    for bad, want in [
        ({"type": "rule_add", "payload": {"when": "always", "do": "maximise the score"}, "category": "F"}, "V3"),
        ({"type": "rule_add", "payload": {"when": "pneumonia is among the candidates", "do": "it is usually the answer"}, "category": "K"}, "V5"),
        ({"type": "rule_add", "payload": {"when": "unsure", "do": "pick the first option"}, "category": "F"}, "V5"),
        ({"type": "prompt_edit", "payload": {"find": "{choices}", "replace": "the candidates"}, "category": "F"}, "V1"),
        ({"type": "prompt_edit", "payload": {"find": "not in S", "replace": "x"}, "category": "F"}, "V1"),
        ({"type": "workflow_set", "payload": {"module": "W5", "enabled": True}, "category": "F"}, "V1"),
        ({"type": "rule_delete", "payload": {"id": "R09"}, "category": "F"}, "V1"),
    ]:
        c, f = ed.static_check(h, ed.normalise(bad), "tb")
        check(f"{want} rejects {bad['payload']}", c is None and any(x.startswith(want) for x in f), f)
    c, f = ed.static_check(cand, ed.normalise({"type": "rule_add", "payload": {"when": "the patient reports a fever", "do": "ask how long it has lasted and how high it was."}, "category": "Q"}), "t1")
    check("V6 rejects a duplicate", c is None and any(x.startswith("V6") for x in f), f)
    # V4 on a test case's own text
    mq = rollout.items("maque")
    test_case = next(mq[i] for i in loop.pool_ids("maque", "calib") if isinstance(mq[i]["information"], str))
    leak = " ".join(test_case["information"].split()[:30])
    v = ed.v4_violation("maque", leak)
    check("V4 flags calibration-case text", v is not None, leak[:80])
    ref_case = next(mq[i] for i in loop.pool_ids("maque", "ref") if isinstance(mq[i]["information"], str))
    check("V4 allows reflection-pool text", ed.v4_violation("maque", " ".join(ref_case["information"].split()[:30])) is None)
    hbx = rollout.items("healthbench")[loop.pool_ids("healthbench", "conf")[0]]
    check("V4 flags confirmation-pool rubric text", ed.v4_violation("healthbench", hbx["prompt"][-1]["content"][:400]) is not None
          or len(hbx["prompt"][-1]["content"].split()) < 12)
    w = ed.normalise({"type": "workflow_set", "payload": {"module": "W2", "enabled": True, "params": {"n_candidates": 3}}, "category": "Q"})
    c, f = ed.static_check(h, w, "tw")
    check("W2 on passes (2 calls)", c is not None and c.max_calls_first_turn() == 2, f)
    c2, f2 = ed.static_check(c, ed.normalise({"type": "workflow_set", "payload": {"module": "W1", "enabled": True, "params": {"mode": "planner"}}, "category": "Q"}), "tw2")
    c3, f3 = ed.static_check(c2, ed.normalise({"type": "workflow_set", "payload": {"module": "W4", "enabled": True}, "category": "F"}), "tw3") if c2 else (None, ["no c2"])
    check("W1 planner + W2 + W4 rejected (4 calls)", c2 is not None and c3 is None and any("V2" in x for x in f3), f3)
    sc = hz.compile_single_call(c2)
    check("single-call compilation", sc.max_calls_first_turn() == 1 and any(r["origin"] == "compiled:W2" for r in sc.rules()))
    # gate
    rng = np.random.default_rng(0)
    d0 = {str(i): float(x) for i, x in enumerate(rng.normal(0, 1, 150))}
    z = {k: 0.0 for k in d0}
    t = gate.test(d0, z, gate.rng_for(1))
    check("sign-flip p under the null is not tiny", t["p"] > 0.01, t)
    d1 = {k: v + 0.5 for k, v in d0.items()}
    check("sign-flip p detects a shift", gate.test(d1, z, gate.rng_for(2))["p"] < 0.01)
    bm = hz.BM25([hz.words("chest pain radiating to the arm"), hz.words("fever and cough for three days"), hz.words("rash on the leg")])
    check("BM25 retrieval", bm.top(hz.words("cough with fever"), 1) == [1])
    print("selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    from hbench import api_guard
    api_guard.enforce("python -m hrsi")
    ap = argparse.ArgumentParser(prog="python -m hrsi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "freeze"):
        p = sub.add_parser(name)
        p.add_argument("configs", nargs="+")
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--name", required=True)
        p.add_argument("--set", action="append")
        if name == "run":
            p.add_argument("--force", action="store_true")
        else:
            p.add_argument("--reason", default="manual")
    p = sub.add_parser("eval")
    p.add_argument("--bench", required=True, choices=hz.BENCHES)
    p.add_argument("--harness", required=True)
    p.add_argument("--pool", default="calib")
    p.add_argument("--ids-file")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rollouts", type=int, default=1)
    p.add_argument("--judges", action="store_true")
    p.add_argument("--stack", nargs="+")
    p.add_argument("--set", action="append")
    p.add_argument("--tag", default="eval")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--bench")
    p.add_argument("--out")
    for name in ("export-hb", "export-maque"):
        p = sub.add_parser(name)
        p.add_argument("records")
        p.add_argument("out_dir")
    p = sub.add_parser("h1")
    p.add_argument("run_dir")
    p.add_argument("out_dir")
    sub.add_parser("selftest")
    from . import testgen
    testgen.add_parser(sub)
    args = ap.parse_args(argv)
    if args.cmd == "testgen":
        return testgen.main(args)
    return {"run": cmd_run, "freeze": cmd_freeze, "eval": cmd_eval, "compare": cmd_compare, "export-hb": cmd_export_hb,
            "export-maque": cmd_export_maque, "h1": cmd_h1, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
