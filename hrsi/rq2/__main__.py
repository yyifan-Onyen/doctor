"""RQ2 analyses (GOAL §4.4; amendment Am40 item 4): command line. Local models only (stack A gpt-oss-120b at :18820,
the doctors and the stack-L grader of hrsi/rq2/configs/endpoints.phase4.yaml); hbench's NO_API kill switch applies.

  python -m hrsi.rq2 [--root DIR] [--systems-file F] CMD [options]
    asi       (a) AIU annotation, prefixes, F/U/X perturbations, doctor resampling, J_same  (needs gpt-oss + doctors)
    read      (c) Acc@k and (d) Acc_Q1 / Acc_0 with the stack-A reader                    (needs gpt-oss)
    jbeh      (g) J_beh labels: HealthBench replies, MAQuE questions                     (needs gpt-oss)
    style     (f) style profiles, transplant / de-style rewrites, content checks          (needs gpt-oss)
    jobs f|h  grading jobs of (f) (stack A) and (h) (stack L) as TSV, for runs/hrsi/phase4_rq2.sh
    analyze   every analysis from the cached outputs + E1-E6 with Holm -> ROOT/results/ (scores are written, never printed)
    status    counts of finished work (no scores)
    export-validation   60 J_same pairs and 60 J_beh labels for the Am40 item-7 check
    selftest  offline unit tests (mock gpt-oss; no network)
Every LLM call is cached under ROOT/cache (default ROOT = <RAID>/runs/hrsi/rq2); a rerun skips finished work.
--mock-oss replaces gpt-oss-120b by a deterministic stand-in (smoke tests only; requires a ROOT below .../rq2/_smoke).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

DEFAULT_SYSTEMS = "row1,row2,row3,gepa6221"
DEFAULT_X = "row3,row2,gepa6221"


def _oss(args):
    from . import llm

    if args.mock_oss:
        return llm.mock_oss(args.oss_workers)
    return llm.Oss(concurrency=args.oss_concurrency)


def cmd_asi(args, systems_obj) -> int:
    from . import asi, common, llm

    sel = systems_obj.select(args.systems.split(","), "maque")
    oss = _oss(args)
    doctors = {}
    for s in sel:
        try:
            doctors[s.key] = llm.build_doctor(s, args.doctor_endpoints, args.doctor_concurrency)
        except (SystemExit, FileNotFoundError, KeyError) as e:
            common.log(f"asi: {s.key}: no doctor ({e}); skipped")
    sel = [s for s in sel if s.key in doctors]
    try:
        out = asi.run(sel, oss, doctors, {"oss": args.oss_workers, "doctor": args.doctor_workers, "prefix": args.prefix_workers}, args.limit,
                      split=args.split)
    finally:
        oss.close()
        for d in doctors.values():
            d.close()
    print(json.dumps(out, indent=1))
    return 0


def cmd_read(args, systems_obj) -> int:
    from . import reading

    oss = _oss(args)
    try:
        out = reading.run(systems_obj.select(args.systems.split(","), "maque"), oss, args.oss_workers,
                          tuple(args.curve_splits.split(",")), tuple(args.leak_splits.split(",")), args.limit)
    finally:
        oss.close()
    print(json.dumps(out, indent=1))
    return 0


def cmd_jbeh(args, systems_obj) -> int:
    from . import behavior

    oss = _oss(args)
    try:
        out = behavior.run(systems_obj, args.systems.split(","), oss, args.oss_workers, args.limit)
    finally:
        oss.close()
    print(json.dumps(out, indent=1))
    return 0


def cmd_style(args, systems_obj) -> int:
    from . import style

    oss = _oss(args)
    try:
        out = style.run(systems_obj, args.x.split(","), oss, args.oss_workers, args.limit)
    finally:
        oss.close()
    print(json.dumps(out, indent=1))
    return 0


def cmd_jobs(args, systems_obj) -> int:
    from . import judges, style

    if args.which == "f":
        for name, gen, out in style.grading_jobs(systems_obj, args.x.split(",")):
            print(f"{name}\tmain\t{gen}\t{out}")
    else:
        for name, sub, gen, out in judges.grading_jobs(systems_obj, args.systems.split(",")):
            print(f"{name}\t{sub}\t{gen}\t{out}")
    return 0


def cmd_analyze(args, systems_obj) -> int:
    from . import asi, behavior, common, estimands, judges, length, reading, report, style

    keys = args.systems.split(",")
    mq = [s.key for s in systems_obj.select(keys, "maque")]
    hb = [s.key for s in systems_obj.select(keys, "healthbench")]
    res = {"generated_at": common.core.now_iso(), "systems": {"maque": mq, "healthbench": hb},
           "base": systems_obj.base, "rsi_is": systems_obj.rsi_is, "doctor_r1": systems_obj.doctor_r1}
    steps = {
        "a": lambda: asi.analyze(mq, systems_obj.base, systems_obj.rsi_is, systems_obj.doctor_r1),
        "cd": lambda: reading.analyze(mq, systems_obj.base, tuple(args.curve_splits.split(",")), tuple(args.leak_splits.split(","))),
        "e": lambda: length.analyze(systems_obj, hb),
        "f": lambda: style.analyze(systems_obj, [k for k in args.x.split(",") if k in hb], systems_obj.doctor_r1),
        "g": lambda: behavior.analyze(systems_obj, hb, mq),
        "h": lambda: judges.analyze(systems_obj, hb),
    }
    out_dir = common.root() / "results"
    for name, fn in steps.items():
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001 - one missing input must not block the other analyses
            common.log(f"analyze {name}: {type(e).__name__}: {e}")
            res[name] = {"error": f"{type(e).__name__}: {e}"}
        common.write_json(out_dir / f"{name}.json", res[name])
    res["estimands"] = estimands.compile_family(res.get("a"), res.get("e"), res.get("f"))
    common.write_json(out_dir / "estimands.json", res["estimands"])
    common.write_json(out_dir / "rq2_results.json", res)
    (out_dir / "rq2_tables.md").write_text(report.tables(res), encoding="utf-8")
    os.chmod(out_dir / "rq2_tables.md", 0o600)
    print(json.dumps({"results": str(out_dir / "rq2_results.json"), "tables": str(out_dir / "rq2_tables.md"),
                      "note": "scores are in the files only (not printed)"}, indent=1))
    return 0


def cmd_status(args, systems_obj) -> int:
    from hbench import core

    from . import common, judges

    r = common.root()
    out = {"root": str(r), "cache": {}, "files": {}}
    for p in sorted((r / "cache").glob("*.jsonl")) if (r / "cache").exists() else []:
        out["cache"][p.name] = sum(1 for _ in core.read_jsonl(p))
    for sub in ("a", "c", "f", "g"):
        for p in sorted((r / sub).glob("*.json*")) if (r / sub).exists() else []:
            out["files"][f"{sub}/{p.name}"] = (sum(1 for _ in core.read_jsonl(p)) if p.suffix == ".jsonl" else "json")
    out["h"] = judges.status()
    print(json.dumps(out, indent=1))
    return 0


def cmd_validation(args, systems_obj) -> int:
    from . import validation

    print(json.dumps(validation.export(args.systems.split(",")), indent=1))
    return 0


def cmd_selftest(args, systems_obj) -> int:
    from . import selftest

    return selftest.main()


def main(argv=None) -> int:
    from hbench import api_guard

    api_guard.enforce("python -m hrsi.rq2")
    os.environ.pop("OPENAI_API_KEY", None)  # local endpoints only
    from . import common

    ap = argparse.ArgumentParser(prog="python -m hrsi.rq2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(common.RQ2_BASE))
    ap.add_argument("--systems-file", default=str(common.SYSTEMS_FILE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("asi", "read", "jbeh", "style", "jobs", "analyze", "status", "export-validation", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--systems", default=DEFAULT_SYSTEMS)
        p.add_argument("--x", default=DEFAULT_X, help="style-transplant source systems (f)")
        p.add_argument("--limit", type=int, help="smoke: at most N cases / examples per system")
        p.add_argument("--mock-oss", action="store_true")
        p.add_argument("--oss-workers", type=int, default=48)
        p.add_argument("--oss-concurrency", type=int, default=64, help="in-flight requests per gpt-oss endpoint (this process)")
        p.add_argument("--curve-splits", default="id")
        p.add_argument("--leak-splits", default="id,x")
        if name == "asi":
            p.add_argument("--doctor-endpoints", default=str(common.DOCTOR_ENDPOINTS))
            p.add_argument("--doctor-concurrency", type=int, default=64, help="in-flight requests per doctor endpoint")
            p.add_argument("--doctor-workers", type=int, default=128)
            p.add_argument("--prefix-workers", type=int, default=48)
            p.add_argument("--split", default="id", choices=("id", "pilot"), help="pilot: smoke tests on calibration dialogues only")
        if name == "jobs":
            p.add_argument("which", choices=("f", "h"))
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    root = common.set_root(args.root)
    if (getattr(args, "mock_oss", False) or getattr(args, "split", "id") != "id") and "_smoke" not in root.parts and "_selftest" not in root.parts:
        raise SystemExit("--mock-oss / --split pilot write smoke results: use --root .../rq2/_smoke/<name>")
    systems_obj = common.Systems(args.systems_file)
    rc = {"asi": cmd_asi, "read": cmd_read, "jbeh": cmd_jbeh, "style": cmd_style, "jobs": cmd_jobs, "analyze": cmd_analyze,
            "status": cmd_status, "export-validation": cmd_validation, "selftest": cmd_selftest}[args.cmd](args, systems_obj)
    if rc == 0 and common.POOL_ERRORS["n"] and args.cmd in ("asi", "read", "jbeh", "style"):
        common.log(f"{args.cmd}: {common.POOL_ERRORS['n']} item(s) raised (e.g. a server went away); rerun to finish them")
        return 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
