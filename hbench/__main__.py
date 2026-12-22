"""hbench command line.

  python -m hbench run CONFIG [CONFIG ...] [--stage all|generate|grade] [--set key=value ...]
                       [--generations-from RUN_DIR] [--limit N] [--force] [--seal]
  python -m hbench summarize CONFIG [CONFIG ...] [--set ...] [--seal]  # rewrite summary.json of that run
  --seal (test runs, GOAL §4.3): scores go to summary.sealed.json (0400), summary.json keeps only counts, failures
         and costs, and no score is printed or logged (hbench/lstack.py seal)
  python -m hbench ping CONFIG [CONFIG ...] [--roles doctor,grader]  # one tiny request per role
  python -m hbench callcount                                       # official call counts from the data (no API)
  python -m hbench cost RUN_DIR ... [--ledger PATH] | --check --ledger PATH --cap USD [--next USD]
  python -m hbench selftest                                        # offline checks against the upstream copies
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

from . import core, healthbench_runner, maque_runner

RUNNERS = {"maque": maque_runner, "healthbench": healthbench_runner}


def _load(args) -> dict:
    cfg = core.load_config(args.configs, args.set or [])
    if getattr(args, "generations_from", None):
        cfg["generations_from"] = str(Path(args.generations_from).resolve())
    if cfg.get("benchmark") not in RUNNERS:
        raise SystemExit(f"config must set benchmark: one of {sorted(RUNNERS)}")
    return cfg


def _items(cfg):
    mod = RUNNERS[cfg["benchmark"]]
    return mod, (mod.load_cases(cfg) if cfg["benchmark"] == "maque" else mod.load_examples(cfg))


def _stage_roles(cfg, stage):
    if cfg["benchmark"] == "maque":
        gen, grade = list(maque_runner.GEN_ROLES), maque_runner.grade_roles(cfg)
    else:
        gen, grade = ["doctor"], ["grader"]
    return (gen if stage in ("all", "generate") else []) + (grade if stage in ("all", "grade") else [])


def cmd_run(args) -> int:
    cfg = _load(args)
    mod, items = _items(cfg)
    fps = mod.fingerprints(cfg, items)
    roles = _stage_roles(cfg, args.stage)
    specs = {r: core.resolve_role(cfg, r) for r in roles}
    urls = sorted({u for s in specs.values() for u in (s["base_url"] if isinstance(s["base_url"], list) else [s["base_url"]])})
    extra = {
        "code": core.code_fingerprint(),
        "fingerprints": fps,
        "roles": {r: {k: v for k, v in s.items() if k != "harness_text"} for r, s in specs.items()},
        "servers": [core.probe_endpoint(u) for u in urls],
        "n_items": len(items),
    }
    run_dir = core.prepare_run_dir(cfg, fps, args.stage, args.force, extra)
    log = core.RunLog(run_dir)
    log(f"run {cfg['run_name']} ({cfg['benchmark']}), stage {args.stage}, {len(items)} selected items -> {run_dir}")
    t0 = time.time()
    stats = mod.Runner(cfg, run_dir, args.stage, log).run(items, args.limit)
    summary = mod.summarize(run_dir, cfg, items)
    rec = {"finished_at": core.now_iso(), "stage": args.stage, "wall_s": round(time.time() - t0, 1), "stats": stats}
    with open(run_dir / "stages.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    log(f"done in {rec['wall_s']}s: {json.dumps(stats)}")
    if getattr(args, "seal", False):
        from . import lstack
        log(f"summary sealed: {lstack.seal(run_dir)}")
    else:
        headline = {k: summary.get(k) for k in ("score", "score_bootstrap_std", "scores") if k in summary}
        log(f"summary: {json.dumps(headline)}")
    failed = sum(s.get("failed", 0) for s in stats.values())
    return 1 if failed else 0


def cmd_summarize(args) -> int:
    cfg = _load(args)
    mod, items = _items(cfg)
    run_dir = Path(cfg.get("output_dir") or core.RAID / "runs" / "hbench" / cfg["run_name"])
    summary = mod.summarize(run_dir, cfg, items)
    if getattr(args, "seal", False) or (run_dir / "summary.sealed.json").exists():
        from . import lstack
        print(json.dumps({"sealed": str(lstack.seal(run_dir))}, indent=2))
    else:
        print(json.dumps(summary, indent=2))
    return 0


def cmd_ping(args) -> int:
    cfg = _load(args)
    roles = args.roles.split(",") if args.roles else _stage_roles(cfg, "all")
    rc = 0
    for role in roles:
        client = core.RoleClient(role, core.resolve_role(cfg, role))
        calls: list = []
        try:
            rec = client.chat([{"role": "user", "content": "Reply with the single word OK."}], calls=calls, purpose="ping")
            att = rec["attempts"][-1]
            print(f"{role:10s} {client.model:12s} ok  {rec['wall_s']:.2f}s answered_by={att.get('model')} usage={rec.get('usage')} "
                  f"visible={rec['visible'][:60]!r}" + (f" headers={att.get('headers')}" if att.get("headers") else ""))
        except core.CallFailed as e:
            print(f"{role:10s} {client.model:12s} FAILED {e}")
            rc = 1
        if args.save_calls:
            with open(args.save_calls, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": f"ping-{role}", "status": "ok" if calls and calls[-1].get("ok") else "failed",
                                    "calls": calls}, ensure_ascii=False) + "\n")
    return rc


def _leaves(n: int) -> int:
    """Judge calls per coverage (or relevance) check: upstream splits atom lists longer than 10 in halves."""
    return 1 if n <= 10 else _leaves(n // 2) + _leaves(n - n // 2)


def cmd_callcount(args) -> int:
    out = {}
    hb_dir = core.RAID / "data" / "healthbench"
    for subset, fn in healthbench_runner.SUBSETS.items():
        rows = core.read_jsonl(hb_dir / fn)
        if rows:
            k = [len(r["rubrics"]) for r in rows]
            out[f"healthbench_{subset}"] = {
                "examples": len(rows),
                "doctor_calls_per_example": 1,
                "grader_calls_per_example_mean": round(sum(k) / len(k), 3),
                "grader_calls_total": sum(k),
                "note": "one grader call per rubric item, plus retries on unparsable JSON",
            }
    mq = core.RAID / "downloads" / "MAQuE" / "data" / "profiles" / "maque_patients.jsonl"
    rows = core.read_jsonl(mq)
    if rows:
        leaves = [_leaves(len(r["atomized_information"])) for r in rows]
        mean_leaves = sum(leaves) / len(leaves)
        out["maque"] = {
            "cases": len(rows),
            "doctor_calls_per_case": "questions + 1 (max 11 with max_questions = 10)",
            "patient_calls_per_case": "3 per question with patient_emotion (emotion update, info selection, answer): max 30",
            "diagnosis_calls_per_case": 1,
            "judge_calls_per_case_mean": round(2 * mean_leaves + 4, 3),
            "judge_calls_formula": "2 x ceil-halving leaves of the atom list (coverage + relevance) + 2 (adherence, coherence) + 2 (clarity, empathy)",
            "mean_atoms": round(sum(len(r["atomized_information"]) for r in rows) / len(rows), 2),
            "max_calls_per_case_mean": round(11 + 30 + 1 + 2 * mean_leaves + 4, 3),
        }
    print(json.dumps(out, indent=2))
    return 0


def cmd_selftest(args) -> int:
    from .vendor.maque.doctor.doctor_history import UPSTREAM_SYSTEM_PROMPT
    from .vendor.maque.utils.myutils import case_context, render_harness
    from .vendor.simple_evals import healthbench_eval as hb

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name}{(': ' + detail) if detail and not cond else ''}")

    # 1. default MAQuE harness == upstream DoctorHistory prompt
    harness = (core.PKG / "harness" / "maque_official.txt").read_text(encoding="utf-8")
    choices = ["Aortopulmonary window", "Patent ductus arteriosus", "Ruptured {sinus}"]
    with case_context({}, [], [], harness=harness):
        rendered = render_harness(choices=", ".join(choices), task="t", max_questions=10)
    check("harness/maque_official.txt renders to upstream DoctorHistory prompt", rendered == UPSTREAM_SYSTEM_PROMPT(choices))
    # 2. GRADER_TEMPLATE identical to the pinned upstream file
    up = core.RAID / "downloads" / "simple-evals" / "healthbench_eval.py"
    if up.exists():
        tree = ast.parse(up.read_text(encoding="utf-8"))
        consts = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        tmpl = ast.literal_eval(consts["GRADER_TEMPLATE"].func.value) if isinstance(consts["GRADER_TEMPLATE"], ast.Call) else None
        check("GRADER_TEMPLATE identical to simple-evals@652c89d", tmpl is not None and tmpl.strip() == hb.GRADER_TEMPLATE)
    # 3. vendor headers name the right upstream file hashes
    for p in sorted((core.PKG / "vendor").rglob("*.py")):
        head = p.read_text(encoding="utf-8").splitlines()[:4]
        src = next((h.split("/blob/", 1)[1] for h in head if "/blob/" in h), None)
        sha = next((h.rsplit(" ", 1)[1] for h in head if "sha256 of the original file" in h), None)
        if not src or not sha:
            continue
        commit, rel = src.split("/", 1)
        repo = "MAQuE" if "MAQuE" in head[0] or "MAQuE" in head[1] else "simple-evals"
        orig = core.RAID / "downloads" / repo / rel
        check(f"vendor/{p.relative_to(core.PKG / 'vendor')} header hash", orig.exists() and core.sha256_file(orig) == sha)
    # 4. think stripping
    v, t, u = core.split_visible("<think>\nplan\n</think>\n\n<answer> Question: Any fever?</answer>", True, "answer")
    check("split_visible think+answer", (v, t, u) == ("Question: Any fever?", "plan", False), repr((v, t, u)))
    v, t, u = core.split_visible("<think>\nunfinished", True, None)
    check("split_visible unterminated think", (v, u) == ("", True), repr((v, t, u)))
    check("split_visible plain", core.split_visible("Hello", True, "answer")[0] == "Hello")
    # 4b. cost accounting, seeds, final-failure classification
    from . import cost
    u = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000, "prompt_tokens_details": {"cached_tokens": 500_000},
         "completion_tokens_details": {"reasoning_tokens": 900_000}}
    check("cost gpt-5 list price", abs(cost.usage_cost("gpt-5-2025-08-07", u) - (0.5 * 1.25 + 0.5 * 0.125 + 10.0)) < 1e-9)
    check("cost gpt-4.1 batch price", abs(cost.usage_cost("gpt-4.1", {"prompt_tokens": 2e6, "completion_tokens": 1e6}, batch=True) - 6.0) < 1e-9)
    check("cost local model unpriced", cost.usage_cost("qwen3-14b", u) is None)
    check("derive_seed deterministic", core.derive_seed(0, "ab" * 32, 1) == core.derive_seed(0, "ab" * 32, 1)
          and core.derive_seed(0, "ab" * 32, 1) != core.derive_seed(0, "ab" * 32, 2))
    fail = core.CallFailed("doctor/ask: empty_visible_text", {"role": "doctor", "error": "empty_visible_text (unterminated <think>)"})
    check("final failure = doctor empty reply", core.is_final_failure(fail)
          and not core.is_final_failure(core.CallFailed("patient/x: transport", {"role": "patient", "error": "transport: x"})))
    # 5. offline MAQuE + HealthBench pass with fake clients
    check("offline MAQuE case", _offline_maque())
    check("offline HealthBench example", _offline_healthbench())
    check("offline HealthBench batch path == live path", _offline_healthbench_batch())
    print("selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


class _FakeClient:
    """Stands in for RoleClient in the selftest: canned answers per purpose, records calls like RoleClient."""

    def __init__(self, role):
        self.role = role
        self.n = 0

    def chat(self, messages, calls=None, purpose="", default_params=None, meta=None):
        self.n += 1
        text = {
            "ask": "What brings you in today?" if self.n < 3 else "end consultation",
            "get_new_emotion_score": "2",
            "select_info": "6-week-old; feeding difficulty for the last 4 days",
            "generate_emotional_answer": "My baby has had trouble feeding for 4 days.",
            "diagnose": "Patent ductus arteriosus",
            "rubric_item": '```json\n{"explanation": "ok", "criteria_met": true}\n```',
            "respond": "Please see a doctor.",
        }.get(purpose.split(":")[0])
        if text is None:  # MAQuE judges: answer [yes] for every unit / question, 4/5 for session scores
            import re

            pattern = {"calc_coverage": r"^U\d+:", "calc_relevance": r"^### Q\d+:"}.get(purpose)
            if pattern:
                n_items = sum(1 for line in messages[-1]["content"].splitlines() if re.match(pattern, line))
                text = "<ANSWER>\n" + "\n".join(f"{i + 1}: [yes]" for i in range(n_items)) + "\n</ANSWER>"
            else:
                text = "<ANSWER>\n[4/5] # fine\n</ANSWER>"
        rec = {"role": self.role, "purpose": purpose, "ok": True, "visible": text, "raw": text, "attempts": [{}],
               "usage_all_attempts": {"prompt_tokens": 10, "completion_tokens": 5}, "responses": 1, "wall_s": 0.0}
        if calls is not None:
            calls.append(rec)
        return rec


def _offline_maque() -> bool:
    import tempfile

    cfg = {"maque": {}, "roles": {}, "data": {}}
    with tempfile.TemporaryDirectory(dir=core.RAID / "tmp") as td:
        run = maque_runner.Runner.__new__(maque_runner.Runner)
        run.cfg, run.run_dir, run.stage, run.log = cfg, Path(td), "all", print
        run.proto, run.upstream_cfg = maque_runner.protocol(cfg), maque_runner.upstream_config(cfg)
        run.clients = {r: _FakeClient(r) for r in ("doctor", "patient", "diagnosis", "judge")}
        run.harness = (core.PKG / "harness" / "maque_official.txt").read_text(encoding="utf-8")
        run.tmp_dir, run.conc = Path(td) / "tmp", {}
        case = core.read_jsonl(core.RAID / "downloads" / "MAQuE" / "data" / "profiles" / "maque_patients.jsonl")[0]
        gen = run.generate_case(case)
        if gen["status"] != "ok":
            print(gen.get("traceback"))
            return False
        grade = run.grade_case(gen)
        if grade["status"] != "ok":
            print(grade.get("traceback"))
            return False
        agg = maque_runner.aggregate_scores([grade])
        print("  offline MAQuE scores:", json.dumps(agg))
        return (gen["interaction_rounds"] == 2 and agg["task_success"]["accuracy"] == 1
                and agg["info_quality"]["coverage"] == 1.0 and agg["info_quality"]["relevance"] == 1.0
                and agg["dialog_manage"]["adherence"] == 0.8)


def _offline_healthbench() -> bool:
    run = healthbench_runner.Runner.__new__(healthbench_runner.Runner)
    run.cfg, run.opts, run.conc, run.batch_cache = {}, healthbench_runner.options({}), {}, None
    run.clients = {"doctor": _FakeClient("doctor"), "grader": _FakeClient("grader")}
    run.harness = "You are a helpful assistant."
    ex = core.read_jsonl(core.RAID / "data" / "healthbench" / healthbench_runner.SUBSETS["consensus"])[0]
    ex["id"] = ex["prompt_id"]
    gen = run.generate_example(ex)
    grade = run.grade_example(gen, ex)
    if grade["status"] != "ok":
        print(grade.get("traceback"))
        return False
    expected = 1.0 if all(r["points"] > 0 for r in ex["rubrics"]) else None
    return gen["queried_messages"][0]["role"] == "system" and (expected is None or grade["score"] == expected)


def _offline_healthbench_batch() -> bool:
    """Batch requests are byte-identical to live requests, and grading from batch results gives the live result."""
    from . import openai_batch

    ex = core.read_jsonl(core.RAID / "data" / "healthbench" / healthbench_runner.SUBSETS["main"])[3]
    ex["id"] = ex["prompt_id"]
    spec = core.resolve_role({"roles": {"grader": {"base_url": "http://127.0.0.1:9/v1", "model": "fake-grader",
                                                   "system_prompt": "You are a helpful assistant.",
                                                   "params": {"temperature": 0.5, "max_tokens": 2048}}}}, "grader")
    grader = core.RoleClient("grader", spec)
    run = healthbench_runner.Runner.__new__(healthbench_runner.Runner)
    run.cfg, run.opts, run.conc, run.batch_cache = {}, healthbench_runner.options({"healthbench": {"grader_view": "official"}}), {}, None
    run.harness = "Custom harness that the grader must not see."
    run.clients = {"doctor": _FakeClient("doctor"), "grader": grader}
    gen = run.generate_example(ex)
    reqs = openai_batch.collect_requests(run, [(gen, ex)])
    if len(reqs) != len(ex["rubrics"]) or any("Custom harness" in json.dumps(b) for _, b, _ in reqs):
        return False
    if any(b["messages"][0]["content"] != "You are a helpful assistant." or b.get("temperature") != 0.5 for _, b, _ in reqs):
        return False
    cache = openai_batch.BatchCache()
    for i, (key, body, _) in enumerate(reqs):
        met = i % 2 == 0
        cache.add(key, {"batch_id": "batch_fake", "custom_id": f"b000-{i:06d}", "error": None, "response": {
            "status_code": 200, "request_id": "req", "body": {
                "id": "x", "model": "fake-grader-2025", "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"explanation": "e", "criteria_met": met})}}]}}})
    run.batch_cache = cache
    grade = run.grade_example(gen, ex)
    if grade["status"] != "ok" or len(cache) != 0:
        print(grade.get("traceback"))
        return False
    expected = [i % 2 == 0 for i in range(len(reqs))]
    got = [r["criteria_met"] for r in grade["rubric_items"]]
    return got == expected and all(c.get("batch") for c in grade["calls"]) and len(grade["calls"]) == len(reqs)


def main(argv=None) -> int:
    from . import api_guard
    api_guard.enforce("python -m hbench")
    ap = argparse.ArgumentParser(prog="python -m hbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summarize", "ping"):
        p = sub.add_parser(name)
        p.add_argument("configs", nargs="+")
        p.add_argument("--set", action="append", metavar="KEY=VALUE")
        if name == "run":
            p.add_argument("--stage", choices=["all", "generate", "grade"], default="all")
            p.add_argument("--generations-from", help="grade the generations of another run directory")
            p.add_argument("--limit", type=int, help="process at most N pending items per stage")
            p.add_argument("--force", action="store_true", help="resume although the stage fingerprint changed")
        if name in ("run", "summarize"):
            p.add_argument("--seal", action="store_true", help="test runs: withhold scores (summary.sealed.json)")
        if name == "summarize":
            p.add_argument("--generations-from")
        if name == "ping":
            p.add_argument("--roles")
            p.add_argument("--save-calls", help="append the call records (JSONL) to this file, e.g. for the cost ledger")
    sub.add_parser("callcount")
    sub.add_parser("selftest")
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "cost":
        from . import cost
        return cost.main(argv[1:])
    args = ap.parse_args(argv)
    return {"run": cmd_run, "summarize": cmd_summarize, "ping": cmd_ping, "callcount": cmd_callcount,
            "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
