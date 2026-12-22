"""MAQuE diagnosis through the OpenAI Batch API (GPT-5 as the second MAQuE reader, GOAL §2.4, §4.7: "GPT-5 诊断也走
Batch"). A grade-only stage on existing MAQuE generations; only the task_success dimension (one diagnosis call per
case, no incremental diagnosis), so the run is billed for the diagnosis model alone.

  python -m hbench.maque_batch CONFIG [CONFIG ...] --generations-from RUN_DIR [--set key=value ...] [--seal]
                               [--limit N] [--force]

1. The exact diagnosis requests are collected by a dry run of MAQuE's TaskSuccessEvaluator per case with a recording
   client, and turned into request bodies with RoleClient.build_body (byte-identical to live requests).
2. openai_batch.prepare submits them in chunks under the enqueued-token cap, one at a time, resumable from
   <run>/batch/state.json, and loads the results.
3. The normal maque_runner grade stage runs with the diagnosis client wrapped so that it answers from the batch
   results first (record `batch: true`, priced at the batch rate) and falls back to a live call when a result is
   missing, failed or empty.
Config: maque.dimensions must be [task_success]; roles.diagnosis must be an OpenAI endpoint; optional
maque.diagnosis_batch (openai_batch options, e.g. est_output_tokens_per_request).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

from . import core, cost, maque_runner, openai_batch


def request_key(messages: list, default_params: dict | None) -> str:
    return core.sha256_json([messages, default_params or {}])


class Recorder:
    """Stands in for the diagnosis client during the dry run: records (messages, default_params), answers choice 1."""

    def __init__(self, base: core.RoleClient, answer: str):
        self.base = base
        self.answer = answer
        self.captured: list = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    def chat(self, messages, calls=None, purpose="", default_params=None, meta=None):
        self.captured.append(([dict(m) for m in messages], dict(default_params or {})))
        return {"visible": self.answer, "ok": True, "responses": 0, "usage_all_attempts": {}}


def collect(runner: maque_runner.Runner, gens: list) -> list:
    """[(key, body, case_id)] for the diagnosis call of every pending generation."""
    base = runner.clients["diagnosis"]
    out = []
    try:
        for g in gens:
            rec = Recorder(base, (g.get("choices") or ["?"])[0])
            runner.clients["diagnosis"] = rec
            runner.grade_case(g)
            for messages, params in rec.captured:
                out.append((request_key(messages, params), base.build_body(messages, params), g["id"]))
    finally:
        runner.clients["diagnosis"] = base
    return out


def batch_record(client: core.RoleClient, messages: list, params: dict, hit: dict, purpose: str) -> dict:
    """A RoleClient.chat call record for one batch result (as openai_batch.call_record, with the caller's purpose and
    default parameters)."""
    body = client.build_body(messages, params)
    resp = hit.get("response") or {}
    rbody = resp.get("body") or {}
    status = resp.get("status_code")
    att = {"url": f"batch:{hit['batch_id']}", "custom_id": hit["custom_id"], "batch_request_id": resp.get("request_id"),
           "status_code": status}
    rec = {"role": client.role, "purpose": purpose, "model": client.model,
           "request_params": {k: v for k, v in body.items() if k not in ("messages", "model")},
           "messages_sha256": core.sha256_json(body["messages"]), "messages": body["messages"] if client.log_messages else None,
           "t_start": round(time.time(), 3), "attempts": [att], "batch": True, "wall_s": 0.0}
    choices = rbody.get("choices") or []
    if status == 200 and choices:
        usage = rbody.get("usage") or {}
        choice = choices[0]
        raw = (choice.get("message") or {}).get("content") or ""
        visible, _, _ = core.split_visible(raw, client.strip_think, client.answer_tag)
        att.update(finish_reason=choice.get("finish_reason"), usage=usage, id=rbody.get("id"), model=rbody.get("model"),
                   usd_list=round(cost.usage_cost(client.model, usage, batch=True) or 0.0, 8))
        rec.update(ok=bool(visible), error=None if visible else "empty_visible_text", responses=1,
                   usage_all_attempts={"prompt_tokens": usage.get("prompt_tokens") or 0,
                                       "completion_tokens": usage.get("completion_tokens") or 0},
                   raw=raw, visible=visible, finish_reason=choice.get("finish_reason"), usage=usage)
    else:
        att["error"] = json.dumps(hit.get("error") or rbody.get("error") or {"status_code": status})[:600]
        rec.update(ok=False, error="batch: " + att["error"], responses=0, usage_all_attempts={"prompt_tokens": 0, "completion_tokens": 0})
    return rec


class Cached:
    """The diagnosis client of the grade stage: batch result first, live call (budget-guarded) otherwise."""

    def __init__(self, base: core.RoleClient, cache: openai_batch.BatchCache):
        self.base = base
        self.cache = cache
        self.stats = {"batch": 0, "live": 0, "batch_unusable": 0}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def chat(self, messages, calls=None, purpose="", default_params=None, meta=None):
        hit = self.cache.take(request_key([dict(m) for m in messages], default_params))
        if hit is not None:
            rec = batch_record(self.base, messages, dict(default_params or {}), hit, purpose)
            if rec["ok"]:
                self.stats["batch"] += 1
                if calls is not None:
                    calls.append(rec)
                return rec
            self.stats["batch_unusable"] += 1
        self.stats["live"] += 1
        return self.base.chat(messages, calls=calls, purpose=purpose, default_params=default_params, meta=meta)


def main(argv=None) -> int:
    from . import api_guard
    api_guard.enforce("python -m hbench.maque_batch")
    api_guard.check("GPT-5 Batch reader")
    ap = argparse.ArgumentParser(prog="python -m hbench.maque_batch")
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--generations-from", required=True)
    ap.add_argument("--set", action="append")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seal", action="store_true")
    args = ap.parse_args(argv)
    cfg = core.load_config(args.configs, args.set or [])
    cfg["generations_from"] = str(Path(args.generations_from).resolve())
    if cfg.get("benchmark") != "maque" or maque_runner.protocol(cfg)["dimensions"] != ["task_success"]:
        raise SystemExit("needs benchmark: maque and maque.dimensions: [task_success]")
    cases = maque_runner.load_cases(cfg)
    fps = maque_runner.fingerprints(cfg, cases)
    roles = maque_runner.grade_roles(cfg)
    specs = {r: core.resolve_role(cfg, r) for r in roles}
    if core.is_local(specs["diagnosis"]["base_url"] if isinstance(specs["diagnosis"]["base_url"], str) else specs["diagnosis"]["base_url"][0]):
        raise SystemExit("roles.diagnosis must be an OpenAI endpoint for the Batch API")
    extra = {"code": core.code_fingerprint(), "fingerprints": fps, "n_items": len(cases), "batch": "maque diagnosis",
             "roles": {r: {k: v for k, v in s.items() if k != "harness_text"} for r, s in specs.items()}}
    run_dir = core.prepare_run_dir(cfg, fps, "grade", args.force, extra)
    log = core.RunLog(run_dir)
    log(f"maque_batch {cfg['run_name']}: diagnosis via Batch API, {len(cases)} selected cases -> {run_dir}")
    t0 = time.time()
    runner = maque_runner.Runner(cfg, run_dir, "grade", log)
    gens = core.latest_records(runner.gen_path)
    done = {k for k, r in core.latest_records(runner.grade_path).items() if r.get("status") == "ok"}
    todo = [gens[str(c["case_id"])] for c in cases if str(c["case_id"]) in gens and gens[str(c["case_id"])].get("status") == "ok"
            and str(c["case_id"]) not in done][: args.limit or None]
    opts = openai_batch.batch_options({"est_output_tokens_per_request": 1000, **((cfg.get("maque") or {}).get("diagnosis_batch") or {})})
    base = runner.clients["diagnosis"]
    if todo:
        requests = collect(runner, todo)
        log(f"diagnosis request parameters: {json.dumps({k: v for k, v in requests[0][1].items() if k != 'messages'})}")
        shim = types.SimpleNamespace(opts={"grader_batch": opts}, clients={"grader": base}, run_dir=run_dir, cfg=cfg)
        cache = openai_batch.prepare(shim, todo, log, requests=requests)
        runner.clients["diagnosis"] = Cached(base, cache)
    stats = runner.run(cases, args.limit)
    if isinstance(runner.clients["diagnosis"], Cached):
        stats["diagnosis_source"] = runner.clients["diagnosis"].stats
    maque_runner.summarize(run_dir, cfg, cases)
    rec = {"finished_at": core.now_iso(), "stage": "grade", "batch": True, "wall_s": round(time.time() - t0, 1), "stats": stats}
    with open(run_dir / "stages.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    log(f"done in {rec['wall_s']}s: {json.dumps(stats)}")
    if args.seal:
        from . import lstack
        log(f"summary sealed: {lstack.seal(run_dir)}")
    failed = sum(s.get("failed", 0) for s in stats.values() if isinstance(s, dict))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
