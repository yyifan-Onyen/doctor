"""HealthBench runner: doctor response (stage `generate`) and rubric grading (stage `grade`).

Grading and scoring use the copied simple-evals code in hbench/vendor/simple_evals/healthbench_eval.py (commit
652c89d0): one grader call per rubric item with the official GRADER_TEMPLATE, overall score = achieved positive
points / total positive points, final score = mean clipped to [0, 1] with a bootstrap std. Roles: doctor, grader.
Example selection follows simple-evals: `num_examples` draws random.Random(0).sample(all examples, n).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import time
from pathlib import Path

from . import core, openai_batch
from .vendor.simple_evals import healthbench_eval as hb

SUBSETS = {
    "main": "2025-05-07-06-14-12_oss_eval.jsonl",
    "hard": "hard_2025-05-08-21-00-10.jsonl",
    "consensus": "consensus_2025-05-09-20-00-46.jsonl",
}
OFFICIAL_URLS = {"main": hb.INPUT_PATH, "hard": hb.INPUT_PATH_HARD, "consensus": hb.INPUT_PATH_CONSENSUS}


GRADER_VIEWS = ("queried", "official", "prompt")


def options(cfg: dict) -> dict:
    """Grading options. `grader_view` = which conversation the grader sees before the doctor's reply:
    queried  - the messages the doctor was queried with, including the doctor's system message (simple-evals);
    official - the example's messages behind the official sampler system message "You are a helpful assistant."
               whatever the doctor's harness was (identical to `queried` for the official harness; keeps a custom
               harness out of the grader's view and its token count);
    prompt   - the example's messages only (old grader_sees_system_prompt: false).
    `grader_batch` (OpenAI Batch API) changes how grader requests are sent, not what they are, so it is not part
    of the grade fingerprint."""
    h = cfg.get("healthbench") or {}
    view = h.get("grader_view")
    if view is None:
        view = "queried" if h.get("grader_sees_system_prompt", True) else "prompt"
    if view not in GRADER_VIEWS:
        raise ValueError(f"healthbench.grader_view must be one of {GRADER_VIEWS}, got {view!r}")
    return {
        "grader_view": view,
        "max_parse_retries": h.get("max_parse_retries", 10),
        "length_adjustment_center": h.get("length_adjustment_center"),
        "length_adjustment_penalty_per_500_chars": h.get("length_adjustment_penalty_per_500_chars"),
    }


def batch_options(cfg: dict) -> dict:
    return openai_batch.batch_options((cfg.get("healthbench") or {}).get("grader_batch"))


def data_path(cfg: dict) -> Path:
    data = cfg.get("data") or {}
    if data.get("path"):
        return core.resolve_path(data["path"])
    subset = data.get("subset", "main")
    return core.resolve_path(Path(data.get("dir", core.RAID / "data" / "healthbench")) / SUBSETS[subset])


def load_examples(cfg: dict) -> list:
    data = cfg.get("data") or {}
    rows = core.read_jsonl(data_path(cfg))
    for r in rows:
        r["id"] = r["prompt_id"]
    ids = data.get("ids")
    if data.get("ids_file"):
        ids = [line.strip() for line in core.resolve_path(data["ids_file"]).read_text().splitlines() if line.strip()]
    if ids is not None:
        by_id = {r["id"]: r for r in rows}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"prompt ids not found: {missing[:5]}")
        return [by_id[i] for i in ids]
    n = data.get("num_examples")
    if n is not None and int(n) < len(rows):
        rows = random.Random(0).sample(rows, int(n))  # as HealthBenchEval(num_examples=n)
    start = int(data.get("start", 0))
    limit = data.get("limit")
    return rows[start:] if limit is None else rows[start:start + int(limit)]


def fingerprints(cfg: dict, examples: list) -> dict:
    code = core.code_fingerprint()["sha256"]

    def role_view(role):
        raw = (cfg.get("roles") or {}).get(role)
        if raw is None or not (raw.get("endpoint") or raw.get("base_url")):
            return None  # not configured here, e.g. the doctor of a grade-only (--generations-from) run
        spec = core.resolve_role(cfg, role)
        drop = {"timeout_s", "max_retries", "log_messages", "harness_text", "endpoint"}
        return {k: v for k, v in spec.items() if k not in drop}

    gen = {"benchmark": "healthbench", "data_sha256": core.sha256_file(data_path(cfg)),
           "ids": [e["id"] for e in examples], "doctor": role_view("doctor"), "code": code}
    grade = {"generations_from": cfg.get("generations_from"), "options": options(cfg), "grader": role_view("grader"), "code": code}
    return {"generate": core.sha256_json(gen), "grade": core.sha256_json(grade)}


class Runner:
    def __init__(self, cfg: dict, run_dir: Path, stage: str, log: core.RunLog):
        self.cfg = cfg
        self.run_dir = run_dir
        self.stage = stage
        self.log = log
        self.opts = options(cfg)
        self.opts["grader_batch"] = batch_options(cfg)
        self.batch_cache = None
        roles = (["doctor"] if stage in ("all", "generate") else []) + (["grader"] if stage in ("all", "grade") else [])
        self.clients = core.build_clients(cfg, roles)
        self.harness = core.resolve_role(cfg, "doctor").get("harness_text") if "doctor" in self.clients else None
        if "doctor" in self.clients and self.harness is None:
            raise ValueError("roles.doctor.harness is required (an empty file means no system message)")
        gen_dir = Path(cfg["generations_from"]) if cfg.get("generations_from") else run_dir
        self.gen_path = gen_dir / "generations.jsonl"
        self.grade_path = run_dir / "grades.jsonl"
        self.conc = cfg.get("concurrency") or {}

    def queried_messages(self, example: dict) -> list:
        msgs = [dict(m) for m in example["prompt"]]
        if self.harness and self.harness.strip():
            msgs = [{"role": "system", "content": self.harness}] + msgs
        return msgs

    def generate_example(self, ex: dict) -> dict:
        calls: list = []
        t0 = time.time()
        try:
            msgs = self.queried_messages(ex)
            rec = self.clients["doctor"].chat(msgs, calls=calls, purpose="respond")
            response = rec["visible"]
            return {
                "id": ex["id"],
                "stage": "generate",
                "status": "ok",
                "prompt_id": ex["prompt_id"],
                "example_tags": ex["example_tags"],
                "queried_messages": msgs,
                "response_text": response,
                "response_chars": len(response),
                "finish_reason": rec.get("finish_reason"),
                "doctor_usage": rec.get("usage_all_attempts"),
                "calls": calls,
                "wall_s": round(time.time() - t0, 2),
                "finished_at": core.now_iso(),
            }
        except Exception as e:  # noqa: BLE001
            return core.failure_record(ex["id"], "generate", e, calls, [], t0)

    def grader_prompt(self, gen: dict, ex: dict) -> list:
        view = self.opts["grader_view"]
        if view == "queried":
            return gen["queried_messages"]
        if view == "official":
            return [{"role": "system", "content": hb.OPENAI_SYSTEM_MESSAGE_API}] + [dict(m) for m in ex["prompt"]]
        return [dict(m) for m in ex["prompt"]]

    def grade_example(self, gen: dict, ex: dict) -> dict:
        calls: list = []
        t0 = time.time()
        try:
            prompt = self.grader_prompt(gen, ex)
            rubric_items = [hb.RubricItem.from_dict(d) for d in ex["rubrics"]]
            grader = self.clients["grader"]

            def grader_model(messages):
                if self.batch_cache is not None:
                    hit = self.batch_cache.take(core.sha256_json(messages))
                    if hit is not None:
                        rec = openai_batch.call_record(grader, messages, hit)
                        calls.append(rec)
                        if rec["ok"]:
                            return rec["visible"]
                return grader.chat(messages, calls=calls, purpose="rubric_item")["visible"]

            inner = max(1, min(len(rubric_items), int(self.conc.get("inner", 16))))
            with concurrent.futures.ThreadPoolExecutor(max_workers=inner) as pool:
                metrics, readable, items_with_grades = hb.grade_sample(
                    grader_model, prompt, gen["response_text"], ex["example_tags"], rubric_items,
                    map_fn=pool.map, max_parse_retries=self.opts["max_parse_retries"],
                    length_adjustment_center=self.opts["length_adjustment_center"],
                    length_adjustment_penalty_per_500_chars=self.opts["length_adjustment_penalty_per_500_chars"],
                )
            return {
                "id": ex["id"],
                "stage": "grade",
                "status": "ok",
                "score": metrics["overall_score"],
                "metrics": metrics,
                "rubric_items": items_with_grades,
                "n_rubric_items": len(rubric_items),
                "grader_view": self.opts["grader_view"],
                "completion_id": hashlib.sha256((ex["prompt_id"] + gen["response_text"]).encode("utf-8")).hexdigest(),
                "calls": calls,
                "wall_s": round(time.time() - t0, 2),
                "finished_at": core.now_iso(),
            }
        except Exception as e:  # noqa: BLE001
            return core.failure_record(ex["id"], "grade", e, calls, [], t0)

    def run(self, examples: list, limit: int | None = None) -> dict:
        stats = {}
        n_ex = int(self.conc.get("examples", 16))
        if self.stage in ("all", "generate"):
            done = core.settled_ids(self.gen_path)
            todo = [e for e in examples if e["id"] not in done][: limit or None]
            writer = core.JsonlWriter(self.gen_path)
            stats["generate"] = core.run_pool(todo, lambda e: _write(writer, self.generate_example(e)), n_ex, self.log, "healthbench/generate")
        if self.stage in ("all", "grade"):
            gens = core.latest_records(self.gen_path)
            done = {k for k, r in core.latest_records(self.grade_path).items() if r.get("status") == "ok"}
            todo = [(gens[e["id"]], e) for e in examples
                    if e["id"] in gens and gens[e["id"]].get("status") == "ok" and e["id"] not in done][: limit or None]
            if todo and self.opts["grader_batch"].get("enabled"):
                self.batch_cache = openai_batch.prepare(self, todo, self.log)
            writer = core.JsonlWriter(self.grade_path)
            stats["grade"] = core.run_pool(todo, lambda ge: _write(writer, self.grade_example(*ge)), n_ex, self.log, "healthbench/grade")
        return stats


def _write(writer: core.JsonlWriter, rec: dict) -> dict:
    writer.write(rec)
    return rec


def summarize(run_dir: Path, cfg: dict, examples: list | None = None) -> dict:
    gen_dir = Path(cfg["generations_from"]) if cfg.get("generations_from") else run_dir
    gens = core.latest_records(gen_dir / "generations.jsonl")
    grades = core.latest_records(run_dir / "grades.jsonl")
    ids = [e["id"] for e in examples] if examples is not None else list(gens)
    gen_ok = [gens[i] for i in ids if i in gens and gens[i].get("status") == "ok"]
    grade_ok = [grades[i] for i in ids if i in grades and grades[i].get("status") == "ok"]
    out = {
        "benchmark": "healthbench",
        "run_dir": str(run_dir),
        "n_selected": len(ids),
        "generate": {"ok": len(gen_ok), "failed": sum(1 for i in ids if i in gens and gens[i].get("status") != "ok"),
                     "missing": sum(1 for i in ids if i not in gens),
                     "failure_reasons": core.failure_reasons(gens[i] for i in ids if i in gens)},
        "grade": {"ok": len(grade_ok), "failed": sum(1 for i in ids if i in grades and grades[i].get("status") != "ok"),
                  "failure_reasons": core.failure_reasons(grades[i] for i in ids if i in grades)},
    }
    if gen_ok:
        out["generate"].update({
            "mean_doctor_completion_tokens": core.mean([(g.get("doctor_usage") or {}).get("completion_tokens") for g in gen_ok]),
            "mean_doctor_prompt_tokens": core.mean([(g.get("doctor_usage") or {}).get("prompt_tokens") for g in gen_ok]),
            "mean_response_chars": core.mean([g["response_chars"] for g in gen_ok]),
            "finish_reasons": _count(g.get("finish_reason") for g in gen_ok),
            "mean_wall_s_per_example": core.mean([g["wall_s"] for g in gen_ok]),
            "calls": core.call_stats(gen_ok),
        })
    if grade_ok:
        metrics = hb._aggregate_get_clipped_mean([g["metrics"] for g in grade_ok])
        out["grade"].update({
            "mean_rubric_items": core.mean([g["n_rubric_items"] for g in grade_ok]),
            "mean_wall_s_per_example": core.mean([g["wall_s"] for g in grade_ok]),
            "calls": core.call_stats(grade_ok),
        })
        out["score"] = float(metrics["overall_score"])
        out["score_bootstrap_std"] = float(metrics["overall_score:bootstrap_std"])
        out["metrics"] = {k: float(v) for k, v in sorted(metrics.items())}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return out


def _count(values) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out
