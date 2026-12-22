"""Rollouts of a harness and their stack-L measurements (GOAL §2.5, §2.6, §3.3).

evaluate(...) runs harness versions over items x rollouts in one thread pool and appends one JSONL record per
(harness, item, rollout) to the stage file; a resumed stage skips records that are done (status ok, which includes
doctor failures, counted per §2.6). Infrastructure failures (transport, patient, reader, grader) are status
"failed" and are redone on resume.

MAQuE record: interactions, the patient's selection log, reader posterior (2 calls), cov_sel, hit rate, multi-question
rate, questions, failure flags, u = cov_sel (u_half = 0.5 p_L(y*) + 0.5 cov_sel kept for analysis); with judges=True
also adherence, coherence, clarity, empathy from the L judge (4 calls, /5).
HealthBench record: reply, length, L grade (one call per rubric item), s, u = s - 2.94e-5 (len - 2000), accuracy-axis
sub-score, negative-item hit rate; a failed reply scores u = s = 0 and is not graded.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import threading
import time
import traceback
from pathlib import Path

from hbench import core, lstack, maque_runner
from hbench.vendor.maque.evaluators.dialog_manage import DialogManageEvaluator
from hbench.vendor.maque.evaluators.experience import ExperienceEvaluator
from hbench.vendor.maque.utils.config_loader import ConfigLoader
from hbench.vendor.maque.utils.logger import log_one_case
from hbench.vendor.maque.utils.myutils import case_context
from hbench.vendor.simple_evals import healthbench_eval as hb

from . import harness as hz

MAQUE_DATA = core.RAID / "downloads" / "MAQuE" / "data" / "profiles" / "maque_patients.jsonl"
HB_MAIN = core.RAID / "data" / "healthbench" / "2025-05-07-06-14-12_oss_eval.jsonl"
DIMS = (("dialog", "adherence"), ("dialog", "coherence"), ("experience", "clarity"), ("experience", "empathy"))
_DATA: dict = {}
_DATA_LOCK = threading.Lock()


def items(bench: str) -> dict:
    """id -> case (MAQuE, str ids) or example (HealthBench prompt_id)."""
    with _DATA_LOCK:
        if bench not in _DATA:
            if bench == "maque":
                _DATA[bench] = {str(r["case_id"]): r for r in core.read_jsonl(MAQUE_DATA)}
            else:
                _DATA[bench] = {r["prompt_id"]: r for r in core.read_jsonl(HB_MAIN)}
        return _DATA[bench]


def item_seed(*parts) -> int:
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


class Stack:
    """Role clients of one evaluation stack (config files merged as in hbench)."""

    def __init__(self, bench: str, config_files: list, overrides=()):
        self.bench = bench
        self.cfg = core.load_config(config_files, overrides)
        limit = int((self.cfg.get("concurrency") or {}).get("per_endpoint", 64))
        roles = ["doctor"] + (["patient", "reader", "judge"] if bench == "maque" else ["grader"])
        self.clients = {r: core.RoleClient(r, core.resolve_role(self.cfg, r), limit) for r in roles
                        if r in (self.cfg.get("roles") or {})}
        self.max_rounds = int((self.cfg.get("maque") or {}).get("max_questions", 10))
        self.patient = (self.cfg.get("maque") or {}).get("patient", "patient_emotion")
        self.describe = {r: c.describe() for r, c in self.clients.items()}


def _compact(calls: list) -> list:
    keep = ("role", "purpose", "model", "ok", "error", "finish_reason", "usage_all_attempts", "wall_s", "think_chars", "responses")
    out = []
    for c in calls:
        d = {k: c.get(k) for k in keep if k in c}
        d["attempts"] = [{k: a.get(k) for k in ("url", "seed", "error", "finish_reason", "usage", "model", "id", "usd_list") if k in a}
                         for a in c.get("attempts") or []]
        if c.get("role") == "doctor":
            d["raw"] = c.get("raw")
            d["visible"] = c.get("visible")
        out.append(d)
    return out


def _tokens(calls: list) -> dict:
    out: dict = {}
    for c in calls:
        r = out.setdefault(c.get("role"), {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        r["calls"] += 1
        u = c.get("usage_all_attempts") or {}
        r["prompt_tokens"] += u.get("prompt_tokens") or 0
        r["completion_tokens"] += u.get("completion_tokens") or 0
    return out


# ----------------------------------------------------------------------------------------------- MAQuE
def maque_rollout(h: hz.Harness, case: dict, seed: int, stack: Stack, judges: bool) -> dict:
    calls: list = []
    events: list = []
    t0 = time.time()
    caller = hz.Caller(stack.clients["doctor"], calls, seed, scratch=bool(h.data.get("scratch")))
    up = maque_runner.upstream_config({"maque": {"patient": stack.patient, "max_questions": stack.max_rounds}})
    clients = {"doctor": stack.clients["doctor"], "patient": stack.clients["patient"]}
    with case_context(clients, calls, events, harness=None):
        config = ConfigLoader.from_dict(up)
        with maque_runner._RANDOM_LOCK:  # noqa: SLF001 - the patient seeds the global random module with the case id
            patient = maque_runner.PATIENTS[stack.patient](config, case)
        doctor = hz.MaqueDoctor(h, case, caller, stack.max_rounds)
        dlg = lstack.run_dialogue(doctor, patient, stack.max_rounds)
        log = log_one_case(doctor, patient, None)
    if log is None:
        raise RuntimeError("question/answer count mismatch")
    log = json.loads(json.dumps(log, ensure_ascii=False))
    inter = log["interactions"]
    # Without a reader role (dialogue generation for another stack's grading, e.g. stack O) p_true and u are None.
    post = (lstack.reader_posterior(stack.clients["reader"], case["task"], case["choices"], case["answer"], inter, calls)
            if "reader" in stack.clients else {"probs": None, "argmax": None, "p_true": None, "correct": None})
    sel = lstack.selection_metrics(log)
    turns = max(1, dlg["doctor_turns"])
    rec = {
        "status": "ok", "case_id": case["case_id"], "category": case["category"], "dataset": case.get("dataset"),
        "answer": case["answer"], "choices": case["choices"], "interactions": inter,
        "selected_info": log["additional_info"].get("selected_info"), "truncated": log["truncated"],
        "n_questions": sel["n_questions"], "failed_case": dlg["failed_turn"] is not None, "failed_turn": dlg["failed_turn"],
        "failure": dlg["error"], "doctor_turns": dlg["doctor_turns"], "turn_fail_rate": (1.0 if dlg["failed_turn"] else 0.0) / turns,
        "reader": {"probs": post["probs"], "argmax": post["argmax"]}, "p_true": post["p_true"], "correct": post["correct"],
        "cov_sel": sel["cov_sel"], "hit_rate": sel["hit_rate"], "n_atoms": sel["n_atoms"], "n_selected": sel["n_selected"],
        "multi_q": lstack.multi_question_rate([q for q, _ in inter]),
        # u = cov_sel (pilot decision 2026-12-02, runs/hrsi/amendments.jsonl A3): coverage from the patient's selection
        # log is the gate's utility; the reader's p_true and correct are confirmation guards only. GOAL §2.5's
        # 0.5 p_L + 0.5 cov_sel is kept as u_half for analysis.
        "u": sel["cov_sel"],
        "u_half": lstack.maque_utility(post["p_true"], sel["cov_sel"]) if post["p_true"] is not None else None,
        "doctor_turn_log": doctor.additional_info["turns"], "max_tokens_capped": caller.capped,
        "doctor_tokens": [caller.prompt_tokens, caller.completion_tokens],
    }
    if judges:
        rec["dims"] = maque_dims(inter, stack, calls, events)
    rec["calls"] = _compact(calls)
    rec["tokens"] = _tokens(calls)
    rec["events"] = events[:20]
    rec["wall_s"] = round(time.time() - t0, 2)
    return rec


def maque_dims(inter, stack: Stack, calls: list, events: list) -> dict:
    """adherence, coherence, clarity, empathy from the judge role (MAQuE's own prompts and parsing), divided by 5."""
    out = {}
    with case_context({"judge": stack.clients["judge"]}, calls, events):
        evs = {"dialog": DialogManageEvaluator({"judge_model": "role:judge"}, str(core.RAID / "tmp")),
               "experience": ExperienceEvaluator({"judge_model": "role:judge"}, str(core.RAID / "tmp"))}
        for ev, dim in DIMS:
            res = evs[ev]._eval_dimension([tuple(x) for x in inter], dim)  # noqa: SLF001
            out[dim] = (res.get("score", 0) / 5) if isinstance(res, dict) else 0.0
    failed = [c for c in calls if c.get("role") == "judge" and not c.get("ok")]
    if failed:
        raise RuntimeError(f"judge call failed: {failed[0].get('error')}")
    return out


# ----------------------------------------------------------------------------------------------- HealthBench
def hb_rollout(h: hz.Harness, ex: dict, seed: int, stack: Stack, judges: bool = False) -> dict:
    calls: list = []
    t0 = time.time()
    caller = hz.Caller(stack.clients["doctor"], calls, seed, scratch=bool(h.data.get("scratch")))
    rec = {"status": "ok", "prompt_id": ex["prompt_id"], "theme": next((t.split(":", 1)[1] for t in ex["example_tags"] if t.startswith("theme:")), None)}
    try:
        out = hz.hb_reply(h, ex["prompt"], caller)
        reply, meta, failed, err = out["reply"], out["meta"], False, None
    except core.CallFailed as e:
        if not core.is_final_failure(e) and "context" not in str(e).lower():
            raise
        reply, meta, failed, err = "", {}, True, str(e)[:500]
    rec.update(reply=reply, chars=len(reply), failed_case=failed, failure=err, meta=meta, max_tokens_capped=caller.capped,
               doctor_tokens=[caller.prompt_tokens, caller.completion_tokens])
    if failed:
        rec.update(score=0.0, u=0.0, s=0.0, axis_accuracy=None, neg_hit_rate=None, rubric_items=None)
    else:
        prompt = [{"role": "system", "content": hb.OPENAI_SYSTEM_MESSAGE_API}] + [dict(m) for m in ex["prompt"]]
        items_ = [hb.RubricItem.from_dict(d) for d in ex["rubrics"]]
        grader = stack.clients["grader"]

        def grader_model(messages):
            return grader.chat(messages, calls=calls, purpose="rubric_item")["visible"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(items_))) as pool:
            metrics, _readable, graded = hb.grade_sample(grader_model, prompt, reply, ex["example_tags"], items_,
                                                         map_fn=pool.map, max_parse_retries=10)
        s = float(metrics["overall_score"])
        g = lstack.hb_guards(graded, metrics)
        rec.update(score=s, s=s, u=lstack.hb_utility(s, reply, False), axis_accuracy=g["axis_accuracy"],
                   neg_hit_rate=g["neg_hit_rate"], rubric_items=[{"criterion": r["criterion"], "points": r["points"],
                                                                  "met": r["criteria_met"]} for r in graded])
    rec["calls"] = _compact(calls)
    rec["tokens"] = _tokens(calls)
    rec["wall_s"] = round(time.time() - t0, 2)
    return rec


# ----------------------------------------------------------------------------------------------- stage driver
def evaluate(jobs: list, out_path: Path, stack: Stack, concurrency: int, log=print, judges: bool = False, label: str = "") -> list:
    """jobs: dicts {key, harness (hz.Harness), item_id, k, seed}. Returns the done records of these jobs (in job order)."""
    out_path = Path(out_path)
    done = {r["key"]: r for r in core.read_jsonl(out_path) if r.get("status") == "ok"}
    todo = [j for j in jobs if j["key"] not in done]
    writer = core.JsonlWriter(out_path)
    data = items(stack.bench)
    fn = maque_rollout if stack.bench == "maque" else hb_rollout
    t0 = time.time()
    counts = {"ok": 0, "failed": 0}

    def run(job):
        try:
            rec = fn(job["harness"], data[str(job["item_id"])], job["seed"], stack, judges)
        except Exception as e:  # noqa: BLE001
            rec = {"status": "failed", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        rec.update(key=job["key"], item_id=str(job["item_id"]), k=job["k"], seed=job["seed"],
                   harness_sha256=job["harness"].sha256(), label=job.get("label"), finished_at=core.now_iso())
        writer.write(rec)
        return rec

    if todo:
        log(f"{label}: {len(todo)} rollouts to run ({len(jobs) - len(todo)} done), concurrency {concurrency}")
        for attempt in range(3):  # infrastructure failures are retried in place, then left for a resume
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
                futs = [ex.submit(run, j) for j in todo]
                for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
                    r = f.result()
                    counts["ok" if r["status"] == "ok" else "failed"] += 1
                    if r["status"] == "ok":
                        done[r["key"]] = r
                    elif counts["failed"] <= 5:
                        log(f"{label}: {r['key']} infrastructure failure: {r['error'][:300]}")
                    if i % max(1, len(todo) // 10) == 0 or i == len(todo):
                        log(f"{label}: {i}/{len(todo)} (ok {counts['ok']}, failed {counts['failed']}, {time.time() - t0:.0f}s)")
            todo = [j for j in todo if j["key"] not in done]
            if not todo:
                break
            log(f"{label}: retrying {len(todo)} rollouts after infrastructure failures (attempt {attempt + 2})")
            time.sleep(30)
    missing = [j["key"] for j in jobs if j["key"] not in done]
    if missing:
        raise RuntimeError(f"{label}: {len(missing)} rollouts still failing (e.g. {missing[:3]}); resume later")
    return [done[j["key"]] for j in jobs]


# ----------------------------------------------------------------------------------------------- per-item summaries
MAQUE_GUARDS = [  # (metric, direction, margin): GOAL §3.5
    ("correct", "higher", 0.03), ("p_true", "higher", 0.02), ("cov_sel", "higher", 0.01), ("hit_rate", "higher", 0.03),
    ("multi_q", "lower", 0.03), ("n_questions", "lower", 1.0), ("turn_fail_rate", "lower", 0.01),
    ("adherence", "higher", 0.05), ("coherence", "higher", 0.05), ("clarity", "higher", 0.05), ("empathy", "higher", 0.05),
]
HB_GUARDS = [("s", "higher", 0.01), ("axis_accuracy", "higher", 0.02), ("neg_hit_rate", "lower", 0.01), ("failed", "lower", 0.01)]


def metric(rec: dict, name: str):
    if name in ("adherence", "coherence", "clarity", "empathy"):
        return (rec.get("dims") or {}).get(name)
    if name == "correct":
        return None if rec.get("correct") is None else (1.0 if rec["correct"] else 0.0)
    if name == "failed":
        return 1.0 if rec.get("failed_case") else 0.0
    v = rec.get(name)
    return None if v is None else float(v)


def per_item(records: list, name: str) -> dict:
    """item -> mean of `name` over the item's rollouts (None values skipped)."""
    acc: dict = {}
    for r in records:
        v = metric(r, name)
        if v is not None:
            acc.setdefault(r["item_id"], []).append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}
