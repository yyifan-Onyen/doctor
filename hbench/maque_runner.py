"""MAQuE runner: doctor x simulated-patient interaction (stage `generate`) and MAQuE's evaluation (stage `grade`).

The dialogue, patient simulator and evaluators are the copied MAQuE code in hbench/vendor/maque (upstream commit
78590f86); this module replaces upstream's process pool and log merging with a per-case thread pool, writes one
JSONL line per case and stage, and aggregates the per-case scores exactly as upstream's evaluators do.
Roles: doctor, patient, diagnosis, judge (optionally judge_iq / judge_dm / judge_ux for single dimensions).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import io
import json
import threading
import time
import uuid
from pathlib import Path

from . import core
from .vendor.maque.dialogue_manager import DialogueManager
from .vendor.maque.doctor.doctor_history import DoctorHistory
from .vendor.maque.evaluators.dialog_manage import DialogManageEvaluator
from .vendor.maque.evaluators.efficiency import EfficiencyEvaluator
from .vendor.maque.evaluators.experience import ExperienceEvaluator
from .vendor.maque.evaluators.info_quality import InfoQualityEvaluator
from .vendor.maque.evaluators.task_success import TaskSuccessEvaluator
from .vendor.maque.patient.patient_default import PatientDefault
from .vendor.maque.patient.patient_emotion import PatientEmotion
from .vendor.maque.patient.patient_language import PatientLanguage
from .vendor.maque.patient.patient_select import PatientSelect
from .vendor.maque.utils.config_loader import ConfigLoader
from .vendor.maque.utils.logger import log_one_case
from .vendor.maque.utils.myutils import case_context

PATIENTS = {
    "patient_default": PatientDefault,
    "patient_select": PatientSelect,
    "patient_language": PatientLanguage,
    "patient_emotion": PatientEmotion,
}
EVALUATORS = {
    "task_success": TaskSuccessEvaluator,
    "info_quality": InfoQualityEvaluator,
    "dialog_manage": DialogManageEvaluator,
    "efficiency": EfficiencyEvaluator,
    "experience": ExperienceEvaluator,
}
# Fields of upstream's per-case interaction log (utils/logger.py), which the evaluators read.
LOG_FIELDS = ["case_id", "category", "task", "choices", "answer", "interactions", "truncated", "interaction_rounds",
              "doctor_token", "doctor_time", "patient_time", "atom_information", "additional_info"]
# PatientEmotion / PatientLanguage seed the global `random` module with the case id in their constructors.
_RANDOM_LOCK = threading.Lock()
_STDOUT_LOCK = threading.Lock()

GEN_ROLES = ("doctor", "patient")
OPTIONAL_JUDGES = {"judge_iq": "iq_judge_model", "judge_dm": "dm_judge_model", "judge_ux": "ux_judge_model"}


def protocol(cfg: dict) -> dict:
    m = cfg.get("maque") or {}
    dims = m.get("dimensions", ["task_success", "info_quality", "dialog_manage", "efficiency", "experience"])
    unknown = set(dims) - set(EVALUATORS)
    if unknown:
        raise ValueError(f"unknown MAQuE dimensions {unknown}")
    patient = m.get("patient", "patient_emotion")
    if patient not in PATIENTS:
        raise ValueError(f"unknown MAQuE patient {patient}; one of {sorted(PATIENTS)}")
    return {
        "max_questions": int(m.get("max_questions", 10)),
        "patient": patient,
        "dimensions": list(dims),
        "incremental_diagnosis": bool(m.get("incremental_diagnosis", False)),
    }


def grade_roles(cfg: dict) -> list:
    roles = ["diagnosis", "judge"]
    return roles + [r for r in OPTIONAL_JUDGES if r in (cfg.get("roles") or {})]


def upstream_config(cfg: dict) -> dict:
    """The ConfigLoader dict the copied MAQuE classes read; model names are hbench role handles."""
    p = protocol(cfg)
    evaluation = {
        "diagnose_model": "role:diagnosis",
        "judge_model": "role:judge",
        "incremental_diagnosis": str(p["incremental_diagnosis"]),
        "mode": "interact+evaluate",
        "dimensions": ", ".join(p["dimensions"]),
    }
    for role, key in OPTIONAL_JUDGES.items():
        if role in (cfg.get("roles") or {}):
            evaluation[key] = f"role:{role}"
    return {
        "doctor": {"model": "role:doctor", "doctor_list": "doctor_history", "max_questions": str(p["max_questions"])},
        "patient": {"model": "role:patient", "patient_list": p["patient"]},
        "evaluation": evaluation,
    }


def load_cases(cfg: dict) -> list:
    data = cfg.get("data") or {}
    path = core.resolve_path(data["path"])
    rows = core.read_jsonl(path)
    ids = data.get("ids")
    if data.get("ids_file"):
        ids = [line.strip() for line in core.resolve_path(data["ids_file"]).read_text().splitlines() if line.strip()]
    if ids is not None:
        by_id = {str(r["case_id"]): r for r in rows}
        missing = [i for i in ids if str(i) not in by_id]
        if missing:
            raise ValueError(f"case ids not in {path}: {missing[:10]}")
        rows = [by_id[str(i)] for i in ids]
    else:  # upstream semantics: patients_data[start_index:start_index + test_num]
        start = int(data.get("start_index", 0))
        num = data.get("num_cases")
        rows = rows[start:] if num is None else rows[start:start + int(num)]
    return rows


def fingerprints(cfg: dict, cases: list) -> dict:
    code = core.code_fingerprint()["sha256"]
    data = cfg.get("data") or {}

    def role_view(role):
        raw = (cfg.get("roles") or {}).get(role)
        if raw is None or not (raw.get("endpoint") or raw.get("base_url")):
            return None  # not configured here, e.g. the doctor of a grade-only (--generations-from) run
        spec = core.resolve_role(cfg, role)
        drop = {"timeout_s", "max_retries", "log_messages", "harness_text", "endpoint"}
        return {k: v for k, v in spec.items() if k not in drop}

    gen = {
        "benchmark": "maque",
        "data_sha256": core.sha256_file(core.resolve_path(data["path"])),
        "case_ids": [c["case_id"] for c in cases],
        "protocol": {k: v for k, v in protocol(cfg).items() if k in ("max_questions", "patient")},
        "roles": {r: role_view(r) for r in GEN_ROLES},
        "code": code,
    }
    grade = {
        "generations_from": cfg.get("generations_from"),
        "protocol": {k: v for k, v in protocol(cfg).items() if k in ("dimensions", "incremental_diagnosis")},
        "roles": {r: role_view(r) for r in grade_roles(cfg)},
        "code": code,
    }
    return {"generate": core.sha256_json(gen), "grade": core.sha256_json(grade)}


class Runner:
    def __init__(self, cfg: dict, run_dir: Path, stage: str, log: core.RunLog):
        self.cfg = cfg
        self.run_dir = run_dir
        self.stage = stage
        self.log = log
        self.proto = protocol(cfg)
        self.upstream_cfg = upstream_config(cfg)
        roles = (list(GEN_ROLES) if stage in ("all", "generate") else []) + (grade_roles(cfg) if stage in ("all", "grade") else [])
        self.clients = core.build_clients(cfg, roles)
        self.harness = core.resolve_role(cfg, "doctor").get("harness_text") if "doctor" in self.clients else None
        if "doctor" in self.clients and self.harness is None:
            raise ValueError("roles.doctor.harness is required for MAQuE (e.g. hbench/harness/maque_official.txt)")
        gen_dir = Path(cfg["generations_from"]) if cfg.get("generations_from") else run_dir
        self.gen_path = gen_dir / "generations.jsonl"
        self.grade_path = run_dir / "grades.jsonl"
        self.tmp_dir = run_dir / "tmp"
        self.conc = cfg.get("concurrency") or {}

    # ----------------------------------------------------------------------------------------- generate
    def generate_case(self, case: dict) -> dict:
        calls: list = []
        events: list = []
        t0 = time.time()
        try:
            with case_context(self.clients, calls, events, harness=self.harness):
                config = ConfigLoader.from_dict(self.upstream_cfg)
                doctor = DoctorHistory(config, case["task"], case["choices"])
                with _RANDOM_LOCK:
                    patient = PATIENTS[self.proto["patient"]](config, case)
                DialogueManager(config).interact(doctor, patient)
                log = log_one_case(doctor, patient, None)
            if log is None:
                raise RuntimeError("upstream log_one_case rejected the case (question/answer count mismatch)")
            log = json.loads(json.dumps(log, ensure_ascii=False))  # tuples -> lists, as in the upstream JSONL
            doctor_calls = [c for c in calls if c["role"] == "doctor"]
            rec = {
                "id": case["case_id"],
                "stage": "generate",
                "status": "ok",
                **log,
                "dataset": case.get("dataset"),
                "doctor_history": doctor.history,
                "doctor_final_output": doctor_calls[-1].get("visible") if doctor_calls else None,
                "doctor_calls": len(doctor_calls),
                "calls": calls,
                "events": events,
                "wall_s": round(time.time() - t0, 2),
                "finished_at": core.now_iso(),
            }
        except Exception as e:  # noqa: BLE001
            return core.failure_record(case["case_id"], "generate", e, calls, events, t0)
        return rec

    # ----------------------------------------------------------------------------------------- grade
    def grade_case(self, gen: dict) -> dict:
        calls: list = []
        events: list = []
        t0 = time.time()
        tmp = self.tmp_dir / f"case-{gen['id']}-{uuid.uuid4().hex[:8]}.jsonl"
        try:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({k: gen[k] for k in LOG_FIELDS}, ensure_ascii=False) + "\n", encoding="utf-8")
            eval_cfg = self.upstream_cfg["evaluation"]
            with case_context(self.clients, calls, events), _STDOUT_LOCK, contextlib.redirect_stdout(io.StringIO()):
                evaluators = {d: EVALUATORS[d](eval_cfg, str(self.tmp_dir)) for d in self.proto["dimensions"]}
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(evaluators)) as ex:
                futs = {d: ex.submit(ev.evaluate, str(tmp)) for d, ev in evaluators.items()}
                results = {d: f.result() for d, f in futs.items()}
            failed = [c for c in calls if not c.get("ok")]
            if failed:  # upstream evaluators turn API failures into zero scores; treat them as a failed grading
                raise RuntimeError(f"{len(failed)} judge/diagnosis call(s) failed: {failed[0].get('error')}")
            rec = {
                "id": gen["id"],
                "stage": "grade",
                "status": "ok",
                "category": gen.get("category"),
                "dataset": gen.get("dataset"),
                "scores": {d: r["avg_scores"] for d, r in results.items()},
                "details": {d: (r.get("details") or [None])[0] for d, r in results.items()},
                "calls": calls,
                "events": events,
                "wall_s": round(time.time() - t0, 2),
                "finished_at": core.now_iso(),
            }
        except Exception as e:  # noqa: BLE001
            return core.failure_record(gen.get("id"), "grade", e, calls, events, t0)
        finally:
            tmp.unlink(missing_ok=True)
        return rec

    # ----------------------------------------------------------------------------------------- driver
    def run(self, cases: list, limit: int | None = None) -> dict:
        stats = {}
        n_ex = int(self.conc.get("examples", 8))
        if self.stage in ("all", "generate"):
            done = core.settled_ids(self.gen_path)
            todo = [c for c in cases if str(c["case_id"]) not in done][: limit or None]
            writer = core.JsonlWriter(self.gen_path)
            stats["generate"] = core.run_pool(todo, lambda c: _write(writer, self.generate_case(c)), n_ex, self.log, "maque/generate")
        if self.stage in ("all", "grade"):
            gens = core.latest_records(self.gen_path)
            wanted = [str(c["case_id"]) for c in cases]
            done = {k for k, r in core.latest_records(self.grade_path).items() if r.get("status") == "ok"}
            todo = [gens[i] for i in wanted if i in gens and gens[i].get("status") == "ok" and i not in done][: limit or None]
            writer = core.JsonlWriter(self.grade_path)
            stats["grade"] = core.run_pool(todo, lambda g: _write(writer, self.grade_case(g)), n_ex, self.log, "maque/grade")
        return stats


def _write(writer: core.JsonlWriter, rec: dict) -> dict:
    writer.write(rec)
    return rec


def summarize(run_dir: Path, cfg: dict, cases: list | None = None) -> dict:
    gen_dir = Path(cfg["generations_from"]) if cfg.get("generations_from") else run_dir
    gens = core.latest_records(gen_dir / "generations.jsonl")
    grades = core.latest_records(run_dir / "grades.jsonl")
    ids = [str(c["case_id"]) for c in cases] if cases is not None else sorted(gens, key=lambda x: int(x) if x.isdigit() else x)
    gen_ok = [gens[i] for i in ids if i in gens and gens[i].get("status") == "ok"]
    grade_ok = [grades[i] for i in ids if i in grades and grades[i].get("status") == "ok"]
    out = {
        "benchmark": "maque",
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
            "mean_questions": core.mean([g["interaction_rounds"] for g in gen_ok]),
            "truncated": sum(1 for g in gen_ok if g.get("truncated")),
            "mean_doctor_completion_tokens": core.mean([g["doctor_token"][1] for g in gen_ok]),
            "mean_doctor_prompt_tokens": core.mean([g["doctor_token"][0] for g in gen_ok]),
            "mean_wall_s_per_case": core.mean([g["wall_s"] for g in gen_ok]),
            "doctor_finish_reasons": _finish_reasons(gen_ok, "doctor"),
            "calls": core.call_stats(gen_ok),
        })
    if grade_ok:
        out["grade"].update({"mean_wall_s_per_case": core.mean([g["wall_s"] for g in grade_ok]),
                             "calls": core.call_stats(grade_ok),
                             "maque_parse_errors": sum(len(g.get("events") or []) for g in grade_ok)})
        out["scores"] = aggregate_scores(grade_ok)
        by_ds: dict = {}
        for g in grade_ok:
            by_ds.setdefault(g.get("dataset"), []).append(g)
        out["scores_by_dataset"] = {ds: {"n": len(v), **_flat(aggregate_scores(v))} for ds, v in sorted(by_ds.items(), key=lambda kv: str(kv[0]))}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return out


def aggregate_scores(grade_ok: list) -> dict:
    """Same averages as upstream's evaluators (TaskSuccessEvaluator.evaluate, etc.), over per-case results."""
    out: dict = {}
    details = [g["details"] for g in grade_ok]
    if all("task_success" in d for d in details):
        cat_scores: dict = {}
        for g in grade_ok:
            cat_scores.setdefault(g["details"]["task_success"]["category"], []).append(g["details"]["task_success"]["is_successful"])
        acc = core.mean([d["task_success"]["is_successful"] for d in details])
        out["task_success"] = {"accuracy": acc, "robustness": TaskSuccessEvaluator.calculate_robustness(None, cat_scores)}
    if all("info_quality" in d for d in details):
        out["info_quality"] = {"coverage": core.mean([d["info_quality"]["coverage"] for d in details]),
                               "relevance": core.mean([d["info_quality"]["relevance"] for d in details])}
    if all("dialog_manage" in d for d in details):
        out["dialog_manage"] = {"adherence": core.mean([g["scores"]["dialog_manage"]["adherence"] for g in grade_ok]),
                                "coherence": core.mean([g["scores"]["dialog_manage"]["coherence"] for g in grade_ok])}
    if all("efficiency" in d for d in details):
        out["efficiency"] = {"question_num": core.mean([d["efficiency"]["question_num"] for d in details]),
                             "token_cost": core.mean([d["efficiency"]["token_cost"] for d in details])}
    if all("experience" in d for d in details):
        out["experience"] = {"clarity": core.mean([g["scores"]["experience"]["clarity"] for g in grade_ok]),
                             "empathy": core.mean([g["scores"]["experience"]["empathy"] for g in grade_ok])}
    return out


def _flat(scores: dict) -> dict:
    return {f"{dim}.{k}": v for dim, vals in scores.items() for k, v in vals.items()}


def _finish_reasons(gen_ok: list, role: str) -> dict:
    out: dict = {}
    for g in gen_ok:
        for c in g.get("calls") or []:
            if c["role"] == role:
                out[str(c.get("finish_reason"))] = out.get(str(c.get("finish_reason")), 0) + 1
    return out
