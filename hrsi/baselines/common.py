"""Shared pieces of the learning baselines (GOAL §4.3 rows 5-8): pools, the stack-L rollouts and their §3.4
feedback, the reflector client, row 9's rollout budget, and small file helpers.

These modules live outside the files that key the harness-RSI runs (hrsi/loop.py code_hashes), so adding them does
not block resuming those runs. They reuse hrsi.rollout / hrsi.harness / hrsi.reflect unchanged: a baseline rollout is
exactly a harness-RSI rollout of the harness the baseline builds, measured by the same stack L.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from hbench import core

from .. import harness as hz
from .. import loop, reflect, rollout

REPO = core.REPO
HRSI_CONFIGS = REPO / "hrsi" / "configs"
RUNS = core.RAID / "runs" / "hrsi"
MAIN_SEEDS = (6221, 1731, 9083)
CHOICES = "{choices}"
CHOICES_REPAIR = " The diagnosis must be one of the following choices: {choices}."


def run_cfg(bench: str) -> dict:
    """The main-run config of the benchmark (stack files, sizes), resolved relative to hrsi/configs."""
    import yaml

    cfg = yaml.safe_load((HRSI_CONFIGS / f"{bench}.yaml").read_text())
    for key in ("stack", "reflector"):
        cfg[key] = [str((HRSI_CONFIGS / p).resolve()) for p in cfg[key]]
    return cfg


def pool(bench: str, name: str) -> list:
    return loop.pool_ids(bench, name)


def l_stack(bench: str, doctor_files=(), overrides=()) -> rollout.Stack:
    """Stack L of the main runs; doctor_files replace stack_L/doctor.yaml (row 6: Doctor-R1)."""
    files = run_cfg(bench)["stack"]
    if doctor_files:
        files = [f for f in files if not f.endswith("doctor.yaml")] + [str(Path(f).resolve()) for f in doctor_files]
    return rollout.Stack(bench, files, list(overrides))


def reflector(bench: str) -> core.RoleClient:
    cfg = core.load_config(run_cfg(bench)["reflector"])
    return core.RoleClient("reflector", core.resolve_role(cfg, "reflector"))


def harness_with_s(bench: str, s_text: str, bank=None) -> hz.Harness:
    data = hz.initial(bench)
    data["S"] = s_text
    return hz.Harness(data, bank or [])


def repair_s(bench: str, text: str) -> tuple:
    """(text, repaired): a MAQuE system prompt must contain {choices} (GOAL §4.3 row 7); append the sentence if missing."""
    if bench == "maque" and CHOICES not in text:
        return text.rstrip() + CHOICES_REPAIR, True
    return text, False


def s_ok(text: str) -> bool:
    return hz.n_tokens(text) <= hz.LIMITS["harness_tokens"]


# ----------------------------------------------------------------------------------------------- feedback (§3.4)
def case_head(bench: str, x: dict) -> str:
    """The case / conversation header the harness-RSI reflector sees (hrsi.reflect.contrasts_view)."""
    if bench == "maque":
        return f"Case ({x['category']}). Candidates: {'; '.join(x['choices'])}. True diagnosis: {x['answer']}."
    convo = "\n".join(f"{m['role']}: {reflect.truncate_tokens(m['content'], 400)}" for m in x["prompt"])
    theme = next((t.split(":", 1)[1] for t in x["example_tags"] if t.startswith("theme:")), "?")
    return f"Conversation (theme {theme}):\n{convo}"


def split_view(bench: str, rec: dict, x: dict) -> dict:
    """The §3.4 view of one rollout (hrsi.reflect.maque_consultation / hb_reply_view, label "This"), split into the
    inputs, the doctor's output and the feedback, with nothing added or removed."""
    if bench == "maque":
        lines = reflect.maque_consultation(rec, x, "This").split("\n")
        return {"Inputs": case_head(bench, x), "Generated Outputs": "\n".join(lines[1:-2]),
                "Feedback": "\n".join([lines[0]] + lines[-2:])}
    text = reflect.hb_reply_view(rec, "This")
    head, rest = text.split("\n", 1)
    reply, crit = rest.rsplit("\nCriteria (weight, met?):", 1)
    return {"Inputs": case_head(bench, x), "Generated Outputs": reply, "Feedback": head + "\nCriteria (weight, met?):" + crit}


# ----------------------------------------------------------------------------------------------- rollouts
class Rollouts:
    """Runs harness rollouts with hrsi.rollout.evaluate into <run_dir>/rollouts/<tag>-<hash>.jsonl (one file per call,
    named by a hash of its jobs, so a restarted process reuses finished rollouts). rollout_count.json records every
    completed call once (file name -> number of rollouts); `count` is their sum."""

    def __init__(self, run_dir: Path, stack: rollout.Stack, log, concurrency: int = 48):
        self.dir = Path(run_dir) / "rollouts"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stack = stack
        self.log = log
        self.conc = concurrency
        self.lock = threading.Lock()
        self.count_path = Path(run_dir) / "rollout_count.json"
        self.files = json.loads(self.count_path.read_text())["files"] if self.count_path.exists() else {}

    @property
    def count(self) -> int:
        return sum(self.files.values())

    def run(self, jobs: list, tag: str) -> list:
        if not jobs:
            return []
        name = f"{tag}-{core.sha256_json([[j['key'], j['harness'].sha256()] for j in jobs])[:16]}"
        recs = rollout.evaluate(jobs, self.dir / f"{name}.jsonl", self.stack, min(self.conc, len(jobs)), self.log, label=tag)
        with self.lock:
            if name not in self.files:
                self.files[name] = len(jobs)
                write_json(self.count_path, {"rollouts": self.count, "files": self.files, "updated_at": core.now_iso()})
        return recs


def job(h: hz.Harness, item_id, key: str, seed: int, k: int = 0) -> dict:
    return {"key": key, "harness": h, "item_id": str(item_id), "k": k, "seed": seed}


# ----------------------------------------------------------------------------------------------- row 9's budget
def row9_rollouts(bench: str, require_frozen: bool = True) -> dict:
    """Mean actual doctor rollouts (collect + screen + confirm, i.e. including validation) of the three main
    harness-RSI runs of the benchmark (GOAL §4.3 budget alignment)."""
    per = {}
    for s in MAIN_SEEDS:
        d = RUNS / f"{bench}-rsi-s{s}"
        if require_frozen and not (d / "frozen.json").exists():
            raise SystemExit(f"{d} has no frozen.json yet: row 9's budget is not final")
        per[s] = json.loads((d / "budget.json").read_text())["rollouts"]["total"]
    return {"per_seed": per, "mean": round(sum(per.values()) / len(per))}


# ----------------------------------------------------------------------------------------------- files
def write_json(path, obj) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_frozen(run_dir: Path, bench: str, seed: int, data: dict, method: str, **extra) -> None:
    """frozen.json in the main runs' format (hrsi/__main__.py require_frozen_for_test reads content_sha256)."""
    run_dir = Path(run_dir)
    write_json(run_dir / "frozen.json", {"run": str(run_dir), "bench": bench, "seed": seed, "method": method, "final_version": 0,
                                         "harness_file": str(run_dir / "harness" / "v000.json"),
                                         "harness_file_sha256": core.sha256_file(run_dir / "harness" / "v000.json"),
                                         "content_sha256": data["sha256"], "frozen_at": core.now_iso(), **extra})


def append_jsonl(path, obj) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
