"""Paths, systems, data loaders and small helpers shared by the RQ2 analyses (GOAL §4.4, amendment Am40 item 4).

Everything this package writes goes under <RAID>/runs/hrsi/rq2 (ROOT; a sub-folder of it for smoke tests). Nothing
score-like is printed: scores go to ROOT/results/*.json only.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

import yaml

from hbench import core

PKG = Path(__file__).resolve().parent
RAID = core.RAID
RQ2_BASE = RAID / "runs" / "hrsi" / "rq2"
TEST = RAID / "runs" / "hbench" / "test"
RUNS = RAID / "runs" / "hrsi"
SPLIT = RAID / "data" / "hbench-split-v1"
MAQUE_DATA = RAID / "downloads" / "MAQuE" / "data" / "profiles" / "maque_patients.jsonl"
HB_MAIN = RAID / "data" / "healthbench" / "2025-05-07-06-14-12_oss_eval.jsonl"
PROMPTS = PKG / "prompts"
SYSTEMS_FILE = PKG / "configs" / "systems.yaml"
DOCTOR_ENDPOINTS = PKG / "configs" / "endpoints.phase4.yaml"
MAQUE_SPLITS = {"id": SPLIT / "maque_test.ids", "x": SPLIT / "maque_test_xsource.ids",
                "pilot": SPLIT / "maque_pilot.ids"}  # pilot: smoke tests only
HB_SUBS = {"main": SPLIT / "healthbench_test_main.ids", "hard": SPLIT / "healthbench_test_hard.ids"}
# GOAL §2.6 as in hbench.pilot_analysis.load_hb: a HealthBench reply that failed, or was cut at max_tokens, scores 0.
LENGTH_CUT_IS_FAILURE = True

_STATE = {"root": RQ2_BASE}


# ----------------------------------------------------------------------------------------------- root and logging
def set_root(path) -> Path:
    """Output root; must be <RAID>/runs/hrsi/rq2 or a folder inside it (write constraint of the RQ2 task)."""
    p = Path(path).resolve()
    if p != RQ2_BASE and RQ2_BASE not in p.parents:
        raise SystemExit(f"output root {p} is not inside {RQ2_BASE}")
    p.mkdir(parents=True, exist_ok=True)
    _STATE["root"] = p
    return p


def root() -> Path:
    return _STATE["root"]


_LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    line = f"[{core.now_iso()}] {msg}"
    with _LOG_LOCK:
        print(line, file=sys.stderr, flush=True)
        d = root() / "logs"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "rq2.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")


def write_json(path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _default(o):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


class Appender:
    """Append-only JSONL file shared by threads (flush per line, fsync every 100 lines; a torn last line is skipped
    by core.read_jsonl on resume)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._f = None
        self._n = 0

    def write(self, rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=False, default=_default) + "\n"
        with self._lock:
            if self._f is None:
                self._f = open(self.path, "a", encoding="utf-8")
            self._f.write(line)
            self._f.flush()
            self._n += 1
            if self._n % 100 == 0:
                os.fsync(self._f.fileno())

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.flush()
                os.fsync(self._f.fileno())
                self._f.close()
                self._f = None


POOL_ERRORS = {"n": 0}  # items that raised in any pool of this process (the CLI exits 1 so that the launcher retries)


def pool(items, fn, workers: int, label: str, every: int | None = None) -> list:
    """fn(item) over items in a thread pool; results in input order. An exception in fn is logged and its result is
    None (the item is redone by the next invocation: every finished piece of work is cached on disk)."""
    items = list(items)
    if not items:
        return []
    out = [None] * len(items)
    t0 = time.time()
    n_err = 0
    every = every or max(1, len(items) // 10)
    log(f"{label}: {len(items)} items, {workers} workers")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for n, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            i = futs[fut]
            try:
                out[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                n_err += 1
                POOL_ERRORS["n"] += 1
                if n_err <= 20:
                    log(f"{label}: item {i} failed: {type(e).__name__}: {str(e)[:300]}")
            if n % every == 0 or n == len(items):
                log(f"{label}: {n}/{len(items)} done ({n_err} errors, {time.time() - t0:.0f}s)")
    return out


def stable_rng(*parts) -> random.Random:
    return random.Random(":".join(str(p) for p in ("20261203", "rq2") + parts))


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower()).strip(" .?!")


def norm_fact(s: str) -> str:
    """AIU strings as MAQuE's patient compares them (patient_select: item.strip().strip('.'))."""
    return str(s or "").strip().strip(".")


# ----------------------------------------------------------------------------------------------- data
_DATA: dict = {}
_DATA_LOCK = threading.Lock()


def maque_cases() -> dict:
    with _DATA_LOCK:
        if "maque" not in _DATA:
            _DATA["maque"] = {str(r["case_id"]): r for r in core.read_jsonl(MAQUE_DATA)}
        return _DATA["maque"]


def hb_examples() -> dict:
    with _DATA_LOCK:
        if "hb" not in _DATA:
            _DATA["hb"] = {r["prompt_id"]: r for r in core.read_jsonl(HB_MAIN)}
        return _DATA["hb"]


def ids_of(path) -> list:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def maque_ids(split: str) -> list:
    return ids_of(MAQUE_SPLITS[split])


def hb_ids(sub: str) -> list:
    return ids_of(HB_SUBS[sub])


def theme_of(tags) -> str:
    return next((t.split(":", 1)[1] for t in (tags or []) if t.startswith("theme:")), "?")


def physician_categories(tags) -> set:
    return {t.split(":", 1)[1] for t in (tags or []) if t.startswith("physician_agreed_category:")}


# ----------------------------------------------------------------------------------------------- systems
def _expand(s: str) -> str:
    return str(s).replace("${TEST}", str(TEST)).replace("${RUNS}", str(RUNS)).replace("${RAID}", str(RAID))


class System:
    def __init__(self, key: str, spec: dict):
        self.key = key
        self.spec = spec
        self.label = spec.get("label", key)
        self.row = spec.get("row")

    def bench(self, bench: str) -> dict:
        return self.spec.get(bench) or {}

    def seeds(self, bench: str) -> list:
        return list(self.bench(bench).get("seeds") or [1])

    def path(self, bench: str, what: str, **fmt) -> Path | None:
        pat = self.bench(bench).get(what)
        return Path(_expand(pat).format(**fmt)) if pat else None

    def learning_run(self, bench: str) -> Path | None:
        p = self.bench(bench).get("learning_run")
        return Path(_expand(p)) if p else None

    def identical_to_h0(self, bench: str) -> bool | None:
        """Am37: True if the learning run's frozen harness equals H_0 (then it is row 1); None if not frozen; False for
        fixed rows and for learned harnesses that differ."""
        run = self.learning_run(bench)
        if run is None:
            return False
        from .. import identical

        st = identical.status(run)
        return None if st is None else bool(st["identical_to_h0"])


class Systems:
    def __init__(self, path=SYSTEMS_FILE):
        data = yaml.safe_load(Path(path).read_text())
        self.path = Path(path)
        self.base = data.get("base", "row1")
        self.rsi_is = data.get("rsi_is", self.base)
        self.doctor_r1 = data.get("doctor_r1", "row3")
        self.all = {k: System(k, v) for k, v in (data.get("systems") or {}).items()}

    def __getitem__(self, key) -> System:
        return self.all[key]

    def select(self, keys, bench: str) -> list:
        """Systems to analyse on `bench`: learning runs whose frozen harness equals H_0 are dropped (row 1 stands in,
        Am37); those without frozen.json or test outputs are dropped with a log line."""
        out = []
        for k in keys:
            s = self.all[k]
            ident = s.identical_to_h0(bench)
            if ident:
                log(f"{k} ({bench}): frozen harness identical to H_0 -> row 1 stands in (Am37); not analysed separately")
                continue
            if ident is None:
                log(f"{k} ({bench}): learning run has no frozen.json; skipped")
                continue
            out.append(s)
        return out


# ----------------------------------------------------------------------------------------------- loaders
def maque_dialogues(system: System, split: str, seed: int) -> dict:
    """case id (str) -> generation record (status ok) of the system's stack-A dialogue."""
    d = system.path("maque", "dialogues", split=split, seed=seed)
    if d is None or not (d / "generations.jsonl").exists():
        return {}
    return {k: r for k, r in core.latest_records(d / "generations.jsonl").items() if r.get("status") == "ok"}


def maque_grades(system: System, split: str, seed: int) -> dict:
    d = system.path("maque", "grades", split=split, seed=seed)
    if d is None or not (d / "grades.jsonl").exists():
        return {}
    return {k: r for k, r in core.latest_records(d / "grades.jsonl").items() if r.get("status") == "ok"}


def maque_run_config(system: System, split: str = "id", seed: int = 1) -> dict | None:
    d = system.path("maque", "dialogues", split=split, seed=seed)
    p = d / "config.json" if d else None
    return json.loads(p.read_text())["config"] if p and p.exists() else None


def hb_records(system: System, sub: str, seed: int, grades_dir: Path | None = None) -> dict:
    """prompt id -> {failed, response, chars, score, rubric, metrics, tags} for every selected example (failures and
    length-cut replies score 0, GOAL §2.6). grades_dir overrides the system's stack-A grades (e.g. a stack-L run)."""
    gdir = system.path("healthbench", "replies", sub=sub, seed=seed)
    rdir = grades_dir or system.path("healthbench", "grades", sub=sub, seed=seed)
    gens = core.latest_records(gdir / "generations.jsonl") if gdir and (gdir / "generations.jsonl").exists() else {}
    grades = core.latest_records(rdir / "grades.jsonl") if rdir and (rdir / "grades.jsonl").exists() else {}
    if not gens:
        return {}
    out = {}
    for pid in hb_ids(sub):
        g, r = gens.get(pid), grades.get(pid)
        ok = bool(g) and g.get("status") == "ok"
        failed = (not ok) or (LENGTH_CUT_IS_FAILURE and g.get("finish_reason") == "length")
        rec = {"id": pid, "gen_status": (g or {}).get("status", "missing"), "failed": failed,
               "response": (g or {}).get("response_text") if ok else None,
               "chars": len((g or {}).get("response_text") or "") if ok else None,
               "graded": bool(r) and r.get("status") == "ok"}
        if rec["graded"]:
            rec.update(score_raw=r["score"], metrics=r.get("metrics") or {},
                       rubric=[{"criterion": x["criterion"], "points": x["points"], "tags": x["tags"], "met": x["criteria_met"]}
                               for x in r.get("rubric_items") or []])
        rec["score"] = 0.0 if failed else (rec.get("score_raw") if rec["graded"] else None)
        out[pid] = rec
    return out


def consensus_score(rec: dict) -> float | None:
    """Score over the consensus (cluster-level) rubric items only (GOAL §2.1; = metrics['level:cluster']); None when
    the example has no positive cluster item; 0 for a failed reply that has cluster items."""
    ex = hb_examples().get(rec["id"]) or {}
    items = [r for r in ex.get("rubrics") or [] if "level:cluster" in r.get("tags", [])]
    if not any(r["points"] > 0 for r in items):
        return None
    if rec["failed"]:
        return 0.0
    m = rec.get("metrics") or {}
    if "level:cluster" in m:
        return float(m["level:cluster"])
    rub = [x for x in rec.get("rubric") or [] if "level:cluster" in x["tags"]]
    pos = sum(x["points"] for x in rub if x["points"] > 0)
    return sum(x["points"] for x in rub if x["met"]) / pos if pos > 0 else None


def run_mean(per_seed: list) -> dict:
    """[{id: value}] over K runs -> {id: mean over the runs that have it} (GOAL §2.7)."""
    acc: dict = {}
    for d in per_seed:
        for k, v in d.items():
            if v is not None:
                acc.setdefault(k, []).append(float(v))
    return {k: sum(v) / len(v) for k, v in acc.items()}
