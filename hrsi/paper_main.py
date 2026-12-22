"""Main-table export for the harness-RSI paper (GOAL §4.3 rows 1-9, statistics of GOAL §2.7, framing of §4.9).

Reads the sealed stack-A test runs under <RAID>/runs/hbench/test (summary.sealed.json and the per-case grades.jsonl next
to it), the frozen split (<RAID>/data/hbench-split-v1, -main500), the MAQuE case file, runs/hrsi/identical_systems.json
(Am37) and, for the stack-A validity evidence, the pilot re-reads (Am39). It writes

  docs/paper/acl_hrsi/tables/main_results.tex    Table 1: rows 1-3, 5-8 and 9-10 (= row 1), mean +- SD over runs
  docs/paper/acl_hrsi/tables/contrasts.tex       Table 3: the 8 registered primary tests (Holm), non-inferiority, Gamma
  docs/paper/acl_hrsi/tables/main_vs_row1.tex    appendix: every row minus row 1 on the key endpoints (exploratory)
  docs/paper/acl_hrsi/tables/per_iteration.tex   appendix: every run of every row next to row 1 at the paired seed
  docs/paper/acl_hrsi/tables/main_integrity.tex  appendix: runs per cell, failed cases, judge parse failures
  docs/paper/acl_hrsi/tables/main_facts.tex      \\mt<Name> macros for every such number quoted in the text
  <RAID>/runs/hrsi/paper_main/main_table.json    everything above, machine readable (+ main_table.md for docs/exps)

Rules (each one is also stated in the table notes):
  - a run counts when its summary.sealed.json exists; a row's cell says how many runs it has; SD is the sample SD (n-1)
    of the per-run scores; one run -> no SD;
  - every selected case stays in the denominator (GOAL §2.6): a case without an ok grade record (failed generation)
    scores 0 on every metric (and counts 0 questions); hbench's own summary averages over graded cases only, so the
    two can differ in the fourth decimal; both are kept in the JSON;
  - HealthBench score = clip(mean of example scores, 0, 1). Test-Main-500 (the reduced set of rows 5, 6, 8 and of GEPA's
    iterations 2-3) is never averaged with the full Test-Main: column "M-500" restricts every row to those 500 cases,
    column "Main" shows the full 1,000 only where a run has them; paired tests use the cases both rows have;
  - contrasts: per-case mean over the row's runs, paired difference, percentile bootstrap over cases (B = 10,000) and
    two-sided sign-flip permutation p (B = 20,000), fixed seeds (GOAL §2.7); Holm over the 8 registered primary tests;
    all other differences to row 1 are exploratory (raw p, and Holm over all of them for the marks in Table 1);
  - Test-X additionally gets a cluster bootstrap over groups of cases with the same answer and candidate set;
  - row 9 (harness RSI) = row 1 by the identical-system rule (Am37), checked against identical_systems.json;
  - MAQuE relevance: the judge (gpt-oss-120b) often answers "Q1: yes" instead of "Q1: [yes]"; MAQuE's parser rejects
    that, and a chunk whose four attempts are all rejected contributes no judgement (its questions count as irrelevant
    for that chunk). The share of such chunks differs between runs (about 5% to 25%), so the stored relevance is not
    comparable across runs. The table reports relevance re-parsed from the stored judge replies (first attempt of each
    chunk that states one yes/no per question, brackets optional; merge rule as upstream); the stored value and the
    failed-chunk share are kept per run. The re-implementation is validated by reproducing every stored value with
    the strict parser. Coverage, the dimension scores and the reader had no parse fallback.

CPU only, read-only on the run directories; numpy from the doctor-rsi env (as hrsi/gate.py). No model, GPU or API call.

    $(PY) -I hrsi/paper_main.py [--no-cache] [--quick]        (`make main` in docs/paper/acl_hrsi)
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
import unicodedata

import numpy as np

RAID = "/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = os.path.join(RAID, "runs", "hbench", "test")
SPLIT = os.path.join(RAID, "data", "hbench-split-v1")
MAIN500_IDS = os.path.join(RAID, "data", "hbench-split-v1-main500", "healthbench_test_main500.ids")
MAQUE_CASES = os.path.join(RAID, "downloads", "MAQuE", "data", "profiles", "maque_patients.jsonl")
IDENTICAL = os.path.join(RAID, "runs", "hrsi", "identical_systems.json")
PILOT = os.path.join(RAID, "runs", "hbench", "pilot")
HPILOT = os.path.join(RAID, "runs", "hrsi", "pilot")
STATE = os.path.join(RAID, "runs", "hrsi", "paper_main")
TABLES = os.path.join(REPO, "docs", "paper", "acl_hrsi", "tables")

B_BOOT, B_PERM = 10_000, 20_000          # GOAL §2.7
MARGIN = {"hb": 2.0, "mq": 4.0}          # non-inferiority margins in points (GOAL §2.7)
EXTRACT_VERSION = 5                      # bump to invalidate the per-run cache
SEEDS = (1, 2, 3)                        # test seeds; run seeds 6221 / 1731 / 9083 pair with them (Am34)
RUN_SEED = {1: 6221, 2: 1731, 3: 9083}

# Rows of GOAL §4.3 that have stack-A test runs. kind fixed: runs/hbench/test/{mq,hb}-<split>-row<r>-s<seed>.A;
# kind learn: runs/hbench/test/learn/r-{maque,hb}-<name>-<tag>/...
ROWS = [
    {"key": "One", "num": "1", "label": "Qwen3-8B (official)", "kind": "fixed", "row": 1},
    {"key": "Two", "num": "2", "label": "\\quad + hand-written prompt", "kind": "fixed", "row": 2},
    {"key": "Three", "num": "3", "label": "Doctor-R1", "kind": "fixed", "row": 3},
    {"key": "Five", "num": "5", "label": "Qwen3-8B + retrieval", "kind": "learn", "name": "er-qwen3-8b", "tags": ("t1", "t2", "t3")},
    {"key": "Six", "num": "6", "label": "Doctor-R1 + retrieval", "kind": "learn", "name": "er-doctor-r1", "tags": ("t1", "t2", "t3")},
    {"key": "Gepa", "num": "7", "label": "GEPA", "kind": "learn", "name": "gepa", "tags": ("s6221", "s1731", "s9083")},
    {"key": "Ace", "num": "8", "label": "ACE", "kind": "learn", "name": "ace", "tags": ("s6221", "s1731", "s9083")},
]
ROW = {r["key"]: r for r in ROWS}
SHORT = {"One": "Qwen3-8B", "Two": "\\ + hand-written", "Three": "Doctor-R1", "Five": "Qwen3-8B + ER", "Six": "Doctor-R1 + ER",
         "Gepa": "GEPA", "Ace": "ACE"}       # table labels (ER: experience retrieval); the long ones are in ROWS
GROUPS = [("Fixed prompts and RL", ("One", "Two", "Three")),
          ("Experience retrieval (one bank, three test seeds)", ("Five", "Six")),
          ("Optimizers at the budget of row 9 (three iterations)", ("Gepa", "Ace"))]
MQ_METRICS = ("acc", "cov", "rel", "adh", "coh", "cla", "emp", "nq")


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_ids(path: str) -> list:
    with open(path) as f:
        return [x.strip() for x in f if x.strip()]


def rng_for(*parts) -> np.random.Generator:
    """Same derivation as hrsi/gate.py: a generator seeded by the sha256 of the parts."""
    return np.random.default_rng(int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def norm_text(s: str) -> str:
    """Option text with Unicode dash and case variants removed (sensitivity check of the exact-match reader score)."""
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[‐-―−­]", "-", s)
    return re.sub(r"\s+", " ", s).strip().strip(".").casefold()


# ------------------------------------------------------------------------------------------------ per-case extraction
ANSWER_RE = re.compile(r"<\s*ANSWER\s*>(.*?)<\s*/\s*ANSWER\s*>", re.DOTALL | re.IGNORECASE)
STRICT_RE = re.compile(r"\[(yes|no)\]", re.IGNORECASE)                     # MAQuE info_quality.py
LINE_RE = re.compile(r"^\s*Q?\s*\d+\s*[:.)\-]\s*\[?\s*(yes|no)\s*\]?\s*\.?\s*$", re.IGNORECASE | re.MULTILINE)
QTEXT_RE = re.compile(r'### Q(\d+):\n"(.*?)"\n(?=### Q\d+:\n"|\Z)', re.DOTALL)


def parse_relevance(text: str, n_q: int, lenient: bool):
    """One judge reply -> list of n_q booleans, or None when the parser rejects it."""
    m = ANSWER_RE.search(text or "")
    if not m:
        return None
    block = m.group(1).strip()
    hits = STRICT_RE.findall(block)
    if len(hits) != n_q and lenient:
        hits = LINE_RE.findall(block)
    if len(hits) != n_q or n_q == 0:      # upstream: zero questions -> division by zero -> retry -> 0.0
        return None
    return [h.lower() == "yes" for h in hits]


def relevance_from_calls(calls: list, n_q: int, questions: list, lenient: bool) -> dict:
    """Recompute MAQuE relevance from the stored judge calls. Chunks = distinct request messages (a retry re-sends
    the same messages); per chunk the first attempt the parser accepts; a question is relevant if any chunk says so
    for a question with the same text (upstream merges chunks by question text)."""
    chunks: dict = {}
    for c in calls:
        if str(c.get("purpose") or "").startswith("calc_relevance"):
            chunks.setdefault(c.get("messages_sha256"), []).append(c)
    per_chunk, failed, first_rejected, repeats, repeats_accepted = [], 0, 0, 0, 0
    for attempts in chunks.values():
        got = None
        if len(attempts) >= 4 and "|a-retry" not in str(attempts[3].get("purpose")):
            # MAQuE's fourth attempt: the first request again, unchanged, at temperature 0 (hbench/stack_a.py). The
            # first one was rejected, so an accepted fourth one shows that the judge is not deterministic.
            repeats += 1
            repeats_accepted += parse_relevance(attempts[3].get("visible") or "", n_q, lenient) is not None
        if parse_relevance(attempts[0].get("visible") or "", n_q, lenient) is None:
            first_rejected += 1      # the first request of a chunk is the temperature-0 one (hbench/stack_a.py)
        for a in attempts:
            got = parse_relevance(a.get("visible") or "", n_q, lenient)
            if got is not None:
                break
        if got is None:
            failed += 1
        else:
            per_chunk.append(got)
    if n_q == 0 or not per_chunk:
        return {"rel": 0.0, "chunks": len(chunks), "failed": failed, "first_rejected": first_rejected,
                "repeats": repeats, "repeats_accepted": repeats_accepted}
    pos = [any(ch[i] for ch in per_chunk) for i in range(n_q)]
    if len(questions) == n_q and len(chunks) > 1:   # upstream ORs over equal question texts only when it merges chunks
        by_text: dict = {}
        for q, v in zip(questions, pos):
            by_text[q] = by_text.get(q, False) or v
        pos = [by_text[q] for q in questions]
    return {"rel": sum(pos) / n_q, "chunks": len(chunks), "failed": failed, "first_rejected": first_rejected,
            "repeats": repeats, "repeats_accepted": repeats_accepted}


def extract_maque(path: str, cases: dict) -> dict:
    """grades.jsonl of a MAQuE run -> {case_id: compact record}; the latest ok record of a case wins (hbench.core)."""
    out: dict = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            cid = str(d.get("id"))
            if cid in out and out[cid]["ok"] and d.get("status") != "ok":
                continue
            if d.get("status") != "ok":
                out[cid] = {"ok": False}
                continue
            det = d["details"]
            iq, dm, ex, ts = det["info_quality"], det["dialog_manage"], det["experience"], det["task_success"]
            rd, cd = iq["relevance_detail"], iq["coverage_detail"]
            calls = d.get("calls") or []
            n_q = int(det["efficiency"]["question_num"])
            questions = [j.get("question") for j in rd.get("judgments") or []]
            if len(questions) != n_q:
                first = next((c for c in calls if str(c.get("purpose") or "").startswith("calc_relevance")), None)
                msgs = (first or {}).get("messages") or []
                questions = [q for _, q in QTEXT_RE.findall(msgs[1]["content"])] if len(msgs) > 1 else []
            strict = relevance_from_calls(calls, n_q, questions, lenient=False)
            lenient = relevance_from_calls(calls, n_q, questions, lenient=True)
            diag = str(ts["diagnosis"][-1]["diagnosis"])
            case = cases[cid]
            in_choices = diag in case["choices"]
            norm_hit = norm_text(diag) == norm_text(case["answer"])
            out[cid] = {
                "ok": True, "acc": 1.0 if ts["is_successful"] else 0.0, "cov": float(iq["coverage"]),
                "rel_stored": float(iq["relevance"]), "rel_strict": strict["rel"], "rel": lenient["rel"],
                "rel_chunks": strict["chunks"], "rel_failed": strict["failed"], "rel_failed_lenient": lenient["failed"],
                "rel_first_rej": strict["first_rejected"], "rel_t0_repeats": strict["repeats"],
                "rel_t0_repeats_accepted": strict["repeats_accepted"],
                "cov_units": int(cd.get("unit_num") or 0), "cov_judged": len(cd.get("judgments") or []),
                "adh": float(dm["adherence_score"]), "coh": float(dm["coherence_score"]),
                "cla": float(ex["clarity_score"]), "emp": float(ex["empathy_score"]), "nq": float(n_q),
                "tok": float(det["efficiency"]["token_cost"]), "events": len(d.get("events") or []),
                "diag_in": bool(in_choices), "acc_norm": 1.0 if norm_hit else 0.0,
            }
    return out


def extract_hb(path: str) -> dict:
    """grades.jsonl of a HealthBench run -> {example_id: {"ok", "s"}}."""
    out: dict = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            head = line[:400]
            m_id = re.search(r'"id": "([^"]+)"', head)
            m_st = re.search(r'"status": "([^"]+)"', head)
            m_sc = re.search(r'"score": (-?[0-9.eE+\-]+)', head)
            if m_id and m_st and (m_sc or m_st.group(1) != "ok") and head.index('"id"') < 5:
                eid, status, score = m_id.group(1), m_st.group(1), float(m_sc.group(1)) if m_sc else None
            else:   # unexpected layout: parse the whole (large) line
                d = json.loads(line)
                eid, status, score = str(d.get("id")), d.get("status"), d.get("score")
            if eid in out and out[eid]["ok"] and status != "ok":
                continue
            out[eid] = {"ok": status == "ok", "s": float(score) if status == "ok" else 0.0}
    return out


def graded_at(run_dir: str):
    """When the run's grading stage last finished (stages.jsonl), ISO local time; None if the file is missing."""
    p = os.path.join(run_dir, "stages.jsonl")
    last = None
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if d.get("stage") in ("all", "grade") and d.get("finished_at"):
                        last = d["finished_at"]
    return last


def cached(path: str, fn, use_cache: bool, *args) -> dict:
    st = os.stat(path)
    key = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:20]
    cpath = os.path.join(STATE, "cache", key + ".json")
    stamp = {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "version": EXTRACT_VERSION}
    if use_cache and os.path.exists(cpath):
        with open(cpath) as f:
            c = json.load(f)
        if c.get("stamp") == stamp:
            return c["cases"]
    cases = fn(path, *args)
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    tmp = cpath + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"stamp": stamp, "cases": cases}, f)
    os.replace(tmp, cpath)
    return cases


# ------------------------------------------------------------------------------------------------ run discovery
def run_dirs(row: dict, idx: int) -> dict:
    """Directories of the row's run number idx (0-2) per split; a split is present when its sealed summary exists."""
    seed = SEEDS[idx]
    if row["kind"] == "fixed":
        cand = {"mq_id": f"mq-id-row{row['row']}-s{seed}.A", "mq_x": f"mq-x-row{row['row']}-s{seed}.A",
                "hb_main": f"hb-main-row{row['row']}-s{seed}.A", "hb_hard": f"hb-hard-row{row['row']}-s{seed}.A"}
    else:
        tag, name = row["tags"][idx], row["name"]
        cand = {"mq_id": f"learn/r-maque-{name}-{tag}/mq-id-A/grade", "mq_x": f"learn/r-maque-{name}-{tag}/mq-x-A/grade",
                "hb_main": f"learn/r-hb-{name}-{tag}/hb-main/grade-A", "hb_main500": f"learn/r-hb-{name}-{tag}/hb-main500/grade-A",
                "hb_hard": f"learn/r-hb-{name}-{tag}/hb-hard/grade-A"}
    out = {}
    for split, rel in cand.items():
        d = os.path.join(TEST, rel)
        if os.path.exists(os.path.join(d, "summary.sealed.json")) and os.path.exists(os.path.join(d, "grades.jsonl")):
            out[split] = d
    return out


def load_everything(use_cache: bool, log) -> dict:
    ids = {"mq_id": read_ids(os.path.join(SPLIT, "maque_test.ids")), "mq_x": read_ids(os.path.join(SPLIT, "maque_test_xsource.ids")),
           "hb_main": read_ids(os.path.join(SPLIT, "healthbench_test_main.ids")), "hb_hard": read_ids(os.path.join(SPLIT, "healthbench_test_hard.ids")),
           "hb_m500": read_ids(MAIN500_IDS)}
    assert set(ids["hb_m500"]) <= set(ids["hb_main"]) and len(ids["hb_m500"]) == 500
    manifest = {}
    with open(os.path.join(SPLIT, "healthbench_manifest.jsonl")) as f:
        for line in f:
            m = json.loads(line)
            manifest[m["prompt_id"]] = m
    cases = {}
    with open(MAQUE_CASES) as f:
        for line in f:
            c = json.loads(line)
            choices = c["choices"]
            if isinstance(choices, str):
                choices = eval(choices, {"__builtins__": {}})  # the release stores the list as a Python literal
            cases[str(c["case_id"])] = {"choices": list(choices), "answer": c["answer"], "category": c["category"], "dataset": c["dataset"]}
    data = {"ids": ids, "manifest": manifest, "cases": cases, "rows": {}, "sources": []}
    for row in ROWS:
        runs = []
        for idx in range(3):
            dirs = run_dirs(row, idx)
            run = {"idx": idx, "seed": SEEDS[idx], "dirs": dirs, "splits": {}, "summary": {}}
            for split, d in dirs.items():
                gpath = os.path.join(d, "grades.jsonl")
                log(f"  {row['num']:>2} run {idx + 1} {split}: {os.path.relpath(d, TEST)}")
                with open(os.path.join(d, "summary.sealed.json")) as f:
                    run["summary"][split] = json.load(f)
                fn = extract_maque if split.startswith("mq") else extract_hb
                run["splits"][split] = cached(gpath, fn, use_cache, *((cases,) if split.startswith("mq") else ()))
                data["sources"].append((os.path.join(d, "summary.sealed.json"), sha256_file(os.path.join(d, "summary.sealed.json"))))
            runs.append(run)
        data["rows"][row["key"]] = runs
    return data


# ------------------------------------------------------------------------------------------------ matrices
def mq_matrix(run: dict, split: str, metric: str, id_list: list):
    """Per-case values of one run in id order; a case without an ok grade scores 0 (GOAL §2.6). None if no run."""
    recs = run["splits"].get(split)
    if recs is None:
        return None
    return np.array([float(recs[i][metric]) if i in recs and recs[i]["ok"] else 0.0 for i in id_list])


def hb_matrix(run: dict, which: str, id_list: list):
    """which: main (full Test-Main only), m500 (the 500 common cases, from a full or a reduced run), hard."""
    if which == "hard":
        recs = run["splits"].get("hb_hard")
    elif which == "main":
        recs = run["splits"].get("hb_main")
    else:
        recs = run["splits"].get("hb_main") or run["splits"].get("hb_main500")
    if recs is None:
        return None
    return np.array([recs[i]["s"] if i in recs and recs[i]["ok"] else 0.0 for i in id_list])


def stack(data: dict, key: str, endpoint: str):
    """(K, n) matrix of the row's runs on an endpoint, the list of run indices and the id list."""
    ids = data["ids"]
    if endpoint.startswith("id_"):
        id_list, get = ids["mq_id"], lambda r: mq_matrix(r, "mq_id", endpoint[3:], ids["mq_id"])
    elif endpoint.startswith("x_"):
        id_list, get = ids["mq_x"], lambda r: mq_matrix(r, "mq_x", endpoint[2:], ids["mq_x"])
    elif endpoint.startswith("pool_"):
        id_list = ids["mq_id"] + ids["mq_x"]

        def get(r, m=endpoint[5:]):
            a, b = mq_matrix(r, "mq_id", m, ids["mq_id"]), mq_matrix(r, "mq_x", m, ids["mq_x"])
            return None if a is None or b is None else np.concatenate([a, b])
    elif endpoint == "hb_main":
        id_list, get = ids["hb_main"], lambda r: hb_matrix(r, "main", ids["hb_main"])
    elif endpoint == "hb_m500":
        id_list, get = ids["hb_m500"], lambda r: hb_matrix(r, "m500", ids["hb_m500"])
    elif endpoint == "hb_hard":
        id_list, get = ids["hb_hard"], lambda r: hb_matrix(r, "hard", ids["hb_hard"])
    else:
        raise KeyError(endpoint)
    mats, idxs = [], []
    for run in data["rows"][key]:
        m = get(run)
        if m is not None:
            mats.append(m)
            idxs.append(run["idx"])
    return (np.vstack(mats) if mats else np.zeros((0, len(id_list)))), idxs, id_list


def run_score(vec: np.ndarray, endpoint: str) -> float:
    m = float(vec.mean())
    return min(1.0, max(0.0, m)) if endpoint.startswith("hb_") else m   # HealthBench: clipped mean (simple-evals)


def cell(data: dict, key: str, endpoint: str) -> dict:
    mat, idxs, _ = stack(data, key, endpoint)
    per_run = [run_score(mat[k], endpoint) for k in range(mat.shape[0])]
    return {"n_runs": len(per_run), "runs": idxs, "per_run": per_run,
            "mean": float(np.mean(per_run)) if per_run else None,
            "sd": float(np.std(per_run, ddof=1)) if len(per_run) > 1 else None}


def s_main(data: dict, key: str, variant: str) -> dict:
    """Post-stratified full-Main estimate (GOAL §2.2) per run: (sum_theta N_theta * mean_theta(Test-Main) + sum Hard) / 5000.
    variant full: theme means from the 1,000 Test-Main cases; m500: from the 500 Test-Main-500 cases."""
    ids, man = data["ids"], data["manifest"]
    n_theta: dict = {}
    for m in man.values():
        if not m["in_hard"]:
            n_theta[m["theme"]] = n_theta.get(m["theme"], 0) + 1
    assert sum(n_theta.values()) == 4000 and len(man) == 5000
    id_list = ids["hb_main"] if variant == "full" else ids["hb_m500"]
    themes = np.array([man[i]["theme"] for i in id_list])
    per_run, idxs = [], []
    for run in data["rows"][key]:
        a = hb_matrix(run, "main" if variant == "full" else "m500", id_list)
        h = hb_matrix(run, "hard", ids["hb_hard"])
        if a is None or h is None:
            continue
        total = float(h.sum()) + sum(n * float(a[themes == t].mean()) for t, n in n_theta.items())
        per_run.append(min(1.0, max(0.0, total / 5000)))
        idxs.append(run["idx"])
    return {"n_runs": len(per_run), "runs": idxs, "per_run": per_run, "variant": variant,
            "mean": float(np.mean(per_run)) if per_run else None,
            "sd": float(np.std(per_run, ddof=1)) if len(per_run) > 1 else None}


# ------------------------------------------------------------------------------------------------ statistics (GOAL §2.7)
def boot_ci(d: np.ndarray, rng, n_boot: int = B_BOOT, groups=None) -> tuple:
    """95% percentile interval of mean(d): cases resampled with replacement; with groups, whole groups are resampled."""
    n = len(d)
    means = []
    if groups is None:
        for start in range(0, n_boot, 1000):
            m = min(1000, n_boot - start)
            idx = rng.integers(0, n, size=(m, n))
            means.append(d[idx].mean(axis=1))
    else:
        labels = sorted(set(groups))
        g_index = {g: k for k, g in enumerate(labels)}
        gi = np.array([g_index[g] for g in groups])
        g_sum = np.bincount(gi, weights=d, minlength=len(labels))
        g_n = np.bincount(gi, minlength=len(labels)).astype(float)
        G = len(labels)
        for start in range(0, n_boot, 1000):
            m = min(1000, n_boot - start)
            idx = rng.integers(0, G, size=(m, G))
            means.append(g_sum[idx].sum(axis=1) / g_n[idx].sum(axis=1))
    means = np.concatenate(means)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_flip_p(d: np.ndarray, rng, n_perm: int = B_PERM) -> float:
    """Two-sided sign-flip permutation p of mean(d) = 0: (1 + #{|mean(eps d)| >= |mean(d)|}) / (1 + B)."""
    obs = abs(float(d.mean()))
    hits = 0
    for start in range(0, n_perm, 2000):
        m = min(2000, n_perm - start)
        eps = rng.integers(0, 2, size=(m, len(d)), dtype=np.int8) * 2 - 1
        hits += int(np.sum(np.abs((eps * d).mean(axis=1)) >= obs - 1e-12))
    return (1 + hits) / (1 + n_perm)


def holm(ps: list) -> list:
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def contrast(data: dict, a: str, b: str, endpoint: str, opts) -> dict | None:
    """Row a minus row b on an endpoint: per-case means over each row's runs, paired over cases (GOAL §2.7)."""
    ma, ia, id_list = stack(data, a, endpoint)
    mb, ib, _ = stack(data, b, endpoint)
    if not ia or not ib:
        return None
    d = ma.mean(axis=0) - mb.mean(axis=0)
    name = f"{a}-{b}:{endpoint}"
    out = {"a": a, "b": b, "endpoint": endpoint, "n_cases": int(len(d)), "runs_a": len(ia), "runs_b": len(ib),
           "mean_a": float(ma.mean()), "mean_b": float(mb.mean()), "delta": float(d.mean()),
           "sd_d": float(d.std(ddof=1)), "p": sign_flip_p(d, rng_for("paper_main", "perm", name), opts.n_perm)}
    out["ci"] = list(boot_ci(d, rng_for("paper_main", "boot", name), opts.n_boot))
    if endpoint.startswith("x_"):
        groups = [data["x_groups"][i] for i in id_list]
        out["ci_cluster"] = list(boot_ci(d, rng_for("paper_main", "cluster", name), opts.n_boot, groups))
    # each run of a against the run of b at the paired seed (learning rows: one iteration each; GOAL §2.7 asks the
    # three iterations to agree in sign before a claim about the method)
    paired = []
    for k, idx in enumerate(ia):
        if idx in ib:
            paired.append({"run": idx + 1, "delta": float((ma[k] - mb[ib.index(idx)]).mean())})
    out["per_run"] = paired
    signs = {math.copysign(1, p["delta"]) for p in paired if p["delta"] != 0}
    out["same_sign"] = len(paired) == 3 and len(signs) == 1
    return out


# ------------------------------------------------------------------------------------------------ pilot evidence (Am39)
def kendall_tau(x: list, y: list):
    conc = disc = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            s = (x[i] - x[j]) * (y[i] - y[j])
            conc += s > 0
            disc += s < 0
    pairs = len(x) * (len(x) - 1) // 2
    return (conc - disc) / pairs if pairs else None


def read_diag(path: str) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("status") == "ok":
                ts = d["details"]["task_success"]
                out[str(d["id"])] = {"diag": str(ts["diagnosis"][-1]["diagnosis"]), "ok": bool(ts["is_successful"])}
    return out


def pilot_evidence(cases: dict) -> dict:
    """Stack-A reader and grader against the official judges on the pilot outputs (the only official outputs there
    are; Am38, Am39). Reader: the three criteria GOAL §2.4 registered for gpt-oss-120b vs GPT-5, applied as Am39 says
    to the official pilot dialogues that gpt-oss-120b re-read. Grader: gpt-oss-120b vs GPT-4.1 on the same replies."""
    systems = {"Doctor-R1 (P1)": (os.path.join(PILOT, "mq-off-r1"), os.path.join(HPILOT, "d3", "mq-off-r1.oss")),
               "H0 (P2)": (os.path.join(PILOT, "hrsi-p2-mq-H0.off"), os.path.join(HPILOT, "p2", "maque", "reread-oss-H0")),
               "H1 (P2)": (os.path.join(PILOT, "hrsi-p2-mq-H1.off"), os.path.join(HPILOT, "p2", "maque", "reread-oss-H1"))}
    out = {"reader": {"systems": {}, "missing": []}, "sources": []}
    acc5, acco, agree_all, n_all, right_all = [], [], 0, 0, 0
    for name, (off, oss) in systems.items():
        po, pa = os.path.join(off, "grades.jsonl"), os.path.join(oss, "grades.jsonl")
        if not (os.path.exists(po) and os.path.exists(pa)):
            out["reader"]["missing"].append(name)
            continue
        g5, go = read_diag(po), read_diag(pa)
        common = sorted(set(g5) & set(go), key=int)
        same = sum(norm_text(g5[i]["diag"]) == norm_text(go[i]["diag"]) for i in common)
        same_exact = sum(g5[i]["diag"] == go[i]["diag"] for i in common)
        same_right = sum(g5[i]["ok"] == go[i]["ok"] for i in common)
        unmapped = sum(1 for i in common for r in (g5, go) if norm_text(r[i]["diag"]) not in {norm_text(c) for c in cases[i]["choices"]})
        a5, ao = sum(g5[i]["ok"] for i in common) / len(common), sum(go[i]["ok"] for i in common) / len(common)
        out["reader"]["systems"][name] = {"n": len(common), "option_agreement": same / len(common),
                                          "option_agreement_exact_string": same_exact / len(common),
                                          "same_correctness": same_right / len(common), "unmapped_answers": unmapped,
                                          "acc_gpt5": a5, "acc_gpt_oss": ao}
        acc5.append(a5); acco.append(ao); agree_all += same; n_all += len(common); right_all += same_right
        out["sources"] += [(po, sha256_file(po)), (pa, sha256_file(pa))]
    rd = out["reader"]
    if "H0 (P2)" in rd["systems"] and "H1 (P2)" in rd["systems"]:
        reads = {}
        for tag, idx in (("gpt5", 0), ("gpt_oss", 1)):
            h0, h1 = read_diag(os.path.join(systems["H0 (P2)"][idx], "grades.jsonl")), read_diag(os.path.join(systems["H1 (P2)"][idx], "grades.jsonl"))
            common = sorted(set(h0) & set(h1), key=int)
            d = np.array([float(h1[i]["ok"]) - float(h0[i]["ok"]) for i in common])
            reads[tag] = {"n": len(common), "delta": float(d.mean()), "ci": list(boot_ci(d, rng_for("paper_main", "pilot", "H1-H0", tag)))}
        rd["h1_minus_h0"] = reads
    if n_all:
        names = list(rd["systems"])
        pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                d5, do = 100 * (acc5[i] - acc5[j]), 100 * (acco[i] - acco[j])
                pairs.append({"pair": f"{names[i]} - {names[j]}", "gpt5": d5, "gpt_oss": do,
                              "counts": abs(d5) >= 3 - 1e-9, "same_sign": d5 * do > 0})
        counted = [p for p in pairs if p["counts"]]
        rd.update(n=n_all, option_agreement=agree_all / n_all, same_correctness=right_all / n_all,
                  n_systems=len(names), kendall_tau=kendall_tau(acc5, acco), pairs=pairs,
                  crit_agreement=agree_all / n_all >= 0.75, crit_tau=(kendall_tau(acc5, acco) or 0) >= 0.6,
                  crit_sign=all(p["same_sign"] for p in counted), n_pairs_counted=len(counted))
        rd["all_hold"] = bool(rd["crit_agreement"] and rd["crit_tau"] and rd["crit_sign"])
        rd["verdict"] = ("stack-A MAQuE accuracy is a primary endpoint as registered" if rd["all_hold"] else
                         "stack-A MAQuE accuracy is exploratory: no confirmatory (Holm-family) claim rests on it (Am39)")
    # HealthBench grader: the P1 Doctor-R1 replies graded by GPT-4.1 (pilot) and by gpt-oss-120b (D3 arm 'official')
    p41, pa = os.path.join(PILOT, "hb-r1.gpt41", "grades.jsonl"), os.path.join(HPILOT, "d3", "hb-r1-off.A", "grades.jsonl")
    if os.path.exists(p41) and os.path.exists(pa):
        def load(p):
            res = {}
            with open(p) as f:
                for line in f:
                    d = json.loads(line)
                    if d.get("status") == "ok":
                        res[str(d["id"])] = (float(d["score"]), d.get("completion_id"))
            return res
        a, b = load(p41), load(pa)
        common = sorted(set(a) & set(b))
        same_reply = [i for i in common if a[i][1] == b[i][1]]
        x, y = np.array([a[i][0] for i in same_reply]), np.array([b[i][0] for i in same_reply])
        out["grader"] = {"n_common": len(common), "n_same_reply": len(same_reply),
                         "pearson": float(np.corrcoef(x, y)[0, 1]) if len(same_reply) > 2 else None,
                         "mean_gpt41": float(x.mean()) if len(x) else None, "mean_gpt_oss": float(y.mean()) if len(y) else None}
        out["sources"] += [(p41, sha256_file(p41)), (pa, sha256_file(pa))]
    for name, rel in (("d7", "d7.json"), ("d3_maque", os.path.join("d3", "d3_maque.json")), ("d3_healthbench", os.path.join("d3", "d3_healthbench.json"))):
        p = os.path.join(HPILOT, rel)
        if os.path.exists(p):
            with open(p) as f:
                out[name] = json.load(f)
            out["sources"].append((p, sha256_file(p)))
    return out


# ------------------------------------------------------------------------------------------------ analysis
ENDPOINTS_T1 = ["hb_main", "hb_m500", "hb_hard", "id_acc", "id_cov", "id_rel", "id_adh", "id_coh", "id_cla", "id_emp", "id_nq", "x_acc", "x_cov"]
ENDPOINTS_KEY = ["hb_main", "hb_m500", "hb_hard", "id_acc", "id_cov", "x_acc", "x_cov", "pool_acc"]
EP_NAME = {"hb_main": "Main", "hb_m500": "MainC", "hb_hard": "Hard", "id_acc": "Acc", "id_cov": "Cov", "id_rel": "Rel", "id_adh": "Adh",
           "id_coh": "Coh", "id_cla": "Cla", "id_emp": "Emp", "id_nq": "Q", "x_acc": "XAcc", "x_cov": "XCov", "pool_acc": "Pool",
           "pool_cov": "PoolCov", "id_rel_stored": "RelStored", "x_rel": "XRel"}


def analyse(data: dict, opts, log) -> dict:
    res = {"cells": {}, "smain": {}, "vs_row1": {}, "integrity": {}, "checks": []}
    # groups of Test-X cases with the same answer and candidate set (GOAL §2.7 cluster bootstrap)
    groups: dict = {}
    for i in data["ids"]["mq_x"]:
        c = data["cases"][i]
        groups[i] = hashlib.sha1((c["answer"] + "|" + "|".join(sorted(c["choices"]))).encode()).hexdigest()[:12]
    data["x_groups"] = groups
    sizes: dict = {}
    for g in groups.values():
        sizes[g] = sizes.get(g, 0) + 1
    res["test_x_groups"] = {"groups_with_2plus": sum(1 for v in sizes.values() if v > 1),
                            "cases_in_them": sum(v for v in sizes.values() if v > 1), "n_groups": len(sizes)}
    # cells
    for row in ROWS:
        k = row["key"]
        res["cells"][k] = {ep: cell(data, k, ep) for ep in ENDPOINTS_T1 + ["pool_acc", "pool_cov", "id_rel_stored", "x_rel", "x_rel_stored",
                                                                           "id_acc_norm", "x_acc_norm", "id_tok", "x_nq"]}
        res["smain"][k] = {"full": s_main(data, k, "full"), "m500": s_main(data, k, "m500")}
    # row 9 = row 1 (Am37)
    with open(IDENTICAL) as f:
        ident = json.load(f)
    rsi = [r for r in ident["runs"] if r["method"] == "rsi"]
    ok = len(rsi) == 6 and all(r["identical_to_h0"] and r["stands_in"]["row"] == 1 and r["stands_in"]["test_seed"] == {v: k for k, v in RUN_SEED.items()}[r["seed"]] for r in rsi)
    stand = all(os.path.exists(os.path.join(p, "summary.sealed.json")) for r in rsi for p in r["stands_in"]["stack_A_runs"])
    res["row9"] = {"identical_to_row1": bool(ok), "stand_in_runs_sealed": bool(stand), "n_rsi_runs": len(rsi),
                   "other_learning_runs_identical_to_h0": [os.path.basename(r["run"]) for r in ident["runs"] if r["method"] != "rsi" and r["identical_to_h0"]],
                   "source": IDENTICAL, "sha256": sha256_file(IDENTICAL)}
    if not ok:
        raise SystemExit("identical_systems.json: a harness-RSI run is not identical to H_0; row 9 needs its own test runs")
    # differences to row 1
    log("contrasts against row 1 ...")
    for row in ROWS[1:]:
        k = row["key"]
        res["vs_row1"][k] = {}
        for ep in dict.fromkeys(ENDPOINTS_T1 + ENDPOINTS_KEY + ["pool_cov", "id_rel_stored"]):
            c = contrast(data, k, "One", ep, opts)
            if c is not None:
                res["vs_row1"][k][ep] = c
    # exploratory Holm over every comparison marked in Table 1
    fam = [(k, ep) for k in res["vs_row1"] for ep in ENDPOINTS_T1 if ep in res["vs_row1"][k]]
    for (k, ep), p in zip(fam, holm([res["vs_row1"][k][ep]["p"] for k, ep in fam])):
        res["vs_row1"][k][ep]["p_holm_table1"] = p
    res["table1_family_size"] = len(fam)
    fam2 = [(k, ep) for k in res["vs_row1"] for ep in ENDPOINTS_KEY if ep in res["vs_row1"][k]]
    for (k, ep), p in zip(fam2, holm([res["vs_row1"][k][ep]["p"] for k, ep in fam2])):
        res["vs_row1"][k][ep]["p_holm_key"] = p
    res["key_family_size"] = len(fam2)
    # A mark in Table 1 / a star in the appendix table needs the Holm-adjusted p below 0.05 and, for rows 5-8 (their runs
    # are learning iterations or retrieval test seeds), all three runs on the same side of row 1 at the paired seed
    # (GOAL §2.7: no claim about a method from iterations that disagree); so a cell with fewer than three runs of
    # such a row carries no mark. Rows 2-3 are fixed systems: the case-level test alone decides.
    for k, d in res["vs_row1"].items():
        for c in d.values():
            c["sign_ok"] = bool(ROW[k]["kind"] != "learn" or c["same_sign"])
            c["mark_table1"] = bool(c.get("p_holm_table1", 1.0) < 0.05 and c["sign_ok"])
            c["mark_key"] = bool(c.get("p_holm_key", 1.0) < 0.05 and c["sign_ok"])
    # the registered primary family: harness RSI (= row 1) minus Qwen3-8B, hand-written, GEPA, Doctor-R1 on two endpoints
    log("primary contrasts ...")
    prim = {}
    for other in ("Two", "Gepa", "Three"):
        hb_ep = "hb_m500" if other == "Gepa" else "hb_main"   # GEPA has the full Test-Main for one iteration only
        prim[other] = {"hb": contrast(data, "One", other, hb_ep, opts), "mq": contrast(data, "One", other, "id_acc", opts)}
        prim[other]["hb"]["set"] = "Test-Main-500 (common cases)" if other == "Gepa" else "Test-Main"
    if "hb_main" in res["vs_row1"]["Gepa"]:
        prim["Gepa"]["hb_full_one_iteration"] = contrast(data, "One", "Gepa", "hb_main", opts)
    ps = [1.0, 1.0] + [prim[o][e]["p"] for o in ("Two", "Gepa", "Three") for e in ("hb", "mq")]
    adj = holm(ps)
    it = iter(adj[2:])
    for o in ("Two", "Gepa", "Three"):
        for e in ("hb", "mq"):
            prim[o][e]["p_holm"] = next(it)
    for e in ("hb", "mq"):
        c = prim["Three"][e]
        c["non_inferior"] = 100 * c["ci"][0] > -MARGIN[e]
    gamma = {"hb": contrast(data, "Three", "Two", "hb_main", opts), "mq": contrast(data, "Three", "Two", "id_acc", opts)}
    for e in ("hb", "mq"):
        gamma[e]["within_margin"] = -MARGIN[e] < 100 * gamma[e]["ci"][0] and 100 * gamma[e]["ci"][1] < MARGIN[e]
    res["primary"] = {"contrasts": prim, "gamma": gamma, "holm_family": 8,
                      "degenerate": "harness RSI minus Qwen3-8B is 0 by identity on both endpoints (Am37), p = 1"}
    res["framing"] = {"S3_gamma_within_margins_both": bool(gamma["hb"]["within_margin"] and gamma["mq"]["within_margin"]),
                      "S3_by_supplementary_rule": True}
    # subgroups (descriptive, GOAL §2.2): psychiatry and answers also seen in the training split
    train_answers = {data["cases"][i]["answer"] for i in read_ids(os.path.join(SPLIT, "maque_train.ids"))}
    psy = set(read_ids(os.path.join(SPLIT, "maque_test_psychiatric.ids"))) | set(read_ids(os.path.join(SPLIT, "maque_test_xsource_psychiatric.ids")))
    sub = {}
    for row in ROWS:
        k = row["key"]
        entry = {}
        for split, name in (("mq_id", "id"), ("mq_x", "x")):
            id_list = data["ids"][split]
            mats = [m for m in (mq_matrix(r, split, "acc", id_list) for r in data["rows"][k]) if m is not None]
            cov = [m for m in (mq_matrix(r, split, "cov", id_list) for r in data["rows"][k]) if m is not None]
            if not mats:
                continue
            acc, cv = np.vstack(mats).mean(axis=0), np.vstack(cov).mean(axis=0)
            seen = np.array([data["cases"][i]["answer"] in train_answers for i in id_list])
            ps_mask = np.array([i in psy for i in id_list])
            entry[name] = {"n_seen": int(seen.sum()), "acc_seen": float(acc[seen].mean()), "acc_unseen": float(acc[~seen].mean()),
                           "cov_seen": float(cv[seen].mean()), "cov_unseen": float(cv[~seen].mean()),
                           "n_psychiatry": int(ps_mask.sum()), "acc_psychiatry": float(acc[ps_mask].mean()), "cov_psychiatry": float(cv[ps_mask].mean())}
        sub[k] = entry
    res["subgroups"] = sub
    # integrity per run
    for row in ROWS:
        k = row["key"]
        runs = []
        for run in data["rows"][k]:
            entry = {"run": run["idx"] + 1, "splits": {}}
            for split, recs in run["splits"].items():
                s = run["summary"][split]
                id_list = data["ids"]["hb_m500" if split == "hb_main500" else split]
                missing = [i for i in id_list if i not in recs or not recs[i]["ok"]]
                e = {"dir": os.path.relpath(run["dirs"][split], TEST), "graded_at": graded_at(run["dirs"][split]),
                     "n_selected": len(id_list), "n_summary": s.get("n_selected"),
                     "graded_ok": sum(1 for i in id_list if i in recs and recs[i]["ok"]), "missing_scored_0": len(missing),
                     "generate_failed": (s.get("generate") or {}).get("failed"), "failure_reasons": (s.get("generate") or {}).get("failure_reasons")}
                if split.startswith("mq"):
                    okr = [recs[i] for i in id_list if i in recs and recs[i]["ok"]]
                    chunks, failed = sum(r["rel_chunks"] for r in okr), sum(r["rel_failed"] for r in okr)
                    first_rej = sum(r["rel_first_rej"] for r in okr)
                    mine = {m: float(np.mean([r[m] for r in okr])) for m in ("acc", "cov", "rel_stored", "rel_strict", "rel", "adh", "coh", "cla", "emp", "nq")}
                    sc = s["scores"]
                    theirs = {"acc": sc["task_success"]["accuracy"], "cov": sc["info_quality"]["coverage"], "rel_stored": sc["info_quality"]["relevance"],
                              "adh": sc["dialog_manage"]["adherence"], "coh": sc["dialog_manage"]["coherence"], "cla": sc["experience"]["clarity"],
                              "emp": sc["experience"]["empathy"], "nq": sc["efficiency"]["question_num"]}
                    worst = max(abs(mine[m] - theirs[m]) for m in theirs)
                    strict_dev = max((abs(r["rel_strict"] - r["rel_stored"]) for r in okr), default=0.0)
                    e.update(truncated_at_10=(s.get("generate") or {}).get("truncated"), parse_events=(s.get("grade") or {}).get("maque_parse_errors"),
                             rel_chunks=chunks, rel_chunks_failed=failed, rel_chunks_failed_share=failed / chunks if chunks else None,
                             rel_first_attempt_rejected_share=first_rej / chunks if chunks else None,
                             rel_t0_repeats=sum(r["rel_t0_repeats"] for r in okr),
                             rel_t0_repeats_accepted=sum(r["rel_t0_repeats_accepted"] for r in okr),
                             rel_chunks_failed_after_reparse=sum(r["rel_failed_lenient"] for r in okr),
                             cases_with_failed_rel_chunk=sum(1 for r in okr if r["rel_failed"]),
                             coverage_units_unjudged=sum(r["cov_units"] - r["cov_judged"] for r in okr),
                             dimension_scores_zero=sum(1 for r in okr for m in ("adh", "coh", "cla", "emp") if r[m] == 0),
                             reader_answer_not_a_candidate=sum(1 for r in okr if not r["diag_in"]),
                             reader_flips_if_normalized=sum(1 for r in okr if r["acc_norm"] != r["acc"]),
                             rel_stored=mine["rel_stored"], rel_reparsed=mine["rel"],
                             max_abs_dev_from_sealed_summary=worst, max_abs_dev_strict_reparse_vs_stored=strict_dev)
                    res["checks"].append({"what": f"{e['dir']}: per-case means = sealed summary", "ok": worst < 1e-3, "dev": worst})
                    res["checks"].append({"what": f"{e['dir']}: strict re-parse reproduces stored relevance", "ok": strict_dev < 1e-9, "dev": strict_dev})
                else:
                    mine = float(np.mean([recs[i]["s"] for i in id_list if i in recs and recs[i]["ok"]]))
                    dev = abs(min(1.0, max(0.0, mine)) - s["score"])
                    e.update(score_sealed_summary=s["score"], score_all_cases=run_score(np.array([recs[i]["s"] if i in recs and recs[i]["ok"] else 0.0 for i in id_list]), "hb_"),
                             finish_length=((s.get("generate") or {}).get("finish_reasons") or {}).get("length"),
                             mean_response_chars=(s.get("generate") or {}).get("mean_response_chars"), max_abs_dev_from_sealed_summary=dev)
                    res["checks"].append({"what": f"{e['dir']}: mean over graded examples = sealed summary", "ok": dev < 1e-9, "dev": dev})
                e["ids_match_split"] = set(recs) <= set(id_list) and (s.get("n_selected") == len(id_list))
                res["checks"].append({"what": f"{e['dir']}: case ids are the frozen split's", "ok": bool(e["ids_match_split"]), "dev": None})
                entry["splits"][split] = e
            runs.append(entry)
        res["integrity"][k] = runs
    # the relevance judge's format failures by the day the run was graded (they follow the day, not the system)
    days: dict = {}
    for k, runs in res["integrity"].items():
        for r in runs:
            for split, e in r["splits"].items():
                if split.startswith("mq") and e.get("graded_at"):
                    days.setdefault(e["graded_at"][:10], []).append((k, e))
    all_mq = [e for v in days.values() for _, e in v]
    rep_n, rep_ok = sum(e["rel_t0_repeats"] for e in all_mq), sum(e["rel_t0_repeats_accepted"] for e in all_mq)
    res["judge_determinism"] = {"t0_repeats_of_a_rejected_request": rep_n, "accepted_on_repeat": rep_ok,
                                "share": rep_ok / rep_n if rep_n else None,
                                "note": "identical request, temperature 0, same run; the first reply was rejected by MAQuE's parser, the repeat was accepted"}
    res["relevance_by_day"] = []
    for day in sorted(days):
        es = [e for _, e in days[day]]
        first = [e["rel_first_attempt_rejected_share"] for e in es]
        fail = [e["rel_chunks_failed_share"] for e in es]
        gap = [e["rel_reparsed"] - e["rel_stored"] for e in es]
        res["relevance_by_day"].append({"day": day, "n_runs": len(es), "rows": sorted({ROW[k]["num"] for k, _ in days[day]}, key=int),
                                        "first_rejected": [min(first), max(first)], "chunks_failed": [min(fail), max(fail)],
                                        "reparsed_minus_stored": [min(gap), max(gap)]})
    return res


# ------------------------------------------------------------------------------------------------ LaTeX
def pts(x: float, nd: int = 1, signed: bool = False) -> str:
    v = 100 * x
    s = f"{abs(v):.{nd}f}"
    if float(s) == 0:
        return s
    return ("\\ensuremath{-}" if v < 0 else ("+" if signed else "")) + s


def raw(x: float, nd: int = 2, signed: bool = False) -> str:
    s = f"{abs(x):.{nd}f}"
    if float(s) == 0:
        return s
    return ("\\ensuremath{-}" if x < 0 else ("+" if signed else "")) + s


def pv(p: float) -> str:
    return "$<$0.001" if p < 0.0005 else f"{p:.3f}"


def ci_txt(c: dict, scale=pts) -> str:
    return f"[{scale(c['ci'][0])}, {scale(c['ci'][1])}]"


def header(res: dict, what: str) -> list:
    lines = [f"% GENERATED by hrsi/paper_main.py (make main) at {res['written_at']}; do not edit by hand. {what}",
             "% Sources: summary.sealed.json and grades.jsonl of the stack-A test runs under",
             f"%   {TEST} (per-run sha256 of the sealed summaries in {os.path.join(STATE, 'main_table.json')});",
             f"%   row 9 = row 1: {IDENTICAL} (sha256 {res['row9']['sha256'][:16]}), Am37.",
             f"% Statistics: GOAL §2.7 (per-case run means, paired bootstrap B = {res['n_boot']:,}, sign-flip permutation B = {res['n_perm']:,}, fixed seeds).",
             f"% Runs present: " + "; ".join(f"row {ROW[k]['num']} MAQuE-ID {res['cells'][k]['id_acc']['n_runs']}, Test-X {res['cells'][k]['x_acc']['n_runs']}, "
                                            f"HB Main {res['cells'][k]['hb_main']['n_runs']}, Main-500 {res['cells'][k]['hb_m500']['n_runs']}, Hard {res['cells'][k]['hb_hard']['n_runs']}" for k in ROW)]
    return lines


def marks(values: dict, nd: int, scale: float = 100.0) -> dict:
    """Best / second best by the displayed value (ties share the mark)."""
    shown = {k: round(scale * v, nd) for k, v in values.items() if v is not None}
    uniq = sorted(set(shown.values()), reverse=True)
    out = {}
    for k, v in shown.items():
        out[k] = "first" if v == uniq[0] else ("second" if len(uniq) > 1 and v == uniq[1] else None)
    return out


def write_main_table(res: dict, path: str) -> None:
    cols = [("hb_main", 1, True), ("hb_m500", 1, True), ("hb_hard", 1, True), ("smain", 1, False), ("id_acc", 1, True), ("id_cov", 1, True),
            ("id_rel", 1, False), ("id_adh", 1, False), ("id_coh", 1, False), ("id_cla", 1, False), ("id_emp", 1, False), ("id_nq", 2, False),
            ("x_acc", 1, True), ("x_cov", 1, True)]
    reduced = {k for k in ROW if res["cells"][k]["hb_main"]["n_runs"] < res["cells"][k]["hb_m500"]["n_runs"]}

    def value(k, ep):
        if ep == "smain":
            return res["smain"][k]["m500" if k in reduced else "full"]
        return res["cells"][k][ep]
    best = {}
    for ep, nd, _ in cols:
        if ep == "id_nq":
            continue
        vals = {k: value(k, ep)["mean"] for k in ROW}
        if ep == "hb_main":   # single-iteration cells are shown but not ranked against three-run means
            vals = {k: v for k, v in vals.items() if v is not None}
        best[ep] = marks(vals, nd)
    n_fam = res["table1_family_size"]

    def fmt(k, ep, nd, with_sd):
        c = value(k, ep)
        if c["mean"] is None:
            return "--"
        scale = 1.0 if ep == "id_nq" else 100.0
        s = f"{scale * c['mean']:.{nd}f}"
        mark = (best.get(ep) or {}).get(k)
        if mark:
            s = f"\\hl{mark}{{{s}}}"
        if with_sd and c["sd"] is not None:
            s += f"$_{{\\pm{scale * c['sd']:.{nd}f}}}$"
        sup = ""
        if ep == "hb_main" and k in reduced:
            sup += "1"
        if ep == "smain" and k in reduced:
            sup += "\\dagger"
        t = res["vs_row1"].get(k, {}).get(ep)
        if t is not None and t.get("mark_table1"):
            sup += "\\vartriangle" if t["delta"] > 0 else "\\triangledown"
        return s + (f"$^{{{sup}}}$" if sup else "")

    def runs_txt(k):
        c = res["cells"][k]
        mq = c["id_acc"]["n_runs"] if c["id_acc"]["n_runs"] == c["x_acc"]["n_runs"] else f"{c['id_acc']['n_runs']}({c['x_acc']['n_runs']})"
        return f"{mq}/{c['hb_hard']['n_runs']}"
    mq_split = [k for k in ROW if res["cells"][k]["id_acc"]["n_runs"] != res["cells"][k]["x_acc"]["n_runs"]]
    r1 = res["cells"]["One"]
    lines = header(res, "Table 1 (GOAL §4.3 rows 1-10).")
    lines += [
        "% Rows 4 (Doctor-R1 at temperature 0) and 14 (other bases) have no test run and are in no schedule; rows 11-12 need the paused API (Am38);",
        "% row 13 = row 3: D3 chose the official prompt for Doctor-R1 on both benchmarks (runs/hrsi/pilot/d3/d3_*.json) and every harness froze at H_0.",
        "\\begin{table*}[t]",
        "    \\caption{Main results on stack \\stackA{} (scores $\\times100$; mean$_{\\pm\\text{SD}}$ over the runs, Runs: MAQuE / HealthBench, no SD for a single run). HealthBench: Test-Main, the 500 Test-Main cases every row was run on (M-500), "
        "Test-Hard and the full-Main estimate $\\sMain$. MAQuE Test-ID: accuracy, coverage, relevance, adherence, coherence, clarity, empathy, questions asked (\\#Q); Test-X: accuracy, coverage. ER: experience retrieval. "
        "\\hlfirst{Best} and \\hlsecond{second best} per column. "
        f"$^{{\\vartriangle}}$/$^{{\\triangledown}}$: above / below row 1, Holm-adjusted $p<0.05$ over the {n_fam} comparisons of this table (exploratory; Appendix~\\ref{{app:main_stats}}). "
        "$^{1}$First iteration only. $^{\\dagger}$From M-500. Rows 4, 11--12 and 14 were not run; row 13 is row 3.}",
        "    \\label{tab:main_results}",
        "    \\renewcommand{\\arraystretch}{1.0}",
        "    \\centering \\scriptsize \\setlength{\\tabcolsep}{0.8pt}",
        "    \\begin{tabular}{rlc|cccc|cccccccc|cc}",
        "        \\toprule",
        "        & \\multirow{2}{*}{\\textbf{Method}} & \\multirow{2}{*}{\\textbf{Runs}} & \\multicolumn{4}{c|}{\\textbf{HealthBench}} & \\multicolumn{8}{c|}{\\textbf{MAQuE Test-ID}} & \\multicolumn{2}{c}{\\textbf{Test-X}} \\\\",
        "        & & & Main & M-500 & Hard & $\\sMain$ & Acc. & Cov. & Rel. & Adh. & Coh. & Cla. & Emp. & \\#Q & Acc. & Cov. \\\\",
    ]
    for title, keys in GROUPS:
        lines += ["        \\midrule", f"        % {title}"]
        for k in keys:
            cells = " & ".join(fmt(k, ep, nd, sd) for ep, nd, sd in cols)
            lines.append(f"        {ROW[k]['num']} & {SHORT[k]} & {runs_txt(k)} & {cells} \\\\")
    lines += ["        \\midrule",
              "        9--10 & \\method{} (ours) & " + runs_txt("One") + " & \\multicolumn{14}{c}{= row 1: identical system, no edit accepted in any of the six iterations (Section~\\ref{sec:rsi_failure})} \\\\",
              "        \\bottomrule", "    \\end{tabular}"]
    if mq_split:
        lines.append("    % MAQuE runs differ between Test-ID and Test-X for rows " + ", ".join(ROW[k]["num"] for k in mq_split) + " (shown as ID(X) in the Runs column).")
    lines.append("\\end{table*}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    del r1


def write_contrasts(res: dict, path: str) -> None:
    prim, gamma = res["primary"]["contrasts"], res["primary"]["gamma"]
    rd = (res.get("pilot") or {}).get("reader") or {}
    expl = rd.get("all_hold") is False

    def row(name, c_hb, c_mq, mark=""):
        return (f"        {name}{mark} & {pts(c_hb['delta'], signed=True)} {ci_txt(c_hb)} & {pv(c_hb['p_holm'])} & "
                f"{pts(c_mq['delta'], signed=True)} {ci_txt(c_mq)} & {pv(c_mq['p_holm'])} \\\\")
    yn = lambda b: "yes" if b else "no"
    lines = header(res, "Table 3: registered primary contrasts (GOAL §2.7), non-inferiority, Gamma (GOAL §4.9).")
    lines += [
        "% HarnessRSI is the row-1 system (Am37), so 'HarnessRSI minus X' is row 1 minus X; the Qwen3-8B cells are 0 by identity (p = 1 in the Holm family of 8).",
        "% GEPA on HealthBench: iterations 2-3 were run on Test-Main-500 only, so the paired test uses those 500 cases for all three iterations and for row 1.",
        "\\begin{table}[t]",
        "    \\caption{Primary contrasts on stack \\stackA{} (points): \\method{}, which is the row-1 system, minus each system; 95\\% paired bootstrap interval, Holm-adjusted $p$ over the 8 tests. "
        "$^{\\ast}$Zero by identity. $^{\\dagger}$On M-500. NI: non-inferior to Doctor-R1 (margins 2.0 and 4.0). $\\Gamma$: Doctor-R1 minus hand-written, within the margin if its interval lies inside it."
        + (" MAQuE accuracy is exploratory (Am39)." if expl else "") + "}",
        "    \\label{tab:contrasts}",
        "    \\renewcommand{\\arraystretch}{1.0}",
        "    \\centering \\scriptsize \\setlength{\\tabcolsep}{2.0pt}",
        "    \\begin{tabular}{lcc|cc}",
        "        \\toprule",
        "        \\multirow{2}{*}{\\textbf{\\method{} $-$}} & \\multicolumn{2}{c|}{\\textbf{HB Test-Main}} & \\multicolumn{2}{c}{\\textbf{MAQuE Acc.}} \\\\",
        "        & $\\Delta$ [CI] & $p$ & $\\Delta$ [CI] & $p$ \\\\",
        "        \\midrule",
        "        Qwen3-8B & 0$^{\\ast}$ & 1 & 0$^{\\ast}$ & 1 \\\\",
        row("Hand-written", prim["Two"]["hb"], prim["Two"]["mq"]),
        row("GEPA", prim["Gepa"]["hb"], prim["Gepa"]["mq"]).replace("GEPA &", "GEPA$^{\\dagger}$ &"),
        row("Doctor-R1", prim["Three"]["hb"], prim["Three"]["mq"]),
        f"        \\quad NI? & \\multicolumn{{2}}{{c|}}{{{yn(prim['Three']['hb']['non_inferior'])}}} & \\multicolumn{{2}}{{c}}{{{yn(prim['Three']['mq']['non_inferior'])}}} \\\\",
        "        \\midrule",
        f"        $\\Gamma$ & {pts(gamma['hb']['delta'], signed=True)} {ci_txt(gamma['hb'])} & -- & {pts(gamma['mq']['delta'], signed=True)} {ci_txt(gamma['mq'])} & -- \\\\",
        f"        Within margin? & \\multicolumn{{2}}{{c|}}{{{yn(gamma['hb']['within_margin'])}}} & \\multicolumn{{2}}{{c}}{{{yn(gamma['mq']['within_margin'])}}} \\\\",
        "        \\bottomrule",
        "    \\end{tabular}",
        "\\end{table}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_vs_row1(res: dict, path: str) -> None:
    """Appendix: one column per row 2-8, one line per endpoint: difference to row 1 with its interval."""
    eps = [("hb_main", "HB Test-Main"), ("hb_m500", "HB M-500"), ("hb_hard", "HB Test-Hard"), ("id_acc", "Test-ID accuracy"), ("id_cov", "Test-ID coverage"),
           ("x_acc", "Test-X accuracy"), ("x_cov", "Test-X coverage"), ("pool_acc", "Pooled accuracy")]
    keys = [r["key"] for r in ROWS[1:]]
    lines = header(res, "Appendix: every row minus row 1 (exploratory).")
    lines += [
        "\\begin{table*}[t]",
        f"    \\caption{{Differences to row 1 (Qwen3-8B with the official prompt, which is also \\method{{}}) on stack \\stackA{{}}, in points, with 95\\% paired bootstrap intervals over cases ($B={res['n_boot']:,}$); "
        f"per-case means over each row's runs. $^{{\\ast}}$: $p<0.05$ after Holm adjustment over the {res['key_family_size']} comparisons of this table (two-sided sign-flip permutation, $B={res['n_perm']:,}$) and, for rows 5--8, "
        "all three runs on the same side of row 1 at the paired seed; all exploratory. HB Test-Main: the full set (GEPA: first iteration only); M-500: the 500 Test-Main cases every row was run on; "
        "pooled: Test-ID and Test-X together (917 cases). Last lines: whether the three runs agree in sign (n/a with fewer than three runs).}",
        "    \\label{tab:main_vs_row1}",
        "    \\renewcommand{\\arraystretch}{1.0}",
        "    \\centering \\scriptsize \\setlength{\\tabcolsep}{2.5pt}",
        "    \\begin{tabular}{l" + "c" * len(keys) + "}",
        "        \\toprule",
        "        \\textbf{Row $-$ row 1} & " + " & ".join(f"\\textbf{{{ROW[k]['num']} {SHORT[k].replace(chr(92) + ' ', '').strip()}}}" for k in keys) + " \\\\",
        "        \\midrule",
    ]
    for ep, name in eps:
        cells = []
        for k in keys:
            c = res["vs_row1"][k].get(ep)
            if c is None:
                cells.append("--")
                continue
            star = "$^{\\ast}$" if c.get("mark_key") else ""
            cells.append(f"{pts(c['delta'], signed=True)}{star} {ci_txt(c)}")
        lines.append(f"        {name} & " + " & ".join(cells) + " \\\\")
    lines.append("        \\midrule")
    for ep, name in (("hb_m500", "Same sign, HB M-500"), ("id_acc", "Same sign, Test-ID accuracy"), ("id_cov", "Same sign, Test-ID coverage")):
        cells = []
        for k in keys:
            c = res["vs_row1"][k].get(ep)
            cells.append("n/a" if c is None or len(c["per_run"]) < 3 else ("yes" if c["same_sign"] else "no"))
        lines.append(f"        {name} & " + " & ".join(cells) + " \\\\")
    lines += ["        \\bottomrule", "    \\end{tabular}", "\\end{table*}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_per_iteration(res: dict, path: str) -> None:
    eps = (("id_acc", "ID Acc."), ("id_cov", "ID Cov."), ("x_acc", "X Acc."), ("x_cov", "X Cov."), ("hb_m500", "HB M-500"), ("hb_hard", "HB Hard"))
    lines = header(res, "Appendix: every run of every row (GOAL §2.7: per-iteration values and their spread).")
    lines += [
        "\\begin{table*}[t]",
        "    \\caption{Per-run results on stack \\stackA{} (scores $\\times100$): MAQuE accuracy and coverage on Test-ID and Test-X, HealthBench on the 500 common Test-Main cases (M-500) and on Test-Hard. "
        "Runs 1--3 are test seeds 1--3; for rows 7--8 and \\method{} they are the iterations from seeds 6221, 1731 and 9083. In parentheses: paired difference to row 1 at the same seed. "
        "Every \\method{} iteration ran three rounds and accepted 0 of 12 proposals, so its values are row 1's at the paired seed (identical system).}",
        "    \\label{tab:per_iteration}",
        "    \\renewcommand{\\arraystretch}{1.0}",
        "    \\centering \\scriptsize \\setlength{\\tabcolsep}{4pt}",
        "    \\begin{tabular}{ll" + "c" * len(eps) + "}",
        "        \\toprule",
        "        \\textbf{Row} & \\textbf{Run} & " + " & ".join(f"\\textbf{{{n}}}" for _, n in eps) + " \\\\",
        "        \\midrule",
    ]
    for row in ROWS:
        k = row["key"]
        label = f"{row['num']} {SHORT[k].replace(chr(92) + ' ', '').strip()}" + (" ($=$ \\method{})" if k == "One" else "")
        first = True
        for idx in range(3):
            cells = []
            for ep, _ in eps:
                c = res["cells"][k][ep]
                if idx not in c["runs"]:
                    cells.append("--")
                    continue
                v = c["per_run"][c["runs"].index(idx)]
                txt = f"{100 * v:.1f}"
                t = res["vs_row1"].get(k, {}).get(ep)
                if t is not None:
                    pr = [q for q in t["per_run"] if q["run"] == idx + 1]
                    if pr:
                        txt += f" ({pts(pr[0]['delta'], signed=True)})"
                cells.append(txt)
            if all(x == "--" for x in cells):
                continue
            lines.append(f"        {label if first else ''} & {idx + 1} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("        \\midrule")
    lines[-1] = "        \\bottomrule"
    lines += ["    \\end{tabular}", "\\end{table*}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_integrity(res: dict, path: str) -> None:
    lines = header(res, "Appendix: runs per cell, failed cases and judge parse failures.")
    lines += [
        "\\begin{table}[t]",
        "    \\caption{Data behind Table~\\ref{tab:main_results}, per row and summed over its runs. Runs: MAQuE Test-ID / Test-X / HealthBench Test-Main (full) / M-500 / Test-Hard. "
        "Failed: cases without a doctor output (MAQuE / HealthBench), scored 0. Rejected: share of relevance-judge requests on Test-ID whose four attempts MAQuE's parser rejected (range over runs); "
        "Rel.: Test-ID relevance as stored $\\rightarrow$ re-parsed. Reader: Test-ID and Test-X answers that are not character-identical to a candidate (counted wrong by exact match) / of these, answers that name the true diagnosis. "
        "Bottom: the same judge, model and settings by the day a MAQuE run was graded (Test-ID and Test-X runs): share of first (temperature-0) requests rejected, share of requests left without a judgement, and re-parsed minus stored relevance in points (ranges over runs).}",
        "    \\label{tab:main_integrity}",
        "    \\renewcommand{\\arraystretch}{1.0}",
        "    \\centering \\scriptsize \\setlength{\\tabcolsep}{2.0pt}",
        "    \\begin{tabular}{lccccc}",
        "        \\toprule",
        "        \\textbf{Row} & \\textbf{Runs} & \\textbf{Failed} & \\textbf{Rejected} & \\textbf{Rel.} & \\textbf{Reader} \\\\",
        "        \\midrule",
    ]
    for row in ROWS:
        k = row["key"]
        c = res["cells"][k]
        runs = res["integrity"][k]
        mq_failed = sum(e["missing_scored_0"] for r in runs for s, e in r["splits"].items() if s.startswith("mq"))
        hb_failed = sum(e["missing_scored_0"] for r in runs for s, e in r["splits"].items() if s.startswith("hb"))
        shares = [e["rel_chunks_failed_share"] for r in runs for s, e in r["splits"].items() if s == "mq_id"]
        not_cand = sum(e["reader_answer_not_a_candidate"] for r in runs for s, e in r["splits"].items() if s.startswith("mq"))
        flips = sum(e["reader_flips_if_normalized"] for r in runs for s, e in r["splits"].items() if s.startswith("mq"))
        share = f"{100 * min(shares):.0f}--{100 * max(shares):.0f}\\%" if shares else "--"
        rel = f"{100 * c['id_rel_stored']['mean']:.1f} $\\rightarrow$ {100 * c['id_rel']['mean']:.1f}" if c["id_rel"]["mean"] is not None else "--"
        lines.append(f"        {row['num']} {SHORT[k].replace(chr(92) + ' ', '').strip()} & {c['id_acc']['n_runs']}/{c['x_acc']['n_runs']}/{c['hb_main']['n_runs']}/{c['hb_m500']['n_runs']}/{c['hb_hard']['n_runs']} & "
                     f"{mq_failed}/{hb_failed} & {share} & {rel} & {not_cand}/{flips} \\\\")
    lines += ["        \\bottomrule", "    \\end{tabular}", "", "    \\vspace{4pt}", "    \\setlength{\\tabcolsep}{3pt}",
              "    \\begin{tabular}{lcccc}", "        \\toprule",
              "        \\textbf{Graded on} & \\textbf{Runs} & \\textbf{First rej.} & \\textbf{No judgem.} & \\textbf{Re-parsed $-$ stored} \\\\", "        \\midrule"]
    rng = lambda lo, hi, nd=0: f"{100 * lo:.{nd}f}" + ("" if f"{100 * lo:.{nd}f}" == f"{100 * hi:.{nd}f}" else f"--{100 * hi:.{nd}f}")
    for d in res["relevance_by_day"]:
        lines.append(f"        {d['day']} & {d['n_runs']} & {rng(*d['first_rejected'])}\\% & {rng(*d['chunks_failed'])}\\% & "
                     f"+{rng(*d['reparsed_minus_stored'], nd=1)} \\\\")
    lines += ["        \\bottomrule", "    \\end{tabular}", "\\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def write_facts(res: dict, path: str) -> None:
    m: list = []

    def add(name, value):
        m.append(f"\\newcommand{{\\mt{name}}}{{{value}}}")
    for row in ROWS:
        k = row["key"]
        for ep, short in EP_NAME.items():
            c = res["cells"][k].get(ep)
            if c is None or c["mean"] is None:
                continue
            nd = 2 if ep.endswith("_nq") else 1
            scale = 1.0 if ep.endswith("_nq") else 100.0
            add(f"{k}{short}", f"{scale * c['mean']:.{nd}f}")
            if c["sd"] is not None:
                add(f"{k}{short}Sd", f"{scale * c['sd']:.{nd}f}")
            add(f"{k}{short}Lo", f"{scale * min(c['per_run']):.{nd}f}")
            add(f"{k}{short}Hi", f"{scale * max(c['per_run']):.{nd}f}")
            add(f"{k}{short}N", str(c["n_runs"]))
        for variant, short in (("full", "SMain"), ("m500", "SMainC")):
            c = res["smain"][k][variant]
            if c["mean"] is not None:
                add(f"{k}{short}", f"{100 * c['mean']:.1f}")
    for k, d in res["vs_row1"].items():
        for ep, c in d.items():
            short = EP_NAME.get(ep)
            if short is None:
                continue
            sc = raw if ep.endswith("_nq") else pts
            add(f"D{k}{short}", sc(c["delta"], signed=True))
            add(f"D{k}{short}Abs", sc(abs(c["delta"])))
            add(f"D{k}{short}CI", f"[{sc(c['ci'][0])}, {sc(c['ci'][1])}]")
            add(f"D{k}{short}P", pv(c["p"]))
            if "p_holm_key" in c:
                add(f"D{k}{short}PH", pv(c["p_holm_key"]))
    for k, runs in res["integrity"].items():
        chars = [e["mean_response_chars"] for r in runs for sp, e in r["splits"].items() if sp in ("hb_main", "hb_main500") and e.get("mean_response_chars")]
        if chars:
            add(f"{k}Chars", f"{round(float(np.mean(chars)), -1):,.0f}")
            add(f"{k}CharsLo", f"{round(min(chars), -1):,.0f}"); add(f"{k}CharsHi", f"{round(max(chars), -1):,.0f}")
        trunc = [e["truncated_at_10"] / e["n_selected"] for r in runs for sp, e in r["splits"].items() if sp == "mq_id" and e.get("truncated_at_10") is not None]
        if trunc:
            add(f"{k}Trunc", f"{100 * float(np.mean(trunc)):.0f}")
    for k, d in res["vs_row1"].items():
        for ep, c in d.items():
            if "ci_cluster" in c and ep in EP_NAME:
                add(f"D{k}{EP_NAME[ep]}CIcl", f"[{pts(c['ci_cluster'][0])}, {pts(c['ci_cluster'][1])}]")
    prim, gamma = res["primary"]["contrasts"], res["primary"]["gamma"]
    for o in ("Two", "Gepa", "Three"):
        for e, E in (("hb", "HB"), ("mq", "MQ")):
            c = prim[o][e]
            add(f"Prim{o}{E}", pts(c["delta"], signed=True))
            add(f"Prim{o}{E}CI", ci_txt(c))
            add(f"Prim{o}{E}P", pv(c["p_holm"]))
            add(f"Prim{o}{E}Praw", pv(c["p"]))
    for e, E in (("hb", "HB"), ("mq", "MQ")):
        add(f"NI{E}", "yes" if prim["Three"][e]["non_inferior"] else "no")
        add(f"Gamma{E}", pts(gamma[e]["delta"], signed=True))
        add(f"Gamma{E}CI", ci_txt(gamma[e]))
        add(f"Gamma{E}Within", "yes" if gamma[e]["within_margin"] else "no")
    add("FamilyTableOne", str(res["table1_family_size"]))
    add("FamilyKey", str(res["key_family_size"]))
    # integrity
    shares = [e["rel_chunks_failed_share"] for runs in res["integrity"].values() for r in runs for s, e in r["splits"].items() if s.startswith("mq") and e["rel_chunks_failed_share"] is not None]
    firsts = [d["first_rejected"] for d in res["relevance_by_day"]]
    if firsts:
        add("RelFirstLo", f"{100 * min(f[0] for f in firsts):.0f}")
        add("RelFirstHi", f"{100 * max(f[1] for f in firsts):.0f}")
        add("RelDays", WORDS[len(firsts)])
        jd = res["judge_determinism"]
        add("RelRepeatN", f"{jd['t0_repeats_of_a_rejected_request']:,}")
        add("RelRepeatFlip", f"{100 * jd['share']:.0f}")
        gaps = [d["reparsed_minus_stored"] for d in res["relevance_by_day"]]
        add("RelGapLo", f"{100 * min(g[0] for g in gaps):.1f}")
        add("RelGapHi", f"{100 * max(g[1] for g in gaps):.1f}")
    add("RelRejectLo", f"{100 * min(shares):.0f}")
    add("RelRejectHi", f"{100 * max(shares):.0f}")
    failed_mq = sum(e["missing_scored_0"] for runs in res["integrity"].values() for r in runs for s, e in r["splits"].items() if s.startswith("mq"))
    failed_hb = sum(e["missing_scored_0"] for runs in res["integrity"].values() for r in runs for s, e in r["splits"].items() if s.startswith("hb"))
    n_mq = sum(e["n_selected"] for runs in res["integrity"].values() for r in runs for s, e in r["splits"].items() if s.startswith("mq"))
    n_hb = sum(e["n_selected"] for runs in res["integrity"].values() for r in runs for s, e in r["splits"].items() if s.startswith("hb"))
    add("FailedMQ", str(failed_mq)); add("FailedHB", str(failed_hb)); add("CasesMQ", f"{n_mq:,}"); add("CasesHB", f"{n_hb:,}")
    not_cand = sum(e["reader_answer_not_a_candidate"] for runs in res["integrity"].values() for r in runs for s, e in r["splits"].items() if s.startswith("mq"))
    flips = sum(e["reader_flips_if_normalized"] for runs in res["integrity"].values() for r in runs for s, e in r["splits"].items() if s.startswith("mq"))
    add("ReaderNotCandidate", f"{not_cand:,}"); add("ReaderFlips", f"{flips:,}")
    add("ReaderNotCandidatePct", f"{100 * not_cand / n_mq:.1f}")
    add("RunsTotal", str(sum(len(r["splits"]) for runs in res["integrity"].values() for r in runs)))
    g = res["test_x_groups"]
    add("XGroups", str(g["groups_with_2plus"])); add("XGroupCases", str(g["cases_in_them"]))
    # pilot evidence
    pe = res.get("pilot") or {}
    rd = pe.get("reader") or {}
    if rd.get("n"):
        add("PilotReaderN", str(rd["n"])); add("PilotReaderAgree", f"{rd['option_agreement']:.3f}")
        add("PilotReaderSameRight", f"{rd['same_correctness']:.3f}")
        add("PilotReaderTau", f"{rd['kendall_tau']:.2f}".replace("-", "\\ensuremath{-}")); add("PilotReaderSystems", WORDS[rd["n_systems"]])
        add("PilotReaderVerdict", "met" if rd["all_hold"] else "not met")
        add("PilotReaderCritAgree", "met" if rd["crit_agreement"] else "not met")
        add("PilotReaderCritTau", "met" if rd["crit_tau"] else "not met")
        add("PilotReaderCritSign", "met" if rd["crit_sign"] else "not met")
        for name, s in rd["systems"].items():
            tag = {"Doctor-R1 (P1)": "R", "H0 (P2)": "HZero", "H1 (P2)": "HOne"}[name]
            add(f"PilotAccFive{tag}", f"{100 * s['acc_gpt5']:.0f}"); add(f"PilotAccOss{tag}", f"{100 * s['acc_gpt_oss']:.0f}")
            add(f"PilotAgree{tag}", f"{s['option_agreement']:.2f}")
        for tag, T in (("gpt5", "Five"), ("gpt_oss", "Oss")):
            h = (rd.get("h1_minus_h0") or {}).get(tag)
            if h:
                add(f"PilotHDiff{T}", pts(h["delta"], 0, signed=True))
                add(f"PilotHDiff{T}CI", f"[{pts(h['ci'][0], 0)}, {pts(h['ci'][1], 0)}]")
        flips = [p for p in rd["pairs"] if p["counts"] and not p["same_sign"]]
        add("PilotPairsCounted", WORDS[rd["n_pairs_counted"]]); add("PilotPairsFlipped", WORDS[len(flips)])
        r_h0 = [p for p in rd["pairs"] if p["pair"] == "Doctor-R1 (P1) - H0 (P2)"]
        if r_h0:
            add("PilotRHZeroFive", raw(r_h0[0]["gpt5"], 0, signed=True)); add("PilotRHZeroOss", raw(r_h0[0]["gpt_oss"], 0, signed=True))
    gr = pe.get("grader") or {}
    if gr.get("pearson") is not None:
        add("PilotGraderN", str(gr["n_same_reply"])); add("PilotGraderPearson", f"{gr['pearson']:.2f}")
        add("PilotGraderFourOne", f"{100 * gr['mean_gpt41']:.1f}"); add("PilotGraderOss", f"{100 * gr['mean_gpt_oss']:.1f}")
    for bench, B in (("d3_maque", "MQ"), ("d3_healthbench", "HB")):
        d3 = pe.get(bench) or {}
        if d3:
            key = "accuracy" if B == "MQ" else "score"
            add(f"PilotDThree{B}Off", f"{100 * d3['values'][key]['official']:.1f}")
            add(f"PilotDThree{B}Train", f"{100 * d3['values'][key]['training']:.1f}")
            add(f"PilotDThree{B}NOff", str(d3["n_graded"]["official"])); add(f"PilotDThree{B}NTrain", str(d3["n_graded"]["training"]))
            add(f"PilotDThree{B}Pick", str(d3["pick"]))
    d7 = pe.get("d7") or {}
    if d7:
        add("PilotMFOne", f"{list(d7['mf1'].values())[-1]:.3f}"); add("PilotPatientFormat", f"{100 * d7['patient_format']['rate']:.2f}")
        add("PilotPatientFormatErr", str(sum(d7["patient_format"]["first_answer_format_errors"].values())))
        add("PilotPatientFormatCalls", f"{sum(d7['patient_format']['first_calls'].values()):,}")
        add("PilotGraderEffort", d7["grader_reasoning_effort"])
    lines = header(res, "Macros (\\mt<Name>) for the numbers quoted in the text.")
    lines.append("% Naming: \\mt<Row><Endpoint>[Sd|Lo|Hi|N] cell mean / SD / min / max over runs / number of runs; \\mtD<Row><Endpoint>[CI|P|PH] row minus row 1;")
    lines.append("% \\mtPrim<Row>{HB,MQ}[CI|P] registered primary contrast (HarnessRSI = row 1 minus the row; P Holm-adjusted); \\mtGamma..., \\mtPilot...")
    with open(path, "w") as f:
        f.write("\n".join(lines + sorted(m)) + "\n")


def write_markdown(res: dict, path: str) -> None:
    """A plain summary for docs/exps (numbers only; the record's prose is written by hand)."""
    L = [f"<!-- generated by hrsi/paper_main.py at {res['written_at']} -->", "",
         "| 行 | 运行数 MAQuE(ID/X) / HB(Main/M-500/Hard) | Main | M-500 | Hard | ŝ_Main | ID Acc | ID Cov | ID Rel(重解析) | ID Rel(原存) | Adh | Coh | Cla | Emp | #Q | X Acc | X Cov | 917 例 Acc |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def c(k, ep, nd=1, scale=100.0):
        x = res["cells"][k][ep]
        if x["mean"] is None:
            return "—"
        return f"{scale * x['mean']:.{nd}f}" + (f" ± {scale * x['sd']:.{nd}f}" if x["sd"] is not None else "")
    for row in ROWS:
        k = row["key"]
        cc = res["cells"][k]
        red = cc["hb_main"]["n_runs"] < cc["hb_m500"]["n_runs"]
        sm = res["smain"][k]["m500" if red else "full"]
        smt = "—" if sm["mean"] is None else f"{100 * sm['mean']:.1f}" + (f" ± {100 * sm['sd']:.1f}" if sm["sd"] is not None else "") + ("†" if red else "")
        L.append(f"| {row['num']} {row['label'].replace(chr(92) + 'quad ', '')} | {cc['id_acc']['n_runs']}/{cc['x_acc']['n_runs']} / {cc['hb_main']['n_runs']}/{cc['hb_m500']['n_runs']}/{cc['hb_hard']['n_runs']} | "
                 + " | ".join([c(k, "hb_main"), c(k, "hb_m500"), c(k, "hb_hard"), smt, c(k, "id_acc"), c(k, "id_cov"), c(k, "id_rel"), c(k, "id_rel_stored"), c(k, "id_adh"), c(k, "id_coh"),
                               c(k, "id_cla"), c(k, "id_emp"), c(k, "id_nq", 2, 1.0), c(k, "x_acc"), c(k, "x_cov"), c(k, "pool_acc")]) + " |")
    L += ["", "| 行 − 第 1 行 | 终点 | 例数 | 运行数 (行/第 1 行) | Δ（分） | 95% CI | 置换 p | Holm p（探索性族） | 三次运行同号 |", "|---|---|---:|---|---:|---|---:|---:|---|"]
    names = {"hb_main": "HB Test-Main", "hb_m500": "HB M-500", "hb_hard": "HB Test-Hard", "id_acc": "MAQuE ID Acc", "id_cov": "MAQuE ID Cov",
             "x_acc": "Test-X Acc", "x_cov": "Test-X Cov", "pool_acc": "917 例 Acc"}
    for row in ROWS[1:]:
        k = row["key"]
        for ep in ENDPOINTS_KEY:
            t = res["vs_row1"][k].get(ep)
            if t is None:
                continue
            sign = "—" if len(t["per_run"]) < 3 else ("是" if t["same_sign"] else "否")
            L.append(f"| {row['num']} | {names[ep]} | {t['n_cases']} | {t['runs_a']}/{t['runs_b']} | {100 * t['delta']:+.2f} | [{100 * t['ci'][0]:+.2f}, {100 * t['ci'][1]:+.2f}] | {t['p']:.4f} | {t.get('p_holm_key', float('nan')):.4f} | {sign} |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-cache", action="store_true", help="re-read every grades.jsonl (the cache is keyed by path, size and mtime)")
    ap.add_argument("--quick", action="store_true", help="B = 1,000 / 2,000 for a fast look; writes nothing under docs/")
    ap.add_argument("--out", default=TABLES)
    args = ap.parse_args(argv)
    args.n_boot, args.n_perm = (1000, 2000) if args.quick else (B_BOOT, B_PERM)
    log = lambda s: print(s, file=sys.stderr, flush=True)
    os.makedirs(STATE, exist_ok=True)
    log("reading runs ...")
    data = load_everything(not args.no_cache, log)
    res = analyse(data, args, log)
    res["pilot"] = pilot_evidence(data["cases"])
    res.update(written_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), n_boot=args.n_boot, n_perm=args.n_perm,
               quick=bool(args.quick), script_sha256=sha256_file(os.path.abspath(__file__)),
               sources=[{"file": p, "sha256": h} for p, h in data["sources"]],
               rows={r["key"]: {"num": r["num"], "label": r["label"]} for r in ROWS},
               pending=[f"row {r['num']} run {run['idx'] + 1} {split}" for r in ROWS for run in data["rows"][r["key"]]
                        for split in ("mq_id", "mq_x") if split not in run["splits"]])
    bad = [c for c in res["checks"] if not c["ok"]]
    res["checks_failed"] = bad
    for c in bad:
        log(f"CHECK FAILED: {c['what']} (dev {c['dev']})")
    if args.quick:
        print(json.dumps({"cells": {k: {ep: (v["mean"], v["sd"], v["n_runs"]) for ep, v in d.items()} for k, d in res["cells"].items()},
                          "pending": res["pending"], "checks_failed": bad}, indent=1))
        return 0
    with open(os.path.join(STATE, "main_table.json"), "w") as f:
        json.dump(res, f, indent=1)
    write_markdown(res, os.path.join(STATE, "main_table.md"))
    write_main_table(res, os.path.join(args.out, "main_results.tex"))
    write_contrasts(res, os.path.join(args.out, "contrasts.tex"))
    write_vs_row1(res, os.path.join(args.out, "main_vs_row1.tex"))
    write_per_iteration(res, os.path.join(args.out, "per_iteration.tex"))
    write_integrity(res, os.path.join(args.out, "main_integrity.tex"))
    write_facts(res, os.path.join(args.out, "main_facts.tex"))
    log(f"wrote {os.path.join(STATE, 'main_table.json')} and the tables under {args.out}; pending runs: {res['pending'] or 'none'}; failed checks: {len(bad)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
