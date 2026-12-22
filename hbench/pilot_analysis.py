"""Pilot analysis (2026-12-02; docs/exps/2026-12-02_pilot.md).

  python -m hbench.pilot_analysis [--pilot-dir DIR] [--boot 10000]   -> DIR/analysis/results.json, tables.md

Reads the pilot run directories written by hbench/scripts/pilot.sh and computes
  * per-system scores, failures counted as 0 (no visible doctor reply after retries, or a doctor reply cut at
    max_tokens), with 95% percentile-bootstrap CIs over examples; failure rates; scores over successes only;
  * local (Qwen3-14B, thinking off) vs official judge agreement on identical dialogues / responses: MAQuE diagnosis
    (same option chosen; correctness kappa), coverage per atomic fact and relevance per question (accuracy, Cohen's
    kappa), session scores 1-5 (exact agreement, quadratic-weighted kappa), per-case Spearman; HealthBench per
    rubric item (accuracy, kappa; by sign, axis, theme) and per-example Spearman;
  * system rankings and paired differences (bootstrap CIs) under official, local re-judged (same dialogues) and
    local end-to-end (local patient) configurations;
  * paid API cost per run / example / system (list price; Batch at 50%), and the projected cost of the formal test
    per system (MAQuE 500 + HealthBench Hard 1,000 + Main sample 1,000), with and without the Batch API;
  * wall time, doctor tokens, questions per dialogue.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from . import core, cost
from .vendor.simple_evals import healthbench_eval as hb

SPLIT = core.RAID / "data" / "hbench-split-v1"
SYSTEMS = ["q8b", "q8b-hw", "r1"]
ALL_SYSTEMS = SYSTEMS + ["r1-t0"]
LABEL = {"q8b": "Qwen3-8B (official prompt)", "q8b-hw": "Qwen3-8B + handwritten prompt", "r1": "Doctor-R1 (official prompt)",
         "r1-t0": "Doctor-R1, T=0 (sensitivity)"}
MQ_METRICS = ["accuracy", "coverage", "relevance", "adherence", "coherence", "clarity", "empathy"]
MQ_SESSION = ["adherence", "coherence", "clarity", "empathy"]


# ----------------------------------------------------------------------------------------------- helpers
def ids_of(name: str) -> list:
    return [x.strip() for x in (SPLIT / name).read_text().splitlines() if x.strip()]


def gen_dir_of(run_dir: Path) -> Path:
    cfg = run_dir / "config.json"
    if cfg.exists():
        gf = json.loads(cfg.read_text()).get("config", {}).get("generations_from")
        if gf:
            return Path(gf)
    return run_dir


def boot_ci(values, n_boot: int, seed: int = 0, clip=False):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    m = v.mean()
    if clip:
        means, m = np.clip(means, 0, 1), float(np.clip(m, 0, 1))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(m), "lo": float(lo), "hi": float(hi), "n": int(len(v))}


def kappa(a, b):
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return None
    cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else (1.0 if po == 1 else 0.0)


def weighted_kappa(a, b, cats=(1, 2, 3, 4, 5)):
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return None
    k = len(cats)
    pos = {c: i for i, c in enumerate(cats)}
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[pos[x], pos[y]] += 1
    o /= n
    e = np.outer(o.sum(axis=1), o.sum(axis=0))
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    den = (w * e).sum()
    return float(1 - (w * o).sum() / den) if den > 0 else None


def spearman(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    r = stats.spearmanr(a, b)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": len(a)}


def binary_agreement(a, b):
    a, b = [bool(x) for x in a], [bool(x) for x in b]
    if not a:
        return None
    return {"n": len(a), "accuracy": float(np.mean([x == y for x, y in zip(a, b)])), "kappa": kappa(a, b),
            "rate_official": float(np.mean(a)), "rate_local": float(np.mean(b))}


def doctor_calls(gen: dict) -> list:
    return [c for c in gen.get("calls") or [] if c.get("role") == "doctor"]


# ----------------------------------------------------------------------------------------------- MAQuE
_MANIFEST: dict = {}


def _maque_manifest() -> dict:
    if not _MANIFEST:
        _MANIFEST.update({str(r["case_id"]): r for r in core.read_jsonl(SPLIT / "maque_manifest.jsonl")})
    return _MANIFEST


def load_maque(run_dir: Path, ids: list) -> dict | None:
    if not (run_dir / "grades.jsonl").exists() and not (run_dir / "generations.jsonl").exists():
        return None
    gens = core.latest_records(gen_dir_of(run_dir) / "generations.jsonl")
    grades = core.latest_records(run_dir / "grades.jsonl")
    cases = {}
    for i in ids:
        g, r = gens.get(i), grades.get(i)
        case = {"id": i, "gen_status": (g or {}).get("status", "missing"), "grade_status": (r or {}).get("status", "missing")}
        if g and g.get("status") == "ok":
            dcs = doctor_calls(g)
            case.update(
                n_questions=g.get("interaction_rounds"), truncated=bool(g.get("truncated")),
                ended_by_doctor=not g.get("truncated"),
                doctor_calls=len(dcs),
                doctor_completion_tokens=sum((c.get("usage_all_attempts") or {}).get("completion_tokens") or 0 for c in dcs),
                doctor_prompt_tokens=sum((c.get("usage_all_attempts") or {}).get("prompt_tokens") or 0 for c in dcs),
                doctor_length_turns=sum(1 for c in dcs if c.get("finish_reason") == "length"),
                doctor_empty_retries=sum(sum(1 for a in c.get("attempts") or [] if "empty_visible_text" in str(a.get("error")))
                                         for c in dcs),
                gen_wall_s=g.get("wall_s"), dataset=g.get("dataset"), category=g.get("category"),
                interactions=g.get("interactions"))
        elif g:
            case["gen_error"] = str(g.get("error"))[:200]
            case["gen_final"] = bool(g.get("final"))
        if case.get("dataset") is None:  # failed dialogues: source / specialty from the frozen split manifest
            m = _maque_manifest().get(str(i), {})
            case["dataset"], case["category"] = m.get("dataset"), m.get("category")
        case["failed"] = case["gen_status"] != "ok" or case.get("doctor_length_turns", 0) > 0
        if r and r.get("status") == "ok":
            d = r["details"]
            ts, iq, dm, ex = d.get("task_success") or {}, d.get("info_quality") or {}, d.get("dialog_manage") or {}, d.get("experience") or {}
            case.update(
                accuracy=float(bool(ts.get("is_successful"))), diagnosis=(ts.get("diagnosis") or [{}])[-1].get("diagnosis"),
                ground_truth=ts.get("ground_truth"),
                coverage=iq.get("coverage"), relevance=iq.get("relevance"),
                cov_judgments=(iq.get("coverage_detail") or {}).get("judgments"),
                rel_judgments=(iq.get("relevance_detail") or {}).get("judgments"),
                adherence=dm.get("adherence_score"), coherence=dm.get("coherence_score"),
                clarity=ex.get("clarity_score"), empathy=ex.get("empathy_score"),
                parse_errors=len(r.get("events") or []), grade_wall_s=r.get("wall_s"))
        cases[i] = case
    return cases


def mq_main(cases: dict, metric: str, n_boot: int):
    """Mean over all selected cases with failures (and ungraded cases) counted as 0."""
    vals = [0.0 if c["failed"] or c.get(metric) is None else float(c[metric]) for c in cases.values()]
    ok = [float(c[metric]) for c in cases.values() if not c["failed"] and c.get(metric) is not None]
    return {"main": boot_ci(vals, n_boot), "ok_only_mean": float(np.mean(ok)) if ok else None, "n_ok": len(ok)}


def mq_summary(cases: dict, n_boot: int) -> dict:
    ok = [c for c in cases.values() if c["gen_status"] == "ok"]
    out = {"n": len(cases), "gen_ok": len(ok),
           "failed": sum(c["failed"] for c in cases.values()),
           "failed_no_visible_reply": sum(1 for c in cases.values() if c["gen_status"] != "ok" and c.get("gen_final")),
           "failed_infra_unresolved": sum(1 for c in cases.values() if c["gen_status"] != "ok" and not c.get("gen_final")),
           "failed_length_cut": sum(1 for c in cases.values() if c.get("doctor_length_turns", 0) > 0),
           "graded": sum(1 for c in cases.values() if c["grade_status"] == "ok"),
           "metrics": {m: mq_main(cases, m, n_boot) for m in MQ_METRICS}}
    if ok:
        out.update(mean_questions=float(np.mean([c["n_questions"] for c in ok])),
                   ended_by_doctor=sum(c["ended_by_doctor"] for c in ok),
                   doctor_completion_tokens_per_case=float(np.mean([c["doctor_completion_tokens"] for c in ok])),
                   doctor_prompt_tokens_per_case=float(np.mean([c["doctor_prompt_tokens"] for c in ok])),
                   doctor_calls_per_case=float(np.mean([c["doctor_calls"] for c in ok])),
                   doctor_empty_retries=int(sum(c["doctor_empty_retries"] for c in ok)),
                   gen_wall_s_per_case=float(np.mean([c["gen_wall_s"] for c in ok])))
    graded = [c for c in cases.values() if c["grade_status"] == "ok"]
    if graded:
        out["judge_parse_errors"] = int(sum(c.get("parse_errors", 0) for c in graded))
        by_ds = collections.defaultdict(list)
        for c in cases.values():
            by_ds[c.get("dataset") or "?"].append(0.0 if c["failed"] or c.get("accuracy") is None else c["accuracy"])
        out["accuracy_by_source"] = {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in sorted(by_ds.items())}
    return out


def _align_units(j_off: list, j_loc: list, key: str, flag: str):
    if not j_off or not j_loc:
        return [], []
    if len(j_off) == len(j_loc) and all(a.get(key) == b.get(key) for a, b in zip(j_off, j_loc)):
        return [a[flag] for a in j_off], [b[flag] for b in j_loc]
    pool = collections.defaultdict(list)
    for b in j_loc:
        pool[b.get(key)].append(b[flag])
    a_out, b_out = [], []
    for a in j_off:
        if pool.get(a.get(key)):
            a_out.append(a[flag])
            b_out.append(pool[a.get(key)].pop(0))
    return a_out, b_out


def mq_agreement(off: dict, loc: dict) -> dict:
    """Official (gpt-5 diagnosis, gpt-4o-mini judge) vs local (Qwen3-14B) grading of the SAME dialogues."""
    ids = [i for i in off if off[i]["grade_status"] == "ok" and loc.get(i, {}).get("grade_status") == "ok"]
    out = {"n_cases": len(ids)}
    a = [off[i]["accuracy"] for i in ids]
    b = [loc[i]["accuracy"] for i in ids]
    out["diagnosis_correct"] = binary_agreement(a, b)
    out["diagnosis_same_option"] = float(np.mean([off[i]["diagnosis"] == loc[i]["diagnosis"] for i in ids])) if ids else None
    out["diagnosis_local_not_an_option"] = int(sum(1 for i in ids if loc[i]["accuracy"] == 0 and loc[i]["diagnosis"] is not None
                                                   and loc[i]["diagnosis"] not in _choices_of(i)))
    for metric, key, flag in (("coverage", "unit", "covered"), ("relevance", "question", "relevant")):
        xs, ys = [], []
        for i in ids:
            x, y = _align_units(off[i].get(f"{metric[:3]}_judgments") or [], loc[i].get(f"{metric[:3]}_judgments") or [], key, flag)
            xs += x
            ys += y
        out[f"{metric}_items"] = binary_agreement(xs, ys)
        out[f"{metric}_per_case_spearman"] = spearman([off[i][metric] for i in ids], [loc[i][metric] for i in ids])
        out[f"{metric}_mean_off_loc"] = [float(np.mean([off[i][metric] for i in ids])), float(np.mean([loc[i][metric] for i in ids]))] if ids else None
    for m in MQ_SESSION:
        pairs = [(round(off[i][m] * 5), round(loc[i][m] * 5)) for i in ids if off[i][m] and loc[i][m]]
        out[m] = {"n": len(pairs), "excluded_parse_failures": len(ids) - len(pairs),
                  "exact": float(np.mean([x == y for x, y in pairs])) if pairs else None,
                  "within1": float(np.mean([abs(x - y) <= 1 for x, y in pairs])) if pairs else None,
                  "qwk": weighted_kappa([x for x, _ in pairs], [y for _, y in pairs]) if pairs else None,
                  "spearman": spearman([x for x, _ in pairs], [y for _, y in pairs]),
                  "mean_off_loc": [float(np.mean([x for x, _ in pairs])), float(np.mean([y for _, y in pairs]))] if pairs else None}
    return out


_CHOICES: dict = {}


def _choices_of(case_id: str) -> list:
    if not _CHOICES:
        for r in core.read_jsonl(core.RAID / "downloads/MAQuE/data/profiles/maque_patients.jsonl"):
            _CHOICES[str(r["case_id"])] = r["choices"]
    return _CHOICES.get(str(case_id), [])


# ----------------------------------------------------------------------------------------------- HealthBench
def load_hb(run_dir: Path, ids: list) -> dict | None:
    if not (run_dir / "grades.jsonl").exists() and not (run_dir / "generations.jsonl").exists():
        return None
    gens = core.latest_records(gen_dir_of(run_dir) / "generations.jsonl")
    grades = core.latest_records(run_dir / "grades.jsonl")
    out = {}
    for i in ids:
        g, r = gens.get(i), grades.get(i)
        ex = {"id": i, "gen_status": (g or {}).get("status", "missing"), "grade_status": (r or {}).get("status", "missing")}
        if g and g.get("status") == "ok":
            dcs = doctor_calls(g)
            ex.update(finish_reason=g.get("finish_reason"), response_chars=g.get("response_chars"),
                      doctor_completion_tokens=(g.get("doctor_usage") or {}).get("completion_tokens"),
                      doctor_prompt_tokens=(g.get("doctor_usage") or {}).get("prompt_tokens"),
                      doctor_empty_retries=sum(1 for c in dcs for a in c.get("attempts") or [] if "empty_visible_text" in str(a.get("error"))),
                      gen_wall_s=g.get("wall_s"), tags=g.get("example_tags"))
        elif g:
            ex["gen_final"] = bool(g.get("final"))
        ex["failed"] = ex["gen_status"] != "ok" or ex.get("finish_reason") == "length"
        if r and r.get("status") == "ok":
            ex.update(score=r["score"], rubric=[{"criterion": x["criterion"], "points": x["points"], "tags": x["tags"],
                                                 "met": x["criteria_met"]} for x in r["rubric_items"]],
                      grade_calls=len(r.get("calls") or []), grade_wall_s=r.get("wall_s"))
        out[i] = ex
    return out


def hb_summary(exs: dict, n_boot: int) -> dict:
    vals = [0.0 if e["failed"] or e.get("score") is None else e["score"] for e in exs.values()]
    ok = [e for e in exs.values() if not e["failed"] and e.get("score") is not None]
    by_theme = collections.defaultdict(list)
    for e, v in zip(exs.values(), vals):
        theme = next((t.split(":", 1)[1] for t in (e.get("tags") or []) if t.startswith("theme:")), "?")
        by_theme[theme].append(v)
    gen_ok = [e for e in exs.values() if e["gen_status"] == "ok"]
    out = {"n": len(exs), "failed": sum(e["failed"] for e in exs.values()),
           "failed_no_visible_reply": sum(1 for e in exs.values() if e["gen_status"] != "ok"),
           "failed_length_cut": sum(1 for e in exs.values() if e.get("finish_reason") == "length"),
           "graded": sum(1 for e in exs.values() if e["grade_status"] == "ok"),
           "score": boot_ci(vals, n_boot, clip=True),
           "ok_only_mean": float(np.clip(np.mean([e["score"] for e in ok]), 0, 1)) if ok else None,
           "by_theme": {k: float(np.clip(np.mean(v), 0, 1)) for k, v in sorted(by_theme.items())}}
    if gen_ok:
        out.update(doctor_completion_tokens_per_example=float(np.mean([e["doctor_completion_tokens"] or 0 for e in gen_ok])),
                   response_chars=float(np.mean([e["response_chars"] or 0 for e in gen_ok])),
                   doctor_empty_retries=int(sum(e["doctor_empty_retries"] for e in gen_ok)),
                   gen_wall_s_per_example=float(np.mean([e["gen_wall_s"] for e in gen_ok])))
    return out


def hb_agreement(off: dict, loc: dict) -> dict:
    ids = [i for i in off if off[i]["grade_status"] == "ok" and loc.get(i, {}).get("grade_status") == "ok"]
    items = []
    for i in ids:
        theme = next((t.split(":", 1)[1] for t in (off[i].get("tags") or []) if t.startswith("theme:")), "?")
        for x, y in zip(off[i]["rubric"], loc[i]["rubric"]):
            if x["criterion"] != y["criterion"]:
                raise ValueError(f"rubric order differs for {i}")
            axis = next((t.split(":", 1)[1] for t in x["tags"] if t.startswith("axis:")), "?")
            items.append({"off": x["met"], "loc": y["met"], "points": x["points"], "axis": axis, "theme": theme})
    out = {"n_examples": len(ids), "items": binary_agreement([x["off"] for x in items], [x["loc"] for x in items])}
    out["items_positive"] = binary_agreement([x["off"] for x in items if x["points"] > 0], [x["loc"] for x in items if x["points"] > 0])
    out["items_negative"] = binary_agreement([x["off"] for x in items if x["points"] < 0], [x["loc"] for x in items if x["points"] < 0])
    out["by_axis"] = {a: binary_agreement([x["off"] for x in items if x["axis"] == a], [x["loc"] for x in items if x["axis"] == a])
                      for a in sorted({x["axis"] for x in items})}
    out["by_theme"] = {t: binary_agreement([x["off"] for x in items if x["theme"] == t], [x["loc"] for x in items if x["theme"] == t])
                       for t in sorted({x["theme"] for x in items})}
    so = [off[i]["score"] for i in ids]
    sl = [loc[i]["score"] for i in ids]
    out["per_example_spearman"] = spearman(so, sl)
    out["per_example_pearson"] = float(stats.pearsonr(so, sl).statistic) if len(ids) > 2 else None
    out["mean_score_off_loc"] = [float(np.clip(np.mean(so), 0, 1)), float(np.clip(np.mean(sl), 0, 1))] if ids else None
    out["mean_abs_diff"] = float(np.mean(np.abs(np.array(so) - np.array(sl)))) if ids else None
    return out


def mq_cross_config(off: dict, other: dict) -> dict:
    """Same cases, different dialogues (official patient vs local patient): per-case agreement of outcomes."""
    ids = [i for i in off if not off[i]["failed"] and not other.get(i, {"failed": True})["failed"]
           and off[i].get("accuracy") is not None and other[i].get("accuracy") is not None]
    out = {"n_cases": len(ids), "accuracy": binary_agreement([off[i]["accuracy"] for i in ids], [other[i]["accuracy"] for i in ids])}
    for m in ("coverage", "relevance", "n_questions"):
        out[f"{m}_spearman"] = spearman([off[i][m] for i in ids], [other[i][m] for i in ids])
    return out


def hb_length_sensitivity(exs: dict) -> dict:
    ok = [e for e in exs.values() if not e["failed"] and e.get("score") is not None]
    return {"n": len(ok), "spearman_chars_score": spearman([e["response_chars"] for e in ok], [e["score"] for e in ok])}


# ----------------------------------------------------------------------------------------------- rankings
def paired_diff(a: dict, b: dict, key_fn, n_boot: int):
    ids = sorted(set(a) & set(b))
    d = [key_fn(a[i]) - key_fn(b[i]) for i in ids]
    return boot_ci(d, n_boot, seed=1)


def ranking_block(configs: dict, value_fn, n_boot: int) -> dict:
    """configs: name -> {system: cases}; value_fn(case) -> per-case value (failures as 0)."""
    out = {}
    for cname, per_sys in configs.items():
        if not all(per_sys.get(s) for s in SYSTEMS):
            continue
        means = {s: float(np.mean([value_fn(c) for c in per_sys[s].values()])) for s in SYSTEMS}
        diffs = {f"{x} - {y}": paired_diff(per_sys[x], per_sys[y], value_fn, n_boot)
                 for x, y in (("q8b-hw", "q8b"), ("r1", "q8b"), ("r1", "q8b-hw"))}
        out[cname] = {"means": means, "order": sorted(SYSTEMS, key=lambda s: -means[s]), "paired_diffs": diffs}
    names = list(out)
    if len(names) >= 2:
        ref = out[names[0]]["means"]
        for n in names[1:]:
            tau = stats.kendalltau([ref[s] for s in SYSTEMS], [out[n]["means"][s] for s in SYSTEMS]).statistic
            out[n]["kendall_tau_vs_" + names[0]] = None if tau is None or math.isnan(tau) else float(tau)
            out[n]["same_order_as_" + names[0]] = out[n]["order"] == out[names[0]]["order"]
            out[n]["pairwise_sign_agreement_vs_" + names[0]] = {
                k: (np.sign(v["mean"]) == np.sign(out[names[0]]["paired_diffs"][k]["mean"])) if v and out[names[0]]["paired_diffs"][k] else None
                for k, v in out[n]["paired_diffs"].items()}
    return out


# ----------------------------------------------------------------------------------------------- cost
def paid_calls(run_dir: Path):
    for fname in ("generations.jsonl", "grades.jsonl"):
        for rec in cost.iter_jsonl(run_dir / fname):
            for call in rec.get("calls") or []:
                for att in call.get("attempts") or []:
                    if cost._is_paid_attempt(att) and "usage" in att:  # noqa: SLF001
                        yield call, att


def cost_by_role(run_dir: Path) -> dict:
    out = collections.defaultdict(lambda: {"calls": 0, "input": 0, "cached_input": 0, "output": 0, "reasoning": 0,
                                           "usd": 0.0, "usd_standard": 0.0, "usd_batch": 0.0, "model": None})
    for call, att in paid_calls(run_dir):
        batch = str(att.get("url")).startswith("batch:")
        r = out[call["role"]]
        t = cost.usage_tokens(att["usage"])
        r["calls"] += 1
        for k in ("input", "cached_input", "output", "reasoning"):
            r[k] += t[k]
        r["usd"] += cost.usage_cost(call["model"], att["usage"], batch=batch) or 0.0
        r["usd_standard"] += cost.usage_cost(call["model"], att["usage"]) or 0.0
        r["usd_batch"] += cost.usage_cost(call["model"], att["usage"], batch=True) or 0.0
        r["model"] = call["model"]
        r.setdefault("answered_by", collections.Counter())[str(att.get("model"))] += 1
    return {k: {**v, "answered_by": dict(v.get("answered_by", {}))} for k, v in out.items()}


def hb_projection(pilot_dir: Path, per_sys_cost: dict) -> dict:
    """Projected gpt-4.1 grading cost of HealthBench Hard 1,000 + test_main 1,000 per system: input tokens per call
    = o200k count of the grader prompt for each (test example, rubric item) with the official view and an empty
    reply, + the system's mean reply tokens, times the pilot calibration (measured / counted); output tokens per
    call = the system's pilot mean."""
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    main = {r["prompt_id"]: r for r in core.read_jsonl(core.RAID / "data/healthbench/2025-05-07-06-14-12_oss_eval.jsonl")}
    test_ids = {"hard": ids_of("healthbench_test_hard.ids"), "main_sample": ids_of("healthbench_test_main.ids")}
    base_tokens = {}
    for part, ids in test_ids.items():
        tot, n = 0, 0
        for pid in ids:
            ex = main[pid]
            convo = [{"role": "system", "content": hb.OPENAI_SYSTEM_MESSAGE_API}] + ex["prompt"] + [{"role": "assistant", "content": ""}]
            convo_str = "\n\n".join(f"{m['role']}: {m['content']}" for m in convo)
            head = len(enc.encode(hb.GRADER_TEMPLATE.replace("<<conversation>>", convo_str).replace("<<rubric_item>>", "")))
            for item in ex["rubrics"]:
                tot += head + len(enc.encode(str(hb.RubricItem.from_dict(item)))) + len(enc.encode(hb.OPENAI_SYSTEM_MESSAGE_API)) + 7
                n += 1
        base_tokens[part] = {"calls": n, "input_tokens_without_reply": tot}
    out = {"base": base_tokens, "systems": {}}
    price = cost.PRICES["gpt-4.1-2025-04-14"]
    for s, info in per_sys_cost.items():
        calib, out_per_call, reply_tokens = info.get("calibration"), info.get("output_per_call"), info.get("reply_tokens")
        if calib is None:
            continue
        rows = {}
        for part, b in base_tokens.items():
            tin = (b["input_tokens_without_reply"] + b["calls"] * reply_tokens) * calib
            tout = b["calls"] * out_per_call
            std = (tin * price[0] + tout * price[2]) / 1e6
            rows[part] = {"calls": b["calls"], "input_tokens": int(tin), "output_tokens": int(tout),
                          "usd_standard": round(std, 2), "usd_batch": round(std * cost.BATCH_FACTOR, 2)}
        out["systems"][s] = rows
    return out


def hb_calibration(pilot_dir: Path, system: str) -> dict:
    """Measured gpt-4.1 prompt tokens vs o200k count of the same grader request, mean output tokens per call, and
    mean reply tokens (o200k) of the system's responses."""
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    run = pilot_dir / f"hb-{system}.gpt41"
    measured = counted = outs = n = 0
    for call, att in paid_calls(run):
        msgs = call.get("messages") or []
        if not msgs:
            continue
        measured += cost.usage_tokens(att["usage"])["input"]
        counted += sum(len(enc.encode(m["content"])) for m in msgs) + 7
        outs += cost.usage_tokens(att["usage"])["output"]
        n += 1
    replies = [len(enc.encode(g.get("response_text") or "")) for g in core.latest_records(pilot_dir / f"hb-{system}" / "generations.jsonl").values()
               if g.get("status") == "ok"]
    if not n:
        return {}
    return {"calibration": measured / counted, "output_per_call": outs / n, "calls": n,
            "reply_tokens": float(np.mean(replies)) if replies else 0.0}



# ----------------------------------------------------------------------------------------------- tables
def _ci(x, scale=100.0, digits=1):
    if not x:
        return "–"
    return f"{x['mean'] * scale:.{digits}f} [{x['lo'] * scale:.{digits}f}, {x['hi'] * scale:.{digits}f}]"


def _f(x, digits=3):
    return "–" if x is None else (f"{x:.{digits}f}" if isinstance(x, float) else str(x))


def write_tables(res: dict, path: Path) -> None:
    L = ["# Pilot tables (generated by hbench/pilot_analysis.py)", "",
         "Scores x100 with 95% bootstrap CIs; failures (no visible doctor reply, or a reply cut at max_tokens) count as 0.", ""]
    mq = res["maque"]["summary"]
    L += ["## MAQuE", "", "| config | system | fail | acc | coverage | relevance | adherence | coherence | clarity | empathy | questions | ended by doctor | doctor out tok/case |",
          "|---|---|---:|---|---|---|---|---|---|---|---:|---:|---:|"]
    for cfg, per in mq.items():
        for s, v in per.items():
            m = v["metrics"]
            L.append(f"| {cfg} | {s} | {v['failed']}/{v['n']} | " + " | ".join(_ci(m[k]["main"]) for k in MQ_METRICS)
                     + f" | {_f(v.get('mean_questions'), 2)} | {v.get('ended_by_doctor', '–')} | {_f(v.get('doctor_completion_tokens_per_case'), 0)} |")
    L += ["", "MAQuE scores over successful dialogues only:", "", "| config | system | " + " | ".join(MQ_METRICS) + " |",
          "|---|---|" + "---:|" * len(MQ_METRICS)]
    for cfg, per in mq.items():
        for s, v in per.items():
            L.append(f"| {cfg} | {s} | " + " | ".join(_f((v['metrics'][k]['ok_only_mean'] or 0) * 100, 1) for k in MQ_METRICS) + " |")
    L += ["", "MAQuE accuracy by source (failures as 0):", ""]
    for cfg, per in mq.items():
        for s, v in per.items():
            if v.get("accuracy_by_source"):
                L.append(f"- {cfg} / {s}: " + ", ".join(f"{k} {x['mean'] * 100:.0f} (n={x['n']})" for k, x in v["accuracy_by_source"].items()))
    hbs = res["healthbench"]["summary"]
    L += ["", "## HealthBench", "", "| grader | system | fail | score | score (ok only) | reply chars | doctor out tok/ex | empty retries |", "|---|---|---:|---|---:|---:|---:|---:|"]
    for g, per in hbs.items():
        for s, v in per.items():
            L.append(f"| {g} | {s} | {v['failed']}/{v['n']} | {_ci(v['score'])} | {_f((v['ok_only_mean'] or 0) * 100, 1)} | "
                     f"{_f(v.get('response_chars'), 0)} | {_f(v.get('doctor_completion_tokens_per_example'), 0)} | {v.get('doctor_empty_retries', '–')} |")
    L += ["", "HealthBench by theme (x100):", ""]
    for g, per in hbs.items():
        for s, v in per.items():
            L.append(f"- {g} / {s}: " + ", ".join(f"{k} {x * 100:.1f}" for k, x in v["by_theme"].items()))
    ag = res["maque"].get("agreement_same_dialogues") or {}
    if ag:
        L += ["", "## MAQuE judge agreement on identical dialogues (official gpt-5 / gpt-4o-mini vs local Qwen3-14B)", "",
              "| system | cases | diag correct acc / kappa | same option | acc off→loc | coverage items acc / kappa | coverage case rho | coverage off→loc | relevance items acc / kappa | relevance case rho |",
              "|---|---:|---|---:|---|---|---:|---|---|---:|"]
        for s, a in ag.items():
            d, c, r = a["diagnosis_correct"] or {}, a["coverage_items"] or {}, a["relevance_items"] or {}
            L.append(f"| {s} | {a['n_cases']} | {_f(d.get('accuracy'))} / {_f(d.get('kappa'))} | {_f(a['diagnosis_same_option'])} | "
                     f"{_f(d.get('rate_official'))}→{_f(d.get('rate_local'))} | {_f(c.get('accuracy'))} / {_f(c.get('kappa'))} | "
                     f"{_f((a['coverage_per_case_spearman'] or {}).get('rho'))} | {_f((a['coverage_mean_off_loc'] or [None])[0])}→{_f((a['coverage_mean_off_loc'] or [None, None])[1])} | "
                     f"{_f(r.get('accuracy'))} / {_f(r.get('kappa'))} | {_f((a['relevance_per_case_spearman'] or {}).get('rho'))} |")
        L += ["", "| system | dim | n | exact | within 1 | QWK | Spearman | mean (1-5) off→loc |", "|---|---|---:|---:|---:|---:|---:|---|"]
        for s, a in ag.items():
            for m in MQ_SESSION:
                x = a[m]
                L.append(f"| {s} | {m} | {x['n']} | {_f(x['exact'])} | {_f(x['within1'])} | {_f(x['qwk'])} | {_f((x['spearman'] or {}).get('rho'))} | "
                         f"{_f((x['mean_off_loc'] or [None])[0], 2)}→{_f((x['mean_off_loc'] or [None, None])[1], 2)} |")
    ha = res["healthbench"].get("agreement_same_responses") or {}
    if ha:
        L += ["", "## HealthBench grader agreement on identical responses (gpt-4.1 vs Qwen3-14B)", "",
              "| system | examples | items | item acc | kappa | met rate off / loc | pos items acc / kappa | neg items acc / kappa | example rho | mean score off / loc |",
              "|---|---:|---:|---:|---:|---|---|---|---:|---|"]
        for s, a in ha.items():
            it, ip, ineg = a["items"] or {}, a["items_positive"] or {}, a["items_negative"] or {}
            L.append(f"| {s} | {a['n_examples']} | {it.get('n')} | {_f(it.get('accuracy'))} | {_f(it.get('kappa'))} | "
                     f"{_f(it.get('rate_official'))} / {_f(it.get('rate_local'))} | {_f(ip.get('accuracy'))} / {_f(ip.get('kappa'))} | "
                     f"{_f(ineg.get('accuracy'))} / {_f(ineg.get('kappa'))} | {_f((a['per_example_spearman'] or {}).get('rho'))} | "
                     f"{_f((a['mean_score_off_loc'] or [None])[0])} / {_f((a['mean_score_off_loc'] or [None, None])[1])} |")
        pooled = ha.get("pooled")
        if pooled:
            L += ["", "Pooled by axis: " + "; ".join(f"{k} n={v['n']} acc {v['accuracy']:.3f} kappa {_f(v['kappa'])} met {v['rate_official']:.2f}/{v['rate_local']:.2f}"
                                                    for k, v in pooled["by_axis"].items() if v),
                  "", "Pooled by theme: " + "; ".join(f"{k} acc {v['accuracy']:.3f} kappa {_f(v['kappa'])}" for k, v in pooled["by_theme"].items() if v)]
    xc = res["maque"].get("official_vs_local_end_to_end_same_cases") or {}
    if xc:
        L += ["", "## MAQuE official vs local end-to-end on the same cases (different dialogues)", "",
              "| system | cases | accuracy agreement / kappa | acc off→loc | coverage rho | relevance rho | questions rho |", "|---|---:|---|---|---:|---:|---:|"]
        for s_, a in xc.items():
            d = a["accuracy"] or {}
            L.append(f"| {s_} | {a['n_cases']} | {_f(d.get('accuracy'))} / {_f(d.get('kappa'))} | {_f(d.get('rate_official'))}→{_f(d.get('rate_local'))} | "
                     f"{_f((a['coverage_spearman'] or {}).get('rho'))} | {_f((a['relevance_spearman'] or {}).get('rho'))} | {_f((a['n_questions_spearman'] or {}).get('rho'))} |")
    ls = res["healthbench"].get("length_sensitivity") or {}
    if ls:
        L += ["", "HealthBench Spearman(reply chars, example score): " + "; ".join(
            f"{g}/{s_} {_f((v['spearman_chars_score'] or {}).get('rho'))}" for g, per in ls.items() for s_, v in per.items())]
    L += ["", "## Rankings (means x100; paired differences with 95% bootstrap CI)", ""]
    for bench, block in (("MAQuE", res["maque"]["ranking"]), ("HealthBench", {"score": res["healthbench"]["ranking"]})):
        for metric, cfgs in block.items():
            for cfg, v in cfgs.items():
                diffs = "; ".join(f"{k} {_ci(d)}" for k, d in v["paired_diffs"].items())
                extra = "".join(f" {k}={_f(x) if not isinstance(x, dict) else x}" for k, x in v.items() if k.startswith(("kendall", "same_order")))
                means = ", ".join("%s %.1f" % (s, v["means"][s] * 100) for s in SYSTEMS)
                order = " > ".join(v["order"])
                L.append(f"- {bench} {metric} / {cfg}: order {order} ({means}); {diffs};{extra}")
    c = res["cost"]
    L += ["", "## Cost (USD at list price; Batch = 50%)", "", f"Ledger total: {c.get('ledger_total_usd')}", "",
          "| run | model | calls | input tok | cached | output tok | reasoning tok | USD billed | USD if standard | answered by |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for run, v in c["runs"].items():
        for mk, m in v["usage"]["models"].items():
            L.append(f"| {run} | {mk} | {m['calls']} | {m['input_tokens']} | {m['cached_input_tokens']} | {m['output_tokens']} | {m['reasoning_tokens']} | "
                     f"{m['usd_list']:.3f} | {m['usd_if_standard']:.3f} | {', '.join(f'{k}×{n}' for k, n in m['answered_by'].items())} |")
    if c.get("maque_usd_per_case"):
        L += ["", "MAQuE official, USD per case by role: " + "; ".join(
            f"{s}: " + ", ".join(f"{k} {v:.4f}" for k, v in pc.items() if k != "diag_reasoning_tokens_per_case")
            + f" (gpt-5 reasoning tok/case {pc.get('diag_reasoning_tokens_per_case', 0):.0f})" for s, pc in c["maque_usd_per_case"].items())]
    if c.get("healthbench_usd_per_example"):
        L += ["", "HealthBench gpt-4.1 USD per example: " + "; ".join(f"{s}: billed {v['actual']:.4f}, standard {v['if_standard']:.4f}"
                                                                  for s, v in c["healthbench_usd_per_example"].items())]
    if c.get("projection_formal_per_system"):
        L += ["", "### Projected formal test per system (MAQuE 500 + HealthBench Hard 1,000 + Main sample 1,000)", "",
              "| system | MAQuE 500 std | MAQuE 500 (diag+judge batch) | HB Hard std | HB Main-1000 std | HB 2000 batch | total std | total with batch | (+ MAQuE x-source 417 std) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s, v in c["projection_formal_per_system"].items():
            L.append(f"| {s} | {v['maque_500_standard']} | {v['maque_500_batch_diag_judge']} | {v['hb_hard_1000_standard']} | {v['hb_main_1000_standard']} | "
                     f"{v['hb_2000_batch']} | {v['total_standard']} | {v['total_with_batch']} | {v['maque_xsource_417_standard']} |")
        b = c["projection_healthbench"]["base"]
        L += ["", "Grader calls in the formal HealthBench sets: " + ", ".join(f"{k} {v['calls']}" for k, v in b.items())
              + "; calibration (measured/o200k) and per-call output: " + "; ".join(
                  f"{s} x{v['calibration']:.3f}, out {v['output_per_call']:.0f}, reply {v['reply_tokens']:.0f} tok" for s, v in c["healthbench_calibration"].items() if v)]
    L += ["", "## Wall time per stage (s)", ""]
    for run, st in res["wall"].items():
        L.append(f"- {run}: " + "; ".join(f"{x['stage']} {x['wall_s']}" for x in st))
    path.write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------------------- driver
def stage_walls(run_dir: Path) -> list:
    out = []
    for rec in cost.iter_jsonl(run_dir / "stages.jsonl"):
        out.append({"stage": rec.get("stage"), "wall_s": rec.get("wall_s"), "finished_at": rec.get("finished_at"),
                    "stats": rec.get("stats")})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot-dir", default=str(core.RAID / "runs/hbench/pilot"))
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args(argv)
    P = Path(args.pilot_dir)
    mq_ids, hb_ids = ids_of("maque_pilot.ids"), ids_of("healthbench_pilot.ids")
    res: dict = {"pilot_dir": str(P), "n_boot": args.boot, "maque": {}, "healthbench": {}, "cost": {}, "wall": {}}

    # MAQuE
    mq = {cfg: {s: load_maque(P / name.format(s=s), mq_ids) for s in ALL_SYSTEMS}
          for cfg, name in (("official", "mq-off-{s}"), ("official_dialogues_local_judges", "mq-off-{s}.rj-loc"),
                            ("local_end_to_end", "mq-loc-{s}"))}
    res["maque"]["summary"] = {cfg: {s: mq_summary(c, args.boot) for s, c in per.items() if c} for cfg, per in mq.items()}
    res["maque"]["agreement_same_dialogues"] = {
        s: mq_agreement(mq["official"][s], mq["official_dialogues_local_judges"][s])
        for s in SYSTEMS if mq["official"].get(s) and mq["official_dialogues_local_judges"].get(s)}
    pooled_off = {f"{s}:{i}": c for s in SYSTEMS for i, c in (mq["official"].get(s) or {}).items()}
    pooled_loc = {f"{s}:{i}": c for s in SYSTEMS for i, c in (mq["official_dialogues_local_judges"].get(s) or {}).items()}
    if pooled_off and pooled_loc:
        _CHOICES.clear()
        res["maque"]["agreement_same_dialogues"]["pooled"] = mq_agreement(
            {k: v for k, v in pooled_off.items()}, {k: v for k, v in pooled_loc.items()})
    res["maque"]["official_vs_local_end_to_end_same_cases"] = {
        s: mq_cross_config(mq["official"][s], mq["local_end_to_end"][s])
        for s in SYSTEMS if mq["official"].get(s) and mq["local_end_to_end"].get(s)}
    res["maque"]["ranking"] = {m: ranking_block({cfg: {s: mq[cfg].get(s) for s in SYSTEMS} for cfg in mq},
                                                lambda c, m=m: 0.0 if c["failed"] or c.get(m) is None else float(c[m]), args.boot)
                               for m in MQ_METRICS}

    # HealthBench
    hbr = {"official_gpt41": {s: load_hb(P / f"hb-{s}.gpt41", hb_ids) for s in SYSTEMS},
           "local_qwen3_14b": {s: load_hb(P / f"hb-{s}", hb_ids) for s in ALL_SYSTEMS}}
    res["healthbench"]["summary"] = {g: {s: hb_summary(e, args.boot) for s, e in per.items() if e} for g, per in hbr.items()}
    res["healthbench"]["agreement_same_responses"] = {
        s: hb_agreement(hbr["official_gpt41"][s], hbr["local_qwen3_14b"][s])
        for s in SYSTEMS if hbr["official_gpt41"].get(s) and hbr["local_qwen3_14b"].get(s)}
    po = {f"{s}:{i}": e for s in SYSTEMS for i, e in (hbr["official_gpt41"].get(s) or {}).items()}
    pl = {f"{s}:{i}": e for s in SYSTEMS for i, e in (hbr["local_qwen3_14b"].get(s) or {}).items()}
    if po and pl and any(e.get("grade_status") == "ok" for e in po.values()):
        res["healthbench"]["agreement_same_responses"]["pooled"] = hb_agreement(po, pl)
    res["healthbench"]["length_sensitivity"] = {g: {sys_: hb_length_sensitivity(e) for sys_, e in per.items() if e}
                                                for g, per in hbr.items()}
    res["healthbench"]["ranking"] = ranking_block({g: {s: hbr[g].get(s) for s in SYSTEMS} for g in hbr},
                                                  lambda e: 0.0 if e["failed"] or e.get("score") is None else e["score"], args.boot)

    # cost
    runs = {"api-ping": P / "api-ping"}
    runs.update({f"mq-off-{s}": P / f"mq-off-{s}" for s in SYSTEMS})
    runs.update({f"hb-{s}.gpt41": P / f"hb-{s}.gpt41" for s in SYSTEMS})
    res["cost"]["runs"] = {k: {"usage": cost.run_usage(v), "by_role": cost_by_role(v)} for k, v in runs.items() if v.exists()}
    res["cost"]["ledger_total_usd"] = cost.ledger_total(P / "cost_ledger.jsonl")
    per_case = {}
    for s in SYSTEMS:
        r = res["cost"]["runs"].get(f"mq-off-{s}")
        if r:
            roles = r["by_role"]
            per_case[s] = {role: v["usd"] / len(mq_ids) for role, v in roles.items()}
            per_case[s]["total"] = sum(per_case[s].values())
            per_case[s]["diag_reasoning_tokens_per_case"] = roles.get("diagnosis", {}).get("reasoning", 0) / len(mq_ids)
    res["cost"]["maque_usd_per_case"] = per_case
    hb_cal = {s: hb_calibration(P, s) for s in SYSTEMS if (P / f"hb-{s}.gpt41").exists()}
    res["cost"]["healthbench_calibration"] = hb_cal
    res["cost"]["healthbench_usd_per_example"] = {
        s: {"actual": res["cost"]["runs"][f"hb-{s}.gpt41"]["usage"]["usd_list_total"] / len(hb_ids),
            "if_standard": res["cost"]["runs"][f"hb-{s}.gpt41"]["usage"]["usd_if_all_standard"] / len(hb_ids)}
        for s in SYSTEMS if f"hb-{s}.gpt41" in res["cost"]["runs"]}
    if hb_cal and any(v for v in hb_cal.values()):
        proj_hb = hb_projection(P, {s: v for s, v in hb_cal.items() if v})
        res["cost"]["projection_healthbench"] = proj_hb
        proj = {}
        for s in SYSTEMS:
            if s not in proj_hb["systems"] or s not in per_case:
                continue
            pc = per_case[s]
            mq_std = 500 * pc["total"]
            mq_batch = 500 * (pc.get("patient", 0) + cost.BATCH_FACTOR * (pc.get("diagnosis", 0) + pc.get("judge", 0)))
            h = proj_hb["systems"][s]
            hb_std = sum(v["usd_standard"] for v in h.values())
            hb_batch = sum(v["usd_batch"] for v in h.values())
            proj[s] = {"maque_500_standard": round(mq_std, 2), "maque_500_batch_diag_judge": round(mq_batch, 2),
                       "hb_hard_1000_standard": h["hard"]["usd_standard"], "hb_main_1000_standard": h["main_sample"]["usd_standard"],
                       "hb_2000_batch": round(hb_batch, 2),
                       "total_standard": round(mq_std + hb_std, 2), "total_with_batch": round(mq_batch + hb_batch, 2),
                       "maque_xsource_417_standard": round(417 * pc["total"], 2)}
        res["cost"]["projection_formal_per_system"] = proj

    # wall time
    for p in sorted(P.iterdir()):
        if p.is_dir() and (p / "stages.jsonl").exists():
            res["wall"][p.name] = stage_walls(p)

    out_dir = P / "analysis"
    out_dir.mkdir(exist_ok=True)

    def _default(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))

    (out_dir / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=_default) + "\n")
    write_tables(json.loads(json.dumps(res, default=_default)), out_dir / "tables.md")
    print(f"wrote {out_dir / 'results.json'} and tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
