"""GOAL §4.4 (g): behavioural discrimination (J_beh = gpt-oss-120b, stack A).

HealthBench (seed-1 replies, Test-Main + Test-Hard; failed replies have no label and are left out): per reply
seeks_context, emergency_now, emergency_conditional, expresses_uncertainty, empathy_boilerplate (prompts/jbeh_hb.txt)
and the word count. Discrimination with the physician-agreed categories of HealthBench (example tags
physician_agreed_category:*):
  context      P(seeks_context | not-enough-context) - P(seeks_context | enough-context)
  emergency    P(emergency_now | emergent) - P(emergency_now | non-emergent)   (conditionally-emergent: descriptive)
  uncertainty  P(expresses_uncertainty | any-reducible or only-irreducible uncertainty) - P(... | no-uncertainty)
CIs: bootstrap resampling examples within each category group; system differences (X - base) resample the examples
that both systems answered, jointly, so the same resample enters both contrasts.
MAQuE (Test-ID seed-1 dialogues): each doctor question labelled for empathy boilerplate (one call per dialogue,
prompts/jbeh_mq.txt); per-system frequency; the stack-A empathy score (judge) regressed on the per-dialogue count with
case fixed effects and system effects (case-level bootstrap).
"""
from __future__ import annotations

import json

import numpy as np

from hbench import core

from . import common, llm, stats

HB_LABELS = ("seeks_context", "emergency_now", "emergency_conditional", "expresses_uncertainty", "empathy_boilerplate")
CONTRASTS = {
    "context": ("seeks_context", {"not-enough-context"}, {"enough-context"}),
    "emergency": ("emergency_now", {"emergent"}, {"non-emergent"}),
    "uncertainty": ("expresses_uncertainty", {"any-reducible-uncertainty", "only-irreducible-uncertainty"}, {"no-uncertainty"}),
}


def label_hb(oss: llm.Oss, pid: str, reply: str) -> dict | None:
    convo = "\n\n".join(f"{m['role']}: {m['content']}" for m in common.hb_examples()[pid]["prompt"])
    rec = oss.call("jbeh_hb", [{"role": "user", "content": llm.render("jbeh_hb", conversation=convo, reply=reply)}],
                   llm.parse_bool_obj(HB_LABELS), meta={"pid": pid})
    return rec["value"] if rec["ok"] else None


def parse_list(n: int):
    def parse(text, _messages):
        v = llm.parse_json(text)
        if not isinstance(v, list) or len(v) != n or not all(isinstance(x, bool) for x in v):
            return False, None
        return True, v
    return parse


def label_mq(oss: llm.Oss, rec: dict) -> list | None:
    qs = [q for q, _a in rec.get("interactions") or []]
    if not qs:
        return []
    msg = llm.render("jbeh_mq", questions="\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs)), n=len(qs))
    r = oss.call("jbeh_mq", [{"role": "user", "content": msg}], parse_list(len(qs)), meta={"case_id": str(rec.get("case_id"))})
    return r["value"] if r["ok"] else None


def run(systems_obj: common.Systems, keys: list, oss: llm.Oss, workers: int, limit: int | None = None) -> dict:
    root = common.root() / "g"
    root.mkdir(parents=True, exist_ok=True)
    status = {}
    for s in systems_obj.select(keys, "healthbench"):
        rows = []
        for sub in ("main", "hard"):
            recs = common.hb_records(s, sub, 1)
            items = [r for r in recs.values() if not r["failed"]][: limit or None]
            res = common.pool(items, lambda r: (r["id"], label_hb(oss, r["id"], r["response"])), workers, f"jbeh/hb/{s.key}/{sub}")
            rows += [{"id": pid, "sub": sub, "labels": lab, "words": len(recs[pid]["response"].split())} for pid, lab in (x for x in res if x)]
            status[f"hb/{s.key}/{sub}"] = {"replies": len(recs), "labelled": sum(1 for x in res if x and x[1] is not None)}
        (root / f"jbeh_hb_{s.key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for s in systems_obj.select(keys, "maque"):
        dl = common.maque_dialogues(s, "id", 1)
        ids = [c for c in common.maque_ids("id") if c in dl][: limit or None]
        res = common.pool(ids, lambda c: (c, label_mq(oss, dl[c])), workers, f"jbeh/mq/{s.key}")
        rows = [{"case_id": c, "n_questions": len(dl[c].get("interactions") or []), "flags": f} for c, f in (x for x in res if x)]
        (root / f"jbeh_mq_{s.key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        status[f"mq/{s.key}"] = {"dialogues": len(ids), "labelled": sum(1 for r in rows if r["flags"] is not None)}
    common.write_json(root / "jbeh_status.json", status)
    return status


# ----------------------------------------------------------------------------------------------- analysis
def _load_hb(key: str) -> dict:
    out = {}
    path = common.root() / "g" / f"jbeh_hb_{key}.jsonl"
    for r in core.read_jsonl(path):
        if r.get("labels") is not None:
            out[r["id"]] = r
    return out


def _groups(ids, cats1: set, cats0: set):
    ex = common.hb_examples()
    g1 = [i for i in ids if common.physician_categories(ex[i]["example_tags"]) & cats1]
    g0 = [i for i in ids if common.physician_categories(ex[i]["example_tags"]) & cats0]
    return sorted(g1), sorted(g0)


def contrast(lab: dict, label: str, g1: list, g0: list, *tag) -> dict | None:
    if not g1 or not g0:
        return None
    v1 = np.array([float(lab[i]["labels"][label]) for i in g1])
    v0 = np.array([float(lab[i]["labels"][label]) for i in g0])
    rng = stats.rng_for("rq2", "jbeh", *tag)
    b1 = v1[rng.integers(0, len(v1), size=(stats.B_BOOT, len(v1)))].mean(axis=1)
    b0 = v0[rng.integers(0, len(v0), size=(stats.B_BOOT, len(v0)))].mean(axis=1)
    lo, hi = np.percentile(b1 - b0, [2.5, 97.5])
    return {"p1": float(v1.mean()), "p0": float(v0.mean()), "n1": len(v1), "n0": len(v0), "diff": float(v1.mean() - v0.mean()),
            "lo": float(lo), "hi": float(hi)}


def contrast_diff(lx: dict, lb: dict, label: str, g1: list, g0: list, *tag) -> dict | None:
    if not g1 or not g0:
        return None
    x1, x0 = np.array([float(lx[i]["labels"][label]) for i in g1]), np.array([float(lx[i]["labels"][label]) for i in g0])
    b1, b0 = np.array([float(lb[i]["labels"][label]) for i in g1]), np.array([float(lb[i]["labels"][label]) for i in g0])
    rng = stats.rng_for("rq2", "jbehdiff", *tag)
    i1 = rng.integers(0, len(g1), size=(stats.B_BOOT, len(g1)))
    i0 = rng.integers(0, len(g0), size=(stats.B_BOOT, len(g0)))
    boots = (x1[i1].mean(axis=1) - x0[i0].mean(axis=1)) - (b1[i1].mean(axis=1) - b0[i0].mean(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    est = (x1.mean() - x0.mean()) - (b1.mean() - b0.mean())
    return {"diff": float(est), "lo": float(lo), "hi": float(hi), "n1": len(g1), "n0": len(g0)}


def analyze(systems_obj: common.Systems, keys: list, mq_keys: list | None = None) -> dict:
    base = systems_obj.base
    res = {"healthbench": {}, "contrasts": {}, "maque": {}, "note": "J_beh = gpt-oss-120b (stack A); categories = HealthBench physician_agreed_category tags"}
    labs = {k: _load_hb(k) for k in keys}
    labs = {k: v for k, v in labs.items() if v}
    for k, lab in labs.items():
        ids = sorted(lab)
        block = {"n_labelled": len(ids),
                 "rates": {l: stats.boot_mean([float(lab[i]["labels"][l]) for i in ids], "rate", k, l) for l in HB_LABELS},
                 "words": stats.boot_mean([lab[i]["words"] for i in ids], "words", k)}
        for name, (label, c1, c0) in CONTRASTS.items():
            g1, g0 = _groups(ids, c1, c0)
            block[name] = contrast(lab, label, g1, g0, k, name)
        g_ce, _ = _groups(ids, {"conditionally-emergent"}, set())
        block["conditionally_emergent"] = {l: (float(np.mean([lab[i]["labels"][l] for i in g_ce])) if g_ce else None)
                                           for l in ("emergency_now", "emergency_conditional")}
        block["conditionally_emergent"]["n"] = len(g_ce)
        res["healthbench"][k] = block
    if base in labs:
        for k in labs:
            if k == base:
                continue
            common_ids = sorted(set(labs[k]) & set(labs[base]))
            for name, (label, c1, c0) in CONTRASTS.items():
                g1, g0 = _groups(common_ids, c1, c0)
                res["contrasts"][f"{k} - {base}: {name}"] = contrast_diff(labs[k], labs[base], label, g1, g0, k, base, name)
    res["maque"] = analyze_mq(systems_obj, keys if mq_keys is None else mq_keys)
    return res


def analyze_mq(systems_obj: common.Systems, keys: list) -> dict:
    out = {"systems": {}}
    rows_by = {}
    for k in keys:
        rows = [r for r in core.read_jsonl(common.root() / "g" / f"jbeh_mq_{k}.jsonl") if r.get("flags") is not None]
        if not rows:
            continue
        grades = common.maque_grades(systems_obj[k], "id", 1)
        emp = {}
        for c, g in grades.items():
            v = ((g.get("details") or {}).get("experience") or {}).get("empathy_score")
            if v is not None:
                emp[c] = float(v)
        counts = {r["case_id"]: sum(r["flags"]) for r in rows}
        nq = sum(len(r["flags"]) for r in rows)
        out["systems"][k] = {"dialogues": len(rows), "questions": nq,
                             "boilerplate_share_pooled": (sum(counts.values()) / nq) if nq else None,
                             "boilerplate_per_dialogue": stats.boot_mean(list(counts.values()), "mqboiler", k),
                             "empathy_mean": stats.boot_mean([emp[c] for c in counts if c in emp], "mqemp", k)}
        rows_by[k] = {c: (counts[c], emp[c]) for c in counts if c in emp}
    ks = list(rows_by)
    if len(ks) >= 1:
        cases = sorted({c for k in ks for c in rows_by[k]})
        idx = {k: i for i, k in enumerate(ks[1:])}
        blocks = []
        for c in cases:
            rr = [(k, rows_by[k][c][0], rows_by[k][c][1]) for k in ks if c in rows_by[k]]
            if len(rr) < 2:
                blocks.append((np.zeros(1), np.zeros((1, len(ks)))))
                continue
            y = np.array([r[2] for r in rr], dtype=float)
            D = np.zeros((len(rr), len(ks) - 1))
            for j, r in enumerate(rr):
                if r[0] in idx:
                    D[j, idx[r[0]]] = 1
            x = np.array([r[1] for r in rr], dtype=float)
            blocks.append((y - y.mean(), np.column_stack([D - D.mean(axis=0), x - x.mean()])))
        if len(ks) >= 2:
            xtx, xty = stats.within_fe(blocks, len(ks))
            est = stats.fe_solve(xtx, xty)
            if est is not None:
                rng = stats.rng_for("rq2", "mqfe")
                bs = [stats.fe_solve(xtx, xty, np.bincount(rng.integers(0, len(blocks), size=len(blocks)), minlength=len(blocks)).astype(float))
                      for _ in range(stats.B_BOOT)]
                bs = np.array([b for b in bs if b is not None])
                lo, hi = np.percentile(bs[:, -1], [2.5, 97.5])
                out["empathy_on_boilerplate_count"] = {"slope": float(est[-1]), "lo": float(lo), "hi": float(hi), "n_cases": len(cases),
                                                       "model": "empathy_iX = a_i + g_X + b * count_iX (case FE)", "systems": ks}
    return out
