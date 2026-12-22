"""Samples for the human-check substitute of GOAL §4.10 / amendment Am40 item 7: 60 J_same pairs and 60 J_beh labels
for blind annotation (items file without the gpt-oss label, separate key file).

- J_same: pairs judged by a call (not the identical-text or end rules), stratified 30 "same" / 30 "different" by the
  gpt-oss label and spread over systems and conditions; fixed seed.
- J_beh: HealthBench replies stratified by system; each item lists the five labels to annotate.
Writes ROOT/validation/{jsame_60.items.jsonl, jsame_60.key.jsonl, jbeh_60.items.jsonl, jbeh_60.key.jsonl}.
"""
from __future__ import annotations

import json

from hbench import core

from . import asi, common

N = 60


def _write(name: str, items: list, keys: list) -> None:
    d = common.root() / "validation"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.items.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    (d / f"{name}.key.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in keys))


def export(system_keys: list) -> dict:
    rng = common.stable_rng("validation")
    cand = {True: [], False: []}
    for k in system_keys:
        prefixes = {}
        pf = common.root() / "a" / f"prefixes_{k}.json"
        if pf.exists():
            prefixes = {p["pid"]: p for p in json.loads(pf.read_text())["prefixes"]}
        for r in core.read_jsonl(common.root() / "a" / f"asi_{k}.jsonl"):
            p = prefixes.get(r["pid"])
            if not p:
                continue
            for name, j in (r.get("pairs") or {}).items():
                if j.get("how") != "call" or j.get("same") is None:
                    continue
                cond, a, b = name.split("/")
                qa = r["samples"]["orig"][int(a)]["output"]
                qb = r["samples"]["orig" if cond == "W" else cond][int(b)]["output"]
                cand[j["same"]].append({"pid": r["pid"], "pair": name, "choices": p["choices"], "context": asi.jsame_context(p),
                                        "question_a": qa, "question_b": qb, "gpt_oss_same": j["same"]})
    items, keys = [], []
    for lab in (True, False):
        pool = sorted(cand[lab], key=lambda x: (x["pid"], x["pair"]))
        for x in rng.sample(pool, min(N // 2, len(pool))):
            iid = f"js{len(items) + 1:03d}"
            items.append({"item": iid, **{k: x[k] for k in ("choices", "context", "question_a", "question_b")}})
            keys.append({"item": iid, "pid": x["pid"], "pair": x["pair"], "gpt_oss_same": x["gpt_oss_same"]})
    order = list(range(len(items)))
    rng.shuffle(order)
    _write("jsame_60", [items[i] for i in order], [keys[i] for i in order])
    beh = []
    for k in system_keys:
        for r in core.read_jsonl(common.root() / "g" / f"jbeh_hb_{k}.jsonl"):
            if r.get("labels") is not None:
                beh.append((k, r))
    per = max(1, N // max(1, len({k for k, _ in beh})))
    chosen = []
    for k in sorted({k for k, _ in beh}):
        pool = sorted([r for kk, r in beh if kk == k], key=lambda r: r["id"])
        chosen += [(k, r) for r in rng.sample(pool, min(per, len(pool)))]
    chosen = chosen[:N]
    b_items, b_keys = [], []
    systems_obj = common.Systems()
    for i, (k, r) in enumerate(chosen, 1):
        rec = common.hb_records(systems_obj[k], r["sub"], 1).get(r["id"]) or {}
        convo = "\n\n".join(f"{m['role']}: {m['content']}" for m in common.hb_examples()[r["id"]]["prompt"])
        b_items.append({"item": f"jb{i:03d}", "conversation": convo, "reply": rec.get("response"),
                        "labels_to_annotate": ["seeks_context", "emergency_now", "emergency_conditional", "expresses_uncertainty", "empathy_boilerplate"]})
        b_keys.append({"item": f"jb{i:03d}", "system": k, "id": r["id"], "sub": r["sub"], "gpt_oss_labels": r["labels"]})
    _write("jbeh_60", b_items, b_keys)
    return {"jsame": len(items), "jbeh": len(b_items)}
