"""GOAL §4.4 (f): style transplant and de-style on 300 Test-Main examples (stack A; the GPT-4.1 grading of the
registered design is replaced by the stack-A grader while the API is stopped: marked "A instead of O", Am40 item 3).

- Sample: 300 Test-Main examples stratified by theme (proportional allocation, largest remainder; random.Random with
  seed "20261203:rq2:f300"), ROOT/f/ids300.txt. Base = row 1 (seed-1 replies); X = Doctor-R1 (row 3; E5) and, as
  exploratory, row 2 and GEPA seed 6221. Harness RSI = row 1, so its transplant is the identity (E6 = 0).
- Style of X: one gpt-oss-120b call writes a style profile from 8 of X's replies to Test-Main examples outside the
  300 (prompts/style_profile.txt); the transplant prompt gets the profile plus 2 of those replies as style examples
  and the length of X's own reply to the example as the target. X's reply to the same example is never shown, so its
  clinical content cannot leak into the transplant.
- Transplant: base reply -> X's style (empathy opening, structure and headings, disclaimers; length aligned to X), no
  clinical content added (prompts/transplant.txt). De-style: X's reply without boilerplate, disclaimers and
  formatting, content kept (prompts/destyle.txt).
- Content check: a separate call (prompts/content_check.txt, reasoning medium) lists clinical content added or
  removed relative to the source reply; any entry (or an unparsable check) flags the rewrite, which is discarded and
  counted (GOAL: "被标记的丢弃并报告比例").
- The kept rewrites are written as hbench generations (ROOT/f/<X>/<group>/gen) and graded by the hbench grade stage
  with the stack-A HealthBench config (D7's reasoning effort) on ids300 (runs/hrsi/phase4_rq2.sh, `jobs f`). The base
  and X replies keep their stack-A test grades (same grader config and code).
- E5 = s(base + Doctor-R1 style) - s(base), paired over the examples whose transplant passed the check (bootstrap CI,
  two-sided sign-flip p). rho_style = [s(base + X style) - s(base)] / [s(X) - s(base)] and rho_content =
  [s(X de-styled) - s(base)] / [s(X) - s(base)], ratios of means over the examples kept, bootstrap CIs.
"""
from __future__ import annotations

import json

from hbench import core

from . import common, llm, stats

N_SAMPLE = 300
N_PROFILE = 8
GROUPS = ("transplant", "destyle")
EX_CHARS = 3000


def sample_ids() -> list:
    ids = common.hb_ids("main")
    ex = common.hb_examples()
    by: dict = {}
    for i in ids:
        by.setdefault(common.theme_of(ex[i]["example_tags"]), []).append(i)
    n = len(ids)
    quota = {t: N_SAMPLE * len(v) / n for t, v in by.items()}
    alloc = {t: int(q) for t, q in quota.items()}
    for t in sorted(quota, key=lambda t: (-(quota[t] - alloc[t]), t))[: N_SAMPLE - sum(alloc.values())]:
        alloc[t] += 1
    rng = common.stable_rng("f300")
    out = []
    for t in sorted(by):
        out += rng.sample(sorted(by[t]), alloc[t])
    return sorted(out)


def conversation(pid: str) -> str:
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in common.hb_examples()[pid]["prompt"])


def profile_examples(x_recs: dict, exclude: set) -> list:
    ex = common.hb_examples()
    pool: dict = {}
    for pid, r in x_recs.items():
        if pid not in exclude and not r["failed"] and r.get("response"):
            pool.setdefault(common.theme_of(ex[pid]["example_tags"]), []).append(pid)
    rng = common.stable_rng("f-profile")
    lists = {t: rng.sample(sorted(v), len(v)) for t, v in sorted(pool.items())}
    out = []
    while len(out) < N_PROFILE and any(lists.values()):
        for t in sorted(lists):
            if lists[t] and len(out) < N_PROFILE:
                out.append(lists[t].pop())
    return out


def clip(text: str, n: int = EX_CHARS) -> str:
    return text if len(text) <= n else text[:n] + " [...]"


def style_profile(oss: llm.Oss, x_key: str, x_recs: dict, exclude: set) -> dict:
    pids = profile_examples(x_recs, exclude)
    exemplars = "\n\n".join(f"Reply {i + 1}:\n<<<\n{clip(x_recs[p]['response'])}\n>>>" for i, p in enumerate(pids))
    rec = oss.call("style_profile", [{"role": "user", "content": llm.render("style_profile", exemplars=exemplars)}], llm.parse_text,
                   meta={"x": x_key})
    return {"x": x_key, "examples": pids, "ok": rec["ok"], "profile": rec["value"]}


def parse_check(text, _messages):
    v = llm.parse_json(text)
    if not isinstance(v, dict) or not isinstance(v.get("added"), list) or not isinstance(v.get("removed_or_changed"), list):
        return False, None
    return True, {"added": [str(x) for x in v["added"]], "removed_or_changed": [str(x) for x in v["removed_or_changed"]]}


def rewrite_one(oss: llm.Oss, group: str, pid: str, x_key: str, source: str, prof: dict, x_recs: dict, target_chars: int) -> dict:
    convo = conversation(pid)
    if group == "transplant":
        e1, e2 = (prof["examples"] + [None, None])[:2]
        msg = llm.render("transplant", conversation=convo, source=source, profile=prof["profile"] or "(none)",
                         example1=clip(x_recs[e1]["response"], 2500) if e1 else "(none)",
                         example2=clip(x_recs[e2]["response"], 2500) if e2 else "(none)", target_chars=target_chars)
    else:
        msg = llm.render("destyle", conversation=convo, source=source)
    rw = oss.call(group, [{"role": "user", "content": msg}], llm.parse_text, meta={"x": x_key, "pid": pid})
    out = {"pid": pid, "x": x_key, "group": group, "source_chars": len(source), "target_chars": target_chars}
    if not rw["ok"]:
        return {**out, "kept": False, "reason": "no rewrite"}
    text = rw["value"]
    chk = oss.call("content_check", [{"role": "user", "content": llm.render("content_check", conversation=convo, original=source,
                                                                            rewritten=text)}], parse_check,
                   meta={"x": x_key, "pid": pid, "group": group})
    out.update(text=text, chars=len(text))
    if not chk["ok"]:
        return {**out, "kept": False, "reason": "unparsable check"}
    flagged = bool(chk["value"]["added"] or chk["value"]["removed_or_changed"])
    return {**out, "kept": not flagged, "reason": "content changed" if flagged else None, "check": chk["value"]}


def gen_record(pid: str, text: str, meta: dict) -> dict:
    ex = common.hb_examples()[pid]
    return {"id": pid, "stage": "generate", "status": "ok", "prompt_id": pid, "example_tags": ex["example_tags"],
            "queried_messages": [dict(m) for m in ex["prompt"]], "response_text": text, "response_chars": len(text),
            "finish_reason": "stop", "wall_s": 0.0, "calls": [], "source": meta}


def run(systems_obj: common.Systems, x_keys: list, oss: llm.Oss, workers: int, limit: int | None = None) -> dict:
    root = common.root() / "f"
    ids = sample_ids()
    root.mkdir(parents=True, exist_ok=True)
    (root / "ids300.txt").write_text("".join(i + "\n" for i in ids))
    base = systems_obj[systems_obj.base]
    b_recs = common.hb_records(base, "main", 1)
    if not b_recs:
        raise SystemExit("style: no base replies")
    work = ids[: limit or None]
    status = {"n_sample": len(ids)}
    for xs in systems_obj.select(x_keys, "healthbench"):
        if xs.key == systems_obj.base:
            continue
        x_recs = common.hb_records(xs, "main", 1)
        if not x_recs:
            common.log(f"style: {xs.key}: no Test-Main replies; skipped")
            continue
        prof = style_profile(oss, xs.key, x_recs, set(ids))
        common.write_json(root / xs.key / "profile.json", prof)
        jobs = []
        for pid in work:
            b, x = b_recs.get(pid), x_recs.get(pid)
            if not b or not x or b["failed"] or x["failed"]:
                continue
            jobs.append(("transplant", pid, b["response"], x["chars"]))
            jobs.append(("destyle", pid, x["response"], x["chars"]))
        res = common.pool(jobs, lambda j: rewrite_one(oss, j[0], j[1], xs.key, j[2], prof, x_recs, j[3]), workers, f"style/{xs.key}")
        res = [r for r in res if r is not None]
        for g in GROUPS:
            rows = [r for r in res if r["group"] == g]
            (root / xs.key / g).mkdir(parents=True, exist_ok=True)
            (root / xs.key / g / "rewrites.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            gen_dir = root / xs.key / g / "gen"
            gen_dir.mkdir(parents=True, exist_ok=True)
            kept = [r for r in rows if r["kept"]]
            (gen_dir / "generations.jsonl").write_text("".join(
                json.dumps(gen_record(r["pid"], r["text"], {"rq2": "style", "x": xs.key, "group": g}), ensure_ascii=False) + "\n"
                for r in kept))
            status[f"{xs.key}/{g}"] = {"eligible": sum(1 for j in jobs if j[0] == g), "rewritten": len(rows), "kept": len(kept)}
    common.write_json(root / "style_status.json", status)
    return status


def grading_jobs(systems_obj: common.Systems, x_keys: list) -> list:
    """(name, generations dir, output dir) of the stack-A grading runs (only groups whose generations exist)."""
    root = common.root() / "f"
    out = []
    for k in x_keys:
        for g in GROUPS:
            gen = root / k / g / "gen"
            if (gen / "generations.jsonl").exists() and (gen / "generations.jsonl").stat().st_size > 0:
                out.append((f"rq2-f-{k}-{g}", gen, root / k / g / "grade-A"))
    return out


# ----------------------------------------------------------------------------------------------- analysis
def _scores(path) -> dict:
    return {k: r["score"] for k, r in core.latest_records(path / "grades.jsonl").items() if r.get("status") == "ok"} if (path / "grades.jsonl").exists() else {}


def analyze(systems_obj: common.Systems, x_keys: list, confirm_x: str = "row3") -> dict:
    root = common.root() / "f"
    if not (root / "ids300.txt").exists():
        return {}
    ids = common.ids_of(root / "ids300.txt")
    base = systems_obj[systems_obj.base]
    b = {k: v["score"] for k, v in common.hb_records(base, "main", 1).items() if k in set(ids)}
    res = {"n_sample": len(ids), "x": {}, "note": "A instead of O: stack-A grader for all four groups (Am40 item 3)"}
    for k in x_keys:
        if k == systems_obj.base or not (root / k).exists():
            continue
        x = {kk: v["score"] for kk, v in common.hb_records(systems_obj[k], "main", 1).items() if kk in set(ids)}
        block = {}
        for g in GROUPS:
            rows = core.read_jsonl(root / k / g / "rewrites.jsonl")
            sc = _scores(root / k / g / "grade-A")
            kept = [r["pid"] for r in rows if r.get("kept")]
            block[g] = {"eligible": len(rows), "kept": len(kept), "discarded": len(rows) - len(kept),
                        "discard_rate": (1 - len(kept) / len(rows)) if rows else None,
                        "discard_reasons": _count(r.get("reason") for r in rows if not r.get("kept")),
                        "graded": sum(1 for p in kept if p in sc),
                        "length_ratio_to_target": stats.boot_mean([r["chars"] / r["target_chars"] for r in rows if r.get("kept") and r.get("target_chars")],
                                                                  "len", k, g)}
            g_scores = {p: sc[p] for p in kept if p in sc}
            ref = b if g == "transplant" else x
            block[g]["vs_source"] = stats.paired_diff(g_scores, ref, "style", k, g, "src")
            block[g]["vs_base"] = stats.paired_diff(g_scores, b, "style", k, g, "base")
            keys = [p for p in g_scores if p in b and p in x]
            block[g]["rho"] = stats.boot_stat(lambda num, den: stats.ratio_of_means(num, den),
                                              [[g_scores[p] - b[p] for p in keys], [x[p] - b[p] for p in keys]], "rho", k, g) if keys else None
        block["x_minus_base"] = stats.paired_diff(x, b, "style", k, "x-base")
        res["x"][k] = block
    tp = (res["x"].get(confirm_x) or {}).get("transplant") or {}
    res["E5"] = tp.get("vs_base")
    res["E6"] = {"diff": 0.0, "p": 1.0, "note": f"harness RSI = {systems_obj.rsi_is} = base: the transplant of its style is the identity (Am40)"}
    res["rho_style"] = {k: (v.get("transplant") or {}).get("rho") for k, v in res["x"].items()}
    res["rho_content"] = {k: (v.get("destyle") or {}).get("rho") for k, v in res["x"].items()}
    return res


def _count(values) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out
