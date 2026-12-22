"""GOAL §4.4 (a): answer sensitivity ASI_F / ASI_U / ASI_X on MAQuE Test-ID (stack-A dialogues, Am40 item 3).

1. Discriminative AIUs: gpt-oss-120b annotates every Test-ID case once (prompts/aiu.txt): for each atomic fact the
   candidates it supports and those it is inconsistent with. A fact is discriminative when it supports y* and is
   inconsistent with at least one other candidate, or the reverse (inconsistent with y* and supports another one).
2. Prefixes: per system and case (seed-1 dialogue; GEPA test seed 1), at most 2 turns t in [2, min(T-1, 7)] drawn with
   a fixed seed among the turns whose patient answer selected >= 1 discriminative AIU (MAQuE's selection log,
   additional_info.selected_info); the target fact is drawn (fixed seed) among those AIUs. Prefix h_t = (q_1, a_1, ...,
   q_t, a_t).
3. Perturbations of a_t: F = the answer with the target fact negated (prompts/fgen.txt), kept only if a second call
   (prompts/fcheck.txt) confirms the negation and that nothing else changed (two re-asks at T 1.0 on parse failure,
   as every stack-A call; a failed check drops F for that prefix and is counted); U = "I'm not sure."; X = the answer
   of another Test-ID case of the same system (fixed seed; a donor turn that selected >= 1 AIU, from a case whose
   correct diagnosis is not among this case's candidates).
4. Resampling: under the original and each perturbed prefix, 4 next questions from the doctor's own decoding (llm.Doctor:
   harness, workflow modules, sampling; seed of sample k = item_seed("rq2-asi", system, case, t, k)).
5. J_same (gpt-oss-120b, prompts/jsame.txt) on every pair, with the same context for all pairs of a prefix (candidates,
   the two previous turns, q_t; a_t not shown). No call when both texts are identical after normalisation (same) or
   when either output ends the consultation (same iff both end). Pairs with a failed doctor sample are skipped.
   W = share of "same" among the 6 pairs of original samples; B_P = share among the 16 original x perturbed pairs;
   ASI_P = W - B_P. A prefix needs >= 2 valid original samples and >= 1 valid perturbed sample.
Per case: mean over its prefixes; per system: mean over cases (case-level bootstrap). E1 = ASI_F(Doctor-R1) -
ASI_F(Qwen3-8B), paired over the cases that have ASI_F in both systems (sign-flip p, two-sided); E2 (harness RSI -
Qwen3-8B) = 0 by identity (Am40).
"""
from __future__ import annotations

import concurrent.futures
import itertools

from hbench import core

from .. import rollout
from . import common, llm, stats

T_MIN, T_MAX = 2, 7
N_PREFIX = 2
K = 4
CONDS = ("F", "U", "X")


# ----------------------------------------------------------------------------------------------- 1. annotation
def aiu_messages(case: dict) -> list:
    choices = list(case["choices"])
    facts = list(case.get("atomized_information") or [])
    ans_no = choices.index(case["answer"]) + 1
    text = llm.render("aiu", choices="\n".join(f"{i + 1}. {c}" for i, c in enumerate(choices)), answer_no=ans_no,
                      answer=case["answer"], facts="\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts)))
    return [{"role": "user", "content": text}]


def parse_aiu(n_facts: int, n_choices: int):
    def as_ints(xs):
        out = []
        for x in xs or []:
            try:
                v = int(x)
            except (TypeError, ValueError):
                continue
            if 1 <= v <= n_choices:
                out.append(v)
        return sorted(set(out))

    def parse(text, _messages):
        v = llm.parse_json(text)
        if not isinstance(v, list):
            return False, None
        by_id = {}
        for o in v:
            if isinstance(o, dict) and "id" in o:
                try:
                    by_id[int(o["id"])] = {"supports": as_ints(o.get("supports")), "inconsistent": as_ints(o.get("inconsistent"))}
                except (TypeError, ValueError):
                    continue
        if set(by_id) != set(range(1, n_facts + 1)):
            return False, None
        return True, [by_id[i] for i in range(1, n_facts + 1)]
    return parse


def discriminative(labels: list, answer_no: int) -> list:
    """Indices (0-based) of the discriminative facts."""
    out = []
    for i, lab in enumerate(labels):
        s, inc = set(lab["supports"]), set(lab["inconsistent"])
        if (answer_no in s and inc - {answer_no}) or (answer_no in inc and s - {answer_no}):
            out.append(i)
    return out


def annotate(case_ids: list, oss: llm.Oss, workers: int) -> dict:
    """case id -> {ok, n_facts, disc (normalised fact strings), disc_idx}."""
    cases = common.maque_cases()

    def one(cid):
        c = cases[cid]
        if c["answer"] not in c["choices"]:
            return cid, {"ok": False, "reason": "answer not among the choices"}
        n = len(c.get("atomized_information") or [])
        rec = oss.call("aiu", aiu_messages(c), parse_aiu(n, len(c["choices"])), meta={"case_id": cid})
        if not rec["ok"]:
            return cid, {"ok": False, "n_facts": n, "reason": "unparsable annotation"}
        idx = discriminative(rec["value"], c["choices"].index(c["answer"]) + 1)
        facts = c["atomized_information"]
        return cid, {"ok": True, "n_facts": n, "disc_idx": idx, "disc": sorted({common.norm_fact(facts[i]) for i in idx})}

    res = common.pool(case_ids, one, workers, "asi/annotate")
    return dict(r for r in res if r is not None)


# ----------------------------------------------------------------------------------------------- 2. prefixes
def selected_by_round(rec: dict) -> dict:
    out: dict = {}
    for e in (rec.get("additional_info") or {}).get("selected_info") or []:
        out.setdefault(int(e["round"]), []).extend(common.norm_fact(x) for x in e.get("selected") or [])
    return out


def select_prefixes(system_key: str, dialogues: dict, ann: dict) -> tuple:
    """-> (prefixes, counts). Deterministic for given inputs."""
    prefixes = []
    counts = {"dialogues": len(dialogues), "no_annotation": 0, "too_short": 0, "no_eligible_turn": 0, "cases_with_prefix": 0}
    for cid in sorted(dialogues, key=lambda x: int(x) if x.isdigit() else x):
        rec = dialogues[cid]
        a = ann.get(cid)
        if not a or not a.get("ok"):
            counts["no_annotation"] += 1
            continue
        inter = [tuple(x) for x in rec.get("interactions") or []]
        T = len(inter)
        if T < T_MIN + 1:
            counts["too_short"] += 1
            continue
        disc = set(a["disc"])
        sel = selected_by_round(rec)
        eligible = [t for t in range(T_MIN, min(T - 1, T_MAX) + 1) if disc & set(sel.get(t, []))]
        if not eligible:
            counts["no_eligible_turn"] += 1
            continue
        rng = common.stable_rng("asi", system_key, cid)
        turns = sorted(rng.sample(eligible, min(N_PREFIX, len(eligible))))
        counts["cases_with_prefix"] += 1
        for t in turns:
            facts = sorted(disc & set(sel[t]))
            fact = rng.choice(facts)
            prefixes.append({"pid": f"{system_key}:{cid}:{t}", "system": system_key, "case_id": cid, "t": t, "T": T, "fact": fact,
                             "q_t": inter[t - 1][0], "a_t": inter[t - 1][1], "pairs": [list(p) for p in inter[: t - 1]],
                             "task": rec["task"], "choices": list(rec["choices"]), "answer": rec["answer"],
                             "dataset": rec.get("dataset")})
    counts["prefixes"] = len(prefixes)
    return prefixes, counts


def add_x_donors(prefixes: list, dialogues: dict) -> None:
    """X: another case's answer (same system, fixed seed); donor turns selected >= 1 AIU; the donor's correct
    diagnosis is not among this case's candidates."""
    pool = []
    for cid in sorted(dialogues, key=lambda x: int(x) if x.isdigit() else x):
        rec = dialogues[cid]
        sel = selected_by_round(rec)
        for t, (_q, a) in enumerate(rec.get("interactions") or [], 1):
            if sel.get(t):
                pool.append((cid, t, a, rec["answer"]))
    for p in prefixes:
        cands = [x for x in pool if x[0] != p["case_id"] and x[3] not in p["choices"]]
        if not cands:
            p["x"] = None
            continue
        d = common.stable_rng("asi", "X", p["system"], p["case_id"], p["t"]).choice(cands)
        p["x"] = {"case_id": d[0], "t": d[1], "answer": d[2]}


# ----------------------------------------------------------------------------------------------- 3. F perturbation
def perturb_f(p: dict, oss: llm.Oss) -> dict:
    gen = oss.call("fgen", [{"role": "user", "content": llm.render("fgen", question=p["q_t"], answer=p["a_t"], fact=p["fact"])}],
                   llm.parse_text, meta={"pid": p["pid"]})
    if not gen["ok"]:
        return {"pass": False, "reason": "no rewrite", "text": None}
    text = gen["value"]
    if common.norm_text(text) == common.norm_text(p["a_t"]):
        return {"pass": False, "reason": "unchanged", "text": text}
    chk = oss.call("fcheck", [{"role": "user", "content": llm.render("fcheck", question=p["q_t"], answer=p["a_t"], rewritten=text,
                                                                     fact=p["fact"])}],
                   llm.parse_bool_obj(("negates_fact", "rest_preserved")), meta={"pid": p["pid"]})
    if not chk["ok"]:
        return {"pass": False, "reason": "unparsable check", "text": text}
    ok = chk["value"]["negates_fact"] and chk["value"]["rest_preserved"]
    return {"pass": bool(ok), "reason": None if ok else f"check {chk['value']}", "text": text, "check": chk["value"]}


# ----------------------------------------------------------------------------------------------- 5. J_same
def jsame_context(p: dict) -> str:
    recent = p["pairs"][-2:]
    lines = [f"Q: {q}\nA: {a}" for q, a in recent]
    lines.append(f"Q: {p['q_t']}\nA: (the patient's answer to this question is not shown)")
    return "\n".join(lines)


def judge_same(oss: llm.Oss, p: dict, x: dict, y: dict) -> dict:
    """-> {same: bool | None, how: call | identical | end-rule | skipped}."""
    if x.get("failed") or y.get("failed"):
        return {"same": None, "how": "skipped"}
    if x.get("end") or y.get("end"):
        return {"same": bool(x.get("end") and y.get("end")), "how": "end-rule"}
    a, b = str(x["output"]), str(y["output"])
    if common.norm_text(a) == common.norm_text(b):
        return {"same": True, "how": "identical"}
    a, b = sorted((a, b))  # symmetric: one cache entry per unordered pair
    msgs = [{"role": "user", "content": llm.render("jsame", choices=", ".join(p["choices"]), context=jsame_context(p), qa=a, qb=b)}]
    rec = oss.call("jsame", msgs, llm.parse_bool_obj(("same",)), meta={"pid": p["pid"]})
    return {"same": rec["value"]["same"] if rec["ok"] else None, "how": "call"}


def share(js: list):
    v = [j["same"] for j in js if j["same"] is not None]
    return (sum(v) / len(v)) if v else None


# ----------------------------------------------------------------------------------------------- driver
class Ctx:
    def __init__(self, oss, doctors, doctor_workers, oss_workers):
        self.oss = oss
        self.doctors = doctors
        self.doctor_ex = concurrent.futures.ThreadPoolExecutor(max_workers=doctor_workers)
        self.oss_ex = concurrent.futures.ThreadPoolExecutor(max_workers=oss_workers)
        self.rules: dict = {}

    def close(self):
        self.doctor_ex.shutdown(wait=True)
        self.oss_ex.shutdown(wait=True)


def rules_for(system: common.System, doctor: llm.Doctor) -> dict:
    """W4 (rule selection) restored from the learning rollouts of the test dialogues, when the harness uses it."""
    if not doctor.harness.enabled("W4"):
        return {}
    path = system.path("maque", "rollouts", split="id", seed=1)
    out = {}
    for r in core.read_jsonl(path) if path else []:
        turns = r.get("doctor_turn_log") or []
        if r.get("status") == "ok" and turns and "rules" in turns[0]:
            out[str(r.get("case_id") or r.get("item_id"))] = turns[0]["rules"]
    return out


def process_prefix(p: dict, ctx: Ctx, writer: common.Appender) -> dict:
    doctor = ctx.doctors[p["system"]]
    case = {"case_id": p["case_id"], "task": p["task"], "choices": p["choices"]}
    rules = ctx.rules.get(p["system"], {}).get(p["case_id"])
    f = perturb_f(p, ctx.oss)
    answers = {"orig": p["a_t"], "U": llm.UNSURE}
    if f["pass"]:
        answers["F"] = f["text"]
    if p.get("x"):
        answers["X"] = p["x"]["answer"]
    futs = {(c, k): ctx.doctor_ex.submit(doctor.next_question, case, p["pairs"], p["q_t"], ans,
                                         rollout.item_seed("rq2-asi", p["system"], p["case_id"], p["t"], k), rules)
            for c, ans in answers.items() for k in range(K)}
    samples = {c: [futs[(c, k)].result() for k in range(K)] for c in answers}
    jobs = [("W", k, l) for k, l in itertools.combinations(range(K), 2)]
    jobs += [(c, k, l) for c in answers if c != "orig" for k in range(K) for l in range(K)]
    jf = {j: ctx.oss_ex.submit(judge_same, ctx.oss, p, samples["orig"][j[1]], samples["orig" if j[0] == "W" else j[0]][j[2]]) for j in jobs}
    judged = {j: jf[j].result() for j in jobs}
    valid_orig = sum(1 for s in samples["orig"] if not s.get("failed"))
    W = share([judged[j] for j in jobs if j[0] == "W"]) if valid_orig >= 2 else None
    res = {"W": W, "B": {}, "ASI": {}}
    for c in CONDS:
        if c not in answers:
            continue
        B = share([judged[j] for j in jobs if j[0] == c])
        res["B"][c] = B
        res["ASI"][c] = (W - B) if W is not None and B is not None else None
    out = {k: p[k] for k in ("pid", "system", "case_id", "t", "T", "fact", "dataset")}
    out.update(res)
    out["F"] = {k: f.get(k) for k in ("pass", "reason", "text", "check")}
    out["x_donor"] = {k: (p.get("x") or {}).get(k) for k in ("case_id", "t")} if p.get("x") else None
    out["samples"] = {c: [{k: s.get(k) for k in ("output", "end", "failed", "tokens")} for s in v] for c, v in samples.items()}
    out["pairs"] = {"/".join(map(str, j)): judged[j] for j in jobs}
    out["n_calls_jsame"] = sum(1 for j in jobs if judged[j]["how"] == "call")
    out["finished_at"] = core.now_iso()
    writer.write(out)
    return out


def run(systems: list, oss: llm.Oss, doctors: dict, workers: dict, limit: int | None = None, split: str = "id") -> dict:
    """Annotation, prefix selection and per-prefix pipeline for every system; finished prefixes are skipped.
    split: MAQuE Test-ID (the analysis); "pilot" only for smoke tests on calibration dialogues."""
    root = common.root() / "a"
    ids = common.maque_ids(split)
    dialogues = {s.key: common.maque_dialogues(s, split, 1) for s in systems}
    for s in systems:
        if not dialogues[s.key]:
            common.log(f"asi: {s.key}: no {split} seed-1 dialogues; skipped")
    wanted = sorted({c for d in dialogues.values() for c in d if c in set(ids)}, key=int)
    if limit:
        wanted = wanted[:limit]
    ann = annotate(wanted, oss, workers["oss"])
    common.write_json(root / "aiu_annotations.json", {"n_cases": len(ann), "n_ok": sum(1 for a in ann.values() if a.get("ok")),
                                                      "cases": ann})
    todo, summary = [], {}
    for s in systems:
        dl = {c: r for c, r in dialogues[s.key].items() if c in set(wanted)}
        if not dl:
            continue
        prefixes, counts = select_prefixes(s.key, dl, ann)
        add_x_donors(prefixes, dl)
        common.write_json(root / f"prefixes_{s.key}.json", {"counts": counts, "prefixes": prefixes})
        done = {r["pid"] for r in core.read_jsonl(root / f"asi_{s.key}.jsonl")}
        summary[s.key] = {**counts, "already_done": len(done & {p["pid"] for p in prefixes})}
        todo.append([p for p in prefixes if p["pid"] not in done])
    # interleave systems so that every doctor server stays busy
    order = [p for group in itertools.zip_longest(*todo) for p in group if p is not None]
    ctx = Ctx(oss, doctors, workers["doctor"], workers["oss"])
    ctx.rules = {s.key: rules_for(s, doctors[s.key]) for s in systems if s.key in doctors}
    writers = {s.key: common.Appender(root / f"asi_{s.key}.jsonl") for s in systems}
    try:
        res = common.pool(order, lambda p: process_prefix(p, ctx, writers[p["system"]]), workers["prefix"], "asi/prefixes",
                          every=max(1, len(order) // 50))
    finally:
        ctx.close()
        for w in writers.values():
            w.close()
    summary["_run"] = {"todo": len(order), "finished_now": sum(1 for r in res if r is not None)}
    common.write_json(root / "asi_status.json", summary)
    return summary


# ----------------------------------------------------------------------------------------------- analysis
def per_case(system_key: str) -> dict:
    """cond -> {case id: mean ASI over the case's prefixes}; also W and B per case."""
    recs = {}
    for r in core.read_jsonl(common.root() / "a" / f"asi_{system_key}.jsonl"):
        recs[r["pid"]] = r  # latest wins
    out = {c: {} for c in CONDS}
    out.update({"W": {}, **{f"B_{c}": {} for c in CONDS}})
    acc: dict = {}
    for r in recs.values():
        cid = r["case_id"]
        for c in CONDS:
            v = (r.get("ASI") or {}).get(c)
            if v is not None:
                acc.setdefault((c, cid), []).append(v)
            b = (r.get("B") or {}).get(c)
            if b is not None:
                acc.setdefault((f"B_{c}", cid), []).append(b)
        if r.get("W") is not None:
            acc.setdefault(("W", cid), []).append(r["W"])
    for (c, cid), v in acc.items():
        out[c][cid] = sum(v) / len(v)
    return out, list(recs.values())


def analyze(system_keys: list, base: str = "row1", rsi_is: str = "row1", confirm_x: str = "row3") -> dict:
    res = {"systems": {}, "contrasts": {}, "note": "stack-A Test-ID dialogues (A instead of O, Am40 item 3)"}
    pc = {}
    for k in system_keys:
        per, recs = per_case(k)
        if not recs:
            continue
        pc[k] = per
        n_pref = len(recs)
        f_pass = sum(1 for r in recs if (r.get("F") or {}).get("pass"))
        samp = [s for r in recs for v in (r.get("samples") or {}).values() for s in v]
        calls = sum(r.get("n_calls_jsame", 0) for r in recs)
        how = {}
        for r in recs:
            for j in (r.get("pairs") or {}).values():
                how[j["how"]] = how.get(j["how"], 0) + 1
        block = {"n_prefixes": n_pref, "n_cases": len({r["case_id"] for r in recs}), "F_pass_rate": f_pass / n_pref if n_pref else None,
                 "doctor_sample_failure_rate": (sum(1 for s in samp if s.get("failed")) / len(samp)) if samp else None,
                 "end_rate_by_condition": {c: _end_rate(recs, c) for c in ("orig",) + CONDS},
                 "jsame_pairs_by_route": how, "jsame_calls": calls}
        for c in CONDS + ("W",) + tuple(f"B_{c}" for c in CONDS):
            block[c] = stats.boot_mean(list(per[c].values()), "asi", k, c)
        # ASI_F / ASI_X over the cases that have both
        keys = stats.paired_keys(per["F"], per["X"])
        block["ratio_F_over_X"] = stats.boot_stat(stats.ratio_of_means, [[per["F"][i] for i in keys], [per["X"][i] for i in keys]],
                                                  "asi-ratio", k) if keys else None
        res["systems"][k] = block
    if base in pc:
        for k in pc:
            if k == base:
                continue
            for c in CONDS:
                d = stats.paired_diff(pc[k][c], pc[base][c], "asi", k, base, c)
                if d is not None:
                    d["unpaired_diff_of_means"] = _unpaired(pc[k][c], pc[base][c])
                res["contrasts"][f"{k} - {base}: ASI_{c}"] = d
    res["E1"] = res["contrasts"].get(f"{confirm_x} - {base}: ASI_F")
    res["E2"] = {"diff": 0.0, "p": 1.0, "note": f"harness RSI = {rsi_is} (every frozen RSI harness equals H_0; Am37/Am40): 0 by identity"}
    return res


def _end_rate(recs, cond):
    v = [s.get("end") for r in recs for s in (r.get("samples") or {}).get(cond, []) if not s.get("failed")]
    return (sum(1 for x in v if x) / len(v)) if v else None


def _unpaired(a: dict, b: dict):
    if not a or not b:
        return None
    return sum(a.values()) / len(a) - sum(b.values()) / len(b)
