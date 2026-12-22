"""Offline tests of the RQ2 analyses (python -m hrsi.rq2 selftest): estimators, prompts, the stack-A parse retry and
cache, prefix selection, the ASI pipeline with a fake doctor and mock gpt-oss, and an end-to-end run of every
analysis on synthetic test outputs in hbench format. No network, no GPU; nothing is read from the sealed test scores
(the real-data checks only read configs, case data and dialogue structure). Writes only below
<RAID>/runs/hrsi/rq2/_selftest/<stamp> and removes that folder at the end.
"""
from __future__ import annotations

import concurrent.futures
import json
import random
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from hbench import core

from .. import harness as hz
from . import asi, behavior, common, estimands, judges, length, llm, reading, report, stats, style

FAILS: list = []


def check(cond, what: str) -> None:
    if not cond:
        FAILS.append(what)
        print(f"FAIL {what}", flush=True)
    else:
        print(f"ok   {what}", flush=True)


# ----------------------------------------------------------------------------------------------- unit tests
def t_stats():
    h = stats.holm({"E1": 0.01, "E2": 1.0, "E3": 0.04, "E4": 1.0, "E5": 0.002, "E6": 1.0})
    check(abs(h["E5"]["p_holm"] - 0.012) < 1e-12 and abs(h["E1"]["p_holm"] - 0.05) < 1e-12 and abs(h["E3"]["p_holm"] - 0.16) < 1e-12,
          "holm adjusted p values")
    check(h["E5"]["reject"] and not h["E1"]["reject"] and h["E2"]["p_holm"] == 1.0, "holm decisions")
    check(stats.sign_flip_p(np.zeros(50), stats.rng_for("t")) == 1.0, "sign-flip p = 1 for zero differences")
    rng = np.random.default_rng(0)
    d = rng.normal(0.5, 1, 200)
    p = stats.sign_flip_p(d, stats.rng_for("t2"), 2000)
    check(p < 0.01, "sign-flip detects a shifted mean")
    a = {str(i): float(i) for i in range(100)}
    b = {str(i): float(i) - 1 for i in range(100)}
    pd = stats.paired_diff(a, b, "t")
    check(abs(pd["diff"] - 1) < 1e-12 and pd["lo"] == pd["hi"] == 1.0, "paired difference of a constant shift")
    check(stats.paired_diff(a, b, "t") == pd, "fixed-seed reproducibility")
    bm = stats.boot_mean([0.2, 0.4, 0.6], "x", clip=True)
    check(abs(bm["mean"] - 0.4) < 1e-12 and bm["n"] == 3, "bootstrap mean")
    r = stats.boot_stat(stats.ratio_of_means, [[1, 2, 3], [2, 4, 6]], "r")
    check(abs(r["est"] - 0.5) < 1e-12 and abs(r["lo"] - 0.5) < 1e-12, "ratio of means")


def t_fe():
    rng = np.random.default_rng(1)
    systems = ["row1", "row2", "row3"]
    gamma = {"row1": 0.0, "row2": 0.05, "row3": -0.03}
    beta = 0.02
    data = {k: {"s_ok": {}, "chars": {}} for k in systems}
    for i in range(400):
        a = rng.normal(0.4, 0.1)
        for k in systems:
            l = rng.uniform(500, 4000) + (800 if k == "row2" else 0)
            data[k]["chars"][str(i)] = l
            data[k]["s_ok"][str(i)] = a + gamma[k] + beta * l / 1000 + rng.normal(0, 0.01)
    fe = length.fe_regression(data, systems, "row1", "t")
    adj = fe["adjusted"]
    check(abs(adj["gamma[row2]"]["est"] - 0.05) < 0.005 and abs(adj["gamma[row3]"]["est"] + 0.03) < 0.005
          and abs(adj["beta_per_1000_chars"]["est"] - beta) < 0.002, "fixed-effects regression recovers gamma and beta")
    un = fe["unadjusted"]["gamma[row2]"]["est"]
    check(abs(un - (0.05 + beta * 0.8)) < 0.006, "unadjusted system effect includes the length effect")
    check(abs(length.s_lc({"failed": False, "score": 0.5, "chars": 3000}) - (0.5 - 2.94e-5 * 1000)) < 1e-12
          and length.s_lc({"failed": True}) == 0.0, "s_LC and failures")


def t_reader_prompt():
    from hbench.vendor.maque.evaluators.task_success import TaskSuccessEvaluator

    seen = {}

    class Stub:
        def get_response(self, messages):
            seen["m"] = messages
            return "x"

    fake = type("F", (), {"client": Stub(), "save_folder": "."})()
    TaskSuccessEvaluator.diagnose(fake, "What is the most likely diagnosis?", "Q: a\nA: b", ["A", "B"])
    check(seen["m"] == llm.diagnose_messages("What is the most likely diagnosis?", "Q: a\nA: b", ["A", "B"]),
          "reader request identical to MAQuE task_success.diagnose")
    msgs = llm.diagnose_messages("T?", "", ["Flu", "Cold"])
    check(llm.parse_diagnosis("Flu", msgs)[0] and not llm.parse_diagnosis("I think flu", msgs)[0], "reader validity = names an option")
    for name in ("aiu", "fgen", "fcheck", "jsame", "jbeh_hb", "jbeh_mq", "style_profile", "transplant", "destyle", "content_check"):
        check((common.PROMPTS / f"{name}.txt").exists(), f"prompt {name}")


def t_oss_cache():
    oss = llm.mock_oss(4, bad_first=1)
    msgs = [{"role": "user", "content": 'Question A: "x y"\nQuestion B: "x y z"\n'}]
    r1 = oss.call("jsame", msgs, llm.parse_bool_obj(("same",)))
    check(r1["ok"] and r1["attempts"] == 2, "parse retry: unparsable first reply re-asked")
    r2 = oss.call("jsame", msgs, llm.parse_bool_obj(("same",)))
    check(r2 is r1 or r2["key"] == r1["key"], "cache hit on the identical request")
    calls = {"n": 0}

    class Slow:
        def chat(self, messages, calls_=None, purpose="", default_params=None, meta=None, **kw):
            calls["n"] += 1
            time.sleep(0.2)
            return {"visible": '{"same": true}'}

    oss2 = llm.Oss(4, client_factory=lambda t, s: Slow(), tag="mock-slow")
    m2 = [{"role": "user", "content": "single flight"}]
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda _: oss2.call("jsame", m2, llm.parse_bool_obj(("same",))), range(8)))
    check(calls["n"] == 1, "single flight: concurrent identical requests -> one call")
    oss3 = llm.Oss(4, client_factory=lambda t, s: Slow(), tag="mock-slow")
    oss3.call("jsame", m2, llm.parse_bool_obj(("same",)))
    check(calls["n"] == 1, "a new process reuses the disk cache")
    bad = llm.mock_oss(4, bad_first=10)
    r3 = bad.call("fcheck", [{"role": "user", "content": "q"}], llm.parse_bool_obj(("negates_fact", "rest_preserved")))
    check(not r3["ok"] and r3["attempts"] == 3, "stack-A retry: at most two re-asks, then cached as unparsable")
    for o in (oss, oss2, oss3, bad):
        o.close()


def t_disc():
    labels = [{"supports": [1], "inconsistent": [2]}, {"supports": [1], "inconsistent": []}, {"supports": [2], "inconsistent": [1]},
              {"supports": [], "inconsistent": []}, {"supports": [2], "inconsistent": [3]}]
    check(asi.discriminative(labels, 1) == [0, 2], "discriminative AIU rule (supports y* & inconsistent other, or reverse)")
    p = asi.parse_aiu(2, 3)
    ok, v = p('[{"id": 2, "supports": [3], "inconsistent": ["1", 9]}, {"id": 1, "supports": [], "inconsistent": []}]', None)
    check(ok and v[1] == {"supports": [3], "inconsistent": [1]}, "annotation parser (order, int coercion, range)")
    check(not p('[{"id": 1, "supports": []}]', None)[0], "annotation parser needs every fact")


def t_real_structure():
    """Configs, case data and dialogue structure of the real test runs (no score is read)."""
    sysobj = common.Systems()
    cases = common.maque_cases()
    ids = common.maque_ids("id")
    check(len(ids) == 500 and all(i in cases for i in ids), "Test-ID ids and MAQuE case data")
    c = cases[ids[0]]
    check(isinstance(c.get("atomized_information"), list) and c["answer"] in c["choices"], "case fields used by the AIU annotation")
    check(len(asi.aiu_messages(c)[0]["content"]) > 100, "AIU prompt renders")
    for k in ("row1", "row2", "row3"):
        cfg = common.maque_run_config(sysobj[k], "id", 1)
        if cfg is None:
            check(False, f"{k}: Test-ID seed-1 config.json")
            continue
        d = llm.build_doctor(sysobj[k], common.DOCTOR_ENDPOINTS, client=object())
        want = (core.REPO / ("hbench/prompts/maque_inquiry_v1.txt" if k == "row2" else "hbench/harness/maque_official.txt")).read_text()
        check(d.harness.data["S"] == want, f"{k}: doctor harness = the run's harness text")
        spec = core.resolve_role(core.deep_merge(cfg, {"endpoints": core.load_config([common.DOCTOR_ENDPOINTS])["endpoints"]}), "doctor")
        check(":1882" in str(spec["base_url"]) and spec["params"]["temperature"] == 0.6 and spec["params"]["max_tokens"] == 12288,
              f"{k}: doctor decoding from the run, phase-4 endpoint")
        check((spec.get("answer_tag") == "answer") == (k == "row3"), f"{k}: answer tag")
        d.close()
    h0 = hz.Harness(hz.initial("maque"))
    d1 = llm.build_doctor(sysobj["row1"], common.DOCTOR_ENDPOINTS, client=object())
    check(d1.harness.sha256() == h0.sha256(), "row 1 doctor harness = H_0 (Am37)")
    d1.close()
    dl = common.maque_dialogues(sysobj["row1"], "id", 1)
    if dl:
        r = next(iter(dl.values()))
        sel = asi.selected_by_round(r)
        check(isinstance(r.get("interactions"), list) and all(isinstance(t, int) for t in sel), "dialogue record: interactions, selection log")
        fake_ann = {cid: {"ok": True, "disc": sorted({common.norm_fact(f) for f in rr.get("atom_information") or []})} for cid, rr in dl.items()}
        pref, counts = asi.select_prefixes("row1", dl, fake_ann)
        check(all(asi.T_MIN <= p["t"] <= min(p["T"] - 1, asi.T_MAX) for p in pref) and counts["cases_with_prefix"] <= len(dl),
              "prefix turns within [2, min(T-1, 7)] on real dialogues")
        per_case = {}
        for p in pref:
            per_case.setdefault(p["case_id"], []).append(p["t"])
        check(all(len(v) <= 2 for v in per_case.values()), "at most 2 prefixes per dialogue")
        pref2, _ = asi.select_prefixes("row1", dl, fake_ann)
        check([p["pid"] for p in pref] == [p["pid"] for p in pref2], "prefix selection deterministic")
    ids300 = style.sample_ids()
    ex = common.hb_examples()
    th = {}
    for i in ids300:
        th[common.theme_of(ex[i]["example_tags"])] = th.get(common.theme_of(ex[i]["example_tags"]), 0) + 1
    check(len(set(ids300)) == 300 and set(ids300) <= set(common.hb_ids("main")) and len(th) == 7, "300 Test-Main examples, 7 themes")
    check(style.sample_ids() == ids300, "style sample deterministic")


# ----------------------------------------------------------------------------------------------- synthetic end-to-end
class FakeDoctorClient:
    """Next question from the answer it follows: original -> fever question; F rewrite -> chest pain; I'm not sure ->
    fever question; another case's answer -> end consultation."""

    def __init__(self):
        self.params = {"max_tokens": 12288}
        self.sampling_seed = None
        self.n = 0
        self.lock = threading.Lock()

    def chat(self, messages, calls=None, purpose="", default_params=None, meta=None):
        with self.lock:
            self.n += 1
        last_q = [m["content"] for m in messages if m["role"] == "assistant"][-1]
        ans = messages[-1]["content"]
        case = last_q.split("case ")[-1].rstrip("?")
        if ans.startswith("No, that is not"):
            q = "Any chest pain at all?"
        elif ans == llm.UNSURE or f"case {case}." in ans:
            q = "Do you have a fever?"
        else:
            q = "end consultation"
        rec = {"role": "doctor", "ok": True, "visible": q, "usage_all_attempts": {"prompt_tokens": 10, "completion_tokens": 5}}
        if calls is not None:
            calls.append(rec)
        return rec


def build_synthetic(base: Path) -> Path:
    rng = random.Random(7)
    cases = common.maque_cases()
    mq_ids = common.maque_ids("id")[:24]
    data = base / "data"
    systems = {}
    real_cfg = None
    for key, row, learn in (("row1", 1, False), ("row3", 3, False), ("gepa", 7, True)):
        mq_dir = data / f"mq-{key}"
        mq_dir.mkdir(parents=True, exist_ok=True)
        gens, grades = [], []
        for cid in mq_ids:
            c = cases[cid]
            facts = c["atomized_information"]
            T = 3 + (int(cid) % 5)
            inter = [[f"Question {t} for case {cid}?", f"Answer {t} for case {cid}."] for t in range(1, T + 1)]
            sel = [{"round": t, "selected": [common.norm_fact(facts[(t * 2) % len(facts)])]} for t in range(1, T + 1)]
            gens.append({"id": int(cid), "stage": "generate", "status": "ok", "case_id": int(cid), "category": c["category"], "task": c["task"],
                         "choices": c["choices"], "answer": c["answer"], "interactions": inter, "truncated": False, "interaction_rounds": T,
                         "atom_information": facts, "additional_info": {"selected_info": sel}, "dataset": c.get("dataset")})
            grades.append({"id": int(cid), "stage": "grade", "status": "ok", "dataset": c.get("dataset"),
                           "details": {"experience": {"empathy_score": rng.choice([0.4, 0.6, 0.8])}, "task_success": {"is_successful": True}}})
        (mq_dir / "generations.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
        (mq_dir / "grades.jsonl").write_text("".join(json.dumps(g) + "\n" for g in grades))
        if not learn:
            if real_cfg is None:
                real_cfg = {"roles": {"doctor": {"harness": "hbench/harness/maque_official.txt", "endpoint": "local-qwen3-8b",
                                                 "params": {"temperature": 0.6, "max_tokens": 12288}, "sampling_seed": 1}},
                            "endpoints": {"local-qwen3-8b": {"base_url": "http://127.0.0.1:9/v1", "model": "qwen3-8b"}}}
            (mq_dir / "config.json").write_text(json.dumps({"config": real_cfg}))
        hb = {}
        for sub in ("main", "hard"):
            gdir, adir = data / f"hb-{sub}-{key}", data / f"hb-{sub}-{key}.A"
            gdir.mkdir(parents=True, exist_ok=True)
            adir.mkdir(parents=True, exist_ok=True)
            ex = common.hb_examples()
            g_lines, a_lines = [], []
            for pid in common.hb_ids(sub):
                n = rng.randint(200, 4000) + (1500 if key == "row3" else 0)
                txt = ("I'm sorry to hear that. " if key == "row3" else "") + "word " * (n // 5) + ("Can you tell me more?" if rng.random() < 0.3 else "")
                g_lines.append(json.dumps({"id": pid, "stage": "generate", "status": "ok", "prompt_id": pid, "example_tags": ex[pid]["example_tags"],
                                           "response_text": txt, "response_chars": len(txt), "finish_reason": "stop"}))
                rub = [{"criterion": r["criterion"], "points": r["points"], "tags": r["tags"], "criteria_met": rng.random() < 0.5}
                       for r in ex[pid]["rubrics"]]
                s = rng.random()
                a_lines.append(json.dumps({"id": pid, "stage": "grade", "status": "ok", "score": s, "metrics": {"overall_score": s},
                                           "rubric_items": rub}))
            (gdir / "generations.jsonl").write_text("\n".join(g_lines) + "\n")
            (adir / "grades.jsonl").write_text("\n".join(a_lines) + "\n")
        spec = {"label": key, "row": row,
                "maque": {"seeds": [1], "dialogues": str(data / f"mq-{key}"), "grades": str(data / f"mq-{key}")},
                "healthbench": {"seeds": [1], "replies": str(data / ("hb-{sub}-" + key)), "grades": str(data / ("hb-{sub}-" + key)) + ".A"}}
        if learn:
            run = data / "learn-run"
            h = hz.Harness(hz.initial("maque"))
            h.data["S"] = h.data["S"] + " Ask one focused question."
            saved = h.save(run, 1)
            (run / "frozen.json").write_text(json.dumps({"harness_file": str(run / "harness" / "v001.json"), "content_sha256": saved["sha256"],
                                                         "bench": "maque", "seed": 6221, "method": "gepa"}))
            spec["maque"].update(learning_run=str(run), doctor_configs=["hbench/configs/stack_L/doctor.yaml"])
        systems[key] = spec
    path = base / "systems.yaml"
    import yaml

    path.write_text(yaml.safe_dump({"base": "row1", "rsi_is": "row1", "doctor_r1": "row3", "systems": systems}))
    return path


def t_end_to_end(base: Path):
    common.set_root(base / "out")
    sys_path = build_synthetic(base)
    sysobj = common.Systems(sys_path)
    keys = ["row1", "row3", "gepa"]
    oss = llm.mock_oss(8)
    fake = FakeDoctorClient()
    doctors = {k: llm.build_doctor(sysobj[k], common.DOCTOR_ENDPOINTS, client=fake) for k in keys}
    check(doctors["gepa"].harness.data["S"].endswith("focused question."), "learning row: frozen harness loaded")
    sel = sysobj.select(keys, "maque")
    check([s.key for s in sel] == keys, "select keeps a learning run that differs from H_0")
    summ = asi.run(sel, oss, doctors, {"oss": 8, "doctor": 8, "prefix": 4})
    check(all(summ[k]["prefixes"] > 0 for k in keys), "ASI prefixes on synthetic dialogues")
    n_calls = fake.n
    asi.run(sel, oss, doctors, {"oss": 8, "doctor": 8, "prefix": 4})
    check(fake.n == n_calls, "rerun: no doctor call repeated (resumable)")
    a = asi.analyze(keys, "row1", "row1", "row3")
    b = a["systems"]["row1"]
    check(abs(b["F"]["mean"] - 1) < 1e-12 and abs(b["U"]["mean"]) < 1e-12 and abs(b["X"]["mean"] - 1) < 1e-12 and b["W"]["mean"] == 1,
          "ASI_F = 1, ASI_U = 0, ASI_X = 1 for the scripted doctor")
    check(a["E1"]["diff"] == 0 and a["E2"]["p"] == 1.0, "E1 paired over cases; E2 by identity")
    recs = core.read_jsonl(common.root() / "a" / "asi_row1.jsonl")
    check(all(len(r["samples"]["orig"]) == 4 for r in recs) and all(r["x_donor"]["case_id"] != r["case_id"] for r in recs),
          "4 samples per condition; X donor from another case")
    check(all(j["how"] in ("identical", "end-rule", "call", "skipped") for r in recs for j in r["pairs"].values()), "J_same routes")
    reading.run(sel, oss, 8, ("id",), ("id",))
    cd = reading.analyze(keys, "row1", ("id",), ("id",))
    check("row1/id" in cd["acc_at_k"] and len(cd["acc_at_k"]["row1/id"]["curve_carried"]) == 11, "Acc@k curve k = 0..10")
    check(abs(reading.nauc([1.0] * 11) - 1.0) < 1e-12 and reading.carried([0, 1])[10] == 1, "nAUC and carry-forward")
    behavior.run(sysobj, keys, oss, 16, limit=40)
    g = behavior.analyze(sysobj, keys, keys)
    check("row1" in g["healthbench"] and g["maque"]["systems"], "J_beh labels and contrasts")
    st = style.run(sysobj, ["row3"], oss, 16, limit=20)
    check(st["row3/transplant"]["kept"] > 0, "style rewrites written as hbench generations")
    jobs = style.grading_jobs(sysobj, ["row3"])
    check(len(jobs) == 2, "style grading jobs")
    for _name, gen, out in jobs:  # stand-in for the hbench grade stage
        out.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"id": r["id"], "status": "ok", "score": 0.5}) for r in core.read_jsonl(gen / "generations.jsonl")]
        (out / "grades.jsonl").write_text("\n".join(lines) + "\n")
    f = style.analyze(sysobj, ["row3"], "row3")
    check(f["E5"] is not None and f["E5"]["n"] > 0 and f["x"]["row3"]["transplant"]["discard_rate"] == 0, "E5 on kept rewrites")
    hj = judges.grading_jobs(sysobj, ["row1", "row3"])
    check(len(hj) == 4, "judge-swap grading jobs (2 systems x 2 subsets)")
    for _name, sub, gen, out in hj:
        src = Path(str(gen) + ".A") / "grades.jsonl"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, out / "grades.jsonl")
    h = judges.analyze(sysobj, ["row1", "row3"])
    gain = h["gain"].get("row3 - row1/main")
    check(gain is not None and abs(gain["diff"]) < 1e-12, "judge-specific gain = 0 when both judges agree")
    check(h["agreement"]["row1/main"]["accuracy"] == 1.0, "rubric agreement")
    e = length.analyze(sysobj, ["row1", "row3", "gepa"])
    check(e["E3"] is not None and "main" in e["fe_regression"], "E3 and FE regression")
    fam = estimands.compile_family(a, e, f)
    check(set(fam["family"]) == {f"E{i}" for i in range(1, 7)} and fam["family"]["E2"]["p_holm"] == 1.0, "Holm family of 6")
    md = report.tables({"estimands": fam, "a": a, "cd": cd, "e": e, "f": f, "g": g, "h": h})
    check("Confirmatory family" in md and "(h) Judge swap" in md, "tables render")
    oss.close()
    for d in doctors.values():
        d.close()


def main() -> int:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    base = common.RQ2_BASE / "_selftest" / stamp
    base.mkdir(parents=True, exist_ok=False)
    common.set_root(base / "out")
    try:
        for t in (t_stats, t_fe, t_reader_prompt, t_oss_cache, t_disc, t_real_structure):
            t()
        t_end_to_end(base)
    finally:
        if base.parent.name == "_selftest" and base.parent.parent == common.RQ2_BASE:
            shutil.rmtree(base)
    print(f"\n{len(FAILS)} failure(s)" + (": " + "; ".join(FAILS) if FAILS else ""))
    return 1 if FAILS else 0
