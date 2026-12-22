#!/usr/bin/env python3
"""Compute table of the HarnessRSI paper (tables/cost.tex), generated from the run logs. Read-only, standard library.

Learning (per iteration, stack L):
  row 9   RAID runs/hrsi/{maque,healthbench}-rsi-s{6221,1731,9083}/budget.json (rollouts, tokens per role, wall_s)
  row 7   runs/hrsi/<bench>-gepa-s<seed>/: rollouts/*.jsonl (per-rollout `tokens`), reflection_calls.jsonl (usage),
          final.json (wall_s), rollout_count.json
  row 8   runs/hrsi/<bench>-ace-s<seed>/: rollouts/*.jsonl, llm_calls.jsonl (reflector and curator calls, usage),
          run.json written_at -> final.json finished_at
  rows 5-6  runs/hrsi/<bench>-er-{qwen3-8b,doctor-r1}/: rollouts/*.jsonl, run.json written_at -> final.json finished_at
Inference (per test case, stack A): generate.calls / grade.calls of every summary.sealed.json of the row
  rows 1-3  RAID runs/hbench/test/{mq-id,hb-hard}-row<k>-s<seed>.A/
  rows 5-8  runs/hbench/test/learn/r-{maque,hb}-<method>-*/{mq-id-A/grade,hb-hard/grade-A}/
API spend: RAID runs/hbench/pilot/cost_ledger.jsonl (latest entry per key, usd_list_total); the formal ledger
  runs/hbench/cost_ledger.jsonl was never written (no paid call after the pilot; Am38).

Not in the logs, hence not in the table: GPU hours per run or per stack (the model servers were shared between
concurrent runs and their lifetimes are only partly recorded in runs/hrsi/servers.tsv), energy, and the training of
Doctor-R1 (done by its authors).

Writes tables/cost.tex and RAID runs/hrsi/paper_main/cost_table.json (+ a parse cache next to it).
"""
import datetime
import glob
import json
import os
import statistics as st
import sys

RAID = "/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor"
R = RAID + "/runs/hrsi"
T = RAID + "/runs/hbench/test"
OUT_JSON = R + "/paper_main/cost_table.json"
CACHE = R + "/paper_main/cache/cost_rollouts.json"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TEX = os.path.join(HERE, "..", "..", "tables", "cost.tex")
SEEDS = (6221, 1731, 9083)
JUDGE_ROLES = {"maque": ("patient", "reader"), "healthbench": ("grader",)}
KNOWN_ROLES = {"doctor", "patient", "reader", "grader"}


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def ts(s):
    return datetime.datetime.fromisoformat(s)


_cache = None


def rollout_tokens(run_dir):
    """Sum the per-rollout `tokens` records of one learning run (cached by file size and mtime)."""
    global _cache
    if _cache is None:
        _cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    files = sorted(glob.glob(run_dir + "/rollouts/*.jsonl"))
    sig = "|".join(f"{os.path.basename(f)}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}" for f in files)
    hit = _cache.get(run_dir)
    if hit and hit["sig"] == sig:
        return hit["val"]
    tot = {}
    n = 0
    for f in files:
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                n += 1
                for role, v in (rec.get("tokens") or {}).items():
                    assert role in KNOWN_ROLES, (f, role)
                    d = tot.setdefault(role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
                    for k in d:
                        d[k] += int(v.get(k, 0) or 0)
    val = {"lines": n, "tokens": tot}
    _cache[run_dir] = {"sig": sig, "val": val}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(_cache, open(CACHE, "w"))
    return val


def usage_sum(rows):
    p = sum(int((r.get("usage") or {}).get("prompt_tokens", 0) or 0) for r in rows)
    c = sum(int((r.get("usage") or {}).get("completion_tokens", 0) or 0) for r in rows)
    return p, c


def learn_from_budget(bench, seed):
    b = json.load(open(f"{R}/{bench}-rsi-s{seed}/budget.json"))
    tok = b["tokens"]
    j = [tok[r] for r in JUDGE_ROLES[bench]]
    return {"rollouts": b["rollouts"]["total"], "doc_calls": tok["doctor"]["calls"], "doc_in": tok["doctor"]["prompt_tokens"],
            "doc_out": tok["doctor"]["completion_tokens"], "judge_calls": sum(x["calls"] for x in j),
            "judge_in": sum(x["prompt_tokens"] for x in j), "judge_out": sum(x["completion_tokens"] for x in j),
            "opt_calls": tok["reflector"]["calls"], "opt_in": tok["reflector"]["prompt_tokens"],
            "opt_out": tok["reflector"]["completion_tokens"], "wall_h": b["wall_s"] / 3600.0}


def learn_from_rollouts(bench, name):
    d = f"{R}/{bench}-{name}"
    rt = rollout_tokens(d)
    tok = rt["tokens"]
    rc = json.load(open(d + "/rollout_count.json"))["rollouts"]
    fin = json.load(open(d + "/final.json"))
    run = json.load(open(d + "/run.json"))
    j = [tok.get(r, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}) for r in JUDGE_ROLES[bench]]
    wall_s = (ts(fin["finished_at"]) - ts(run["written_at"])).total_seconds()
    out = {"rollouts": rc, "rollout_lines": rt["lines"], "doc_calls": tok["doctor"]["calls"], "doc_in": tok["doctor"]["prompt_tokens"],
           "doc_out": tok["doctor"]["completion_tokens"], "judge_calls": sum(x["calls"] for x in j),
           "judge_in": sum(x["prompt_tokens"] for x in j), "judge_out": sum(x["completion_tokens"] for x in j),
           "opt_calls": 0, "opt_in": 0, "opt_out": 0, "wall_h": wall_s / 3600.0}
    if os.path.exists(d + "/reflection_calls.jsonl"):       # GEPA
        rows = jl(d + "/reflection_calls.jsonl")
        out["opt_calls"] = len(rows)
        out["opt_in"], out["opt_out"] = usage_sum(rows)
        out["wall_logged_h"] = fin.get("wall_s", 0) / 3600.0
    if os.path.exists(d + "/llm_calls.jsonl"):              # ACE: reflector and curator
        rows = jl(d + "/llm_calls.jsonl")
        out["opt_calls"] = len(rows)
        out["opt_in"], out["opt_out"] = usage_sum(rows)
    return out


def mean_of(runs):
    keys = [k for k in runs[0] if isinstance(runs[0][k], (int, float))]
    m = {k: st.mean(r[k] for r in runs) for k in keys}
    m["rollouts_sd"] = st.stdev(r["rollouts"] for r in runs) if len(runs) > 1 else None
    m["n_runs"] = len(runs)
    return m


def sealed(paths):
    out = []
    for p in paths:
        for f in sorted(glob.glob(p)):
            out.append(json.load(open(f)))
    return out


def infer(summaries, bench):
    if not summaries:
        return None
    doc = [s["generate"]["calls"]["doctor"] for s in summaries]
    out = {"n_runs": len(summaries), "doc_calls": st.mean(d["calls_per_example"] for d in doc),
           "doc_in": st.mean(d["prompt_tokens_per_example"] for d in doc),
           "doc_out": st.mean(d["completion_tokens_per_example"] for d in doc),
           "judge_calls": st.mean(sum(v["calls_per_example"] for v in s["grade"]["calls"].values()) for s in summaries),
           "judge_in": st.mean(sum(v["prompt_tokens_per_example"] for v in s["grade"]["calls"].values()) for s in summaries),
           "judge_out": st.mean(sum(v["completion_tokens_per_example"] for v in s["grade"]["calls"].values()) for s in summaries)}
    if bench == "maque":
        pat = [s["generate"]["calls"]["patient"] for s in summaries]
        out["patient_calls"] = st.mean(d["calls_per_example"] for d in pat)
        out["patient_in"] = st.mean(d["prompt_tokens_per_example"] for d in pat)
        out["patient_out"] = st.mean(d["completion_tokens_per_example"] for d in pat)
    return out


def kpair(a, b):
    return f"{a / 1e3:.1f} / {b / 1e3:.1f}"


def num(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def main():
    rows_learn = {}
    for bench in ("maque", "healthbench"):
        rows_learn[("5", bench)] = mean_of([learn_from_rollouts(bench, "er-qwen3-8b")])
        rows_learn[("6", bench)] = mean_of([learn_from_rollouts(bench, "er-doctor-r1")])
        rows_learn[("7", bench)] = mean_of([learn_from_rollouts(bench, f"gepa-s{s}") for s in SEEDS])
        rows_learn[("8", bench)] = mean_of([learn_from_rollouts(bench, f"ace-s{s}") for s in SEEDS])
        rows_learn[("9", bench)] = mean_of([learn_from_budget(bench, s) for s in SEEDS])
    test = {
        "1": ([f"{T}/mq-id-row1-s*.A/summary.sealed.json"], [f"{T}/hb-hard-row1-s*.A/summary.sealed.json"]),
        "2": ([f"{T}/mq-id-row2-s*.A/summary.sealed.json"], [f"{T}/hb-hard-row2-s*.A/summary.sealed.json"]),
        "3": ([f"{T}/mq-id-row3-s*.A/summary.sealed.json"], [f"{T}/hb-hard-row3-s*.A/summary.sealed.json"]),
        "5": ([f"{T}/learn/r-maque-er-qwen3-8b-t*/mq-id-A/grade/summary.sealed.json"], [f"{T}/learn/r-hb-er-qwen3-8b-t*/hb-hard/grade-A/summary.sealed.json"]),
        "6": ([f"{T}/learn/r-maque-er-doctor-r1-t*/mq-id-A/grade/summary.sealed.json"], [f"{T}/learn/r-hb-er-doctor-r1-t*/hb-hard/grade-A/summary.sealed.json"]),
        "7": ([f"{T}/learn/r-maque-gepa-s*/mq-id-A/grade/summary.sealed.json"], [f"{T}/learn/r-hb-gepa-s*/hb-hard/grade-A/summary.sealed.json"]),
        "8": ([f"{T}/learn/r-maque-ace-s*/mq-id-A/grade/summary.sealed.json"], [f"{T}/learn/r-hb-ace-s*/hb-hard/grade-A/summary.sealed.json"]),
    }
    rows_inf = {k: {"maque": infer(sealed(mq), "maque"), "healthbench": infer(sealed(hb), "healthbench")} for k, (mq, hb) in test.items()}
    for k, v in rows_inf.items():
        assert v["maque"] and v["healthbench"], k

    # API spend: latest ledger entry per key.
    led = {}
    for e in jl(RAID + "/runs/hbench/pilot/cost_ledger.jsonl"):
        led[e["key"]] = e
    usd = sum(e["usd_list_total"] for e in led.values())
    formal = os.path.exists(RAID + "/runs/hbench/cost_ledger.jsonl")
    assert not formal, "a formal cost ledger exists: add it to the table"

    names = {"1": "1 Qwen3-8B", "2": "2 + hand-written", "3": "3 Doctor-R1", "5": "5 Qwen3-8B + retrieval", "6": "6 Doctor-R1 + retrieval",
             "7": "7 GEPA", "8": "8 ACE", "9": "9 \\method{}"}
    L = []
    L += ["% GENERATED by figures/src/cost_table.py (make cost) -- do not edit. Sources: see the script header.",
          "% Every count is a sum over the run logs; means are over iterations (rows 7-9: three seeds) or over test runs.",
          "\\begin{table*}[t]",
          "    \\caption{Compute, summed from the run logs. (a) Learning on the local stack, per iteration (rows 7--9: mean over three seeds; rows 5--6: one run): doctor rollouts (consultations / replies, validation included), calls and tokens (prompt / completion, thinking included) of the doctor and of the local patient, reader and grader, calls and tokens of the optimizer's own model (reflector; for ACE reflector and curator), and wall-clock time. (b) Inference on the sealed tests, per case, mean over the row's test runs (MAQuE Test-ID; HealthBench Test-Hard): calls and tokens of the doctor and of the test-side patient, judge, reader and grader. \\emph{Not measured:} GPU hours and energy. The model servers were shared between concurrent runs (the six row-9 iterations on three doctor and two judge replicas; the 16 runs of rows 5--8 together on one doctor server per model and one judge server), so wall-clock time includes waiting and is not comparable between these two groups. Doctor-R1 was trained by its authors; its training cost is not measured here.}",
          "    \\label{tab:cost}",
          "    \\renewcommand{\\arraystretch}{1.0}",
          "    \\centering \\footnotesize \\setlength{\\tabcolsep}{2.3pt}",
          "    \\begin{tabular}{llrrrrrrrr}",
          "        \\toprule",
          "        \\multicolumn{10}{l}{\\textbf{(a) Learning, per iteration}} \\\\",
          "        & & & \\multicolumn{2}{c}{\\textbf{Doctor}} & \\multicolumn{2}{c}{\\textbf{Local judges}} & \\multicolumn{2}{c}{\\textbf{Optimizer model}} & \\\\",
          "        \\textbf{Benchmark} & \\textbf{Row} & \\textbf{Rollouts} & calls (k) & tokens (M) & calls (k) & tokens (M) & calls & tokens (k) & \\textbf{Wall (h)} \\\\",
          "        \\midrule"]
    for bench, bname in (("maque", "MAQuE"), ("healthbench", "HealthBench")):
        for i, k in enumerate(("5", "6", "7", "8", "9")):
            m = rows_learn[(k, bench)]
            roll = num(m["rollouts"]) + (f"\\ensuremath{{_{{\\pm{num(m['rollouts_sd'])}}}}}" if m["rollouts_sd"] is not None else "")
            opt = (f"{num(m['opt_calls'])} & {num(m['opt_in'] / 1e3)} / {num(m['opt_out'] / 1e3)}" if m["opt_calls"] else "-- & --")
            L.append(f"        {bname if i == 0 else ''} & {names[k]} & {roll} & {m['doc_calls'] / 1e3:.1f} & {m['doc_in'] / 1e6:.1f} / {m['doc_out'] / 1e6:.1f} & "
                     f"{m['judge_calls'] / 1e3:.1f} & {m['judge_in'] / 1e6:.1f} / {m['judge_out'] / 1e6:.1f} & {opt} & {m['wall_h']:.1f} \\\\")
        if bench == "maque":
            L.append("        \\midrule")
    L += ["        \\bottomrule",
          "    \\end{tabular}",
          "",
          "    \\vspace{4pt}",
          "    \\begin{tabular}{lrrrrrrrrrr}",
          "        \\toprule",
          "        \\multicolumn{11}{l}{\\textbf{(b) Inference, per test case} (tokens in thousands, prompt / completion)} \\\\",
          "        & \\multicolumn{6}{c}{\\textbf{MAQuE Test-ID}} & \\multicolumn{4}{c}{\\textbf{HealthBench Test-Hard}} \\\\",
          "        & \\multicolumn{2}{c}{Doctor} & \\multicolumn{2}{c}{Patient} & \\multicolumn{2}{c}{Judge and reader} & \\multicolumn{2}{c}{Doctor} & \\multicolumn{2}{c}{Grader} \\\\",
          "        \\textbf{Row} & calls & tokens & calls & tokens & calls & tokens & calls & tokens & calls & tokens \\\\",
          "        \\midrule"]
    for k in ("1", "2", "3", "5", "6", "7", "8"):
        a, b = rows_inf[k]["maque"], rows_inf[k]["healthbench"]
        L.append(f"        {names[k]} & {a['doc_calls']:.1f} & {kpair(a['doc_in'], a['doc_out'])} & {a['patient_calls']:.1f} & {kpair(a['patient_in'], a['patient_out'])} & "
                 f"{a['judge_calls']:.1f} & {kpair(a['judge_in'], a['judge_out'])} & {b['doc_calls']:.1f} & {kpair(b['doc_in'], b['doc_out'])} & "
                 f"{b['judge_calls']:.1f} & {kpair(b['judge_in'], b['judge_out'])} \\\\")
    L += ["        9 \\method{} & \\multicolumn{10}{c}{$=$ row 1 (every iteration froze at $H_0$)} \\\\",
          "        \\bottomrule",
          "    \\end{tabular}",
          f"    \\par\\smallskip\\raggedright\\footnotesize On MAQuE, ``judge and reader'' sums the judge's calls and the reader's diagnosis call; all test-side roles other than the doctor are gpt-oss-120b. OpenAI API spend: US\\${usd:.2f} in total, all in the pilot (Table~\\ref{{tab:budget}}); no test or learning run after the pilot made a paid call. Failures and truncation per test run: Table~\\ref{{tab:main_integrity}}.",
          "\\end{table*}", ""]
    with open(OUT_TEX, "w") as f:
        f.write("\n".join(L))
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump({"written_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "learning": {f"row{k}/{b}": v for (k, b), v in rows_learn.items()}, "inference": rows_inf,
               "api_usd_pilot_ledger": usd, "formal_ledger_exists": formal}, open(OUT_JSON, "w"), indent=1)
    for (k, b), v in sorted(rows_learn.items()):
        print(f"learn row {k} {b:11s} rollouts {v['rollouts']:.0f} doc {v['doc_calls']:.0f} calls {v['doc_in']/1e6:.2f}/{v['doc_out']/1e6:.2f} M; "
              f"judge {v['judge_calls']:.0f} calls {v['judge_in']/1e6:.2f}/{v['judge_out']/1e6:.2f} M; opt {v['opt_calls']:.0f} calls; wall {v['wall_h']:.2f} h"
              + (f" (logged {v['wall_logged_h']:.2f})" if "wall_logged_h" in v else "") + (f"; lines {v['rollout_lines']:.0f}" if "rollout_lines" in v else ""))
    for k, v in rows_inf.items():
        print("infer row", k, {b: {kk: round(vv, 1) for kk, vv in x.items()} for b, x in v.items()})
    print(f"API spend (pilot ledger, latest entry per key): {usd:.5f}; wrote {os.path.normpath(OUT_TEX)}")


if __name__ == "__main__":
    sys.exit(main())
