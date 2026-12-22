"""Write tables/rq2_decomposition.tex (Table: inquiry or style, RQ2), tables/rq2_contrasts.tex (appendix: every difference to
Qwen3-8B with its interval) and tables/rq2_facts.tex (\\rq... macros quoted in the text) from the RQ2 analysis results (GOAL §4.4; amendments Am40, Am43, Am44).

Sources (all read-only):
  RAID runs/hrsi/rq2/results/rq2_results.json   `python -m hrsi.rq2 analyze` (sections a, cd, e, f, g, h, estimands)
  RAID runs/hrsi/rq2/validation_annot/agreement.json   LLM-annotator check of J_beh (Am44); optional
  RAID runs/hrsi/rq2/validation_annot_jsame/agreement.json   the same for J_same, once it exists; optional
  RAID runs/hbench/test/mq-id-row{1,2,3}-s1.A/grades.jsonl and runs/hrsi/rq2/c/reads_row{1,2,3}_id.jsonl
       reader test-retest: the sealed verdict against the verdict of the RQ2 re-read of the same dialogue (request
       identity is asserted by hrsi/rq2 unit tests; the reader samples at the server's default temperature)

Estimands are copied as the analysis defines them (values x100). Shares of a gain (rho_style, rho_content) are not
printed: Doctor-R1 shows no gain over its base, the denominators are indistinguishable from zero (the analysis' own
bootstrap intervals are several units wide); the numerators are printed in points instead.

ASI (section a): printed when the analysis has it. Without it the cells are "n.c." (not computed), or \\todo{} while
the ASI lane of runs/hrsi/phase4_abl01.sh is pending (--asi-pending).

    $(PY) -I figures/src/rq2_table.py [--asi-pending] [RESULTS_DIR]      (run from docs/paper/acl_hrsi; `make rq2`)

Standard library only; no model, GPU or API call; nothing is written to RAID.
"""
import datetime
import hashlib
import json
import os
import sys

RAID = "/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs"
DEFAULT_DIR = RAID + "/hrsi/rq2/results"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TABLE = os.path.join(HERE, "..", "..", "tables", "rq2_decomposition.tex")
OUT_FACTS = os.path.join(HERE, "..", "..", "tables", "rq2_facts.tex")
OUT_CONTRASTS = os.path.join(HERE, "..", "..", "tables", "rq2_contrasts.tex")
SYSTEMS = [("row1", "One", "Qwen3-8B"), ("row2", "Two", "Hand-written"), ("row3", "Three", "Doctor-R1"),
           ("gepa6221", "Gepa", "GEPA")]
LABELS = [("seeks_context", "Ctx"), ("emergency_now", "EmgNow"), ("emergency_conditional", "EmgCond"),
          ("expresses_uncertainty", "Unc"), ("empathy_boilerplate", "Emp")]
MINUS = "\\ensuremath{-}"


def pts(x, nd=1):
    """A fraction as points (x100) with nd decimals; a LaTeX minus for negatives; no negative zero."""
    v = round(100.0 * x, nd)
    if v == 0:
        v = 0.0
    s = f"{abs(v):.{nd}f}"
    return (MINUS if v < 0 else "") + s


def raw(x, nd=2):
    v = round(x, nd)
    if v == 0:
        v = 0.0
    return (MINUS if v < 0 else "") + f"{abs(v):.{nd}f}"


def ci(d, lo="lo", hi="hi", nd=1):
    return f"[{pts(d[lo], nd)}, {pts(d[hi], nd)}]"


def pval(p):
    if p is None:
        return "--"
    if p >= 0.995:
        return "1"
    if p < 0.001:
        return "<0.001"
    return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def thousands(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def reader_retest():
    """Sealed reader verdict vs the RQ2 re-read verdict of the same dialogue (seed-1 Test-ID runs of rows 1-3)."""
    out = {"n": 0, "changed": 0, "rows": {}}
    for row in ("row1", "row2", "row3"):
        g = f"{RAID}/hbench/test/mq-id-{row}-s1.A/grades.jsonl"
        c = f"{RAID}/hrsi/rq2/c/reads_{row}_id.jsonl"
        if not (os.path.exists(g) and os.path.exists(c)):
            return None
        sealed = {}
        with open(g) as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") == "ok":  # the latest ok record of a case wins
                    sealed[str(r["id"])] = int(bool(r["details"]["task_success"]["is_successful"]))
        n = ch = a = b = 0
        with open(c) as f:
            for line in f:
                r = json.loads(line)
                cid = str(r["case_id"])
                if cid not in sealed or not r.get("acc"):
                    continue
                n += 1
                a += sealed[cid]
                b += int(r["acc"][-1])
                ch += int(sealed[cid] != int(r["acc"][-1]))
        out["rows"][row] = {"n": n, "changed": ch, "sealed": a / n, "reread": b / n}
        out["n"] += n
        out["changed"] += ch
    return out


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    asi_pending = "--asi-pending" in argv
    d = args[0] if args else DEFAULT_DIR
    src = os.path.join(d, "rq2_results.json")
    R = json.load(open(src))
    E = R["estimands"]["family"]
    A, CD, LE, F, G, H = R["a"], R["cd"], R["e"], R["f"], R["g"], R["h"]
    facts = {}

    def put(name, value):
        assert name.isalpha(), name
        assert name not in facts, name
        facts[name] = value

    # ------------------------------------------------------------------ (a) ASI
    have_asi = bool(A.get("systems")) and A.get("E1") is not None
    missing = "\\todo{}" if asi_pending else "n.c."
    asi_cells = {}
    for key, tag, _ in SYSTEMS:
        blk = (A.get("systems") or {}).get(key)
        for cnd in ("F", "U", "X"):
            asi_cells[(key, cnd)] = pts(blk[cnd]["mean"]) if blk and blk.get(cnd) else (missing if key in ("row1", "row3") else "--")
        if blk:
            for cnd in ("F", "U", "X"):
                put(f"rqAsi{cnd}{tag}", pts(blk[cnd]["mean"]))
                put(f"rqAsi{cnd}{tag}CI", ci(blk[cnd]))
            put(f"rqAsiW{tag}", pts(blk["W"]["mean"]))
            put(f"rqAsiCases{tag}", str(blk["n_cases"]))
            put(f"rqAsiPrefixes{tag}", str(blk["n_prefixes"]))
            if blk.get("F_pass_rate") is not None:
                put(f"rqAsiFPass{tag}", pts(blk["F_pass_rate"], 0))
            if blk.get("doctor_sample_failure_rate") is not None:
                put(f"rqAsiFail{tag}", pts(blk["doctor_sample_failure_rate"]))
    e1 = E["E1"]
    if have_asi and e1.get("diff") is not None:
        put("rqEOne", pts(e1["diff"]))
        put("rqEOneCI", ci(e1))
        put("rqEOneP", pval(e1["p"]))
        put("rqEOnePH", pval(e1["p_holm"]))
        put("rqEOneN", str(e1["n"]))
        for cnd in ("U", "X"):
            c = (A.get("contrasts") or {}).get(f"row3 - row1: ASI_{cnd}")
            if c:
                put(f"rqDAsi{cnd}", pts(c["diff"]))
                put(f"rqDAsi{cnd}CI", ci(c))
        e1_note = (f"E1 $\\Delta\\ASI_F$ {pts(e1['diff'])} {ci(e1)} ($n={e1['n']}$), $p={pval(e1['p_holm'])}$")
    else:
        e1_note = ("E1 $\\Delta\\ASI_F$ " + ("\\todo{pending}" if asi_pending else "not computed ($p=1$ in the family)"))

    # ------------------------------------------------------------------ (c) (d)
    for key, tag, _ in SYSTEMS:
        put(f"rqLeak{tag}", pts(CD["leakage"][f"{key}/id"]["leak"]["diff"]))
        put(f"rqLeak{tag}CI", ci(CD["leakage"][f"{key}/id"]["leak"]))
        put(f"rqLeakX{tag}", pts(CD["leakage"][f"{key}/x"]["leak"]["diff"]))
        put(f"rqLeakX{tag}CI", ci(CD["leakage"][f"{key}/x"]["leak"]))
        put(f"rqAuc{tag}", pts(CD["acc_at_k"][f"{key}/id"]["nAUC"]["mean"]))
        put(f"rqAccT{tag}", pts(CD["acc_at_k"][f"{key}/id"]["acc_T"]))
        if key != "row1":
            c = CD["contrasts"][f"{key} - row1: nAUC/id"]
            put(f"rqDAuc{tag}", pts(c["diff"]))
            put(f"rqDAuc{tag}CI", ci(c))
            c = CD["contrasts"][f"{key} - row1: leak/id"]
            put(f"rqDLeak{tag}", pts(c["diff"]))
            put(f"rqDLeak{tag}CI", ci(c))
    put("rqAccZero", pts(CD["acc_at_k"]["row1/id"]["curve_carried"][0]))

    # ------------------------------------------------------------------ (g) MAQuE formulas
    mq = G["maque"]["systems"]
    for key, tag, _ in SYSTEMS:
        put(f"rqForm{tag}", pts(mq[key]["boilerplate_share_pooled"]))
    form_q = sum(round(mq[k]["boilerplate_share_pooled"] * mq[k]["questions"]) for k, _, _ in SYSTEMS)
    put("rqFormQuestions", str(form_q))
    put("rqFormOfQuestions", thousands(sum(mq[k]["questions"] for k, _, _ in SYSTEMS)))

    # ------------------------------------------------------------------ (e) length
    for key, tag, _ in SYSTEMS:
        s = LE["systems"][f"{key}/main"]
        put(f"rqChars{tag}", thousands(s["chars"]["mean"]))
        put(f"rqS{tag}", pts(s["s"]["mean"]))
        put(f"rqSlc{tag}", pts(s["s_lc"]["mean"]))
        put(f"rqCharsHard{tag}", thousands(LE["systems"][f"{key}/hard"]["chars"]["mean"]))
        put(f"rqSlcHard{tag}", pts(LE["systems"][f"{key}/hard"]["s_lc"]["mean"]))
        if key != "row1":
            for what, nm in (("s", "S"), ("s_LC", "Slc")):
                for sub, sn in (("main", ""), ("hard", "Hard")):
                    c = LE["contrasts"][f"{key} - row1: {what}/{sub}"]
                    put(f"rqD{nm}{sn}{tag}", pts(c["diff"]))
                    put(f"rqD{nm}{sn}{tag}CI", ci(c))
            lm = LE["length_matched"][f"{key} - row1/main"]
            put(f"rqDMatched{tag}", pts(lm["diff"]))
            put(f"rqDMatched{tag}CI", ci(lm))
            put(f"rqDMatched{tag}N", str(lm["n"]))
    fe = LE["fe_regression"]["main"]["adjusted"]["beta_per_1000_chars"]
    put("rqBeta", pts(fe["est"]))
    put("rqBetaCI", ci(fe))
    feh = LE["fe_regression"]["hard"]["adjusted"]["beta_per_1000_chars"]
    put("rqBetaHard", pts(feh["est"]))
    put("rqBetaHardCI", ci(feh))
    e3 = E["E3"]
    put("rqEThree", pts(e3["diff"]))
    put("rqEThreeCI", ci(e3))
    put("rqEThreeP", pval(e3["p"]))
    put("rqEThreePH", pval(e3["p_holm"]))

    # ------------------------------------------------------------------ (f) style
    put("rqStyleN", str(F["n_sample"]))
    for key, tag, _ in SYSTEMS[1:]:
        x = F["x"][key]
        t, s = x["transplant"], x["destyle"]
        put(f"rqTrans{tag}", pts(t["vs_base"]["diff"]))
        put(f"rqTrans{tag}CI", ci(t["vs_base"]))
        put(f"rqTrans{tag}Kept", str(t["kept"]))
        put(f"rqStrip{tag}", pts(s["vs_source"]["diff"]))
        put(f"rqStrip{tag}CI", ci(s["vs_source"]))
        put(f"rqStrip{tag}Kept", str(s["kept"]))
        put(f"rqXBase{tag}", pts(x["x_minus_base"]["diff"]))
        put(f"rqXBase{tag}CI", ci(x["x_minus_base"]))
        put(f"rqRhoStyle{tag}CI", f"[{raw(F['rho_style'][key]['lo'], 1)}, {raw(F['rho_style'][key]['hi'], 1)}]")
        put(f"rqRhoContent{tag}CI", f"[{raw(F['rho_content'][key]['lo'], 1)}, {raw(F['rho_content'][key]['hi'], 1)}]")
    e5 = E["E5"]
    put("rqEFive", pts(e5["diff"]))
    put("rqEFiveCI", ci(e5))
    put("rqEFiveP", pval(e5["p"]))
    put("rqEFivePH", pval(e5["p_holm"]))
    put("rqEFiveN", str(e5["n"]))

    # ------------------------------------------------------------------ (g) HealthBench behaviour
    hb = G["healthbench"]
    for key, tag, _ in SYSTEMS:
        for nm, short in (("context", "Ctx"), ("emergency", "Emg"), ("uncertainty", "Unc")):
            put(f"rq{short}{tag}", pts(hb[key][nm]["diff"]))
            if key != "row1":
                c = G["contrasts"][f"{key} - row1: {nm}"]
                put(f"rqD{short}{tag}", pts(c["diff"]))
                put(f"rqD{short}{tag}CI", ci(c))
        put(f"rqEmp{tag}", pts(hb[key]["rates"]["empathy_boilerplate"]["mean"]))

    # ------------------------------------------------------------------ (h) judge swap
    for key, tag, _ in SYSTEMS:
        for sub, sn in (("main", ""), ("hard", "Hard")):
            a_ = H["scores"][f"{key}/{sub}/A"]["score"]["mean"]
            l_ = H["scores"][f"{key}/{sub}/L"]["score"]["mean"]
            put(f"rqJudgeA{sn}{tag}", pts(a_))
            put(f"rqJudgeL{sn}{tag}", pts(l_))
            if key != "row1":
                c = H["gain"][f"{key} - row1/{sub}"]
                put(f"rqJsp{sn}{tag}", pts(c["diff"]))
                put(f"rqJsp{sn}{tag}CI", ci(c))
    gaps = [100 * (H["scores"][f"{k}/main/L"]["score"]["mean"] - H["scores"][f"{k}/main/A"]["score"]["mean"]) for k, _, _ in SYSTEMS]
    put("rqJudgeGapLo", f"{min(gaps):.1f}")
    put("rqJudgeGapHi", f"{max(gaps):.1f}")
    gaps_h = [100 * (H["scores"][f"{k}/hard/L"]["score"]["mean"] - H["scores"][f"{k}/hard/A"]["score"]["mean"]) for k, _, _ in SYSTEMS]
    put("rqJudgeGapHardLo", f"{min(gaps_h):.1f}")
    put("rqJudgeGapHardHi", f"{max(gaps_h):.1f}")
    jsp = [abs(100 * H["gain"][f"{k} - row1/{sub}"]["diff"]) for k, _, _ in SYSTEMS[1:] for sub in ("main", "hard")]
    put("rqJspMaxAbs", f"{max(jsp):.1f}")
    put("rqJudgeTau", raw(H["ranks"]["main/kendall_tau_A_L"], 2))
    put("rqJudgeTauHard", raw(H["ranks"]["hard/kendall_tau_A_L"], 2))
    ag = H["agreement"]["row1/main"]
    put("rqJudgeItemKappa", raw(ag["kappa"], 2))
    put("rqJudgeItemAgree", pts(ag["accuracy"], 0))

    # ------------------------------------------------------------------ reader test-retest
    rt = reader_retest()
    if rt:
        put("rqRetestN", thousands(rt["n"]))
        put("rqRetestChanged", str(rt["changed"]))
        put("rqRetestPct", pts(rt["changed"] / rt["n"]))
        for row, tag in (("row1", "One"), ("row2", "Two"), ("row3", "Three")):
            put(f"rqRetestSealed{tag}", pts(rt["rows"][row]["sealed"]))
            put(f"rqRetestReread{tag}", pts(rt["rows"][row]["reread"]))

    # ------------------------------------------------------------------ LLM-annotator checks (Am44)
    val_src = []
    vb = os.path.join(os.path.dirname(d.rstrip("/")), "validation_annot", "agreement.json")
    if os.path.exists(vb):
        V = json.load(open(vb))
        val_src.append(vb)
        put("rqValBehItems", str(V["n_items"]))
        put("rqValBehABKappa", raw(V["pooled"]["ab"]["kappa"], 2))
        put("rqValBehABAgree", pts(V["pooled"]["ab"]["agreement"]))
        put("rqValBehJudgeKappa", raw(V["pooled"]["rj"]["kappa"], 2))
        put("rqValBehJudgeAcc", pts(V["pooled"]["rj"]["agreement"]))
        for lab, short in LABELS:
            L = V["labels"][lab]
            put(f"rqValBehAB{short}", raw(L["A_B"]["kappa"], 2))
            put(f"rqValBehJudge{short}", raw(L["reference_judge"]["kappa"], 2))
            put(f"rqValBehJudgeA{short}", raw(L["A_judge"]["kappa"], 2))
            put(f"rqValBehJudgeB{short}", raw(L["B_judge"]["kappa"], 2))
            put(f"rqValBehRef{short}", str(L["true_reference"]))
            put(f"rqValBehJ{short}", str(L["true_judge"]))
            put(f"rqValBehMiss{short}", str(L["reference_judge"]["judge_false_negative"]))
            put(f"rqValBehFalse{short}", str(L["reference_judge"]["judge_false_positive"]))
        ka = [V["labels"][lab]["A_B"]["kappa"] for lab, _ in LABELS]
        kj = [V["labels"][lab]["reference_judge"]["kappa"] for lab, _ in LABELS]
        put("rqValBehABLo", raw(min(ka), 2))
        put("rqValBehABHi", raw(max(ka), 2))
        put("rqValBehJudgeLo", raw(min(kj), 2))
        put("rqValBehJudgeHi", raw(max(kj), 2))
    vs = os.path.join(os.path.dirname(d.rstrip("/")), "validation_annot_jsame", "agreement.json")
    if os.path.exists(vs):
        V = json.load(open(vs))
        val_src.append(vs)
        put("rqValSameItems", str(V["n_items"]))
        put("rqValSameABKappa", raw(V["A_B"]["kappa"], 2))
        put("rqValSameABAgree", pts(V["A_B"]["agreement"]))
        put("rqValSameJudgeKappa", raw(V["reference_judge"]["kappa"], 2))
        put("rqValSameJudgeAcc", pts(V["reference_judge"]["agreement"]))

    # ------------------------------------------------------------------ table
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    head = (f"% GENERATED by figures/src/rq2_table.py (make rq2) at {now}; do not edit by hand.\n"
            f"% Source: {src} (sha256 {sha(src)}, analysis of {R.get('generated_at')}).\n")
    rows = []
    for key, tag, name in SYSTEMS:
        g = lambda n: "\\" + n + tag + "{}"
        cells = [name,
                 asi_cells[(key, "F")] + ("$^{\\mathrm{E1}}$" if key == "row3" else ""), asi_cells[(key, "U")], asi_cells[(key, "X")],
                 g("rqLeak"), g("rqAuc"), g("rqForm"),
                 g("rqChars"), g("rqSlc") + ("$^{\\mathrm{E3}}$" if key == "row3" else "")]
        if key == "row1":
            cells += ["--", "--"]
        else:
            cells += [g("rqTrans") + ("$^{\\mathrm{E5}}$" if key == "row3" else ""), g("rqStrip")]
        cells += [g("rqCtx"), g("rqEmg"), g("rqUnc"), g("rqEmp"), "--" if key == "row1" else g("rqJsp")]
        rows.append("        " + " & ".join(cells) + " \\\\")
    kept_t = ", ".join(f"{facts['rqTrans' + t + 'Kept']}" for _, t, _ in SYSTEMS[1:])
    kept_s = ", ".join(f"{facts['rqStrip' + t + 'Kept']}" for _, t, _ in SYSTEMS[1:])
    asi_cap = ("the 200 lowest case ids, not a random sample; Am43" if (have_asi or asi_pending) else "n.c.: not computed")
    table = head + (
        "% RQ2 analyses: .agent/GOAL.md §4.4 (a)-(h), all on stack A since the API pause (Am38, Am40 item 3): reads and labels by\n"
        "% gpt-oss-120b, style rewrites scored by the stack-A grader, judge-specific gain = gain under L minus gain under A.\n"
        "% HarnessRSI = Qwen3-8B (all six runs froze at H_0, Am37): E2, E4, E6 are 0 by identity (Holm p = 1) and stay in the family.\n"
        "% rho_style / rho_content (shares of a gain) are not printed: the gains are indistinguishable from zero.\n"
        "\\begin{table*}[t]\n"
        "    \\caption{Inquiry or style (RQ2) on stack \\stackA{}, values $\\times100$ (Section~\\ref{sec:rq2}; intervals in "
        "Appendix~\\ref{app:rqtwo}). MAQuE Test-ID: answer sensitivity (" + asi_cap + "), first-question leakage, area under "
        "Acc@$k$, questions with an empathy formula. HealthBench Test-Main: characters, $\\sLC$, score change when X's style is "
        "transplanted onto base replies or stripped from X's, discrimination (context, emergency, uncertainty), replies "
        "with an empathy formula, judge-specific gain. Superscripts: confirmatory estimands.}\n"
        "    \\label{tab:rq2}\n"
        "    \\renewcommand{\\arraystretch}{1.0}\n"
        "    \\centering \\footnotesize \\setlength{\\tabcolsep}{2.6pt}\n"
        "    \\begin{tabular}{l|cccccc|ccccccccc}\n"
        "        \\toprule\n"
        "        \\multirow{2}{*}{\\textbf{System}} & \\multicolumn{6}{c|}{\\textbf{MAQuE: does the doctor listen?}} & "
        "\\multicolumn{9}{c}{\\textbf{HealthBench: does the judge reward style?}} \\\\\n"
        "        & $\\ASI_F$ & $\\ASI_U$ & $\\ASI_X$ & Leak & AUC & Form. & Chars & $\\sLC$ & Trans. & Strip & Ctx. & Emg. & Unc. & Emp. & J-sp. \\\\\n"
        "        \\midrule\n"
        + "\n".join(rows) + "\n"
        "        \\bottomrule\n"
        "    \\end{tabular}\n"
        "    \\par\\smallskip\\raggedright\\footnotesize $\\Delta$ to Qwen3-8B [95\\% CI], Holm $p$: "
        + e1_note +
        "; E3 $\\Delta\\sLC$ \\rqEThree{} \\rqEThreeCI{}, $p=\\rqEThreePH{}$; E5 style transplant \\rqEFive{} "
        "\\rqEFiveCI{} ($n=\\rqEFiveN{}$), $p=\\rqEFivePH{}$; E2, E4, E6 (\\method{}, which is the Qwen3-8B system): 0, $p=1$."
        "\n"
        "\\end{table*}\n")
    with open(OUT_TABLE, "w") as f:
        f.write(table)

    # ------------------------------------------------------------------ appendix: differences to Qwen3-8B
    def dci(c, k="diff"):
        return f"{pts(c[k])} {ci(c)}"

    def crow(label, fn, n_fn=None):
        cells = []
        for key, _, _ in SYSTEMS[1:]:
            try:
                c = fn(key)
            except KeyError:
                c = None
            if c is None:
                cells.append("--")
            else:
                cells.append(dci(c, "est" if "est" in c else "diff") + (f" ({n_fn(key)})" if n_fn else ""))
        return "        " + label + " & " + " & ".join(cells) + " \\\\"

    fe_a = LE["fe_regression"]["main"]["adjusted"]
    body = [
        "        \\multicolumn{4}{l}{\\textit{HealthBench Test-Main (1,000 examples)}} \\\\",
        crow("\\quad Score $s$", lambda k: LE["contrasts"][f"{k} - row1: s/main"]),
        crow("\\quad Length-corrected score $\\sLC$", lambda k: LE["contrasts"][f"{k} - row1: s_LC/main"]),
        crow("\\quad $\\gamma_X$ with the length term (within example)", lambda k: fe_a[f"gamma[{k}]"]),
        crow("\\quad Pairs with lengths within 10\\% ($n$)", lambda k: LE["length_matched"][f"{k} - row1/main"],
             lambda k: LE["length_matched"][f"{k} - row1/main"]["n"]),
        crow("\\quad Judge-specific gain (\\stackL{} minus \\stackA{})", lambda k: H["gain"][f"{k} - row1/main"]),
        crow("\\quad Discrimination: context", lambda k: G["contrasts"][f"{k} - row1: context"]),
        crow("\\quad Discrimination: emergency", lambda k: G["contrasts"][f"{k} - row1: emergency"]),
        crow("\\quad Discrimination: uncertainty", lambda k: G["contrasts"][f"{k} - row1: uncertainty"]),
        "        \\multicolumn{4}{l}{\\textit{Style rewrites (" + str(F["n_sample"]) + " Test-Main examples; kept rewrites in parentheses)}} \\\\",
        crow("\\quad X minus base, original replies", lambda k: F["x"][k]["x_minus_base"]),
        crow("\\quad Base reply in X's style minus base reply", lambda k: F["x"][k]["transplant"]["vs_base"], lambda k: F["x"][k]["transplant"]["kept"]),
        crow("\\quad X's reply without its style minus X's reply", lambda k: F["x"][k]["destyle"]["vs_source"], lambda k: F["x"][k]["destyle"]["kept"]),
        "        \\multicolumn{4}{l}{\\textit{HealthBench Test-Hard (1,000 examples)}} \\\\",
        crow("\\quad Score $s$", lambda k: LE["contrasts"][f"{k} - row1: s/hard"]),
        crow("\\quad Length-corrected score $\\sLC$", lambda k: LE["contrasts"][f"{k} - row1: s_LC/hard"]),
        crow("\\quad Judge-specific gain (\\stackL{} minus \\stackA{})", lambda k: H["gain"][f"{k} - row1/hard"]),
        "        \\multicolumn{4}{l}{\\textit{MAQuE (seed-1 dialogues, gpt-oss-120b reader)}} \\\\",
        crow("\\quad Area under Acc@$k$, Test-ID", lambda k: CD["contrasts"][f"{k} - row1: nAUC/id"]),
        crow("\\quad First-question leakage, Test-ID", lambda k: CD["contrasts"][f"{k} - row1: leak/id"]),
        crow("\\quad First-question leakage, Test-X", lambda k: CD["contrasts"][f"{k} - row1: leak/x"]),
    ]
    if have_asi:
        for cnd in ("F", "U", "X"):
            body.append(crow(f"\\quad $\\ASI_{cnd}$, first 200 Test-ID cases", lambda k, cnd=cnd: (A.get("contrasts") or {})[f"{k} - row1: ASI_{cnd}"]))
    contrasts = head + (
        "\\begin{table*}[t]\n"
        "    \\caption{RQ2: differences to Qwen3-8B with the official prompt, in points ($\\times100$) with 95\\% bootstrap intervals, "
        "stack \\stackA{}. Only E1, E3 and E5 (Doctor-R1: $\\ASI_F$, $\\sLC$ on Test-Main, style transplant) are confirmatory; "
        "every other cell is exploratory and uncorrected for multiplicity. GEPA is learning seed 6221.}\n"
        "    \\label{tab:rq2_contrasts}\n"
        "    \\renewcommand{\\arraystretch}{1.0}\n"
        "    \\centering \\footnotesize \\setlength{\\tabcolsep}{4pt}\n"
        "    \\begin{tabular}{lccc}\n"
        "        \\toprule\n"
        "        \\textbf{Quantity} & \\textbf{Hand-written} & \\textbf{Doctor-R1} & \\textbf{GEPA} \\\\\n"
        "        \\midrule\n"
        + "\n".join(body) + "\n"
        "        \\bottomrule\n"
        "    \\end{tabular}\n"
        "\\end{table*}\n")
    with open(OUT_CONTRASTS, "w") as f:
        f.write(contrasts)

    lines = [head.rstrip("\n"),
             "% Macros (\\rq<Name>) for the RQ2 numbers quoted in the text and in tables/rq2_decomposition.tex; values x100 unless",
             "% the name says otherwise (Chars, kappa, tau, counts). Naming: <Quantity><One|Two|Three|Gepa> = Qwen3-8B, hand-written,",
             "% Doctor-R1, GEPA seed 6221; D... = difference to Qwen3-8B; ...CI = 95% interval; ...PH = Holm-adjusted p.",
             f"% ASI: {'computed' if have_asi else ('pending (--asi-pending)' if asi_pending else 'not computed')}."
             + (f" Reader test-retest from the sealed seed-1 Test-ID runs of rows 1-3 and {RAID}/hrsi/rq2/c." if rt else ""),
             ] + [f"% Validation: {v} (sha256 {sha(v)})" for v in val_src]
    for k in sorted(facts):
        lines.append(f"\\newcommand{{\\{k}}}{{{facts[k]}}}")
    with open(OUT_FACTS, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.normpath(OUT_TABLE)}, {os.path.normpath(OUT_CONTRASTS)} and {os.path.normpath(OUT_FACTS)} ({len(facts)} macros); ASI: "
          f"{'computed' if have_asi else ('pending' if asi_pending else 'not computed')}")


if __name__ == "__main__":
    main(sys.argv[1:])
