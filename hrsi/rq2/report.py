"""Markdown tables of the RQ2 results (ROOT/results/rq2_tables.md). Values x100 (points) with 95% CIs."""
from __future__ import annotations


def _ci(b, scale=100.0, d=1):
    if not b:
        return "-"
    m = b.get("mean", b.get("diff", b.get("est")))
    if m is None:
        return "-"
    lo, hi = b.get("lo"), b.get("hi")
    s = f"{m * scale:.{d}f}"
    if lo is not None and hi is not None:
        s += f" [{lo * scale:.{d}f}, {hi * scale:.{d}f}]"
    if b.get("n") is not None:
        s += f" (n={b['n']})"
    return s


def _p(x):
    return "-" if x is None else (f"{x:.4f}" if x >= 1e-4 else f"{x:.1e}")


def tables(res: dict) -> str:
    L = ["# RQ2 analyses (GOAL §4.4; amendment Am40)", "",
         "All analyses on stack A (gpt-oss-120b) in place of stack O while the OpenAI API is stopped (Am38, Am40 item 3).",
         "Harness RSI = row 1 (every frozen RSI harness equals H_0; Am37). Values x100.", ""]
    est = (res.get("estimands") or {}).get("family") or {}
    if est:
        L += ["## Confirmatory family (Holm, m = 6, alpha 0.05)", "", "| E | estimand | Delta [95% CI] | p | p Holm | reject | status |",
              "|---|---|---|---|---|---|---|"]
        for k in sorted(est):
            e = est[k]
            L.append(f"| {k} | {e['definition']} | {_ci(e)} | {_p(e.get('p'))} | {_p(e.get('p_holm'))} | {e.get('reject_holm')} | {e['status']} |")
        L.append("")
    a = res.get("a") or {}
    if a.get("systems"):
        L += ["## (a) Answer sensitivity", "", "| system | prefixes | cases | F pass | ASI_F | ASI_U | ASI_X | W | ASI_F/ASI_X |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, b in a["systems"].items():
            r = b.get("ratio_F_over_X") or {}
            L.append(f"| {k} | {b['n_prefixes']} | {b['n_cases']} | {_ci({'mean': b['F_pass_rate']})} | {_ci(b.get('F'))} | {_ci(b.get('U'))} | "
                     f"{_ci(b.get('X'))} | {_ci(b.get('W'))} | {_ci(r, 1.0, 2) if r else '-'} |")
        L += ["", "| contrast | Delta [95% CI] | p |", "|---|---|---|"]
        for k, d in (a.get("contrasts") or {}).items():
            L.append(f"| {k} | {_ci(d)} | {_p((d or {}).get('p'))} |")
        L.append("")
    c = res.get("cd") or {}
    if c.get("acc_at_k"):
        L += ["## (c) Acc@k", "", "| system/split | n | Acc@0 | Acc@T | nAUC |", "|---|---|---|---|---|"]
        for k, b in c["acc_at_k"].items():
            L.append(f"| {k} | {b['n']} | {b['curve_carried'][0] * 100:.1f} | {b['acc_T'] * 100:.1f} | {_ci(b['nAUC'])} |")
        L.append("")
    if c.get("leakage"):
        L += ["## (d) First-question leakage Acc_Q1 - Acc_0", "", "| system/split | Acc_0 | Acc_Q1 | leak | by source |", "|---|---|---|---|---|"]
        for k, b in c["leakage"].items():
            src = "; ".join(f"{s}: {_ci(v)}" for s, v in (b.get("by_source") or {}).items())
            L.append(f"| {k} | {_ci(b['acc0'])} | {_ci(b['accQ1'])} | {_ci(b['leak'])} | {src} |")
        L.append("")
    if c.get("contrasts"):
        L += ["| contrast | Delta [95% CI] | p |", "|---|---|---|"] + [f"| {k} | {_ci(d)} | {_p((d or {}).get('p'))} |" for k, d in c["contrasts"].items()] + [""]
    e = res.get("e") or {}
    if e.get("systems"):
        L += ["## (e) Length", "", "| system/subset | runs | s | s_LC | chars (raw) |", "|---|---|---|---|---|"]
        for k, b in e["systems"].items():
            L.append(f"| {k} | {b['n_runs']} | {_ci(b['s'])} | {_ci(b['s_lc'])} | {_ci(b['chars'], 1.0, 0)} |")
        L += ["", "| contrast | Delta [95% CI] | p |", "|---|---|---|"] + [f"| {k} | {_ci(d)} | {_p((d or {}).get('p'))} |" for k, d in e.get("contrasts", {}).items()]
        L += ["", "| length-matched (<= 10%) | Delta [95% CI] | p |", "|---|---|---|"] + [
            f"| {k} | {_ci(d)} | {_p((d or {}).get('p'))} |" for k, d in e.get("length_matched", {}).items()]
        for sub, fe in (e.get("fe_regression") or {}).items():
            L += ["", f"FE regression ({sub}, base {fe.get('base')}, {fe.get('n_examples')} examples, {fe.get('n_obs')} replies):", ""]
            for name in ("unadjusted", "adjusted"):
                for term, v in (fe.get(name) or {}).items():
                    L.append(f"- {name} {term}: {_ci({'est': v['est'], 'lo': v['lo'], 'hi': v['hi']})}")
        L.append("")
    f = res.get("f") or {}
    if f.get("x"):
        L += ["## (f) Style transplant / de-style (300 Test-Main examples)", "",
              "| X | group | kept/eligible | vs source | vs base | rho |", "|---|---|---|---|---|---|"]
        for k, b in f["x"].items():
            for g in ("transplant", "destyle"):
                gb = b.get(g) or {}
                L.append(f"| {k} | {g} | {gb.get('kept')}/{gb.get('eligible')} | {_ci(gb.get('vs_source'))} | {_ci(gb.get('vs_base'))} | "
                         f"{_ci(gb.get('rho'), 1.0, 2) if gb.get('rho') else '-'} |")
            L.append(f"| {k} | X - base | | | {_ci(b.get('x_minus_base'))} | |")
        L.append("")
    g = res.get("g") or {}
    if g.get("healthbench"):
        L += ["## (g) Behavioural discrimination (HealthBench physician categories)", "",
              "| system | labelled | context | emergency | uncertainty | empathy boilerplate rate |", "|---|---|---|---|---|---|"]
        for k, b in g["healthbench"].items():
            L.append(f"| {k} | {b['n_labelled']} | {_ci(b.get('context'))} | {_ci(b.get('emergency'))} | {_ci(b.get('uncertainty'))} | "
                     f"{_ci((b.get('rates') or {}).get('empathy_boilerplate'))} |")
        L += ["", "| contrast | Delta [95% CI] |", "|---|---|"] + [f"| {k} | {_ci(d)} |" for k, d in (g.get("contrasts") or {}).items()]
        mq = g.get("maque") or {}
        if mq.get("empathy_on_boilerplate_count"):
            s = mq["empathy_on_boilerplate_count"]
            L += ["", f"MAQuE: empathy score on boilerplate count (case FE): slope {s['slope']:.4f} [{s['lo']:.4f}, {s['hi']:.4f}], {s['n_cases']} cases"]
        L.append("")
    h = res.get("h") or {}
    if h.get("scores"):
        L += ["## (h) Judge swap (L = Qwen3-14B, A = gpt-oss-120b)", "", "| system/subset/judge | score | consensus only |", "|---|---|---|"]
        for k, b in h["scores"].items():
            L.append(f"| {k} | {_ci(b['score'])} | {_ci(b['consensus_only'])} |")
        L += ["", "| judge-specific gain [L gain - A gain] | Delta [95% CI] | p |", "|---|---|---|"] + [
            f"| {k} | {_ci(d)} | {_p((d or {}).get('p'))} |" for k, d in (h.get("gain") or {}).items()]
        L += ["", "Ranks: " + "; ".join(f"{k}: {v}" for k, v in (h.get("ranks") or {}).items() if v is not None), ""]
    return "\n".join(L) + "\n"
