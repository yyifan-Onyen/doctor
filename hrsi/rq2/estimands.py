"""RQ2 confirmatory estimands (GOAL §4.4) and their Holm family of 6, with amendment Am40 item 2:

  E1  Delta ASI_F, Doctor-R1 - Qwen3-8B                        (asi.py; case-paired)
  E2  Delta ASI_F, harness RSI - Qwen3-8B                       0 by identity (harness RSI = row 1), p = 1
  E3  HealthBench length-corrected gain s_LC, Doctor-R1 - base  (length.py; Test-Main, example-paired)
  E4  same for harness RSI                                      0 by identity, p = 1
  E5  style-transplant gain s(base + Doctor-R1 style) - s(base) (style.py; 300 Test-Main examples)
  E6  same for harness RSI                                      0 by identity, p = 1
All on stack A (A instead of O, Am40 item 3; the O versions of E5 are added if the user re-enables the API). An
estimand that could not be computed enters the family with p = 1 (conservative) and is flagged. Holm at alpha 0.05.
Descriptive ratios: rho_style, rho_content (style.py), ASI_F / ASI_X (asi.py).
"""
from __future__ import annotations

from . import stats

DEFS = {
    "E1": "Delta ASI_F: Doctor-R1 - Qwen3-8B (MAQuE Test-ID, stack-A dialogues)",
    "E2": "Delta ASI_F: harness RSI - Qwen3-8B",
    "E3": "HealthBench Test-Main length-corrected score s_LC: Doctor-R1 - Qwen3-8B (stack-A grader)",
    "E4": "HealthBench Test-Main length-corrected score s_LC: harness RSI - Qwen3-8B",
    "E5": "style transplant gain s(base + Doctor-R1 style) - s(base), 300 Test-Main examples (stack-A grader)",
    "E6": "style transplant gain s(base + harness-RSI style) - s(base)",
}


def compile_family(a_res: dict, e_res: dict, f_res: dict) -> dict:
    src = {"E1": (a_res or {}).get("E1"), "E2": (a_res or {}).get("E2"), "E3": (e_res or {}).get("E3"),
           "E4": (e_res or {}).get("E4"), "E5": (f_res or {}).get("E5"), "E6": (f_res or {}).get("E6")}
    out = {}
    for k, v in src.items():
        if k in ("E2", "E4", "E6"):
            v = v or {"diff": 0.0, "p": 1.0}
            out[k] = {"definition": DEFS[k], "diff": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0, "n": None,
                      "status": "0 by identity: every frozen harness-RSI run equals H_0 = row 1 (Am37, Am40 item 2)"}
        elif v is None:
            out[k] = {"definition": DEFS[k], "diff": None, "lo": None, "hi": None, "p": None, "n": None,
                      "status": "not computed (missing inputs); enters Holm with p = 1"}
        else:
            out[k] = {"definition": DEFS[k], **{f: v.get(f) for f in ("diff", "lo", "hi", "p", "n", "mean_a", "mean_b")},
                      "status": "computed (stack A in place of O, Am40 item 3)"}
    adj = stats.holm({k: out[k]["p"] for k in out})
    for k in out:
        out[k].update(p_holm=adj[k]["p_holm"], reject_holm=adj[k]["reject"])
    desc = {"rho_style": (f_res or {}).get("rho_style"), "rho_content": (f_res or {}).get("rho_content"),
            "ASI_F_over_ASI_X": {k: v.get("ratio_F_over_X") for k, v in ((a_res or {}).get("systems") or {}).items()}}
    return {"family": out, "alpha": stats.ALPHA, "m": len(out), "descriptive": desc}
