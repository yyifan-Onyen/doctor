"""RQ2 analyses of the harness-RSI study (GOAL §4.4 (a), (c)-(h) and the confirmatory estimands E1-E6; amendment Am40
item 4). New package: it changes nothing in hrsi/ or hbench/ and is outside the files that key the harness-RSI runs
(hrsi/loop.py code_hashes) and hbench's code fingerprint (hbench/*.py only). See hrsi/rq2/__main__.py for the CLI and
runs/hrsi/phase4_rq2.sh for the phase-4 launcher.

  asi.py        (a) ASI_F / ASI_U / ASI_X; E1 (E2 = 0 by identity)
  reading.py    (c) Acc@k and normalised AUC; (d) first-question leakage Acc_Q1 - Acc_0 by source
  length.py     (e) s_LC, within-example fixed-effects regression, length-matched pairs; E3 (E4 = 0)
  style.py      (f) style transplant / de-style on 300 Test-Main examples with a content check; E5 (E6 = 0)
  behavior.py   (g) J_beh labels and the three discrimination contrasts; MAQuE empathy boilerplate
  judges.py     (h) judge swap stack L vs stack A: scores, consensus-only scores, ranks, judge-specific gain
  estimands.py  E1-E6, Holm family of 6
  llm.py        cached gpt-oss-120b calls with the stack-A parse retry; cached doctor resampling
  stats.py      bootstrap / sign-flip / Holm / fixed-effects helpers (GOAL §2.7 conventions)
"""
