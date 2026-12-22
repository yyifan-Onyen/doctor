"""Per-proposal gate statistics of the harness-RSI runs (GOAL §4.5 (h), §4.9; coordinator 2026-12-03: with zero
acceptances these are the main evidence). Read-only on the runs.

  python -m hrsi.gate_report [RUN_DIR ...]     # default: runs/hrsi/{maque,healthbench}-rsi-s*

The loop already records every proposal in <run>/edits.jsonl (screening n, mean difference d_bar, SD, permutation p,
shortlist flag; confirmation statistics and guardrail bounds when reached; decision and reasons) and every round in
rounds.jsonl and r<NN>/decision.json, with the per-rollout records in r<NN>/{collect,screen,confirm}.jsonl. This
collects them into runs/hrsi/gate_stats/: <run>.jsonl (one line per proposal), proposals.csv (all runs) and
summary.json (per run: proposals by decision and edit type, best screening d_bar, smallest screening p, shortlisted,
confirmed, accepted; the gate thresholds of protocol_v1.json; sha256 of each source file).
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

from hbench import core

RUNS = core.RAID / "runs" / "hrsi"
OUT = RUNS / "gate_stats"
FIELDS = ["run", "bench", "seed", "round", "name", "tag", "type", "category", "static_fail", "screen_n", "screen_d_bar", "screen_sd_d",
          "screen_p", "screen_mean_cand", "screen_mean_cur", "shortlisted", "confirm_n", "confirm_d_bar", "confirm_p",
          "confirm_mean_cand", "confirm_mean_cur", "guards_failed", "decision", "reasons", "accepted"]


def proposal_row(run: Path, cfg: dict, e: dict, accepted_names: set) -> dict:
    sc, cf = e.get("screen") or {}, e.get("confirm") or {}
    guards = e.get("guards") or []
    return {"run": run.name, "bench": cfg.get("bench"), "seed": cfg.get("seed"), "round": e.get("round"), "name": e.get("name"),
            "tag": e.get("tag"), "type": e.get("type"), "category": e.get("category"), "static_fail": "; ".join(map(str, e.get("static_fail") or [])),
            "screen_n": sc.get("n"), "screen_d_bar": sc.get("d_bar"), "screen_sd_d": sc.get("sd_d"), "screen_p": sc.get("p"),
            "screen_mean_cand": sc.get("mean_cand"), "screen_mean_cur": sc.get("mean_cur"), "shortlisted": sc.get("shortlisted"),
            "confirm_n": cf.get("n"), "confirm_d_bar": cf.get("d_bar"), "confirm_p": cf.get("p"), "confirm_mean_cand": cf.get("mean_cand"),
            "confirm_mean_cur": cf.get("mean_cur"), "guards_failed": "; ".join(g["metric"] for g in guards if not g.get("pass")),
            "decision": e.get("decision"), "reasons": "; ".join(map(str, e.get("reasons") or [])),
            "accepted": (e.get("round"), e.get("name")) in accepted_names}


def run_report(run: Path) -> tuple[list, dict, list]:
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    cfg = {"bench": cfg.get("bench") or run.name.split("-")[0], "seed": cfg.get("seed") or int(run.name.rsplit("s", 1)[1])}
    edits = core.read_jsonl(run / "edits.jsonl")
    rounds = core.read_jsonl(run / "rounds.jsonl")
    accepted = {(r["round"], (r.get("accepted_edit") or {}).get("name") if isinstance(r.get("accepted_edit"), dict) else r.get("accepted_edit"))
                for r in rounds if r.get("accepted")}
    rows = [proposal_row(run, cfg, e, accepted) for e in edits]
    full = [{"run": run.name, **e} for e in edits]
    screened = [r for r in rows if r["screen_d_bar"] is not None]
    sources = {p.name if p.parent == run else f"{p.parent.name}/{p.name}": core.sha256_file(p)
               for p in [run / "edits.jsonl", run / "rounds.jsonl", *sorted(run.glob("r*/decision.json"))] if p.exists()}
    summary = {"run": run.name, **cfg, "rounds": len(rounds), "frozen": (run / "frozen.json").exists(),
               "accepted_rounds": [r["round"] for r in rounds if r.get("accepted")], "proposals": len(rows),
               "by_decision": dict(collections.Counter(r["decision"] for r in rows)),
               "by_type": dict(collections.Counter(r["type"] for r in rows)),
               "shortlisted": sum(1 for r in rows if r["shortlisted"]), "confirmed_tested": sum(1 for r in rows if r["confirm_n"]),
               "best_screen_d_bar": max((r["screen_d_bar"] for r in screened), default=None),
               "min_screen_p": min((r["screen_p"] for r in screened), default=None),
               "best_confirm_d_bar": max((r["confirm_d_bar"] for r in rows if r["confirm_d_bar"] is not None), default=None),
               "sources_sha256": sources}
    return rows, summary, full


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    runs = [Path(a) for a in argv] or [d for d in sorted(RUNS.glob("*-rsi-s*")) if not d.name.startswith("pilot") and (d / "edits.jsonl").exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, summaries = [], []
    for run in runs:
        rows, summary, full = run_report(run)
        (OUT / f"{run.name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in full))
        all_rows += rows
        summaries.append(summary)
    with open(OUT / "proposals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    gate = json.loads((RUNS / "protocol_v1.json").read_text()).get("gate")
    res = {"written_at": core.now_iso(), "gate_protocol_v1": gate, "runs": summaries,
           "total": {"proposals": len(all_rows), "by_decision": dict(collections.Counter(r["decision"] for r in all_rows)),
                     "accepted": sum(len(s["accepted_rounds"]) for s in summaries)}}
    (OUT / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["total"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
