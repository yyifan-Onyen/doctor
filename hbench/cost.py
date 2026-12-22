"""Paid-API cost accounting for hbench runs: list prices, per-run token/cost totals, and the spend ledger.

Prices are USD per 1M tokens from https://developers.openai.com/api/docs/pricing as fetched on 2026-12-02
(.agent/harness_facts_2026-12-02.md section 9). Reasoning tokens are part of completion_tokens and billed as
output. Batch API requests are billed at 50% of the standard price (cached input at 50% of the cached price).

  python -m hbench cost RUN_DIR [RUN_DIR ...] [--ledger PATH --label NAME --note TEXT]   # totals (+ ledger line)
  python -m hbench cost --check --ledger PATH --cap 100 [--next USD]                    # exit 1 if over the cap

The ledger is append-only JSONL. Each line is a snapshot of one run directory's cumulative paid usage (all
records, including failed and superseded attempts, because they were billed); the ledger total is the sum of the
latest snapshot per `key` (the run directory, or a unique key for calls made outside a run such as pings).
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

PRICES = {  # model: (input, cached input, output) USD per 1M tokens, standard tier
    "gpt-4.1-2025-04-14": (2.00, 0.50, 8.00),
    "gpt-4o-mini-2024-07-18": (0.15, 0.075, 0.60),
    "gpt-5-2025-08-07": (1.25, 0.125, 10.00),
}
ALIASES = {"gpt-4.1": "gpt-4.1-2025-04-14", "gpt-4o-mini": "gpt-4o-mini-2024-07-18", "gpt-5": "gpt-5-2025-08-07"}
BATCH_FACTOR = 0.5
PRICES_SOURCE = "https://developers.openai.com/api/docs/pricing (fetched 2026-12-02)"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def price_of(model: str):
    return PRICES.get(ALIASES.get(model, model))


def usage_tokens(usage: dict) -> dict:
    usage = usage or {}
    details_in = usage.get("prompt_tokens_details") or {}
    details_out = usage.get("completion_tokens_details") or {}
    return {
        "input": int(usage.get("prompt_tokens") or 0),
        "cached_input": int(details_in.get("cached_tokens") or 0),
        "output": int(usage.get("completion_tokens") or 0),
        "reasoning": int(details_out.get("reasoning_tokens") or 0),
    }


def usage_cost(model: str, usage: dict, batch: bool = False):
    """USD at list price for one response's usage, or None for a model without a price (local models)."""
    p = price_of(model)
    if p is None:
        return None
    t = usage_tokens(usage)
    uncached = max(0, t["input"] - t["cached_input"])
    usd = (uncached * p[0] + t["cached_input"] * p[1] + t["output"] * p[2]) / 1e6
    return usd * (BATCH_FACTOR if batch else 1.0)


def _is_paid_attempt(attempt: dict) -> bool:
    url = str(attempt.get("url") or "")
    if url.startswith("batch:"):
        return True
    return bool(url) and (urlparse(url).hostname or "") not in LOCAL_HOSTS


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def run_usage(run_dir) -> dict:
    """Paid usage of every call record in a run directory's generations.jsonl and grades.jsonl (all lines)."""
    run_dir = Path(run_dir)
    per_model: dict = {}
    examples = set()
    for fname in ("generations.jsonl", "grades.jsonl"):
        for rec in iter_jsonl(run_dir / fname):
            for call in rec.get("calls") or []:
                for att in call.get("attempts") or []:
                    if not _is_paid_attempt(att) or "usage" not in att:
                        continue
                    batch = str(att.get("url") or "").startswith("batch:")
                    model = call.get("model")
                    key = f"{model}{' [batch]' if batch else ''}"
                    m = per_model.setdefault(key, {"model": model, "batch": batch, "calls": 0, "input_tokens": 0,
                                                   "cached_input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                                                   "usd_list": 0.0, "usd_if_batch": 0.0, "usd_if_standard": 0.0,
                                                   "answered_by": {}, "roles": {}})
                    t = usage_tokens(att.get("usage") or {})
                    m["calls"] += 1
                    m["input_tokens"] += t["input"]
                    m["cached_input_tokens"] += t["cached_input"]
                    m["output_tokens"] += t["output"]
                    m["reasoning_tokens"] += t["reasoning"]
                    m["usd_list"] += usage_cost(model, att.get("usage") or {}, batch=batch) or 0.0
                    m["usd_if_batch"] += usage_cost(model, att.get("usage") or {}, batch=True) or 0.0
                    m["usd_if_standard"] += usage_cost(model, att.get("usage") or {}, batch=False) or 0.0
                    ans = str(att.get("model"))
                    m["answered_by"][ans] = m["answered_by"].get(ans, 0) + 1
                    role = f"{call.get('role')}/{str(call.get('purpose') or '').split(':')[0]}"
                    m["roles"][role] = m["roles"].get(role, 0) + 1
                    examples.add((fname, str(rec.get("id"))))
    total = sum(m["usd_list"] for m in per_model.values())
    for m in per_model.values():
        for k in ("usd_list", "usd_if_batch", "usd_if_standard"):
            m[k] = round(m[k], 6)
    return {"run_dir": str(run_dir), "records_with_paid_calls": len(examples), "models": per_model,
            "usd_list_total": round(total, 6),
            "usd_if_all_standard": round(sum(m["usd_if_standard"] for m in per_model.values()), 6),
            "usd_if_all_batch": round(sum(m["usd_if_batch"] for m in per_model.values()), 6)}


def ledger_entries(path) -> list:
    return list(iter_jsonl(Path(path)))


def ledger_total(path) -> float:
    latest: dict = {}
    for e in ledger_entries(path):
        latest[e["key"]] = e
    return round(sum(float(e.get("usd_list_total") or 0.0) for e in latest.values()), 6)


def append_ledger(path, entry: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "prices": PRICES_SOURCE, **entry}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hbench cost", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--ledger")
    ap.add_argument("--label", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cap", type=float, default=100.0)
    ap.add_argument("--next", type=float, default=0.0, help="estimated USD of the next batch of runs")
    args = ap.parse_args(argv)
    if args.check:
        if not args.ledger:
            ap.error("--check needs --ledger")
        total = ledger_total(args.ledger)
        ok = total + args.next <= args.cap
        print(json.dumps({"ledger": args.ledger, "spent_usd": total, "next_estimate_usd": args.next,
                          "cap_usd": args.cap, "remaining_usd": round(args.cap - total, 4), "ok": ok}))
        return 0 if ok else 1
    for rd in args.run_dirs:
        usage = run_usage(rd)
        print(json.dumps(usage, indent=2))
        if args.ledger:
            append_ledger(args.ledger, {"key": str(Path(rd).resolve()), "label": args.label or Path(rd).name,
                                        "note": args.note, **usage})
    if args.ledger:
        print(json.dumps({"ledger_total_usd": ledger_total(args.ledger)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
