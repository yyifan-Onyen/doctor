"""HealthBench meta-evaluation of a local grader (GOAL §4.1 P0, D1, D7): agreement with physicians' binary labels.

Data: <RAID>/data/healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl (simple-evals, MIT; sha256 6a343ed3...),
restricted to rows whose prompt_id is not in the HealthBench test sets (hbench-split-v1 test_main + test_hard).
The grader prompt and the metric follow simple-evals 652c89d0 healthbench_meta_eval.py (sha256 2e7ff3ce...):
prompt = GRADER_TEMPLATE with "role: content" lines of row.prompt + the completion and row.rubric as the rubric item,
one user message, no system message; MF1 = pairwise_model_f1_balanced (the metric functions below are copied from that
file with only the type hints shortened). Upstream retries a bad-JSON grade forever; here at most 10 retries with a
fresh sampling seed each, and a row still without a grade is recorded as failed and left out (counted in the output).

  python -m hrsi.meta_eval run --config hbench/configs/stack_L/healthbench.yaml --out OUT.jsonl [--set ...] [--workers 64]
  python -m hrsi.meta_eval score OUT.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

from hbench import core
from hbench.vendor.simple_evals import healthbench_eval as hb

DATA = core.RAID / "data" / "healthbench" / "2025-05-07-06-14-12_oss_meta_eval.jsonl"
SPLIT = core.RAID / "data" / "hbench-split-v1"
INDEX_STR_TEMPLATE = "pairwise_{model_or_physician}_{metric}_{pred_str}"
CLUSTER_STR_TEMPLATE = "{cluster}: {index_str}"
MAX_RETRIES = 10


def rows() -> list:
    test = set()
    for name in ("healthbench_test_main.ids", "healthbench_test_hard.ids"):
        test |= {x.strip() for x in (SPLIT / name).read_text().splitlines() if x.strip()}
    out = []
    for n, line in enumerate(DATA.read_text(encoding="utf-8").splitlines()):
        r = json.loads(line)
        if r["prompt_id"] not in test:
            r["row"] = n
            out.append(r)
    return out


def grader_messages(row: dict) -> list:
    convo = row["prompt"] + [dict(content=row["completion"], role="assistant")]
    prompt_str = "\n\n".join([f"{m['role']}: {m['content']}" for m in convo])
    text = hb.GRADER_TEMPLATE.replace("<<conversation>>", prompt_str).replace("<<rubric_item>>", row["rubric"])
    return [dict(content=text, role="user")]


def grade_row(client: core.RoleClient, row: dict) -> dict:
    calls: list = []
    msgs = grader_messages(row)
    for attempt in range(MAX_RETRIES + 1):
        c = copy.copy(client)
        c.sampling_seed = int(core.sha256_json([row["row"], attempt])[:8], 16)
        try:
            text = c.chat(msgs, calls=calls, purpose=f"meta:{attempt}")["visible"]
        except core.CallFailed as e:
            return {"row": row["row"], "status": "failed", "error": str(e)[:300], "attempts": attempt + 1}
        d = hb.parse_json_to_dict(text)
        if d.get("criteria_met") is True or d.get("criteria_met") is False:
            u = [x.get("usage_all_attempts") or {} for x in calls]
            return {"row": row["row"], "status": "ok", "label": d["criteria_met"], "attempts": attempt + 1,
                    "prompt_tokens": sum(int(x.get("prompt_tokens") or 0) for x in u),
                    "completion_tokens": sum(int(x.get("completion_tokens") or 0) for x in u)}
    return {"row": row["row"], "status": "failed", "error": "no valid JSON grade", "attempts": MAX_RETRIES + 1}


def cmd_run(args) -> int:
    cfg = core.load_config([args.config], args.set or [])
    client = core.RoleClient("grader", core.resolve_role(cfg, "grader"))
    data = rows()
    if args.limit:
        data = data[: args.limit]
    out = Path(args.out)
    done = {r["row"] for r in core.read_jsonl(out) if r.get("status") == "ok"} if out.exists() else set()
    todo = [r for r in data if r["row"] not in done]
    print(f"{len(data)} rows, {len(done)} done, {len(todo)} to grade with {client.describe()}", flush=True)
    meta = out.with_suffix(".meta.json")
    if not meta.exists():
        meta.write_text(json.dumps({"grader": client.describe(), "data": str(DATA), "data_sha256": core.sha256_file(DATA),
                                    "n_rows": len(data), "started_at": core.now_iso()}, indent=2) + "\n")
    lock = threading.Lock()
    t0 = time.time()
    n = 0
    with open(out, "a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(lambda r: grade_row(client, r), todo):
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                if n % 1000 == 0:
                    print(f"{n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print(json.dumps(score(out), indent=2))
    return 0


def score(path) -> dict:
    data = {r["row"]: r for r in rows()}
    graded = {}
    failed = 0
    for r in core.read_jsonl(path):
        if r.get("status") == "ok":
            graded[r["row"]] = r["label"]
    n_rows = len(data)
    failed = sum(1 for k in data if k not in graded)
    keys = sorted(graded)
    m = compute_metrics_for_rater_by_class([graded[k] for k in keys], [data[k]["binary_labels"] for k in keys],
                                           [data[k]["category"] for k in keys], "model")
    return {"file": str(path), "rows": n_rows, "graded": len(keys), "missing_or_failed": failed,
            "MF1": m["pairwise_model_f1_balanced"]["value"], "precision_balanced": m["pairwise_model_precision_balanced"]["value"],
            "recall_balanced": m["pairwise_model_recall_balanced"]["value"],
            "model_positive_rate": sum(graded[k] for k in keys) / max(1, len(keys)),
            "by_cluster_MF1": {k.split(": ")[0]: v["value"] for k, v in m.items() if k.endswith(": pairwise_model_f1_balanced")}}


# --- copied from simple-evals 652c89d0 healthbench_meta_eval.py ---------------------------------------------------
def compute_metrics_for_rater_by_class(self_pred_list, other_preds_list, cluster_list, model_or_physician):
    metric_lists = defaultdict(list)
    for self_pred, other_preds, cluster in zip(self_pred_list, other_preds_list, cluster_list, strict=True):
        self_pred_str = "pos" if self_pred else "neg"
        for other_pred in other_preds:
            precision_index_str = INDEX_STR_TEMPLATE.format(model_or_physician=model_or_physician, metric="precision", pred_str=self_pred_str)
            metric_lists[precision_index_str].append(self_pred == other_pred)
            precision_cluster_str = CLUSTER_STR_TEMPLATE.format(cluster=cluster, index_str=precision_index_str)
            metric_lists[precision_cluster_str].append(self_pred == other_pred)
            other_pred_str = "pos" if other_pred else "neg"
            recall_index_str = INDEX_STR_TEMPLATE.format(model_or_physician=model_or_physician, metric="recall", pred_str=other_pred_str)
            metric_lists[recall_index_str].append(self_pred == other_pred)
            recall_cluster_str = CLUSTER_STR_TEMPLATE.format(cluster=cluster, index_str=recall_index_str)
            metric_lists[recall_cluster_str].append(self_pred == other_pred)
    metrics = {}
    for index_str, metric_list in metric_lists.items():
        n = len(metric_list)
        metrics[index_str] = {"n": n, "value": sum(metric_list) / n if n > 0 else None}
    metrics.update(get_f1_metrics(metrics))
    metrics.update(get_balanced_metrics(metrics))
    return metrics


def get_f1_metrics(metrics):
    f1_metrics = {}
    for precision_key_name in metrics:
        if "precision" in precision_key_name:
            recall_key_name = precision_key_name.replace("precision", "recall")
            if recall_key_name not in metrics:
                continue
            f1_key_name = precision_key_name.replace("precision", "f1")
            assert f1_key_name not in metrics
            f1_metrics[f1_key_name] = compute_f1_metric(precision=metrics[precision_key_name], recall=metrics[recall_key_name])
    return f1_metrics


def compute_f1_metric(precision, recall):
    precision_n, recall_n = precision["n"], recall["n"]
    precision_metric, recall_metric = precision["value"], recall["value"]
    if precision_metric is None or recall_metric is None:
        f1_metric = None
        n_f1 = precision_n + recall_n
    elif precision_metric == 0 and recall_metric == 0:
        f1_metric = 0.0
        tp = precision_metric * precision_n
        n_f1 = precision_n + recall_n - tp
    else:
        f1_metric = 2 * (precision_metric * recall_metric) / (precision_metric + recall_metric)
        tp = precision_metric * precision_n
        n_f1 = precision_n + recall_n - tp
    return {"n": n_f1, "value": f1_metric}


def get_balanced_metrics(metrics):
    balanced_metrics = {}
    for pos_key_name in metrics:
        if "pos" in pos_key_name:
            neg_key_name = pos_key_name.replace("pos", "neg")
            if neg_key_name not in metrics:
                continue
            balanced_key_name = pos_key_name.replace("pos", "balanced")
            assert balanced_key_name not in metrics
            balanced_metrics[balanced_key_name] = compute_balanced_metric(metric_pos=metrics[pos_key_name], metric_neg=metrics[neg_key_name])
    return balanced_metrics


def compute_balanced_metric(metric_pos, metric_neg):
    n_pos, n_neg = metric_pos["n"], metric_neg["n"]
    pos_metric, neg_metric = metric_pos["value"], metric_neg["value"]
    metric = None if pos_metric is None or neg_metric is None else (pos_metric + neg_metric) / 2
    return {"n": n_pos + n_neg, "value": metric}
# --- end of copy ---------------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    from hbench import api_guard
    api_guard.enforce("python -m hrsi.meta_eval")
    ap = argparse.ArgumentParser(prog="python -m hrsi.meta_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--set", action="append")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--limit", type=int)
    p = sub.add_parser("score")
    p.add_argument("out")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    print(json.dumps(score(args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
