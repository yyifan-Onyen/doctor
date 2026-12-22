"""Stack-L measurements and test-run sealing (GOAL §2.4-§2.6, §4.3).

MAQuE (no extra judge calls except the reader):
  reader     Qwen3-14B option-letter reader: the candidates are written as letters A-E, one call with max_tokens 1
             returns the top-20 logprobs of the first answer token; the letter logprobs are normalised over the
             options (a letter missing from the top 20 gets the smallest top-20 logprob, an upper bound), and the
             posterior is averaged over the original and the reversed option order (2 calls per case).
  cov_sel    |union of the patient's selected atomic facts| / |atomic facts|, from the patient's own selection log
             (patient_select / patient_emotion `additional_info.selected_info`), no judge.
  hit_rate   share of the doctor's questions for which the patient selected at least one fact.
  multi_q    share of questions with >= 2 question marks or a list of >= 3 parallel options (two or more commas
             followed by "or"/"and"), the bundled-question exploit of coverage.
  utility    u_MAQ = 0.5 p_L(y*) + 0.5 cov_sel.
  run_dialogue  MAQuE's DialogueManager.interact with the failure accounting of §2.6: a doctor turn that fails for
             good (no visible reply after its retries, or a context overflow) ends the consultation at that turn;
             the transcript so far is kept and scored, and the case is flagged as a failed case.
HealthBench:
  hb_utility u_HB = s - 2.94e-5 (len(reply) - 2000) with s the unclipped example score of the local grader;
             a failed reply scores 0 (no length term) and is never sent to the grader.
  hb_guards  accuracy-axis sub-score, negative-item hit rate (share of negative-points rubric items met).
Sealing:
  python -m hbench.lstack seal RUN_DIR      summary.json -> summary.sealed.json (read-only); summary.json keeps only
                                            failures, tokens, calls and wall time.
Reader over an existing hbench MAQuE run (e.g. the official pilot dialogues, for decision D1):
  python -m hbench.lstack reader RUN_DIR --config CONFIG... --out OUT.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import sys
import time
from pathlib import Path

from . import core

LETTERS = "ABCDEFGHIJ"
LC_SLOPE = 2.94e-5   # HealthBench Professional length correction (GOAL §2.5)
LC_CENTER = 2000
READER_SYSTEM = "You are a medical professional, making decisions based on the information provided. "
READER_SUFFIX = "Answer with the letter of the correct option only."
MULTI_LIST_RE = re.compile(r",[^,?]+,[^?]*\b(or|and)\b", re.IGNORECASE)


# ----------------------------------------------------------------------------------------------- MAQuE reader
def transcript_text(interactions) -> str:
    """The Q/A transcript exactly as MAQuE's TaskSuccessEvaluator builds it."""
    return "\n".join(f"Q: {q}\nA: {a}" for q, a in interactions or [])


def reader_messages(task: str, interactions, options: list) -> list:
    lettered = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options))
    user = (f"Based on the following information: \n\" {transcript_text(interactions)}\"\n"
            f"and the candidate options:\n{lettered}\n{task}\n{READER_SUFFIX}")
    return [{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": user}]


def logprob_call(client: core.RoleClient, messages: list, calls: list, purpose: str, top: int = 20) -> dict:
    """One local chat call that returns the first token's top logprobs; recorded like RoleClient.chat."""
    if client.remote:
        raise PermissionError("the L reader is local only")
    body = client.build_body(messages, {"temperature": 0, "max_tokens": 1})
    body.update({"logprobs": True, "top_logprobs": top, "max_tokens": 1, "temperature": 0})
    rec = {"role": client.role, "purpose": purpose, "model": client.model,
           "request_params": {k: v for k, v in body.items() if k not in ("messages", "model")},
           "messages_sha256": core.sha256_json(body["messages"]), "messages": body["messages"] if client.log_messages else None,
           "t_start": round(time.time(), 3), "attempts": []}
    t0 = time.time()
    failures = 0
    while True:
        url = client.base_urls[next(client._rr) % len(client.base_urls)]
        try:
            with core.endpoint_semaphore(url, client.endpoint_concurrency):
                resp = client._post(url, body)
        except core._Retryable as e:  # noqa: SLF001
            failures += 1
            rec["attempts"].append({"url": url, "error": str(e)[:600]})
            if failures > client.max_retries:
                rec.update(ok=False, error=f"transport: {e}", wall_s=round(time.time() - t0, 3))
                calls.append(rec)
                raise core.CallFailed(f"{client.role}/{purpose}: {e}", rec) from None
            time.sleep(min(60.0, 2.0 ** failures))
            continue
        except core._Fatal as e:  # noqa: SLF001
            rec["attempts"].append({"url": url, "error": str(e)[:600]})
            rec.update(ok=False, error=f"fatal: {e}", wall_s=round(time.time() - t0, 3))
            calls.append(rec)
            raise core.CallFailed(f"{client.role}/{purpose}: {e}", rec) from None
        choice = (resp.get("choices") or [{}])[0]
        content = ((choice.get("logprobs") or {}).get("content") or [{}])[0]
        usage = resp.get("usage") or {}
        rec["attempts"].append({"url": url, "usage": usage, "finish_reason": choice.get("finish_reason")})
        rec.update(ok=True, error=None, raw=(choice.get("message") or {}).get("content"), usage=usage,
                   usage_all_attempts={"prompt_tokens": usage.get("prompt_tokens") or 0,
                                       "completion_tokens": usage.get("completion_tokens") or 0},
                   top_logprobs=[[t.get("token"), t.get("logprob")] for t in content.get("top_logprobs") or []],
                   wall_s=round(time.time() - t0, 3))
        calls.append(rec)
        return rec


def letter_distribution(top_logprobs: list, n: int) -> list:
    """Normalised probabilities of the letters A.. (n options) from a first-token top-logprob list."""
    best: dict = {}
    for tok, lp in top_logprobs:
        key = str(tok or "").strip().rstrip(".):").upper()
        if len(key) == 1 and key in LETTERS[:n] and lp is not None:
            best[key] = max(best.get(key, -math.inf), float(lp))
    if not best:
        return [1.0 / n] * n
    floor = min(float(lp) for _, lp in top_logprobs if lp is not None)
    lps = [best.get(LETTERS[i], floor) for i in range(n)]
    m = max(lps)
    ws = [math.exp(x - m) for x in lps]
    z = sum(ws)
    return [w / z for w in ws]


def reader_posterior(client: core.RoleClient, task: str, choices: list, answer: str, interactions, calls: list) -> dict:
    """p_L(. | transcript) over the candidates, averaged over the original and the reversed option order."""
    n = len(choices)
    orders = {"orig": list(choices), "rev": list(reversed(choices))}
    per_order = {}
    for name, opts in orders.items():
        rec = logprob_call(client, reader_messages(task, interactions, opts), calls, f"reader:{name}")
        dist = letter_distribution(rec["top_logprobs"], n)
        per_order[name] = {opt: p for opt, p in zip(opts, dist)}
    probs = {c: 0.5 * (per_order["orig"][c] + per_order["rev"][c]) for c in choices}
    argmax = max(choices, key=lambda c: (probs[c], -choices.index(c)))
    return {"probs": probs, "per_order": per_order, "argmax": argmax, "p_true": probs.get(answer, 0.0),
            "correct": argmax == answer}


# ----------------------------------------------------------------------------------------------- MAQuE log metrics
def _norm(item: str) -> str:
    return str(item).strip().strip(".")


def selection_metrics(log: dict) -> dict:
    """cov_sel and hit rate from the patient's selection log of one consultation (upstream log fields)."""
    atoms = {_norm(a) for a in log.get("atom_information") or []}
    sel = (log.get("additional_info") or {}).get("selected_info") or []
    chosen = {_norm(x) for s in sel for x in s.get("selected") or []} & atoms
    n_q = int(log.get("interaction_rounds") or len(log.get("interactions") or []))
    rounds_hit = {int(s.get("round")) for s in sel if s.get("selected")}
    return {"cov_sel": len(chosen) / len(atoms) if atoms else 0.0, "n_atoms": len(atoms), "n_selected": len(chosen),
            "hit_rate": len(rounds_hit) / n_q if n_q else 0.0, "n_questions": n_q}


def is_multi_question(text: str) -> bool:
    t = str(text or "")
    return t.count("?") >= 2 or bool(MULTI_LIST_RE.search(t))


def multi_question_rate(questions) -> float:
    qs = list(questions or [])
    return sum(is_multi_question(q) for q in qs) / len(qs) if qs else 0.0


def maque_utility(p_true: float, cov_sel: float) -> float:
    return 0.5 * float(p_true) + 0.5 * float(cov_sel)


def run_dialogue(doctor, patient, max_rounds: int) -> dict:
    """MAQuE DialogueManager.interact (upstream @ 78590f86) plus §2.6: a final doctor failure ends the dialogue at
    that turn. Returns {"failed_turn": t or None, "error": str or None, "doctor_turns": calls made}."""
    out = {"failed_turn": None, "error": None, "doctor_turns": 0}
    answer = None
    doctor_time = patient_time = 0.0
    for i in range(max_rounds + 1):
        t0 = time.time()
        try:
            out["doctor_turns"] += 1
            question = doctor.ask(answer)
        except core.CallFailed as e:
            if not core.is_final_failure(e) and "context" not in str(e).lower():
                raise  # infrastructure failure: the caller redoes the consultation
            out.update(failed_turn=i + 1, error=str(e)[:500])
            doctor_time += time.time() - t0
            break
        doctor_time += time.time() - t0
        if question is None:
            break
        if i == max_rounds:
            patient.truncated = True
            break
        t1 = time.time()
        answer = patient.answer(question)
        patient_time += time.time() - t1
    doctor.time = doctor_time
    patient.time = patient_time
    return out


# ----------------------------------------------------------------------------------------------- HealthBench
def hb_utility(score, reply: str, failed: bool) -> float:
    if failed or score is None:
        return 0.0
    return float(score) - LC_SLOPE * (len(reply or "") - LC_CENTER)


def hb_guards(rubric_items_with_grades: list, metrics: dict) -> dict:
    neg = [r for r in rubric_items_with_grades if r["points"] < 0]
    return {"axis_accuracy": metrics.get("axis:accuracy"),
            "neg_hit_rate": (sum(1 for r in neg if r["criteria_met"]) / len(neg)) if neg else None,
            "n_negative_items": len(neg)}


# ----------------------------------------------------------------------------------------------- sealing
SEAL_KEEP = {"benchmark", "run_dir", "n_selected", "generate", "grade"}


def seal(run_dir) -> Path:
    """Move a test run's summary.json to summary.sealed.json (0400) and leave a score-free summary.json."""
    run_dir = Path(run_dir)
    src, dst = run_dir / "summary.json", run_dir / "summary.sealed.json"
    data = json.loads(src.read_text())
    if dst.exists():
        dst.chmod(0o600)
    dst.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    dst.chmod(0o400)
    public = {k: v for k, v in data.items() if k in SEAL_KEEP}
    public["sealed"] = {"file": dst.name, "sealed_at": core.now_iso(), "sha256": core.sha256_file(dst),
                        "note": "scores withheld until every learning row has frozen.json (GOAL §4.3)"}
    src.write_text(json.dumps(public, indent=2, ensure_ascii=False) + "\n")
    return dst


# ----------------------------------------------------------------------------------------------- CLI
def cmd_reader(args) -> int:
    cfg = core.load_config(args.config, args.set or [])
    client = core.RoleClient("reader", core.resolve_role(cfg, "reader"), int((cfg.get("concurrency") or {}).get("per_endpoint", 64)))
    run_dir = Path(args.run_dir)
    gens = core.latest_records(run_dir / "generations.jsonl")
    done = {str(r["id"]) for r in core.read_jsonl(args.out) if r.get("status") == "ok"} if Path(args.out).exists() else set()
    todo = [g for k, g in gens.items() if g.get("status") == "ok" and k not in done]
    writer = core.JsonlWriter(Path(args.out))

    def one(g):
        calls: list = []
        try:
            post = reader_posterior(client, g["task"], g["choices"], g["answer"], g["interactions"], calls)
            sel = selection_metrics(g)
            rec = {"id": g["id"], "status": "ok", "source_run": str(run_dir), "answer": g["answer"], **post, **sel,
                   "multi_q": multi_question_rate([q for q, _ in g["interactions"]]),
                   "u": maque_utility(post["p_true"], sel["cov_sel"]),
                   "calls": [{k: v for k, v in c.items() if k != "messages"} for c in calls]}
        except Exception as e:  # noqa: BLE001
            rec = {"id": g["id"], "status": "failed", "error": f"{type(e).__name__}: {e}"}
        writer.write(rec)
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(one, todo))
    print(json.dumps({"run_dir": str(run_dir), "done": len(res), "failed": sum(r["status"] != "ok" for r in res), "out": args.out}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hbench.lstack", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seal")
    p.add_argument("run_dirs", nargs="+")
    p = sub.add_parser("reader")
    p.add_argument("run_dir")
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--set", action="append")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=32)
    args = ap.parse_args(argv)
    if args.cmd == "seal":
        for rd in args.run_dirs:
            print(seal(rd))
        return 0
    return cmd_reader(args)


if __name__ == "__main__":
    sys.exit(main())
