"""OpenAI Batch API for HealthBench rubric grading (billed at 50% of the standard price).

Used by healthbench_runner when `healthbench.grader_batch.enabled` is true and the grader is an OpenAI endpoint:

1. For every pending (generation, example) the exact grader requests are collected by a dry run of simple-evals'
   grade_sample with a recording grader, and turned into request bodies with RoleClient.build_body, so batch and
   live requests are byte-identical (same messages, model, temperature, max_tokens).
2. Requests not covered by an earlier batch of this run are written to <run>/batch/requests-NNN.jsonl in chunks of
   at most `max_enqueued_tokens` estimated input tokens (the org's per-model batch queue limit is ~1.35M tokens for
   gpt-4.1 at usage tier 2), uploaded (purpose=batch) and submitted to /v1/batches (endpoint
   /v1/chat/completions, 24h window) ONE AT A TIME: the next chunk is submitted when the previous one is terminal.
   A chunk rejected by the enqueued-token limit is retried with half the cap. The estimated cost is checked
   against the process budget (core.check_remote_budget) before each submission. <run>/batch/state.json records
   every batch, so a restarted run resumes polling instead of resubmitting; batch creation is never retried
   blindly (an uncertain creation is resolved by listing batches and matching a per-batch nonce). A batch still
   unfinished `max_wait_s` after creation is cancelled; its finished results are kept.
3. Download the output and error files to <run>/batch/.
4. grade_example asks the BatchCache first (key = sha256 of the grader messages before the client adds its system
   message). A missing, failed or unparsable batch result falls back to a live call through the normal,
   budget-guarded grader client; a bad-JSON grade is retried live exactly as in sync mode.
Call records of batch results carry `batch: true` and an attempt url `batch:<batch_id>`; hbench/cost.py prices
them at the batch rate.
"""
from __future__ import annotations

import collections
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from . import core, cost
from .vendor.simple_evals import healthbench_eval as hb

TERMINAL = {"completed", "failed", "expired", "cancelled"}
DEFAULTS = {"enabled": False, "completion_window": "24h", "poll_s": 60, "max_requests_per_batch": 40000,
            "max_enqueued_tokens": 1_000_000,  # estimated input tokens per batch; tier-2 gpt-4.1 queue limit is 1.35M
            "max_wait_s": 6 * 3600,            # cancel a batch still unfinished after this; the rest is graded live
            "est_output_tokens_per_request": 150}


class BatchError(RuntimeError):
    pass


def batch_options(cfg_opts: dict | None) -> dict:
    out = dict(DEFAULTS)
    out.update(cfg_opts or {})
    return out


def estimate_tokens(texts) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return sum(len(enc.encode(t)) for t in texts)
    except Exception:  # noqa: BLE001 - offline fallback, deliberately pessimistic
        return int(sum(len(t) for t in texts) / 3.0)


class OpenAIFilesAPI:
    def __init__(self, client: core.RoleClient):
        base = client.base_urls[0]
        if core.is_local(base):
            raise BatchError("batch grading needs a remote OpenAI endpoint")
        self.base = base.rstrip("/")
        self._key = client._api_key
        self._opener = urllib.request.build_opener()

    def _request(self, method: str, path: str, data: bytes | None = None, headers: dict | None = None,
                 raw: bool = False, retries: int = 6):
        for i in range(retries + 1):
            req = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Authorization": f"Bearer {self._key}", **(headers or {})})
            try:
                with self._opener.open(req, timeout=900) as resp:
                    body = resp.read()
                    return body if raw else json.loads(body)
            except urllib.error.HTTPError as e:
                detail = e.read()[:2000].decode("utf-8", "replace")
                if (e.code in core.RETRYABLE_HTTP or e.code >= 500) and i < retries:
                    time.sleep(min(60.0, 2.0 ** (i + 1)))
                    continue
                raise BatchError(f"{method} {path}: HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if i < retries:
                    time.sleep(min(60.0, 2.0 ** (i + 1)))
                    continue
                raise BatchError(f"{method} {path}: {type(e).__name__}: {e}") from None
        raise BatchError(f"{method} {path}: retries exhausted")

    def upload(self, path: Path) -> dict:
        from . import api_guard
        api_guard.check("Batch API upload")
        boundary = uuid.uuid4().hex
        head = (f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                "Content-Type: application/jsonl\r\n\r\n").encode()
        body = head + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        return self._request("POST", "/files", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})

    def create_batch(self, file_id: str, window: str, metadata: dict) -> dict:
        from . import api_guard
        api_guard.check("Batch API submission")
        payload = {"input_file_id": file_id, "endpoint": "/v1/chat/completions", "completion_window": window,
                   "metadata": metadata}
        # retries=0: a retried POST could create a second (billed) batch; uncertainty is resolved by find_batch.
        return self._request("POST", "/batches", data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"}, retries=0)

    def find_batch(self, nonce: str) -> dict | None:
        listing = self._request("GET", "/batches?limit=100")
        for b in listing.get("data") or []:
            if (b.get("metadata") or {}).get("hbench_nonce") == nonce:
                return b
        return None

    def get_batch(self, batch_id: str) -> dict:
        return self._request("GET", f"/batches/{batch_id}")

    def cancel(self, batch_id: str) -> dict:
        return self._request("POST", f"/batches/{batch_id}/cancel", data=b"{}", headers={"Content-Type": "application/json"}, retries=2)

    def content(self, file_id: str) -> bytes:
        return self._request("GET", f"/files/{file_id}/content", raw=True)


class BatchCache:
    """key (sha256 of grader messages) -> queue of batch results; thread-safe."""

    def __init__(self):
        self._results: dict = collections.defaultdict(collections.deque)
        self._lock = threading.Lock()

    def add(self, key: str, result: dict) -> None:
        with self._lock:
            self._results[key].append(result)

    def take(self, key: str):
        with self._lock:
            q = self._results.get(key)
            return q.popleft() if q else None

    def __len__(self):
        with self._lock:
            return sum(len(q) for q in self._results.values())


def collect_requests(runner, todo) -> list:
    """[(key, body, example_id)] for every grader call of every pending (gen, ex), in rubric order."""
    grader = runner.clients["grader"]
    out = []
    for gen, ex in todo:
        prompt = runner.grader_prompt(gen, ex)
        rubric_items = [hb.RubricItem.from_dict(d) for d in ex["rubrics"]]
        captured: list = []

        def recording_grader(messages):
            captured.append(messages)
            return '{"explanation": "", "criteria_met": false}'

        hb.grade_sample(recording_grader, prompt, gen["response_text"], ex["example_tags"], rubric_items)
        out.extend((core.sha256_json(m), grader.build_body(m), ex["id"]) for m in captured)
    return out


def call_record(grader: core.RoleClient, messages: list, hit: dict) -> dict:
    """A call record in RoleClient.chat's format for one batch result."""
    body = grader.build_body(messages)
    resp = hit.get("response") or {}
    rbody = resp.get("body") or {}
    status = resp.get("status_code")
    att = {"url": f"batch:{hit['batch_id']}", "custom_id": hit["custom_id"], "batch_request_id": resp.get("request_id"),
           "status_code": status}
    rec = {"role": grader.role, "purpose": "rubric_item", "model": grader.model,
           "request_params": {k: v for k, v in body.items() if k not in ("messages", "model")},
           "messages_sha256": core.sha256_json(body["messages"]),
           "messages": body["messages"] if grader.log_messages else None,
           "t_start": round(time.time(), 3), "attempts": [att], "batch": True, "wall_s": 0.0}
    choices = rbody.get("choices") or []
    if status == 200 and choices:
        usage = rbody.get("usage") or {}
        choice = choices[0]
        raw = (choice.get("message") or {}).get("content") or ""
        visible, _, _ = core.split_visible(raw, grader.strip_think, grader.answer_tag)
        att.update(finish_reason=choice.get("finish_reason"), usage=usage, id=rbody.get("id"), model=rbody.get("model"),
                   system_fingerprint=rbody.get("system_fingerprint"),
                   usd_list=round(cost.usage_cost(grader.model, usage, batch=True) or 0.0, 8))
        rec.update(ok=bool(visible), error=None if visible else "empty_visible_text", responses=1,
                   usage_all_attempts={"prompt_tokens": usage.get("prompt_tokens") or 0,
                                       "completion_tokens": usage.get("completion_tokens") or 0},
                   raw=raw, visible=visible, finish_reason=choice.get("finish_reason"), usage=usage)
    else:
        att["error"] = json.dumps(hit.get("error") or rbody.get("error") or {"status_code": status})[:600]
        rec.update(ok=False, error="batch: " + att["error"], responses=0,
                   usage_all_attempts={"prompt_tokens": 0, "completion_tokens": 0})
    return rec


class _State:
    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {"batches": []}

    @property
    def batches(self) -> list:
        return self.data["batches"]

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.path)


def _token_limit_error(entry: dict) -> bool:
    text = json.dumps(entry.get("errors") or "").lower()
    return "token_limit" in text or "enqueued token" in text or "queue limit" in text


def _wait(api: OpenAIFilesAPI, state: _State, entries: list, opts: dict, log) -> None:
    """Poll the given batches until terminal; cancel any that exceed opts['max_wait_s'] since submission."""
    last_log = 0.0
    while True:
        pending = [b for b in entries if b.get("batch_id") and b.get("status") not in TERMINAL]
        if not pending:
            return
        for b in pending:
            info = api.get_batch(b["batch_id"])
            b.update(status=info.get("status"), request_counts=info.get("request_counts"),
                     output_file_id=info.get("output_file_id"), error_file_id=info.get("error_file_id"),
                     errors=info.get("errors"),
                     timestamps={k: info.get(k) for k in ("created_at", "in_progress_at", "finalizing_at", "completed_at",
                                                          "failed_at", "expired_at", "cancelling_at", "cancelled_at")})
            created = (b.get("timestamps") or {}).get("created_at") or time.time()
            if b["status"] not in TERMINAL and b["status"] != "cancelling" and time.time() - created > float(opts["max_wait_s"]):
                log(f"batch {b['index']} {b['batch_id']}: waited more than {opts['max_wait_s']} s, cancelling "
                    "(results so far are kept; the rest is graded live)")
                api.cancel(b["batch_id"])
                b["cancel_requested_at"] = core.now_iso()
        state.save()
        if time.time() - last_log > 300:
            log("batch: waiting: " + "; ".join(f"{b['batch_id']} {b['status']} {b.get('request_counts')}" for b in pending))
            last_log = time.time()
        time.sleep(float(opts["poll_s"]))


def prepare(runner, todo: list, log, requests: list | None = None) -> BatchCache:
    """Submit (or resume) the batches covering `todo` one at a time (the org's enqueued-token limit per model is
    small at low usage tiers), wait for each, and return all loaded results. `requests` ([(key, body, item_id)]) is
    collected from a HealthBench runner when not given; hbench/maque_batch.py passes MAQuE diagnosis requests."""
    opts = batch_options(runner.opts.get("grader_batch"))
    grader = runner.clients["grader"]
    api = OpenAIFilesAPI(grader)
    bdir = runner.run_dir / "batch"
    bdir.mkdir(parents=True, exist_ok=True)
    state = _State(bdir / "state.json")

    # 0. batches submitted by an earlier invocation: wait for them first
    _wait(api, state, state.batches, opts, log)

    requests = collect_requests(runner, todo) if requests is None else requests
    covered = collections.Counter()
    for b in state.batches:
        if b.get("status") == "failed" and not b.get("output_file_id"):
            continue  # rejected as a whole (e.g. enqueued-token limit): its requests are resubmitted
        if b.get("keys_file") and Path(b["keys_file"]).exists():
            covered.update(json.loads(Path(b["keys_file"]).read_text()).values())
    remaining = []
    for key, body, ex_id in requests:
        if covered[key] > 0:
            covered[key] -= 1
        else:
            remaining.append((key, body, ex_id))
    log(f"batch: {len(requests)} grader requests for {len(todo)} examples; {len(requests) - len(remaining)} covered by "
        f"{len(state.batches)} earlier batch(es); {len(remaining)} to submit")

    # 1. sequential chunks under the enqueued-token cap
    reserved_here: dict = {}  # batch id -> estimate added to this process's spend at submission
    sizes = [estimate_tokens(m["content"] for m in body["messages"]) + 8 for _, body, _ in remaining]
    cap_tokens = int(opts["max_enqueued_tokens"])
    pos = 0
    halvings = 0
    while pos < len(remaining):
        end, tok = pos, 0
        while end < len(remaining) and end - pos < int(opts["max_requests_per_batch"]) and (end == pos or tok + sizes[end] <= cap_tokens):
            tok += sizes[end]
            end += 1
        chunk = remaining[pos:end]
        idx = len(state.batches)
        nonce = uuid.uuid4().hex
        cid_keys, lines = {}, []
        for i, (key, body, _ex_id) in enumerate(chunk):
            cid = f"b{idx:03d}-{i:06d}"
            cid_keys[cid] = key
            lines.append(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": body},
                                    ensure_ascii=False))
        req_path, keys_path = bdir / f"requests-{idx:03d}.jsonl", bdir / f"keys-{idx:03d}.json"
        req_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        keys_path.write_text(json.dumps(cid_keys) + "\n")
        est_out = int(opts["est_output_tokens_per_request"]) * len(chunk)
        est_usd = cost.usage_cost(grader.model, {"prompt_tokens": tok, "completion_tokens": est_out}, batch=True) or 0.0
        try:
            core.check_remote_budget(est_usd)
        except core._Fatal as e:  # noqa: SLF001
            raise BatchError(str(e)) from None
        entry = {"index": idx, "nonce": nonce, "requests_file": str(req_path), "keys_file": str(keys_path),
                 "n_requests": len(chunk), "est_input_tokens": tok, "est_output_tokens": est_out,
                 "est_usd_batch": round(est_usd, 4), "model": grader.model, "status": "uploading",
                 "created_local": core.now_iso()}
        state.batches.append(entry)
        state.save()
        f = api.upload(req_path)
        entry.update(input_file_id=f["id"], input_file_bytes=f.get("bytes"), status="creating")
        state.save()
        try:
            b = api.create_batch(f["id"], opts["completion_window"],
                                 {"hbench_run": str(runner.cfg.get("run_name")), "hbench_nonce": nonce})
        except BatchError as e:
            log(f"batch {idx}: creation uncertain ({e}); looking it up by nonce")
            time.sleep(10)
            b = api.find_batch(nonce)
            if b is None:
                entry["status"] = "failed"
                entry["errors"] = str(e)[:2000]
                state.save()
                raise
        core.add_remote_spend(est_usd)  # reserved until the actual cost is known
        reserved_here[b["id"]] = est_usd
        entry.update(batch_id=b["id"], status=b.get("status"), submitted_at=core.now_iso())
        state.save()
        log(f"batch {idx}: submitted {b['id']} ({len(chunk)} requests, ~{tok} input tokens, est {est_usd:.2f} USD at batch price)")
        _wait(api, state, [entry], opts, log)
        if entry["status"] == "failed" and not entry.get("output_file_id"):
            core.add_remote_spend(-reserved_here.pop(entry["batch_id"], 0.0))
            if _token_limit_error(entry) and len(chunk) > 20 and halvings < 6:
                cap_tokens = max(20_000, tok // 2)
                halvings += 1
                log(f"batch {idx}: rejected by the enqueued-token limit; retrying with chunks of <= {cap_tokens} tokens")
                continue
            raise BatchError(f"batch {idx} {entry['batch_id']} failed: {json.dumps(entry.get('errors'))[:1500]}")
        log(f"batch {idx} {entry['batch_id']}: {entry['status']} {entry.get('request_counts')}")
        pos = end

    # 2. download and load every usable batch of this run
    cache = BatchCache()
    for b in state.batches:
        if not b.get("batch_id"):
            continue
        for kind in ("output", "error"):
            fid = b.get(f"{kind}_file_id")
            local = bdir / f"{kind}-{b['index']:03d}.jsonl"
            if fid and not local.exists():
                local.write_bytes(api.content(fid))
            if fid:
                b[f"{kind}_file"] = str(local)
        state.save()
        keys = json.loads(Path(b["keys_file"]).read_text())
        actual = 0.0
        n_ok = n_err = 0
        for kind in ("output", "error"):
            if not b.get(f"{kind}_file"):
                continue
            for line in Path(b[f"{kind}_file"]).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                key = keys.get(item.get("custom_id"))
                if key is None:
                    continue
                cache.add(key, {"batch_id": b["batch_id"], "custom_id": item.get("custom_id"),
                                "response": item.get("response"), "error": item.get("error")})
                resp = item.get("response") or {}
                if resp.get("status_code") == 200:
                    n_ok += 1
                    actual += cost.usage_cost(grader.model, (resp.get("body") or {}).get("usage") or {}, batch=True) or 0.0
                else:
                    n_err += 1
        core.add_remote_spend(actual - reserved_here.pop(b["batch_id"], 0.0))
        b.update(loaded_ok=n_ok, loaded_errors=n_err, actual_usd_batch=round(actual, 4))
        state.save()
        log(f"batch {b['index']} {b['batch_id']}: {b['status']}, {n_ok} ok / {n_err} errored results, "
            f"{actual:.2f} USD at batch price (estimate {b.get('est_usd_batch')})")
    return cache
