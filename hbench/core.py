"""hbench core: configuration, OpenAI-compatible role clients, run directories and JSONL records.

Every model (doctor, simulated patient, diagnosis model, judge, rubric grader) is a *role* bound to an
OpenAI-compatible chat-completions endpoint: base_url + model + extra request parameters. Swapping a local
vLLM judge for an official OpenAI judge is a config change (see configs/endpoints.openai.yaml). Calls to
non-local endpoints are refused unless HBENCH_ALLOW_REMOTE=1 is set, so nothing reaches a paid API by accident.
"""
from __future__ import annotations

import concurrent.futures
import copy
import datetime
import hashlib
import http.client
import itertools
import json
import os
import platform
import random
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import yaml

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
RAID = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


# ----------------------------------------------------------------------------------------------- configuration
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def deep_merge(base, over):
    """Recursively merge dict `over` into a copy of `base`; non-dict values (including None) replace."""
    if not isinstance(base, dict) or not isinstance(over, dict):
        return copy.deepcopy(over)
    out = copy.deepcopy(base)
    for key, value in over.items():
        out[key] = deep_merge(out[key], value) if isinstance(out.get(key), dict) and isinstance(value, dict) else copy.deepcopy(value)
    return out


def _expand(obj):
    if isinstance(obj, str):
        return obj.replace("${RAID}", str(RAID)).replace("${REPO}", str(REPO)).replace("${PKG}", str(PKG))
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


def _load_file(path: Path, sources: list, stack: tuple) -> dict:
    if path in stack:
        raise ValueError(f"config include cycle at {path}")
    text = path.read_text(encoding="utf-8")
    data = (json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)) or {}
    includes = data.pop("include", []) or []
    if isinstance(includes, str):
        includes = [includes]
    merged: dict = {}
    for inc in includes:
        merged = deep_merge(merged, _load_file((path.parent / inc).resolve(), sources, stack + (path,)))
    merged = deep_merge(merged, data)
    sources.append({"path": str(path), "sha256": sha256_bytes(text.encode("utf-8"))})
    return merged


def set_dotted(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(paths, overrides=()) -> dict:
    """Merge YAML/JSON config files in order (each may `include:` others, relative to itself), then apply
    `--set dotted.key=value` overrides (values parsed as YAML), then expand ${RAID}/${REPO}/${PKG}."""
    cfg: dict = {}
    sources: list = []
    for p in paths:
        cfg = deep_merge(cfg, _load_file(Path(p).resolve(), sources, ()))
    for ov in overrides:
        key, _, raw = ov.partition("=")
        if not key or not _:
            raise ValueError(f"--set expects key=value, got {ov!r}")
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    cfg = _expand(cfg)
    cfg["_sources"] = sources
    cfg["_overrides"] = list(overrides)
    return cfg


def resolve_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO / p).resolve()


ROLE_DEFAULTS = {
    "base_url": None,          # str or list of str (round-robin), e.g. http://127.0.0.1:18801/v1
    "model": None,             # model name sent in the request
    "api_key_env": None,       # name of the env var holding the key; None sends "EMPTY" (local vLLM)
    "params": {},              # request parameters (temperature, max_tokens, top_p, seed, ...); null drops one
    "chat_template_kwargs": None,  # vLLM only, e.g. {enable_thinking: false}; null = not sent
    "extra_body": {},          # any other provider-specific request keys
    "system_prompt": None,     # prepended as a system message by the client (HealthBench grader)
    "strip_think": True,       # downstream roles only see the text after the last </think>
    "answer_tag": None,        # e.g. "answer": keep only <answer>...</answer> when present (Doctor-R1 format)
    "first_message_suffix": None,  # appended to messages[0].content (upstream MAQuE added "\\no_think" for qwen3)
    "timeout_s": 900,
    "max_retries": 6,          # transport / 5xx / 429 retries with exponential backoff
    "empty_retries": 2,        # extra attempts when the visible text is empty
    "log_messages": True,      # store full request messages in the call records
    "sampling_seed": None,     # int: send a per-request `seed` derived from (sampling_seed, messages, attempt)
    "allow_empty": False,      # accept an empty reply that was not cut at max_tokens as the answer (MAQuE patient,
                               # diagnosis and judge roles: upstream passes "" to its callers, e.g. select_info's
                               # "If nothing is relevant, return an empty string")
}


def resolve_role(cfg: dict, role: str) -> dict:
    spec = (cfg.get("roles") or {}).get(role)
    if spec is None:
        raise KeyError(f"role {role!r} is not configured")
    ep_name = spec.get("endpoint")
    base = {}
    if ep_name is not None:
        if ep_name not in (cfg.get("endpoints") or {}):
            raise KeyError(f"role {role}: unknown endpoint {ep_name!r}")
        base = cfg["endpoints"][ep_name]
    merged = deep_merge(ROLE_DEFAULTS, deep_merge(base, {k: v for k, v in spec.items() if k != "endpoint"}))
    merged["endpoint"] = ep_name
    if not merged.get("base_url") or not merged.get("model"):
        raise ValueError(f"role {role}: base_url and model are required")
    if merged.get("harness"):
        path = resolve_path(merged["harness"])
        raw = path.read_bytes()
        merged["harness"] = str(path)
        merged["harness_sha256"] = sha256_bytes(raw)
        merged["harness_text"] = raw.decode("utf-8")
    return merged


def is_local(url: str) -> bool:
    return (urlparse(url).hostname or "") in LOCAL_HOSTS


# ----------------------------------------------------------------------------------------------- client
class CallFailed(RuntimeError):
    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


class _Retryable(Exception):
    pass


class _Fatal(Exception):
    pass


_SEMAPHORES: dict = {}
_SEM_LOCK = threading.Lock()
_JITTER = random.Random()
RETRYABLE_HTTP = {408, 409, 425, 429}


def endpoint_semaphore(url: str, limit: int) -> threading.BoundedSemaphore:
    with _SEM_LOCK:
        if url not in _SEMAPHORES:
            _SEMAPHORES[url] = threading.BoundedSemaphore(max(1, int(limit)))
        return _SEMAPHORES[url]


# Remote (paid) API spend of this process at list price. Every call to a non-local endpoint is refused once
# the spend would exceed HBENCH_REMOTE_BUDGET_USD (required together with HBENCH_ALLOW_REMOTE=1). The guard
# keeps a reserve for the requests already in flight; the run's records stay the authoritative ledger source.
_SPEND = {"usd": 0.0, "calls": 0}
_SPEND_LOCK = threading.Lock()
REMOTE_RESERVE_USD = float(os.environ.get("HBENCH_REMOTE_RESERVE_USD", "1.0"))


def remote_budget_usd() -> float:
    raw = os.environ.get("HBENCH_REMOTE_BUDGET_USD")
    if raw is None:
        raise PermissionError("HBENCH_REMOTE_BUDGET_USD must be set (per-process cap on paid API spend, USD at list price)")
    return float(raw)


def remote_spend_usd() -> float:
    with _SPEND_LOCK:
        return _SPEND["usd"]


def add_remote_spend(usd: float) -> None:
    with _SPEND_LOCK:
        _SPEND["usd"] += float(usd or 0.0)
        _SPEND["calls"] += 1


def check_remote_budget(extra_usd: float = 0.0) -> None:
    """Raise if this process's paid spend plus `extra_usd` plus the in-flight reserve would exceed its budget."""
    budget = remote_budget_usd()
    spent = remote_spend_usd()
    if spent + extra_usd + REMOTE_RESERVE_USD > budget:
        raise _Fatal(f"budget: remote spend {spent:.4f} + {extra_usd:.4f} + reserve {REMOTE_RESERVE_USD} USD would exceed "
                     f"HBENCH_REMOTE_BUDGET_USD={budget}")


def derive_seed(base: int, messages_sha256: str, attempt: int) -> int:
    """Per-request sampling seed: reproducible for the same (base seed, request messages, attempt number)."""
    return (int(base) * 1_000_003 + int(messages_sha256[:12], 16) + 7919 * int(attempt)) % (2 ** 31 - 1)


def split_visible(text: str, strip_think: bool = True, answer_tag: str | None = None):
    """Return (visible, think_text, unterminated_think). Visible text is what downstream roles see:
    everything after the last </think> (as upstream MAQuE), or nothing if a <think> block never closed."""
    visible, think, unterminated = text or "", "", False
    if strip_think:
        if "</think>" in visible:
            head, visible = visible.rsplit("</think>", 1)
            think = head.replace("<think>", "", 1).strip()
        elif "<think>" in visible:
            visible, think = visible.split("<think>", 1)
            unterminated = True
    if answer_tag:
        open_t, close_t = f"<{answer_tag}>", f"</{answer_tag}>"
        if open_t in visible:
            visible = visible.split(open_t, 1)[1].split(close_t, 1)[0]
    return visible.strip(), think, unterminated


class RoleClient:
    def __init__(self, role: str, spec: dict, endpoint_concurrency: int = 64):
        self.role = role
        self.spec = spec
        urls = spec["base_url"] if isinstance(spec["base_url"], list) else [spec["base_url"]]
        self.base_urls = [u.rstrip("/") for u in urls]
        remote = [u for u in self.base_urls if not is_local(u)]
        if remote and os.environ.get("HBENCH_ALLOW_REMOTE") != "1":
            raise PermissionError(
                f"role {role} points at non-local endpoint(s) {remote}; set HBENCH_ALLOW_REMOTE=1 only once API use is authorized"
            )
        self.remote = bool(remote)
        if self.remote:
            remote_budget_usd()  # refuse early when no budget is set
            from . import cost as _cost
            if _cost.price_of(spec["model"]) is None:
                raise PermissionError(f"role {role}: no list price for remote model {spec['model']!r} in hbench/cost.py")
        key_env = spec.get("api_key_env")
        if key_env:
            if not os.environ.get(key_env):
                raise PermissionError(f"role {role}: environment variable {key_env} is not set")
            self._api_key = os.environ[key_env]
        else:
            self._api_key = "EMPTY"
        self.model = spec["model"]
        self.params = dict(spec.get("params") or {})
        self.chat_template_kwargs = spec.get("chat_template_kwargs")
        self.extra_body = dict(spec.get("extra_body") or {})
        self.system_prompt = spec.get("system_prompt")
        self.strip_think = bool(spec.get("strip_think", True))
        self.answer_tag = spec.get("answer_tag")
        self.first_message_suffix = spec.get("first_message_suffix")
        self.timeout = float(spec.get("timeout_s", 900))
        self.max_retries = int(spec.get("max_retries", 6))
        self.empty_retries = int(spec.get("empty_retries", 2))
        self.log_messages = bool(spec.get("log_messages", True))
        self.sampling_seed = spec.get("sampling_seed")
        self.allow_empty = bool(spec.get("allow_empty", False))
        self.endpoint_concurrency = endpoint_concurrency
        self._rr = itertools.count()
        self._local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def describe(self) -> dict:
        d = {k: v for k, v in self.spec.items() if k not in ("harness_text",)}
        d["api_key"] = "<from env>" if self.spec.get("api_key_env") else None
        return d

    def _post(self, url: str, body: dict) -> dict:
        req = urllib.request.Request(
            url + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
        )
        opener = self._local_opener if is_local(url) else urllib.request.build_opener()
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
                if not is_local(url):  # request id and rate-limit state, for diagnosing 429s and support tickets
                    data["_headers"] = {k.lower(): v for k, v in resp.headers.items()
                                        if k.lower().startswith("x-ratelimit") or k.lower() in ("x-request-id", "openai-processing-ms")}
                return data
        except urllib.error.HTTPError as e:
            detail = e.read()[:1500].decode("utf-8", "replace")
            if e.code in RETRYABLE_HTTP or e.code >= 500:
                raise _Retryable(f"HTTP {e.code}: {detail}") from None
            raise _Fatal(f"HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, http.client.HTTPException, json.JSONDecodeError) as e:
            raise _Retryable(f"{type(e).__name__}: {e}") from None

    def build_body(self, messages, default_params: dict | None = None) -> dict:
        """The request body this client sends for `messages` (also used to build OpenAI Batch API requests)."""
        msgs = [dict(m) for m in messages]
        if self.system_prompt:
            msgs = [{"role": "system", "content": self.system_prompt}] + msgs
        if self.first_message_suffix and msgs:
            msgs[0] = {**msgs[0], "content": msgs[0]["content"] + self.first_message_suffix}
        params = dict(default_params or {})
        params.update(self.params)
        params = {k: v for k, v in params.items() if v is not None}
        body = {"model": self.model, "messages": msgs, **params}
        if self.chat_template_kwargs is not None:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        body.update(self.extra_body)
        return body

    def chat(self, messages, calls: list | None = None, purpose: str = "", default_params: dict | None = None, meta: dict | None = None) -> dict:
        """One logical call (with retries). Returns the call record; raises CallFailed after the last retry.
        The record (success or failure) is appended to `calls`."""
        body = self.build_body(messages, default_params)
        msgs = body["messages"]
        record = {
            "role": self.role,
            "purpose": purpose,
            "model": self.model,
            "request_params": {k: v for k, v in body.items() if k not in ("messages", "model")},
            "messages_sha256": sha256_json(msgs),
            "messages": msgs if self.log_messages else None,
            "t_start": round(time.time(), 3),
            "attempts": [],
        }
        if meta:
            record["meta"] = meta
        usage_all = {"prompt_tokens": 0, "completion_tokens": 0}
        transport_failures = empties = responses = 0
        t0 = time.time()

        def finish(ok: bool, error: str | None = None):
            record.update(ok=ok, error=error, responses=responses, usage_all_attempts=usage_all,
                          wall_s=round(time.time() - t0, 3))
            if calls is not None:
                calls.append(record)
            if not ok:
                raise CallFailed(f"{self.role}/{purpose}: {error}", record)
            return record

        n_attempt = 0
        while True:
            url = self.base_urls[next(self._rr) % len(self.base_urls)]
            attempt = {"url": url}
            if self.sampling_seed is not None:
                body["seed"] = derive_seed(self.sampling_seed, record["messages_sha256"], n_attempt)
                attempt["seed"] = body["seed"]
            n_attempt += 1
            try:
                if not is_local(url):
                    check_remote_budget()
                with endpoint_semaphore(url, self.endpoint_concurrency):
                    t_req = time.time()
                    resp = self._post(url, body)
                attempt["latency_s"] = round(time.time() - t_req, 3)
                if not is_local(url):
                    from . import cost as _cost
                    usd = _cost.usage_cost(self.model, resp.get("usage") or {}) or 0.0
                    add_remote_spend(usd)
                    attempt["usd_list"] = round(usd, 8)
                    attempt["headers"] = resp.pop("_headers", None)
                attempt.update({k: resp.get(k) for k in ("id", "model", "system_fingerprint", "service_tier") if resp.get(k) is not None})
            except _Retryable as e:
                attempt.update(error=str(e)[:600], latency_s=round(time.time() - t0, 3))
                record["attempts"].append(attempt)
                transport_failures += 1
                if transport_failures > self.max_retries:
                    return finish(False, f"transport: {e}")
                time.sleep(min(60.0, 2.0 ** transport_failures) * (0.5 + 0.5 * _JITTER.random()))
                continue
            except _Fatal as e:
                attempt.update(error=str(e)[:600])
                record["attempts"].append(attempt)
                return finish(False, f"fatal: {e}")
            responses += 1
            usage = resp.get("usage") or {}
            usage_all["prompt_tokens"] += usage.get("prompt_tokens") or 0
            usage_all["completion_tokens"] += usage.get("completion_tokens") or 0
            choice = (resp.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            raw = message.get("content") or ""
            visible, think, unterminated = split_visible(raw, self.strip_think, self.answer_tag)
            attempt.update(finish_reason=choice.get("finish_reason"), usage=usage)
            genuine_empty = self.allow_empty and not unterminated and choice.get("finish_reason") != "length"
            if not visible and not genuine_empty:
                attempt.update(error="empty_visible_text" + (" (unterminated <think>)" if unterminated else ""), raw=raw)
                record["attempts"].append(attempt)
                empties += 1
                if empties > self.empty_retries:
                    record.update(raw=raw, visible="", finish_reason=choice.get("finish_reason"), usage=usage,
                                  unterminated_think=unterminated)
                    return finish(False, attempt["error"])
                continue
            record["attempts"].append(attempt)
            reasoning_field = message.get("reasoning_content") or message.get("reasoning")
            record.update(
                raw=raw,
                visible=visible,
                think_chars=len(think),
                reasoning_field=reasoning_field,
                finish_reason=choice.get("finish_reason"),
                usage=usage,
                latency_s=attempt["latency_s"],
            )
            return finish(True)


def build_clients(cfg: dict, roles) -> dict:
    limit = int((cfg.get("concurrency") or {}).get("per_endpoint", 64))
    return {role: RoleClient(role, resolve_role(cfg, role), limit) for role in roles}


def probe_endpoint(base_url: str) -> dict:
    """Ask a local vLLM server which weights it serves (GET /models) and read their provenance.json."""
    if not is_local(base_url):
        return {"base_url": base_url, "probe": "skipped (non-local)"}
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base_url.rstrip("/") + "/models", timeout=10) as resp:
            data = json.loads(resp.read())["data"]
    except Exception as e:  # noqa: BLE001
        return {"base_url": base_url, "probe_error": f"{type(e).__name__}: {e}"}
    out = {"base_url": base_url, "served": [{k: m.get(k) for k in ("id", "root", "max_model_len")} for m in data]}
    for m in out["served"]:
        prov = Path(m.get("root") or "") / "provenance.json"
        if prov.is_file():
            p = json.loads(prov.read_text())
            m["provenance"] = {"repo": p.get("repo_id") or p.get("source"), "revision": p.get("revision"),
                               "provenance_sha256": sha256_file(prov)}
    return out


# ----------------------------------------------------------------------------------------------- records
class JsonlWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a torn last line after a crash; the example is simply redone
    return out


def latest_records(path) -> dict:
    """id -> latest record; an ok record is never replaced by a later failed one."""
    out: dict = {}
    for rec in read_jsonl(path):
        key = str(rec.get("id"))
        if key in out and out[key].get("status") == "ok" and rec.get("status") != "ok":
            continue
        out[key] = rec
    return out


NON_RUNTIME_MODULES = {"pilot_analysis.py", "split_v1.py"}  # offline analysis / data-split scripts, not run logic


def code_fingerprint() -> dict:
    files = sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts and p.name not in NON_RUNTIME_MODULES)
    digests = {str(p.relative_to(PKG)): sha256_file(p) for p in files}
    return {"sha256": sha256_json(digests), "files": digests}


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class RunLog:
    """Progress lines to stderr and <run_dir>/run.log (stdout is left to third-party prints)."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "run.log"
        self._lock = threading.Lock()

    def __call__(self, msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        with self._lock:
            print(line, file=sys.stderr, flush=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def prepare_run_dir(cfg: dict, fingerprints: dict, stage: str, force: bool, extra: dict) -> Path:
    """Create or reuse the run directory. A run is only resumed when the fingerprint of the stage being run
    (config of the roles involved, data selection, protocol, code) matches the one recorded at its start."""
    run_name = cfg.get("run_name")
    if not run_name or not all(c.isalnum() or c in "-_." for c in run_name):
        raise ValueError(f"bad run_name {run_name!r}")
    run_dir = Path(cfg.get("output_dir") or RAID / "runs" / "hbench" / run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "fingerprints.json"
    recorded = json.loads(state_path.read_text()) if state_path.exists() else {}
    stages = ["generate", "grade"] if stage == "all" else [stage]
    for st in stages:
        old = recorded.get(st)
        if old and old != fingerprints[st] and not force:
            raise SystemExit(
                f"{run_dir}: the {st} configuration or code changed since this run started "
                f"({old[:12]} -> {fingerprints[st][:12]}); use a new run_name (or --force to resume anyway)"
            )
        recorded[st] = fingerprints[st]
    state_path.write_text(json.dumps(recorded, indent=2) + "\n")
    snapshot = {
        "written_at": now_iso(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "argv": sys.argv,
        "stage": stage,
        "config": {k: v for k, v in cfg.items()},
        **extra,
    }
    with open(run_dir / "invocations.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
    if not (run_dir / "config.json").exists():
        (run_dir / "config.json").write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
    return run_dir


def failure_reasons(records) -> dict:
    """Count the errors of failed records (latest record per id), e.g. 'CallFailed: doctor/ask: empty_visible_text'."""
    out: dict = {}
    for r in records:
        if r.get("status") != "ok":
            key = str(r.get("error") or "unknown").splitlines()[0][:160]
            out[key] = out.get(key, 0) + 1
    return out


def run_pool(items, fn, concurrency: int, log: RunLog, label: str) -> dict:
    """Run fn(item) over items with a thread pool; fn returns a record with 'status'. Logs progress."""
    items = list(items)
    t0 = time.time()
    counts = {"ok": 0, "failed": 0}
    if not items:
        log(f"{label}: nothing to do")
        return {"n": 0, **counts, "wall_s": 0.0}
    log(f"{label}: {len(items)} items, concurrency {concurrency}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futures = {ex.submit(fn, it): it for it in items}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            rec = fut.result()
            counts["ok" if rec.get("status") == "ok" else "failed"] += 1
            if rec.get("status") != "ok":
                log(f"{label}: {rec.get('id')} FAILED: {str(rec.get('error'))[:300]}")
            if i == len(items) or i % max(1, len(items) // 20) == 0:
                log(f"{label}: {i}/{len(items)} done (ok {counts['ok']}, failed {counts['failed']}, {time.time() - t0:.0f}s)")
    return {"n": len(items), **counts, "wall_s": round(time.time() - t0, 1)}


def is_final_failure(exc: BaseException) -> bool:
    """A failure that belongs to the system under test and must not be retried on resume: the doctor produced
    no visible reply (e.g. thinking looped until max_tokens) after its configured empty_retries. Transport, API
    and judge failures are infrastructure failures and are redone when the run is resumed."""
    rec = getattr(exc, "record", None) or {}
    return isinstance(exc, CallFailed) and rec.get("role") == "doctor" and "empty_visible_text" in str(rec.get("error") or "")


def settled_ids(path) -> set:
    """Ids that a resumed stage skips: an ok record, or a final (system-under-test) failure."""
    return {k for k, r in latest_records(path).items() if r.get("status") == "ok" or r.get("final")}


def failure_record(item_id, stage: str, exc: BaseException, calls: list, events: list, t0: float) -> dict:
    return {
        "id": item_id,
        "stage": stage,
        "status": "failed",
        "final": is_final_failure(exc),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-6000:],
        "calls": calls,
        "events": events,
        "wall_s": round(time.time() - t0, 2),
        "finished_at": now_iso(),
    }


# ----------------------------------------------------------------------------------------------- statistics
def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def call_stats(records, stage_key="calls") -> dict:
    """Per-role call counts, retries, failures, tokens and latency over a list of per-example records."""
    per_role: dict = {}
    n = len(records)
    for rec in records:
        for c in rec.get(stage_key) or []:
            r = per_role.setdefault(c["role"], {"calls": 0, "http_attempts": 0, "failed_calls": 0, "prompt_tokens": 0,
                                                "completion_tokens": 0, "latency_s": []})
            r["calls"] += 1
            r["http_attempts"] += len(c.get("attempts") or [])
            r["failed_calls"] += 0 if c.get("ok") else 1
            u = c.get("usage_all_attempts") or {}
            r["prompt_tokens"] += u.get("prompt_tokens") or 0
            r["completion_tokens"] += u.get("completion_tokens") or 0
            if c.get("ok"):
                r["latency_s"].append(c.get("wall_s"))
    out = {}
    for role, r in per_role.items():
        out[role] = {
            "calls_total": r["calls"],
            "calls_per_example": round(r["calls"] / n, 3) if n else None,
            "http_attempts_total": r["http_attempts"],
            "failed_calls": r["failed_calls"],
            "prompt_tokens_per_example": round(r["prompt_tokens"] / n, 1) if n else None,
            "completion_tokens_per_example": round(r["completion_tokens"] / n, 1) if n else None,
            "mean_call_latency_s": round(mean(r["latency_s"]) or 0, 2),
        }
    return out
