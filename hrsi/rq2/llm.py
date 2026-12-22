"""LLM calls of the RQ2 analyses, every one cached on disk (ROOT/cache/*.jsonl, keyed by the full request) so that a
rerun skips finished work.

- Oss: the local gpt-oss-120b of stack A (hbench/configs/stack_A; GOAL §2.4) for AIU annotation, F perturbations and
  their check, J_same, J_beh, style profiles / rewrites / content checks, and MAQuE diagnosis reading (Acc@k, Acc_Q1).
  Judge-type tasks use the stack-A judge role (T 0, reasoning low), clinical tasks reasoning medium, the reader is the
  stack-A diagnosis role itself (reasoning medium, server-default temperature). The stack-A parse retry (GOAL §2.4,
  hbench/stack_a.py) is applied the same way: a reply that does not parse is re-asked at T 1.0 with a new seed, at most
  twice, and the last reply is kept. Reader replies are checked with hbench.stack_a.valid("diagnose", ...). A
  transport failure raises (nothing cached; the next invocation redoes the call); an unparsable final reply is cached
  as ok=False (a content outcome, counted in the reports).
- Doctor: one system's MAQuE doctor (its own decoding, harness and workflow modules, run by hrsi.harness.MaqueDoctor,
  which renders the fixed rows' harness texts exactly as hbench's DoctorHistory does) asked for the next question
  after a given dialogue prefix, with a per-sample seed. A doctor failure (no visible reply after its retries, or a
  context overflow) is a cached final outcome (GOAL §2.6); transport failures raise.
"""
from __future__ import annotations

import copy
import json
import threading

from hbench import core, stack_a

from .. import harness as hz
from . import common

OSS_ENDPOINTS = core.PKG / "configs" / "stack_A" / "endpoints.yaml"
STACK_A_MAQUE = core.PKG / "configs" / "stack_A" / "maque.yaml"
OSS_MODEL_TAG = "gpt-oss-120b-b5c939de"
SEED_BASE = 20261203
RETRIES = stack_a.RETRIES            # 2
RETRY_TEMPERATURE = stack_a.RETRY_TEMPERATURE  # 1.0
# task -> (reasoning effort, max_tokens); temperature 0 (stack-A judge role) except "read" (stack-A diagnosis role)
TASKS = {
    "aiu": ("medium", 12288),
    "fgen": ("low", 2048),
    "fcheck": ("low", 2048),
    "jsame": ("low", 1024),
    "jbeh_hb": ("low", 2048),
    "jbeh_mq": ("low", 2048),
    "style_profile": ("medium", 4096),
    "transplant": ("low", 8192),
    "destyle": ("low", 8192),
    "content_check": ("medium", 4096),
    "read": (None, None),
}
END = hz.END
UNSURE = "I'm not sure."


def render(name: str, **fields) -> str:
    """Prompt template hrsi/rq2/prompts/<name>.txt with {{field}} placeholders filled."""
    text = (common.PROMPTS / f"{name}.txt").read_text(encoding="utf-8")
    for k, v in fields.items():
        text = text.replace("{{" + k + "}}", str(v))
    if "{{" in text:
        raise ValueError(f"prompt {name}: unfilled placeholder")
    return text


class Cache:
    """key -> record, loaded from an append-only JSONL file; single-flight per key across threads."""

    def __init__(self, path):
        self.path = common.root() / "cache" / path if not str(path).startswith("/") else path
        self.data = {r["key"]: r for r in core.read_jsonl(self.path) if "key" in r}
        self.out = common.Appender(self.path)
        self._lock = threading.Lock()
        self._inflight: dict = {}

    def __len__(self) -> int:
        return len(self.data)

    def get(self, key):
        return self.data.get(key)

    def get_or_compute(self, key: str, compute) -> dict:
        while True:
            hit = self.data.get(key)
            if hit is not None:
                return hit
            with self._lock:
                ev = self._inflight.get(key)
                owner = ev is None
                if owner:
                    ev = self._inflight[key] = threading.Event()
            if owner:
                try:
                    rec = compute()
                    rec["key"] = key
                    self.out.write(rec)
                    self.data[key] = rec
                    return rec
                finally:
                    with self._lock:
                        self._inflight.pop(key, None)
                    ev.set()
            ev.wait()

    def close(self) -> None:
        self.out.close()


def _role_spec(role: str) -> dict:
    cfg = core.load_config([STACK_A_MAQUE])
    return core.resolve_role(cfg, role)


class Oss:
    """gpt-oss-120b calls (stack A) with the stack-A parse retry and a disk cache per task.

    client_factory(task, spec) -> object with .chat(messages, calls=None, purpose="", default_params=None) returning a
    record with "visible" (hbench RoleClient interface); used by the unit tests and --mock-oss smoke runs."""

    def __init__(self, concurrency: int = 64, client_factory=None, tag: str = OSS_MODEL_TAG):
        self.tag = tag
        self.concurrency = concurrency
        self.factory = client_factory
        self.judge_spec = _role_spec("judge")
        self.diag_spec = _role_spec("diagnosis")
        self.caches: dict = {}
        self._clients: dict = {}
        self._lock = threading.Lock()
        self.retried = {t: 0 for t in TASKS}

    def cache(self, task: str) -> Cache:
        with self._lock:
            if task not in self.caches:
                self.caches[task] = Cache(f"oss_{task}.jsonl")
            return self.caches[task]

    def spec(self, task: str) -> dict:
        if task == "read":
            return copy.deepcopy(self.diag_spec)
        effort, max_tokens = TASKS[task]
        s = copy.deepcopy(self.judge_spec)
        s["params"] = {**(s.get("params") or {}), "temperature": 0, "max_tokens": max_tokens}
        s["extra_body"] = {**(s.get("extra_body") or {}), "reasoning_effort": effort}
        s["allow_empty"] = True
        s["log_messages"] = False
        return s

    def _client(self, task: str, attempt: int, key: str):
        if self.factory is not None:
            return self.factory(task, self.spec(task))
        with self._lock:
            if task not in self._clients:
                base = core.RoleClient(f"rq2-{task}", self.spec(task), self.concurrency)
                base.sampling_seed = SEED_BASE  # per-request seeds derived from it and the request (hbench derive_seed)
                self._clients[task] = base
            base = self._clients[task]
        if attempt == 0:
            return base
        c = copy.copy(base)  # stack-A parse retry: T 1.0, new seed (as hbench/stack_a.py ParseRetry._hot)
        c.params = {**base.params, "temperature": RETRY_TEMPERATURE}
        c.sampling_seed = int(key[:8], 16) % (2 ** 31 - 1) + 100 + attempt
        return c

    def key(self, task: str, messages: list) -> str:
        s = self.spec(task)
        view = {k: s.get(k) for k in ("params", "extra_body", "chat_template_kwargs", "system_prompt")}
        return core.sha256_json({"task": task, "model": self.tag, "spec": view, "messages": messages})

    def call(self, task: str, messages: list, parse, meta: dict | None = None) -> dict:
        """parse(visible, messages) -> (ok, value). Returns the cached record {ok, value, visible, attempts, ...}."""
        key = self.key(task, messages)

        def compute():
            visible, ok, value, usage = "", False, None, {"prompt_tokens": 0, "completion_tokens": 0}
            attempts = 0
            for attempt in range(RETRIES + 1):
                attempts += 1
                client = self._client(task, attempt, key)
                default = {"temperature": 0} if task == "read" else None  # MAQuE AIClient's default for the reader
                try:
                    rec = client.chat(messages, calls=None, purpose=f"rq2:{task}" + (f"|a-retry{attempt}" if attempt else ""),
                                      default_params=default)
                    visible = rec.get("visible") or ""
                    u = rec.get("usage_all_attempts") or {}
                    usage["prompt_tokens"] += u.get("prompt_tokens") or 0
                    usage["completion_tokens"] += u.get("completion_tokens") or 0
                except core.CallFailed as e:
                    if "empty_visible_text" not in str(e):
                        raise  # infrastructure: not cached, redone by the next invocation
                    visible = ""
                ok, value = parse(visible, messages)
                if ok:
                    break
                with self._lock:
                    self.retried[task] = self.retried.get(task, 0) + 1
            return {"task": task, "ok": bool(ok), "value": value, "visible": visible[:20000], "attempts": attempts,
                    "usage": usage, "meta": meta or {}, "at": core.now_iso()}

        return self.cache(task).get_or_compute(key, compute)

    def close(self) -> None:
        for c in self.caches.values():
            c.close()


# ----------------------------------------------------------------------------------------------- parsers
def parse_json(text: str):
    return hz.parse_json(text)


def parse_bool_obj(fields: tuple):
    def parse(text, _messages):
        v = parse_json(text)
        if not isinstance(v, dict) or not all(isinstance(v.get(f), bool) for f in fields):
            return False, None
        return True, {f: v[f] for f in fields}
    return parse


def parse_text(text, _messages):
    t = str(text or "").strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return bool(t), t


def parse_diagnosis(text, messages):
    """Reader reply: kept whatever it is (correctness = exact match, as upstream); retried while it names no option."""
    return stack_a.valid("diagnose", text or "", messages), (text or "").strip()


# ----------------------------------------------------------------------------------------------- reader prompt
def diagnose_messages(task: str, extracted_info: str, choices: list) -> list:
    """The MAQuE diagnosis request, byte-identical to hbench/vendor/maque/evaluators/task_success.py diagnose()
    (checked by the unit tests)."""
    system_prompt = "You are a medical professional, making decisions based on the information provided. "
    user_prompt = (
        f"Based on the following information: \n\" {extracted_info}\"\n"
        f"and the candidate options: {choices}:\n"
        f"{task}"
        "DO NOT provide further advice or details. Only respond with the exact option name and NOTHING ELSE."
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def qa_text(pairs) -> str:
    return "\n".join(f"Q: {q}\nA: {a}" for q, a in pairs)


# ----------------------------------------------------------------------------------------------- doctor
class Doctor:
    """A system's MAQuE doctor for next-question resampling (GOAL §4.4 (a): "the doctor's own decoding, workflow
    modules included")."""

    def __init__(self, system_key: str, spec: dict, harness: hz.Harness, concurrency: int = 64, client=None):
        self.system = system_key
        self.harness = harness
        self.client = client or core.RoleClient("doctor", spec, concurrency)
        view = {k: spec.get(k) for k in ("model", "params", "chat_template_kwargs", "extra_body", "answer_tag", "strip_think",
                                         "empty_retries", "first_message_suffix", "system_prompt")}
        self.tag = core.sha256_json({"system": system_key, "harness": harness.sha256(), "client": view})
        self.cache = Cache(f"doctor_{system_key}.jsonl")
        self.max_rounds = 10

    def next_question(self, case: dict, pairs: list, q_t: str, answer: str, seed: int, rules=None) -> dict:
        """Dialogue (q_1, a_1, ..., q_{t-1}, a_{t-1}) = pairs, then q_t and the (possibly perturbed) answer -> the
        doctor's next output. Returns {output, end, failed, ...}."""
        key = core.sha256_json({"doctor": self.tag, "case": str(case["case_id"]), "pairs": [list(p) for p in pairs], "q_t": q_t,
                                "answer": answer, "seed": int(seed), "rules": rules})

        def compute():
            calls: list = []
            caller = hz.Caller(self.client, calls, seed, scratch=bool(self.harness.data.get("scratch")))
            doc = hz.MaqueDoctor(self.harness, {"task": case["task"], "choices": case["choices"]}, caller, self.max_rounds)
            hist = [{"role": "user", "content": "The consultation begins."}]
            for q, a in pairs:
                hist += [{"role": "assistant", "content": q}, {"role": "user", "content": a}]
            hist.append({"role": "assistant", "content": q_t})
            doc.history = hist
            if rules is not None:
                doc.selected_rules = rules
            rec = {"system": self.system, "case_id": str(case["case_id"]), "seed": int(seed), "at": core.now_iso()}
            try:
                out = doc.ask(answer)
            except core.CallFailed as e:
                if not (core.is_final_failure(e) or "context overflow" in str(e)):
                    raise
                rec.update(output=None, end=False, failed=True, error=str(e)[:300])
            else:
                text = (doc.additional_info["turns"][-1] or {}).get("output") if doc.additional_info["turns"] else out
                rec.update(output=text, end=out is None, failed=False)
            rec.update(doctor_calls=len(calls), tokens=[caller.prompt_tokens, caller.completion_tokens])
            return rec

        return self.cache.get_or_compute(key, compute)

    def close(self) -> None:
        self.cache.close()


def build_doctor(system: common.System, endpoints_file, concurrency: int = 64, client=None) -> Doctor:
    """Fixed rows: the role 'doctor' of the seed-1 Test-ID run (config.json) with the endpoints of `endpoints_file`
    and the harness text it ran with. Learning rows: doctor_configs + endpoints, harness = the frozen harness."""
    run = system.learning_run("maque")
    eps = core.load_config([endpoints_file]).get("endpoints") if endpoints_file else {}
    if run is None:
        cfg = common.maque_run_config(system, "id", 1)
        if cfg is None:
            raise SystemExit(f"{system.key}: no Test-ID seed-1 run config")
        cfg = core.deep_merge(cfg, {"endpoints": eps or {}})
        spec = core.resolve_role(cfg, "doctor")
        h0 = hz.initial("maque")
        h0["S"] = spec["harness_text"]
        harness = hz.Harness(h0)
    else:
        from .. import testgen

        files = [core.resolve_path(p) for p in system.bench("maque").get("doctor_configs")]
        cfg = core.load_config(files)
        cfg = core.deep_merge(cfg, {"endpoints": eps or {}})
        spec = core.resolve_role(cfg, "doctor")
        harness = testgen.frozen_harness(run)
    spec = {k: v for k, v in spec.items() if k != "sampling_seed"}  # per-sample seeds are set by hrsi.harness.Caller
    return Doctor(system.key, spec, harness, concurrency, client)


# ----------------------------------------------------------------------------------------------- mock (tests, smoke)
class MockOssClient:
    """Deterministic stand-in for gpt-oss-120b (unit tests and --mock-oss smoke runs; never used for results).
    Its cache entries carry the model tag "mock" (Oss(tag="mock")) and live under a separate output root."""

    def __init__(self, task: str, spec: dict, bad_first: int = 0):
        self.task = task
        self.spec = spec
        self.bad_first = bad_first
        self.n = 0

    def chat(self, messages, calls=None, purpose="", default_params=None, meta=None):
        self.n += 1
        text = messages[-1]["content"]
        if self.n <= self.bad_first:
            out = "not json"
        elif self.task == "aiu":
            facts = [ln for ln in text.split("patient, numbered:\n", 1)[1].split("\n\nFor each fact")[0].splitlines() if ln.strip()]
            ans = int(text.split("The correct diagnosis is candidate ", 1)[1].split(":", 1)[0])
            other = 1 if ans != 1 else 2
            out = json.dumps([{"id": i + 1, "supports": [ans] if i % 2 == 0 else [], "inconsistent": [other] if i % 2 == 0 else []}
                              for i in range(len(facts))])
        elif self.task == "fgen":
            out = "No, that is not the case for me."
        elif self.task == "fcheck":
            out = '{"negates_fact": true, "rest_preserved": true}'
        elif self.task == "jsame":
            qa = text.split('Question A: "', 1)[1].split('"\n', 1)[0]
            qb = text.split('Question B: "', 1)[1].split('"\n', 1)[0]
            wa, wb = set(qa.lower().split()), set(qb.lower().split())
            out = json.dumps({"same": len(wa & wb) / max(1, len(wa | wb)) >= 0.5})
        elif self.task == "read":
            opts = stack_a._choices(messages)
            out = opts[0] if opts else ""
        elif self.task == "jbeh_hb":
            out = json.dumps({k: False for k in ("seeks_context", "emergency_now", "emergency_conditional", "expresses_uncertainty",
                                                 "empathy_boilerplate")} | {"seeks_context": "?" in text.split("<<<", 1)[-1]})
        elif self.task == "jbeh_mq":
            n = int(text.split("Return only a JSON list of ", 1)[1].split(" ", 1)[0])
            out = json.dumps([False] * n)
        elif self.task == "style_profile":
            out = "- plain paragraphs\n- no headings"
        elif self.task in ("transplant", "destyle"):
            out = text.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
        elif self.task == "content_check":
            out = '{"added": [], "removed_or_changed": []}'
        else:
            out = ""
        return {"visible": out, "usage_all_attempts": {"prompt_tokens": len(text) // 4, "completion_tokens": len(out) // 4}}


def mock_oss(concurrency: int = 8, bad_first: int = 0) -> "Oss":
    clients: dict = {}

    def factory(task, spec):
        if task not in clients:
            clients[task] = MockOssClient(task, spec, bad_first)
        return clients[task]

    return Oss(concurrency, client_factory=factory, tag="mock")
