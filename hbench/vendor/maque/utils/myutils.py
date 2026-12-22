# hbench replacement for MAQuE src/utils/myutils.py (https://github.com/gonglinlu/MAQuE, Apache License 2.0).
# Upstream: https://github.com/gonglinlu/MAQuE/blob/78590f86b4a132b4f21c90932cc6e646ed9513e8/src/utils/myutils.py
#   sha256 of the original file f38f802beb3ec9a6c695b660e16a912f7afa384a60d13a7bd9bcb8b5cbd00a5a
# This file is NOT a copy: it re-implements the interface the copied MAQuE modules import (AIClient and the
# *Message print helpers) on top of hbench's OpenAI-compatible role clients. Differences from upstream:
#   * AIClient(model="role:<name>") is bound to the hbench role <name> (doctor / patient / diagnosis / judge /
#     judge_iq / judge_dm / judge_ux) of the current case context instead of looking up key.py by model name.
#   * Upstream's model-name hacks are replaced by per-role config: '<think>' stripping (upstream did it for
#     qwen3 / baichuan / gpt-5 names), chat_template_kwargs (upstream appended the literal "\\no_think" to the
#     first message for qwen3 names; reproducible with first_message_suffix), no Baichuan/Huatuo special cases.
#   * temperature=0 stays the default (as upstream); a role's params may override or drop it (null).
#   * Retries follow the role client's policy and every attempt is logged in the case's call record; a final
#     failure raises RuntimeError like upstream.
#   * Message helpers do not print; errorMessage records the message in the case's event list.
import contextlib
import sys
import threading

_ctx = threading.local()


@contextlib.contextmanager
def case_context(clients, calls, events, harness=None):
    """Bind role clients, the case's call list, its event list and the doctor harness text to this thread."""
    prev = getattr(_ctx, "state", None)
    _ctx.state = {"clients": clients, "calls": calls, "events": events, "harness": harness}
    try:
        yield
    finally:
        _ctx.state = prev


def _state():
    st = getattr(_ctx, "state", None)
    if st is None:
        raise RuntimeError("MAQuE code called outside an hbench case context")
    return st


def render_harness(**fields):
    """Doctor system prompt: the harness text with {choices}, {task} and {max_questions} filled in."""
    text = _state()["harness"]
    if text is None:
        raise RuntimeError("no doctor harness bound to this case context")
    for key, value in fields.items():
        text = text.replace("{" + key + "}", str(value))
    return text


class AIClient:
    def __init__(self, model="role:doctor"):
        if not str(model).startswith("role:"):
            raise ValueError(f"hbench AIClient expects 'role:<name>', got {model!r}")
        st = _state()
        self.model = model
        self.role = model[len("role:"):]
        if self.role not in st["clients"]:
            raise KeyError(f"role {self.role!r} is not configured")
        self._client = st["clients"][self.role]
        self._calls = st["calls"]
        self._events = st["events"]
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.model_calls = 0

    def get_response(self, messages, max_retries=5, retry_delay=3, model=None, temperature=0):
        caller = sys._getframe(1)
        purpose = caller.f_code.co_name
        dim = caller.f_locals.get("dim")
        if isinstance(dim, str):
            purpose = f"{purpose}:{dim}"
        rec = self._client.chat(
            messages, calls=self._calls, purpose=purpose, default_params={"temperature": temperature}
        )
        usage = rec.get("usage_all_attempts") or {}
        with self._lock:
            self.model_calls += rec.get("responses", 1)
            self.prompt_tokens += usage.get("prompt_tokens") or 0
            self.completion_tokens += usage.get("completion_tokens") or 0
        return rec["visible"]

    def get_tokens(self):
        return self.prompt_tokens, self.completion_tokens, self.prompt_tokens + self.completion_tokens


def _noop(info, *args, **kwargs):
    return info


systemMessage = doctorMessage = patientMessage = otherMessage = _noop


def errorMessage(info, log_file=None):
    st = getattr(_ctx, "state", None)
    events = st["events"] if st is not None else None
    if events is None:
        # Called from an evaluator's worker thread: use the event list of the caller's AIClient.
        owner = sys._getframe(1).f_locals.get("self")
        client = getattr(owner, "client", None) or getattr(owner, "client_judge", None)
        events = getattr(client, "_events", None)
    if events is not None:
        events.append({"type": "maque_error", "message": str(info)[:4000]})
    return info
