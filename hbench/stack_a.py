"""Stack A runs (GOAL §2.4): every role on the local gpt-oss-120b, with its parse retry: "on a parse failure gpt-oss
roles retry at T 1.0 with a new seed, at most twice".

  python -m hbench.stack_a run CONFIG [CONFIG ...] [hbench run options]    # = python -m hbench run, gpt-oss roles wrapped

The hbench pipeline is unchanged (this module only wraps the role clients it builds), so the benchmark code keeps its
own parsing. A parse failure is seen in one of two ways:
- the benchmark code sends the identical request again (MAQuE's judges and diagnosis loops, HealthBench's grader
  parse retries): the 1st and 2nd repeats of a request go out at temperature 1.0 with a new seed; later repeats are
  sent unchanged (deterministic at T 0, so the benchmark's own loop then ends as it would without gpt-oss retries);
- the benchmark code has no retry and falls back silently: the patient's emotion level (must be an integer 1-5), the
  patient's information selection (a non-empty answer must contain at least one item copied exactly from the list)
  and the diagnosis (must name one of the candidate options) are checked here and re-asked at T 1.0 with a new seed,
  at most twice; the last answer is returned either way.
Repeat detection applies to the roles whose benchmark code re-sends on a parse failure (judge, diagnosis, grader); a
patient asked the same question twice answers as usual (T 0). Every retry is recorded in the call records (purpose
suffix "|a-retry<n>"). Clients of other models are not wrapped.
"""
from __future__ import annotations

import ast
import copy
import re
import sys
import threading

from . import core

RETRIES = 2
RETRY_TEMPERATURE = 1.0
OSS = "gpt-oss"
RESEND_ROLES = ("judge", "diagnosis", "grader")


def _choices(messages) -> list:
    text = messages[-1]["content"] if messages else ""
    m = re.search(r"candidate options: (\[.*?\]):\n", text, re.DOTALL)
    try:
        return [str(c) for c in ast.literal_eval(m.group(1))] if m else []
    except (ValueError, SyntaxError):
        return []


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _info_items(messages) -> set:
    text = messages[-1]["content"] if messages else ""
    head = "List of information items:\n"
    return {x.strip().strip(".") for x in text.split(head, 1)[1].split("; ")} if head in text else set()


def valid(purpose: str, text: str, messages) -> bool:
    """Format check for the calls whose benchmark code has no retry of its own (MAQuE patient_select / patient_emotion
    / TaskSuccessEvaluator)."""
    p = purpose.split(":")[0]
    if p == "select_info":
        items = _info_items(messages)
        got = [x.strip().strip(".") for x in text.split(";")]
        return not text.strip() or not items or any(x in items for x in got)
    if p == "get_new_emotion_score":
        t = text.strip()
        return t.isdigit() and 1 <= int(t) <= 5
    if p == "diagnose":
        opts = [_norm(c) for c in _choices(messages)]
        return not opts or _norm(text) in opts
    return True


class ParseRetry:
    """RoleClient wrapper implementing the stack-A parse retry."""

    def __init__(self, base: core.RoleClient):
        self.base = base
        self.seen: dict = {}
        self.lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _hot(self, n: int, key: str) -> core.RoleClient:
        c = copy.copy(self.base)
        c.params = {**(self.base.params or {}), "temperature": RETRY_TEMPERATURE}
        c.sampling_seed = int(key[:8], 16) % (2 ** 31 - 1) + n
        return c

    def chat(self, messages, calls=None, purpose="", default_params=None, meta=None):
        key = core.sha256_json([messages, default_params or {}])
        with self.lock:
            n = self.seen.get(key, 0)
            self.seen[key] = n + 1
        if 1 <= n <= RETRIES and self.base.role in RESEND_ROLES:  # the benchmark code re-sent the request after a parse failure
            return self._hot(n, key).chat(messages, calls=calls, purpose=f"{purpose}|a-retry{n}", default_params=default_params, meta=meta)
        rec = self.base.chat(messages, calls=calls, purpose=purpose, default_params=default_params, meta=meta)
        if n == 0:
            for i in range(1, RETRIES + 1):
                if valid(purpose, rec.get("visible") or "", messages):
                    break
                rec = self._hot(100 + i, key).chat(messages, calls=calls, purpose=f"{purpose}|a-retry{i}", default_params=default_params, meta=meta)
        return rec


def install() -> None:
    """Wrap every client that hbench builds for a gpt-oss endpoint."""
    original = core.build_clients

    def build_clients(cfg, roles):
        out = original(cfg, roles)
        return {r: (ParseRetry(c) if OSS in str(c.model) else c) for r, c in out.items()}

    core.build_clients = build_clients


def main(argv=None) -> int:
    install()
    from . import __main__ as cli

    return cli.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    sys.exit(main())
