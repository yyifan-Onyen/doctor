"""Async chat client for the study's local vLLM servers (configs/stack.tsv). Local only: no remote API."""
from __future__ import annotations

import asyncio
import json
import re
import time
import zlib
from pathlib import Path

from openai import AsyncOpenAI, InternalServerError

ROOT = Path(__file__).resolve().parents[1]
# Logical pools: a role names a pool; dialogues are pinned to one replica so prefix caching works.
POOLS = {"oss": ["oss-a"], "qwen4b": ["qwen4b"], "qwen8b": ["qwen8b"], "mistral24b": ["mistral24b"]}
LIMITS = {"oss-a": 192, "qwen4b": 192, "qwen8b": 192, "mistral24b": 96}


def _ports() -> dict[str, int]:
    rows = [l.split("\t") for l in (ROOT / "configs/stack.tsv").read_text().splitlines()[1:] if l.strip()]
    return {r[0]: int(r[3]) for r in rows}


class Usage:
    def __init__(self):
        self.calls = 0
        self.prompt = 0
        self.completion = 0
        self.seconds = 0.0

    def add(self, u, dt):
        self.calls += 1
        self.prompt += getattr(u, "prompt_tokens", 0) or 0
        self.completion += getattr(u, "completion_tokens", 0) or 0
        self.seconds += dt

    def as_dict(self):
        return {"calls": self.calls, "prompt_tokens": self.prompt, "completion_tokens": self.completion,
                "seconds": round(self.seconds, 2)}


class LLM:
    """One client per process. `chat(pool, messages, key=...)` routes to a replica chosen by `key`."""

    def __init__(self):
        ports = _ports()
        self.failures = 0
        self.clients = {n: AsyncOpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="local", timeout=900,
                                       max_retries=1) for n, p in ports.items()}
        self.sem = {n: asyncio.Semaphore(LIMITS.get(n, 64)) for n in ports}

    def replica(self, pool: str, key: str) -> str:
        names = POOLS[pool]
        return names[zlib.crc32(key.encode()) % len(names)]

    async def chat(self, pool: str, messages: list[dict], *, key: str = "", max_tokens: int = 512,
                   temperature: float = 0.0, seed: int = 0, schema: dict | None = None,
                   reasoning: str | None = None, usage: Usage | None = None, think: bool = False) -> str:
        name = self.replica(pool, key)
        kw: dict = dict(model=name, messages=messages, max_tokens=max_tokens, temperature=temperature, seed=seed)
        extra: dict = {}
        if name.startswith("qwen"):
            extra["chat_template_kwargs"] = {"enable_thinking": think}
            kw.update(top_p=0.8 if temperature > 0 else 1.0)
            extra["top_k"] = 20 if temperature > 0 else -1
        if name.startswith("oss"):
            kw["reasoning_effort"] = reasoning or "low"
        if schema is not None and not name.startswith("oss"):  # gpt-oss loops on whitespace under constrained decoding
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
        if extra:
            kw["extra_body"] = extra
        async with self.sem[name]:
            t0 = time.time()
            for k in range(4):
                try:
                    r = await self.clients[name].chat.completions.create(**kw)
                    break
                except InternalServerError:  # gpt-oss sometimes ends in an invalid state; the same seed fails again
                    if k == 3:
                        raise
                    kw["seed"] += 7919
                    kw["temperature"] = max(kw["temperature"], 0.3)
        if usage is not None:
            usage.add(r.usage, time.time() - t0)
        return (r.choices[0].message.content or "").strip()

    async def json(self, pool: str, messages: list[dict], schema: dict, *, seed: int = 0, tries: int = 3, **kw) -> dict:
        """Structured call; retries with a new seed (and some temperature) when the output does not parse."""
        if pool == "oss":
            messages = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + "\n\nAnswer with one JSON object only, in this form: " + example(schema)}]
        for i in range(tries):
            if i:
                kw["temperature"] = max(kw.get("temperature", 0.0), 0.5)
            out = parse_json(await self.chat(pool, messages, schema=schema, seed=seed + 1000 * i, **kw))
            if isinstance(out, dict) and all(k in out for k in schema.get("required", [])):
                return out
        self.failures += 1
        return {}


def example(s: dict) -> str:
    """Compact skeleton of a JSON schema, for models that get the format in the prompt."""
    if "enum" in s:
        return "|".join(json.dumps(x) for x in s["enum"])
    t = s.get("type")
    if t == "object":
        return "{" + ", ".join(f"{json.dumps(k)}: {example(v)}" for k, v in s["properties"].items()) + "}"
    if t == "array":
        return "[" + example(s["items"]) + ", ...]"
    return {"integer": "int", "boolean": "true|false", "string": '"..."'}.get(t, "null")


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
