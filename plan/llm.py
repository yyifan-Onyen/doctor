"""Client for the local vLLM servers of configs/stack.tsv; there is no remote API.

Every request has its own connection and a short timeout: on reused connections some answers were never read and a run hung for half an hour.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import openai

ROOT = Path(__file__).resolve().parents[1]
PORTS = {name: port for name, _, _, port, *_ in (l.split("\t") for l in (ROOT / "configs/stack.tsv").read_text().splitlines()[1:])}
AT_ONCE = {"qwen4b": 192, "qwen8b": 192}  # requests in flight per server; 128 for the others


class Usage:
    def __init__(self):
        self.calls = self.prompt = self.completion = 0

    def add(self, u):
        self.calls += 1
        self.prompt += getattr(u, "prompt_tokens", 0) or 0
        self.completion += getattr(u, "completion_tokens", 0) or 0


class LLM:
    def __init__(self, timeout: float = 240):
        self.clients = {
            name: openai.AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local", timeout=timeout, max_retries=4, http_client=openai.DefaultAsyncHttpxClient(timeout=timeout), default_headers={"Connection": "close"})
            for name, port in PORTS.items()
        }
        self.sem = {name: asyncio.Semaphore(AT_ONCE.get(name, 128)) for name in PORTS}

    def trained(self, model: str):
        """Make "qwen4b:RUN", a training run that the server of qwen4b holds as an adapter, available under this name."""
        base = model.split(":")[0]
        self.clients[model], self.sem[model] = self.clients[base], self.sem[base]

    async def chat(self, name: str, messages: list[dict], *, max_tokens: int = 512, temperature: float = 0.0, seed: int = 0, schema: dict | None = None, reasoning: str = "low", usage: Usage | None = None) -> str:
        kw: dict = dict(model=name, messages=messages, max_tokens=max_tokens, temperature=temperature, seed=seed)
        if name.startswith("qwen"):
            kw |= dict(top_p=0.8 if temperature > 0 else 1.0, extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20 if temperature > 0 else -1})
        if name.startswith("oss"):
            kw["reasoning_effort"] = reasoning
        elif schema is not None:  # gpt-oss loops on whitespace when the form of its answer is forced
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
        async with self.sem[name]:
            for k in range(4):
                try:
                    r = await self.clients[name].chat.completions.create(**kw)
                    break
                except openai.InternalServerError:  # gpt-oss sometimes ends in an invalid state; the same seed fails again
                    if k == 3:
                        raise
                    kw["seed"] += 7919
                    kw["temperature"] = max(kw["temperature"], 0.3)
        if usage is not None:
            usage.add(r.usage)
        return (r.choices[0].message.content or "").strip()

    async def json(self, name: str, messages: list[dict], schema: dict, *, seed: int = 0, tries: int = 3, **kw) -> dict:
        """An answer with all fields of `schema`; asked again with a new seed and some temperature if it cannot be read. {} if none can."""
        for i in range(tries):
            if i:
                kw["temperature"] = max(kw.get("temperature", 0.0), 0.5)
            out = parse_json(await self.chat(name, messages, schema=schema, seed=seed + 1000 * i, **kw))
            if isinstance(out, dict) and all(k in out for k in schema.get("required", [])):
                return out
        return {}


def example(s: dict) -> str:
    """A JSON schema as a short pattern, for models that get the form in the prompt."""
    if "enum" in s:
        return "|".join(json.dumps(x) for x in s["enum"])
    t = s.get("type")
    if t == "object":
        return "{" + ", ".join(f"{json.dumps(k)}: {example(v)}" for k, v in s["properties"].items()) + "}"
    if t == "array":
        return "[" + example(s["items"]) + ", ...]"
    return {"integer": "int", "boolean": "true|false", "string": '"..."'}.get(t, "null")


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
