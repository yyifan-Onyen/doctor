"""Local client for the plan study. Every request has its own connection and a short timeout: on reused connections some answers were never read and a run hung for half an hour."""

from __future__ import annotations

import openai

from mgate import llm
from supervise.models import LLM as Base


class LLM(Base):
    def __init__(self, timeout: float = 240):
        super().__init__()
        limits = openai.DefaultAsyncHttpxClient().__class__  # the httpx flavour this openai version uses
        self.clients = {
            name: openai.AsyncOpenAI(base_url=str(c.base_url), api_key="local", timeout=timeout, max_retries=4, http_client=limits(timeout=timeout), default_headers={"Connection": "close"})
            for name, c in self.clients.items()
        }

    def trained(self, model: str):
        """Make "qwen4b:RUN", a training run that the server of qwen4b holds as an adapter, available under this name."""
        base = model.split(":")[0]
        llm.POOLS[model], self.clients[model], self.sem[model] = [model], self.clients[base], self.sem[base]
