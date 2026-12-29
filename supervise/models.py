"""The study's local client with the servers of configs/stack-supervise.tsv added; mgate/llm.py and configs/stack.tsv are frozen with version 1."""

from __future__ import annotations

import asyncio
import socket

from openai import AsyncOpenAI

from mgate import llm

ROWS = [
    l.split("\t")
    for l in (llm.ROOT / "configs/stack-supervise.tsv").read_text().splitlines()[1:]
    if l.strip()
]


def up(port: str) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", int(port))) == 0


class LLM(llm.LLM):
    def __init__(self):
        super().__init__()
        for name, _, _, port, *_ in ROWS:
            llm.POOLS[name] = [name]
            if name.endswith("-b") and up(port):  # a second copy of a model shares its work
                llm.POOLS[name[:-2]] = [name[:-2], name]
            url = f"http://127.0.0.1:{port}/v1"
            self.clients[name] = AsyncOpenAI(base_url=url, api_key="local", timeout=1800, max_retries=1)
            self.sem[name] = asyncio.Semaphore(128)
