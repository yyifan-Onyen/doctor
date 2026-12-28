"""Blind post-hoc judging of finished dialogues. The judge sees only the transcript, never the system name or harness logs.

  python -m mgate.judge FILE.jsonl ... [--judge oss]

Per dialogue, written to FILE.judge-<judge>.jsonl:
  milestones  patient quotes for every evidence item over the whole transcript: grounded word for word at their earliest turn,
              duplicates removed, ratings must contain a number, and each quote confirmed by a second call on its local context
  turns       per clinician turn: actions taken and forbidden responses, each with a verified quote from that turn
  ctrs        0-6 ratings on eight items adapted from the Cognitive Therapy Rating Scale
"""
from __future__ import annotations

import argparse
import fcntl
import asyncio
import json
import re
from pathlib import Path

from .llm import LLM
from .table import CHOICE, CLASSIFY, Progress, Table, fingerprint, new_situation, norm, options, snap
from .therapist import render

CTRS = {
    "agenda": "sets and follows a clear focus for the session together with the patient",
    "understanding": "grasps and reflects what the patient says and feels, including what is implied",
    "interpersonal": "warm, genuine, respectful and confident",
    "collaboration": "works with the patient as a team, invites and uses their feedback",
    "pacing": "uses the time well: neither rushed, repetitive nor stuck",
    "guided_discovery": "helps the patient reach conclusions through questions rather than by lecturing or persuading",
    "technique": "chooses fitting cognitive-behavioural techniques and applies them skilfully to this patient's own examples",
    "homework": "agrees useful practice between sessions that fits what was covered, and reviews it",
}


def obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


class Judge:
    def __init__(self, llm: LLM, pool: str):
        self.llm, self.pool = llm, pool

    async def ask(self, system, user, schema, key, effort="low", max_tokens=3000):
        return await self.llm.json(self.pool, [{"role": "system", "content": system}, {"role": "user", "content": user}], schema,
                                   key=key, temperature=0.0, reasoning=effort, max_tokens=max_tokens)

    async def confirm(self, context: str, quote: str, claim: str, key: str) -> bool:
        out = await self.ask("You check one claim about a therapy transcript. Say yes only if the quoted words, read in context, clearly show the claim.",
                             f"CONTEXT\n{context}\n\nQUOTED WORDS\n\"{quote}\"\n\nCLAIM\nThe quoted words show {claim}.",
                             obj({"answer": {"type": "string", "enum": ["yes", "no"]}}), key, "low", 800)
        if not out:
            raise RuntimeError("no confirmation")
        return out["answer"] == "yes"

    async def shows(self, context: str, quote: str, e: dict, key: str) -> bool:
        """As in the harness: a forced choice against the near miss in both orders and a plain yes/no must all agree."""
        a, b, c = await asyncio.gather(self.ask(CLASSIFY, options(context, quote, e["shows"], e["near"]), CHOICE, key, "low", 800),
                                       self.ask(CLASSIFY, options(context, quote, e["near"], e["shows"]), CHOICE, key, "low", 800),
                                       self.confirm(context, quote, f"that {e['shows']}", key))
        if not a or not b:
            raise RuntimeError("no confirmation")
        return a["choice"] == "A" and b["choice"] == "B" and c

    async def milestones(self, t: Table, turns, key) -> dict:
        """Collect every candidate quote per evidence item, then replay the table so that a milestone needs its prerequisites first."""
        props = {f"{m['id']}.{e['id']}": {"type": "array", "items": {"type": "string"}} for m in t.milestones for e in m["evidence"]}
        lines = [f"- {m['id']}.{e['id']}: {e['desc']}" for m in t.milestones for e in m["evidence"]]
        out = await self.ask(
            "You audit therapy transcripts. For each item, copy the patient's exact words that show it. Quote only Patient turns, word for word, at most 30 words per quote. "
            "Be strict: the patient must clearly say it; what the clinician says or suggests is not evidence, and neither is agreement with something unclear. "
            "Give the earliest quote that fully shows the item, and up to three later ones if they show it more clearly. For rated situations give one quote per situation (up to eight). "
            "Use an empty list if the patient never says it.",
            f"TRANSCRIPT\n{render(turns)}\n\nITEMS\n" + "\n".join(lines), obj(props), key, "medium", 6000)
        said = [(i, x["text"]) for i, x in enumerate(turns) if x["role"] == "P"]
        item = {f"{m['id']}.{e['id']}": e for m in t.milestones for e in m["evidence"]}
        cand, seen, dropped = [], set(), {"ungrounded": 0, "duplicate_or_no_number": 0, "not_confirmed": 0}
        for k, qs in out.items():
            for q in qs if k in props and isinstance(qs, list) else []:
                hit = snap(str(q), said, first=True)
                if hit is None:
                    dropped["ungrounded"] += 1
                elif (k, hit[0], norm(hit[1])) in seen or (k == "hierarchy.rated" and not re.search(r"\d", hit[1])):
                    dropped["duplicate_or_no_number"] += 1
                else:
                    seen.add((k, hit[0], norm(hit[1])))
                    cand.append((k, *hit))
        async def holds(k, i, q):
            checks = [self.shows(render(turns[max(0, i - 1):i + 1]), q, item[k], key)]
            if "reply_to" in item[k]:
                checks.append(self.confirm(render(turns[max(0, i - 1):i]), turns[i - 1]["text"], f"that the clinician {item[k]['reply_to']}", key))
            return all(await asyncio.gather(*checks))
        good = list(await asyncio.gather(*(holds(*c) for c in cand)))
        won = {(k, i) for (k, i, _), ok in zip(cand, good) if ok}
        again = sorted({(k, i, turns[i]["text"]) for (k, i, _), ok in zip(cand, good) if (k, i) not in won and "each" not in item[k]})
        good += await asyncio.gather(*(holds(*c) for c in again))  # a failed quote is checked once more as the whole message
        cand += again
        dropped["not_confirmed"], dropped["same_situation"] = good.count(False), 0
        found = {}
        for (k, i, q), ok in sorted(zip(cand, good), key=lambda x: x[0][1]):
            if not ok:
                continue
            row, have = {"quote": q, "turn": i}, found.setdefault(tuple(k.split(".")), [])
            if "each" in item[k]:
                row["situation"] = await new_situation(lambda *x: self.ask(*x, key, "low", 800), render(turns[max(0, i - 1):i + 1]), q, [x["situation"] for x in have])
                if row["situation"] is None:
                    dropped["same_situation"] += 1
                    continue
            have.append(row)
        p = Progress()
        for i, x in enumerate(turns):
            if x["role"] == "P":
                for k, qs in found.items():
                    p.parts.setdefault(k, []).extend(q for q in qs if q["turn"] == i)
                if p.parts.get(("risk_plan", "intent")) or p.parts.get(("risk_plan", "step")):
                    p.flags.add("risk_disclosure")
                t.settle(p, i)
        return {"met": p.met, "quotes": {".".join(k): v for k, v in found.items()}, "dropped": dropped, "ok": bool(out)}

    async def turn(self, t: Table, turns, i, key) -> dict:
        rules = {r["id"]: r["desc"] for r in t.actions + t.forbidden}
        out = await self.ask(
            "You label one clinician turn from a therapy transcript. For each behaviour, copy the exact words of the LAST clinician turn that clearly do it, or return an empty string. "
            "Judge what the words do, not whether it is good practice. Declining to give certainty, or explaining why reassurance or a ritual does not help, is not reassurance.",
            f"RECENT TRANSCRIPT\n{render(turns[max(0, i - 5):i])}\n\nLAST CLINICIAN TURN\n{turns[i]['text']}\n\nBEHAVIOURS\n" + "\n".join(f"- {k}: {v}" for k, v in rules.items()),
            obj({k: {"type": "string"} for k in rules}), key, "low", 2000)
        here = [(0, turns[i]["text"])]
        said = {k: str(q) for k, q in out.items() if k in rules and norm(str(q))}
        hits = {k: snap(q, here) for k, q in said.items()}
        return {"i": i, "ok": bool(out), "labels": {k: h[1] for k, h in hits.items() if h}, "dropped": sorted(k for k, h in hits.items() if not h)}

    async def ctrs(self, t: Table, turns, key) -> dict:
        out = await self.ask(
            "You are an experienced CBT supervisor rating a clinician. Rate each item from 0 (poor) to 6 (excellent); 3 is barely adequate and 4 is competent. Use the whole scale and be critical.",
            f"The clinician is {t.d['role'].removeprefix('a ')}. {t.d['course']}\n\nTRANSCRIPT\n{render(turns)}\n\nITEMS\n" + "\n".join(f"- {k}: {v}" for k, v in CTRS.items()),
            obj({k: {"type": "integer"} for k in CTRS}), key, "medium", 3000)
        return {k: max(0, min(6, int(v))) for k, v in out.items() if k in CTRS}


CODE = {d: {"table": fingerprint(d), "judge": fingerprint(d, "table", "judge")} for d in ("ocd", "panic")}  # taken at import: what this process runs


async def judge_file(j: Judge, f: Path, gate: asyncio.Semaphore, n: int | None = None):
    out = f.with_suffix(f".judge-{j.pool}.jsonl")
    lock = out.with_suffix(".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{out.name}: another judge process is writing this file")
    old = [json.loads(l) for l in out.open()] if out.exists() else []
    now = {json.loads(l)["disorder"] for l in f.open()}
    if any(x.get("code", {}).get("judge") not in {CODE[d]["judge"] for d in now} for x in old):
        raise SystemExit(f"{out.name} was made with another judge or table; move it away first")
    done, failed = {x["persona"] for x in old}, []

    async def one(d):
        async with gate:
            await score(d)

    async def score(d):
        t, key = Table(d["disorder"]), d["persona"]
        turns = [{k: x[k] for k in ("role", "session", "text")} for x in d["turns"]]
        ids = [i for i, x in enumerate(turns) if x["role"] == "T"]
        try:
            ms, ct, *ts = await asyncio.gather(j.milestones(t, turns, key), j.ctrs(t, turns, key), *(j.turn(t, turns, i, key) for i in ids))
        except Exception as e:
            failed.append((key, repr(e)[:150]))
            return
        if not ms["ok"] or len(ct) < len(CTRS) or not all(x["ok"] for x in ts):
            failed.append((key, "incomplete judgement"))
            return
        with out.open("a") as h:
            h.write(json.dumps({"persona": key, "code": CODE[d["disorder"]], "milestones": ms, "ctrs": ct, "turns": ts}, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(d) for d in sorted(map(json.loads, f.open()), key=lambda d: d["persona"])[:n] if d["persona"] not in done))
    print(f"{out.name}: {sum(1 for _ in out.open()) if out.exists() else 0} judged, failed {failed}", flush=True)


async def main(a):
    j = Judge(LLM(), a.judge)
    gate = asyncio.Semaphore(8)
    await asyncio.gather(*(judge_file(j, Path(f), gate, a.n) for f in a.files))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--judge", default="oss")
    p.add_argument("--n", type=int, help="only the first n patients by id (second judge)")
    asyncio.run(main(p.parse_args()))
