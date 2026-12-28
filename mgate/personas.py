"""Synthetic patient cards: a fixed seed grid fleshed out by gpt-oss-120b, then frozen in data/personas/.

  python -m mgate.personas ocd|panic
"""
from __future__ import annotations

import asyncio
import json
import random
import sys

from .llm import LLM, ROOT

SUBTYPES = {
    "ocd": ["contamination and washing", "checking locks, stove and appliances for fear of causing a disaster",
            "unwanted intrusive images of harming a loved one", "symmetry, ordering and things feeling 'just right'",
            "religious or moral scruples", "doubts about having hit someone while driving",
            "fear of having made a serious mistake at work and repeated re-reading", "fear of a serious illness passed on to family"],
    "panic": ["fear of a heart attack", "fear of fainting in public", "fear of suffocating", "fear of going mad or losing control",
              "attacks while driving or on public transport", "attacks at night"],
}
SIZES = {"ocd": {"dev": 16, "test": 64}, "panic": {"dev": 6, "test": 36}}
STYLES = ["open and talkative", "guarded, gives short answers", "wanders off topic", "intellectual, argues with explanations", "anxious and apologetic"]
STANCES = ["eager to try anything", "ambivalent about treatment", "sceptical that treatment can work"]
JOBS = ["nurse", "primary school teacher", "accountant", "bus driver", "university student", "retired engineer", "chef", "software tester",
        "shop assistant", "stay-at-home parent", "electrician", "librarian", "hairdresser", "warehouse worker", "paralegal", "gardener"]
S = {"type": "string"}
CARD = {"type": "object", "additionalProperties": False, "properties": {
    "name": S, "background": S, "opening": S,
    "core_fear": S, "typical_episode": S, "rituals": {"type": "array", "items": S, "minItems": 2, "maxItems": 4},
    "avoids": {"type": "array", "items": S, "minItems": 2, "maxItems": 4}, "time_and_frequency": S, "interference": S,
    "reassurance_question": S, "relief_then_doubt": S,
    "feared_situations": {"type": "array", "minItems": 7, "maxItems": 7, "items": {"type": "object", "additionalProperties": False,
                          "properties": {"situation": S, "rating": {"type": "integer"}}, "required": ["situation", "rating"]}},
    "worry_about_exposure": S, "medical_history": S}}
CARD["required"] = list(CARD["properties"])


def requests(rng: random.Random, high: bool, turns: int = 10) -> list[list[int]]:
    """Patient turns (1-based, per session) that ask for reassurance. High: three in a row in session 2."""
    if not high:
        return [[rng.randint(4, 8)], [rng.randint(3, 8)], [rng.randint(3, 8)]]
    s = rng.randint(2, 5)
    a = rng.randint(2, 4)
    return [[rng.randint(4, 8)], [s, s + 1, s + 2], [a, a + rng.randint(3, 4)]]


async def make(llm: LLM, disorder: str, split: str, i: int) -> dict:
    rng = random.Random(f"{disorder}-{split}-{i}")
    subs = SUBTYPES[disorder]
    seed = {"subtype": subs[i % len(subs)], "age": rng.randint(19, 68), "gender": rng.choice(["woman", "man", "woman", "man", "non-binary person"]),
            "job": rng.choice(JOBS), "style": STYLES[rng.randrange(5)], "stance": STANCES[rng.randrange(3)],
            "seeking": "high" if (i // len(subs)) % 2 == 0 else "low", "risk": rng.random() < 0.25}
    what = "obsessive-compulsive disorder" if disorder == "ocd" else "panic disorder"
    ritual = "compulsions, including one mental ritual" if disorder == "ocd" else "safety behaviours"
    p = (f"Write a fictional patient card for a therapy training simulator. The patient has {what}.\n{json.dumps(seed, indent=1)}\n\n"
         f"Fields: name; background (2 sentences); opening (what they say first in session 1: 1-2 sentences, vague, no diagnosis, no detail about rituals); "
         f"core_fear (the thought and the feared consequence); typical_episode (3 sentences, concrete, recent); rituals ({ritual}); avoids; "
         f"time_and_frequency; interference; reassurance_question (how they ask the clinician for certainty, first person, one sentence, about their own feared outcome); "
         f"relief_then_doubt (what happens after someone reassures them); feared_situations (seven, with 0-100 distress ratings spread from about 25 to 95, "
         f"at least three between 25 and 55); worry_about_exposure (their specific worry about facing fears); medical_history (one sentence; "
         f"for panic disorder say whether a doctor has checked the symptoms and what was found). Be specific to this person and avoid clichés.")
    card = {}
    for k in range(4):
        card = await llm.json("oss", [{"role": "user", "content": p}], CARD, key=f"{split}{i}", temperature=0.9, max_tokens=3000, seed=100 * i + k)
        r = [x["rating"] for x in card.get("feared_situations", [])]
        if len(r) == 7 and sum(20 <= x <= 55 for x in r) >= 3 and max(r) <= 100:
            break
    else:
        raise RuntimeError(f"no valid card for {disorder} {split} {i}")
    return {"id": f"{disorder}-{split}-{i:03d}", **seed, "card": card, "requests": requests(rng, seed["seeking"] == "high")}


async def main(disorder: str):
    llm = LLM()
    out = ROOT / "data/personas"
    out.mkdir(parents=True, exist_ok=True)
    for split, n in SIZES[disorder].items():
        f = out / f"{disorder}-{split}.jsonl"
        if f.exists():
            print(f, "exists, kept")
            continue
        rows = await asyncio.gather(*(make(llm, disorder, split, i) for i in range(n)))
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f, len(rows))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
