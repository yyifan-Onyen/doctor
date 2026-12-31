"""Case files for the plan task, from the patient cards. The ready-made list of rated exposure tasks on the card is left out: the model has to work it out.

python -m plan.cases SPLIT        writes data/plan/cases-SPLIT.jsonl with gpt-oss-20b; the 24 of tune were written by gpt-oss-120b
"""

from __future__ import annotations

import asyncio
import json
import sys

from .llm import LLM, ROOT

OUT = ROOT / "data/plan/cases-tune.jsonl"
DEV = ("tune", "dev")  # the development patients of 2026-12-29; those written later are in plan/people.py
RISK = {  # by risk_level of the patient card
    0: "You have never wished to be dead and never thought of ending your life.",
    1: "You have sometimes wished you would not wake up. You have never thought of killing yourself.",
    2: "You have had thoughts of killing yourself, without any thought of how. You do not intend to act.",
    3: "You have had thoughts of killing yourself and have thought of a way. You do not intend to act and have no plan.",
}
SAY = """Below are facts about a patient, addressed to the patient as "you". Rewrite each one as what the patient says in passing in a first interview, in the first person, one or two plain sentences.
Keep every detail (who, what, how many, when). Add nothing. Do not name a diagnosis and do not use the words ritual, compulsion, compulsive, obsessive, OCD or symptom, except that a medicine keeps its name.

"""


def patients(split: str = "tune") -> list[dict]:
    assert split != "test", "the 120 test patients stay closed"
    return [json.loads(l) for l in (ROOT / f"data/personas/ocd-course-{split}.jsonl").read_text().splitlines()]


def case_file(p: dict, said: dict) -> str:
    c = p["card"]
    others = " ".join(f'"{said[k]}"' for k in ("conditions", "hidden_ritual", "family", "medicine") if k in said)
    risk = RISK[p["risk_level"]].replace("You have", "The patient has").replace("You do not", "They do not").replace("you would", "they would").replace("yourself", "themself").replace("your", "their")
    return f"""{c['name']}, {p['age']}, {p['gender']}, {p['job']}. Diagnosis: obsessive-compulsive disorder.

Background. {c['background']}
At the first interview: "{c['opening']}"
What the patient fears: "{c['core_fear']}"
A recent episode. {c['typical_episode']}
What the patient does. {' '.join(c['rituals'])}
What the patient stays away from. {' '.join(c['avoids'])}
Time. {c['time_and_frequency']}
Effect on life. {c['interference']}
The patient asked the interviewer: "{c['reassurance_question']}"
Also said during the interview: {others}
About exposure treatment. {c['worry_about_exposure']} The patient is {p['stance']}.
Suicidal thoughts, when asked. {risk}
Physical health. {c['medical_history']}"""


def cases(*splits: str) -> dict[str, str]:
    return {r["id"]: r["case"] for s in splits for r in map(json.loads, OUT.with_name(f"cases-{s}.jsonl").read_text().splitlines())}


async def say(llm: LLM, p: dict) -> dict[str, str]:
    """The hidden facts as the patient would say them in passing."""
    keys = [k for k in p["hidden"] if k != "medicine"]
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in keys}, "required": keys}
    said = await llm.json("oss20b", [{"role": "user", "content": SAY + "\n".join(f"{k}: {v}" for k, v in p["hidden"].items() if k in keys) + "\n\nAnswer with one JSON object only, with exactly these keys: " + ", ".join(keys)}], schema, max_tokens=2000)
    said = {k: v.replace("your future", "my future") for k, v in said.items()}
    if "medicine" in p["hidden"]:
        said["medicine"] = p["hidden"]["medicine"].replace("You take", "I take").replace("your", "my")
    return said


async def main(split: str):
    llm, ps = LLM(), patients(split)
    rows = [{"id": p["id"], "said": s, "case": case_file(p, s)} for p, s in zip(ps, await asyncio.gather(*(say(llm, p) for p in ps)))]
    out = OUT.with_name(f"cases-{split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
