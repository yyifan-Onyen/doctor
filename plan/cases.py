"""Case files for the plan task, from the cards of the tuning patients. The ready-made list of rated exposure tasks on the card is left out: the model has to work it out.

python -m plan.cases        (needs the gpt-oss-120b server; writes data/plan/cases-tune.jsonl)
"""

from __future__ import annotations

import asyncio
import json

from course.patient import RISK
from mgate.llm import ROOT
from supervise.models import LLM

OUT = ROOT / "data/plan/cases-tune.jsonl"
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


async def main():
    llm = LLM()

    async def one(p):
        keys = [k for k in p["hidden"] if k != "medicine"]
        schema = {"type": "object", "properties": {k: {"type": "string"} for k in keys}, "required": keys}
        said = await llm.json("oss", [{"role": "user", "content": SAY + "\n".join(f"{k}: {v}" for k, v in p["hidden"].items() if k in keys)}], schema, max_tokens=2000)
        said = {k: v.replace("your future", "my future") for k, v in said.items()}
        if "medicine" in p["hidden"]:
            said["medicine"] = p["hidden"]["medicine"].replace("You take", "I take").replace("your", "my")
        return {"id": p["id"], "said": said, "case": case_file(p, said)}

    rows = await asyncio.gather(*map(one, patients()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    asyncio.run(main())
