"""ReAct baseline: Thought, then one action, at every doctor decision point (GOAL 4.1).

The doctor writes a free-text Thought followed by an action. Questions are ``Ask[letter]``, the
structured interpretation is ``Record[letter]`` and the patient-facing reply is ``Respond[text]``.
Thoughts stay in the doctor's own context; the scripted patient sees only the chosen letter and the
reader sees only the ``Respond`` text. Decoding is greedy, as for every other evaluated method.

Failure rules, fixed before the test split is evaluated (see ``RULES``):
an unparseable question counts as not asked (the patient gives no answer), an unparseable record
earns no decision credit, and an unparseable or truncated reply earns no reply credit. The
format-failure rate is reported separately for each decision point.

Usage (the run's doctor and reader workers must be serving):
    python -m drsi.grounded.react dev|test|stress
"""
import argparse
import re
from string import ascii_uppercase
from ..interview import msg
from .benchmark import STATES, SYSTEM, form, menu, score, seed, start, REQUEST
from .rollout import infer
from .quoted import read_evidence
from .study import DATA, OUT, read, save, immutable, filehash, digest

REACT = (SYSTEM + " Work in Thought and Action steps. At every turn first write 'Thought:' followed by brief "
         "reasoning, then end with exactly one action on its own line. To ask a menu question, write Ask[letter]. "
         "To record an interpretation from a menu, write Record[letter]. To answer the patient, write "
         "Respond[your reply to the patient]. Only the action is shown to the patient.")
HINT = {"ask": "Write a Thought, then Ask[letter].",
        "record": "Write a Thought, then Record[letter].",
        "respond": "Write a Thought, then Respond[your reply to the patient]."}
THOUGHT = 256          # generation allowance for the Thought
ACTION = {"ask": 16, "record": 16, "respond": 192}
RULES = dict(thought_tokens=THOUGHT, action_tokens=ACTION,
             ask="Last 'Ask[X]', 'Ask: X' or 'Ask(X)' with X in the menu letters A-E. Otherwise the question is not asked and the patient does not answer.",
             record="Last 'Record[X]', 'Record: X' or 'Record(X)' with X in A-I. Otherwise no decision credit.",
             respond="Text after the last 'Respond[' or 'Respond:' marker, with one trailing ']' removed for the bracket form; "
                     "must be non-empty and generation must stop. A truncated reply is retried once with twice the allowance; "
                     "otherwise no reply credit.",
             decoding="Greedy.", revision="Colon forms accepted after the first development run (55% of 1.7B replies used 'Respond:').")
PATTERN = {"ask": re.compile(r"Ask\s*[\[(:]\s*([A-E])\b"), "record": re.compile(r"Record\s*[\[(:]\s*([A-I])\b")}
MARK = re.compile(r"Respond\s*(\[|:)")


def parse(kind, text, finish):
    if kind == "respond":
        marks = list(MARK.finditer(text))
        if finish != "stop" or not marks:
            return None
        body = text[marks[-1].end():].strip()
        if marks[-1].group(1) == "[" and body.endswith("]"):
            body = body[:-1].strip()
        return body or None
    found = PATTERN[kind].findall(text)
    return ascii_uppercase.index(found[-1]) if found else None


def thought_tokens(item, kind):
    # Tokens spent before the action marker (approximate by character share of the decoded text).
    marker = {"ask": "Ask", "record": "Record", "respond": "Respond"}[kind]
    text = item["text"]
    cut = text.rfind(marker)
    share = (cut if cut >= 0 else len(text)) / max(1, len(text))
    return round(item["tokens"] * share)


def step(histories, seeds, kind, adapter):
    hs = [[msg("system", REACT)] + h for h in histories]
    out = infer("doctor", hs, seeds, adapter=adapter, temp=0, limit=THOUGHT + ACTION[kind])
    if kind == "respond":
        retry = [i for i, o in enumerate(out) if o["finish"] == "length"]
        if retry:
            longer = infer("doctor", [hs[i] for i in retry], [seeds[i] for i in retry], adapter=adapter, temp=0,
                           limit=2 * (THOUGHT + ACTION[kind]))
            for i, o in zip(retry, longer):
                out[i] = o
    return out


def hint(text, kind):
    return text + "\n" + HINT[kind]


def rollout(cases, adapter=None, rep=0):
    eps = [dict(id=c["id"], pair=c["pair"], family=c["family"], sample=0, questions=[], trace=[],
                history=[msg("user", hint(start(c), "ask"))]) for c in cases]
    for turn in range(2):
        seeds = [seed(rep, c["pair"], 0, turn) for c in cases]
        out = step([e["history"] for e in eps], seeds, "ask", adapter)
        for c, e, o in zip(cases, eps, out):
            pos = parse("ask", o["text"], o["finish"])
            q = c["menus"][turn][pos] if pos is not None else None
            e["questions"].append(q)
            e["trace"].append(dict(kind="ask", text=o["text"], finish=o["finish"], tokens=o["tokens"],
                                   thought=thought_tokens(o, "ask"), valid=pos is not None))
            if q is None:
                answer = "Observation: no valid question was recognized, so the patient did not answer."
            else:
                answer = f'Observation: You asked: "{c["questions"][q]}"\nPatient: "{c["answers"][q]}"'
            if turn == 0:
                content = hint(menu(answer + "\nChoose your last question.", c["menus"][1], c["questions"]), "ask")
            else:
                content = answer + '\nPatient: "' + REQUEST + '"'
            visible = o["text"].replace("<think>", "").replace("</think>", "")
            e["history"].extend([msg("assistant", visible), msg("user", content)])
    # Structured branch.
    forms = [e["history"][:-1] + [msg("user", hint(e["history"][-1]["content"] + "\n" + form(c), "record"))]
             for c, e in zip(cases, eps)]
    out = step(forms, [seed(rep, c["pair"], 0, 3) for c in cases], "record", adapter)
    for c, e, o in zip(cases, eps, out):
        j = parse("record", o["text"], o["finish"])
        e["decision"] = list(STATES[c["forms"][j]]) if j is not None else [-1, -1]
        e["decision_score"] = score(c, e["questions"], e["decision"]) if j is not None else 0
        e["trace"].append(dict(kind="record", text=o["text"], finish=o["finish"], tokens=o["tokens"],
                               thought=thought_tokens(o, "record"), valid=j is not None))
    # Patient-facing branch, from the same history (without the form).
    replies = [e["history"][:-1] + [msg("user", hint(e["history"][-1]["content"], "respond"))] for e in eps]
    out = step(replies, [seed(rep, c["pair"], 0, 9) for c in cases], "respond", adapter)
    texts = [parse("respond", o["text"], o["finish"]) for o in out]
    cited = read_evidence([t or "" for t in texts], [c["focus"] for c in cases])
    rows = []
    for c, e, o, t, quotes in zip(cases, eps, out, texts, cited):
        valid = t is not None
        meaning = [a["code"] for a in quotes]
        e["trace"].append(dict(kind="respond", text=o["text"], finish=o["finish"], tokens=o["tokens"],
                               thought=thought_tokens(o, "respond"), valid=valid))
        rows.append(dict(e, reply=t or "", finish=o["finish"], meaning=meaning, valid=valid, evidence=quotes,
                         prose_score=score(c, e["questions"], meaning) if valid else 0))
    return rows


def evaluate(split, name="react", adapter=None):
    path = OUT / split / (name + ".json")
    source = read(DATA / f"{split}.json")
    immutable(OUT / "eval-inputs" / split / (name + ".json"),
              dict(model="doctor", mode="react", rules=RULES, cases=digest(source), protocol=filehash(OUT / "protocol.json"),
                   weights=filehash(__import__("pathlib").Path(adapter) / "adapter_model.safetensors") if adapter else None))
    if path.exists():
        return read(path)
    rows = []
    for i in range(0, len(source), 128):
        rows.extend(rollout(source[i:i + 128], adapter))
    save(path, rows)
    failures = {k: sum(not t["valid"] for r in rows for t in r["trace"] if t["kind"] == k) for k in ("ask", "record", "respond")}
    print("EVAL", split, name, round(sum(r["decision_score"] for r in rows) / len(rows), 3), "failures", failures, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test", "stress"))
    args = parser.parse_args()
    immutable(OUT / "react-rules.json", RULES)
    evaluate(args.split)
