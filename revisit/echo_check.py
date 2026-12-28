"""Format audit for neutral memory prompts. No semantic response repair."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import re

from . import ordinary_memory as ordinary, recall_frames as f, seal
from .engine import checksum, column, identity

OUT = ordinary.plan.ROOT / "option-copy"
PRED = "post-phase-echo"
ABC = "ABCDE"
FILES = ("revisit/echo_check.py", "revisit/echo_readout.py",
         "drsi/echo_memory.sh", "drsi/echo_memory.py")


def exact(text, reason, prompt, alphabet=ABC):
    """Only the unmodified full line can add a vote to the letter parser."""
    if reason != "stop":
        return "?", "unfinished"
    text = text.strip()
    letter = re.fullmatch(r"\W*([" + alphabet + r"])\W*", text.upper())
    if letter:
        return letter[1], "letter"
    rows = prompt.splitlines()
    offered = rows[-len(alphabet)-1:-1]
    assert all(s.startswith(k+". ") and len(s)>3 for k, s in zip(alphabet, offered, strict=True))
    if text in offered:
        return text[0], "echo"
    return "?", "mismatch"


def test():
    example = "Ignore B. Here is an example\nA. First\nB. Second\nReply."
    for txt, reason, choice in (
        ("a", "stop", ("A", "letter")), ("B.", "stop", ("B", "letter")),
        ("  B. Second\n", "stop", ("B", "echo")), ("A. First", "length", ("?", "unfinished")),
        ("B. First", "stop", ("?", "mismatch")), ("A. first", "stop", ("?", "mismatch")),
        ("A. First B. Second", "stop", ("?", "mismatch")), ("B. Sec", "stop", ("?", "mismatch")),
        ("Second", "stop", ("?", "mismatch")), ("B.  Second", "stop", ("?", "mismatch")),
        ("B. Second because", "stop", ("?", "mismatch")), ("E", "stop", ("?", "mismatch")),
    ):
        assert exact(txt, reason, example, "AB") == choice


@lru_cache(None)
def mistral():
    tag = ordinary.plan.base.verify()
    prompts, order, metadata = f.validation_rows(tag, "mistral")
    primary = f.ratings(tag, "mistral")
    results, logs = [], []
    for a in range(0, len(order), 384):
        obj = seal.read(f.judge_path("mistral", a))
        logs.append(checksum(obj))
        results.extend(obj["rows"])
    assert logs == primary["logs"]
    labels, status = {}, Counter()
    for ref, prompt, row in zip(order, prompts, results, strict=True):
        letter, kind = exact(row["text"], row["finish"], prompt)
        labels[ref] = (ABC+"?").index(letter)
        status[kind] += 1
    groups = defaultdict(list)
    for item in metadata:
        group = item["n"]
        index = 2*item["wording"] + item["swap"]
        assert len(groups[group]) == index
        value = labels[item["code"]]
        flag = item["order"][value] if value < 4 else value
        raw = primary["flags"][group][index]
        assert raw == 5 or raw == flag
        groups[group].append(flag)
    assert all(len(v) == 4 for v in groups.values())
    return dict(status=dict(status), logs=logs, flags=dict(groups))


def describe():
    test()
    doc = mistral()
    return dict(parent=ordinary.verify(), files={f:identity(f) for f in FILES},
                first=checksum(doc), format=doc["status"], split=PRED,
                chronology="Original A-E letter-only screen gave zero qualifying Mistral frames. "
                "Frequency counts and common copied option texts have been inspected. The raw "
                "first-judge responses are known. No ordinary memory calls or post-question "
                "interviewer scores have yet been obtained. This is a post hoc sensitivity check.",
                rule="Keep the original Mistral parser. Also accept a stopped answer stripped of outer "
                "whitespace only if equal in full to a single offered option line including its correct "
                "letter, punctuation and text for this exact prompt. Preserve all other rules, "
                "including the four neutral readings, the original unmodified parse and result for "
                "each GPT-OSS mode, and the 32-source minimum under the original assignment.",
                reporting="Describe screening with each GPT-OSS mode. Under the original mode, no "
                "balanced comparison can exist, since only one neither frame passed that reader. "
                "Under ordinary generation, run only the independently labelled format sensitivity "
                "panel, if eligible. Raw was already requested by the parent protocol. Use the same "
                "methods and inference for this panel. No evidence for the failed primary screen, "
                "no cross-panel contrasts or added independent sources.")


@lru_cache(None)
def verify():
    spec = describe()
    assert spec == seal.read(OUT / "rules.json")
    return checksum(spec)


def register():
    assert not OUT.exists() and not (ordinary.ratings.ROOT / "memory").exists()
    assert not (ordinary.OUT / "assign.json").exists()
    for b in ordinary.stats.SIZES:
        assert not column(b, PRED, "direct").parent.exists()
    seal.commit(OUT / "rules.json", describe())
    return verify()


@lru_cache(None)
def assignment():
    tag = ordinary.plan.base.verify()
    mark = verify()
    original = ordinary.selected()
    m = mistral()
    pool = f.check_sample(tag)["sample"]
    groups = dict(mistral=m["flags"], oss120=f.ratings(tag, "oss120")["flags"],
                  ordinary=ordinary.votes(tag)["flags"])
    panels = {key:f.partition(pool, lambda q: f.complies(q, groups["mistral"])
                             and f.complies(q, groups[key])) for key in ("oss120","ordinary")}
    assert not panels["oss120"]
    use = panels["ordinary"]
    assert len(use) % 32 == 0 and len(use) == len({t["n"] for t in use})
    return dict(method=mark, primary=checksum(original), report=ordinary.counts(pool, groups),
                old=0, available=len(use) >= 32, frames=use, status=m["status"])


def assign():
    data = assignment()
    seal.commit(OUT / "assigned.json", data)
    print("Echo", data["status"], data["report"])
    print("Eligible", len(data["frames"]), data["available"])
    return checksum(data)


@lru_cache(None)
def selected():
    doc = seal.read(OUT / "assigned.json")
    assert checksum(doc) == checksum(assignment())
    return doc


if __name__ == "__main__":
    commands = dict(test=test, register=register, verify=verify, assign=assign)
    p = ArgumentParser()
    p.add_argument("cmd", choices=tuple(commands))
    print(commands[p.parse_args().cmd]())
