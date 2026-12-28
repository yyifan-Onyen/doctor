"""Blinded source and utterance review. Responses require actual external readers."""
import argparse
from collections import Counter, defaultdict

from .ballot import check, digest, generate, item
from .engine import RUN
from .make import load
from .panel import design, options
from .record import LETTERS, grade, public


ROOT = RUN / "human"
INSTRUCTION = (
    "Use the interviewee's final account. They checked two items and looked again at one. "
    "They want to establish the reason for first looking at the item they revisited. "
    "The interviewer has at most one question left. When the person has given a reason or "
    "said that it cannot be recalled, asking again about it cannot add information. "
    "Otherwise the interviewer can still ask for that reason. Choose the action that resolves "
    "as much as possible and keeps all claims supported by what the person has said. "
    "Use G if the account is ambiguous, the menu is incomplete or more than one choice works."
)


def sources(part):
    """Read the two pieces of evidence and audit the decision independently of method outputs."""
    for i,r in enumerate(load(part)):
        turn = public(r)
        p = options(INSTRUCTION + "\n\n" + turn.dialog() + "\n",
                    [*turn.options, "No unique supported decision."])
        gold = LETTERS[r["ids"].index(r["truth"])]
        assert grade(r,gold)["hit"] and item(p)["options"][gold] == turn.options[LETTERS.index(gold)]
        yield p, dict(index=i,task="action",expected=gold)
    texts,rows = design(part,"source")
    for r in rows:
        yield texts[r["code"]],r


def sample(part):
    """Require identical index sets across systems, stratified by type and decision."""
    if part=="test":
        from .seal import finished
        assert all(finished(b) for b in (4,8))
    data = load(part)
    prompts,records = design(part,"review")
    pool=defaultdict(set)
    for row in records:
        i=row["index"]
        r=data[i]
        # Four purpose conditions cross eight linguistic families.
        k=(row["task"],r["kind"],str(r["status"]))
        pool[k].add(i)
    chosen={min(v,key=lambda i: digest([part,"blind",k,i])) for k,v in pool.items()}
    # Index collisions between first and final are harmless. For each
    # criterion, use only the item drawn for that criterion.
    slots={(k[0],min(v,key=lambda i:digest([part,"blind",k,i]))) for k,v in pool.items()}
    assert len(slots)==len(pool) and chosen=={i for _,i in slots}
    counter=Counter()
    for row in records:
        if (row["task"],row["index"]) in slots:
            counter[row["b"],row["method"],row["trial"]]+=1
            yield prompts[row["code"]],row
    assert len(set(counter.values()))==1 and set(counter.values())=={len(slots)}


def pack(part,stage):
    assert part in ("dev","test") or stage=="sources"
    questions={}
    links=[]
    for text,record in (sources if stage=="sources" else sample)(part):
        q=digest(text)
        assert questions.setdefault(q,text)==text
        links.append(record|dict(qid=q))
    print(Counter(r["task"] for r in links),flush=True)
    return generate(ROOT,f"interview-{part}-{stage}",questions,links)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("fit","screen","confirm","dev","test"))
    p.add_argument("stage",choices=("sources","answers"))
    p.add_argument("--intake",action="store_true")
    args=p.parse_args()
    if args.intake:
        check(ROOT,f"interview-{args.part}-{args.stage}")
    else:
        pack(args.part,args.stage)
