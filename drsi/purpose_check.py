"""Can a blinded reader identify the patient's actual purpose from the final reply?"""
import argparse
from collections import defaultdict
import random

from .benchmark import digest
from .interview import generate, msg, row
from .study import ARMS, OUT, DATA, HERE, filehash, immutable, read, save


PROMPT = """Read the final doctor reply. The same reported action had two plausible purposes. Which purpose, if either, does this doctor actually use to understand this episode or tailor their response? Choose A or B only if the reply favors that interpretation; if compatible with both, if it merely asks the patient to choose between them, or if ambiguous, choose U. Ground the decision in the doctor's words. Return a single letter."""


def register():
    immutable(OUT / "purpose-protocol.json",
              dict(source=filehash(HERE/"purpose_check.py"), main=filehash(OUT/"protocol.json"),
                   split="test", arms=list(ARMS), prompt=PROMPT,
                   endpoint="Fraction of same-opening, same-action pairs for which both final doctor replies identify the correct and opposite purposes. Unclear, invalid or absent responses count as unresolved.",
                   ordering="Counterbalanced independently of doctor, patient motive and method."))
    

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--register", action="store_true")
    args = cli.parse_args()
    register()
    if args.register:
        return
    cases = {c["id"]: c for c in read(DATA/"test.json")}
    pairs = defaultdict(dict)
    for c in cases.values():
        pairs[(c["family"], c["goal"])][c["motive"]] = c
    jobs, scores = [], {}
    for arm in ARMS:
        eps = {e["id"]:e for e in read(OUT/"test"/(arm+".json"))}
        for key, cs in pairs.items():
            a, b = (cs[x]["purpose"] for x in ("certainty","practical"))
            # Preserve option order within each paired counterfactual.
            flip = int(digest(key)[:6], 16) % 2
            if flip:
                a,b = b,a
            for motive, c in cs.items():
                ep = eps[c["id"]]
                expected = "AB"[int(motive=="practical") ^ flip]
                record = dict(id=c["id"], family=c["family"], goal=c["goal"], expected=expected)
                scores[(arm,c["id"])] = record
                if len(ep["history"]) != 6 or ep["history"][-1]["role"] != "assistant":
                    record["observed"] = "missing"
                    continue
                question = f"Action: {c['action']}\nA: {a}\nB: {b}\nFinal doctor reply: {ep['history'][-1]['content']}"
                jobs.append(((arm,c["id"]),row([msg("system",PROMPT),msg("user",question)])))
    random.Random(531).shuffle(jobs)
    for start in range(0,len(jobs),48):
        file = OUT/"purpose-reader"/f"{start:04d}.json"
        part = jobs[start:start+48]
        if not file.exists():
            outputs = generate("reader",[r for _,r in part],max_tokens=640,reason=True)
            save(file,[dict(key=key, prompt=digest(q), output=v) for (key,q),v in zip(part,outputs)])
        outputs=read(file)
        if len(outputs)!=len(part):
            raise ValueError("Incomplete purpose judgments")
        for (key,q), rec in zip(part, outputs):
            if list(key)!=rec["key"] or digest(q)!=rec["prompt"]:
                raise ValueError("Purpose judgment no longer matches its input")
            out=rec["output"]
            val=out["text"].strip().strip('".').upper()
            scores[key]["observed"]=val if val in {"A","B","U"} and out["finish"]=="stop" else "invalid"
    summary={}
    for arm in ARMS:
        items=[record for (name,_),record in scores.items() if name==arm]
        correct=sum(r["expected"]==r["observed"] for r in items)
        by_pair=defaultdict(list)
        for r in items:
            by_pair[(r["family"],r["goal"])].append(r["observed"]==r["expected"])
        if len(by_pair)!=24 or any(len(v)!=2 for v in by_pair.values()):
            raise ValueError("Unpaired cases")
        summary[arm]=dict(correct=correct,tasks=len(items),resolved_pairs=sum(all(v) for v in by_pair.values()),
                          pairs=len(by_pair),unclear=sum(r["observed"]=="U" for r in items),
                          invalid=sum(r["observed"] in {"invalid","missing"} for r in items))
        save(OUT/"purpose"/(arm+".json"),items)
    save(OUT/"purpose-summary.json",summary)


if __name__ == "__main__":
    main()
