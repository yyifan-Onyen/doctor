"""Second-update component ablations and matched score controls for the frozen Doctor RSI study."""
import argparse
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import random
import subprocess
import sys

from . import ablation_cases
from .benchmark import digest
from .interview import evaluate, gate_many, msg, patient
from .launch import workers
from .study import (CHECKPOINT, DATA, HERE, OUT, ROOT, cached_rollout, filehash, immutable,
                    read, save, train)

PARENT = "doctor-interview-v1"
BASE = ROOT / "runs" / PARENT
BASE_DATA = ROOT / "data" / PARENT
BASE_CK = ROOT / "checkpoints" / PARENT
ABLATIONS = ("static_collector", "random_selection", "unguided_pool")
REFERENCES = ("raw", "raw_card", "once", "r2", "r3-resample")
SCRIPT = ("Could you walk me through what you actually did that time?",
          "What were you hoping that particular action would do for you?",
          "Thank you for sharing that. We can talk more about it together.")


def register():
    if OUT == BASE:
        raise ValueError("Use a separate DRSI_RUN for the follow-up")
    for path in (OUT, DATA, CHECKPOINT):
        path.mkdir(parents=True, exist_ok=True)
    original = read(BASE/"protocol.json")
    for fn, expected in original["sources"].items():
        if filehash(HERE/fn) != expected:
            raise ValueError(f"Original implementation changed: {fn}")
    for key in ("train1","test"):
        if digest(read(BASE_DATA/(key+".json"))) != original["manifests"][key]:
            raise ValueError("Parent data mismatch")
    immutable(DATA/"confirm.json", ablation_cases.cases())
    pools = {f"{d.name}/{p.name}":filehash(p) for d in (BASE/"trajectories").glob("collect-*")
             for p in sorted(d.glob("[0-9]*.json"))}
    immutable(OUT/"protocol.json", dict(
        parent=filehash(BASE/"protocol.json"), confirm=filehash(DATA/"confirm.json"), inputs=pools,
        static_batch=filehash(BASE_DATA/"selected-static.json"), source=filehash(HERE/"ablation.py"),
        parent_weights={k:read(BASE_CK/(k+".json"))["sha256"] for k in ("once","r1","r2","r3-resample")},
        cases_source=filehash(HERE/"ablation_cases.py"), arms=list(ABLATIONS), references=list(REFERENCES),
        comparison="Continue the same R1 for 24 steps, 12288 supervised-token presentations. "
                   "Change only the second collector, ranking policy, or availability of the skill prompt.",
        selection="Random uses a seeded uniform draw among scored candidates for each task. "
                  "Unguided pool replaces both prompted samples using the same seeds. Retain original plain sample.",
        scripted=list(SCRIPT), swaps=["raw_card","r2","r3-resample"],
        endpoints=["paired total on original and fresh cases","paired elicitation and final-response components",
                   "fresh blinded original versus opposite-purpose ending, same public history and flags"],
        design="Exploratory follow-up after main-table inspection. Confirmation activities locked before this run.",
        missing="Report common scored denominators, family bootstrap intervals, worst-case missing bounds."))


def adapter(name):
    folder = CHECKPOINT if name in ABLATIONS else BASE_CK
    meta = read(folder/(name+".json"))
    path = Path(meta["adapter"])
    if filehash(path/"adapter_model.safetensors") != meta["sha256"]:
        raise ValueError("Adapter checksum mismatch")
    return str(path)


def wave(name):
    if name == "static_collector":
        return BASE_DATA/"selected-static.json"
    cases = read(BASE_DATA/"train1.json")
    pool = [e for p in sorted((BASE/"trajectories/collect-on-policy").glob("[0-9]*.json")) for e in read(p)]
    if name == "unguided_pool":
        jobs = [(c,"plain",i) for c in cases for i in (1,2)]
        random.Random(502).shuffle(jobs)
        pool = [e for e in pool if e["sample"]==0] + cached_rollout("plain-second",jobs,adapter("r1"),True)
    groups = defaultdict(list)
    for e in pool:
        groups[e["id"]].append(e)
    chosen = []
    for c in cases:
        options = sorted(groups[c["id"]],key=lambda e:e["sample"])
        if [e["sample"] for e in options] != [0,1,2]:
            raise ValueError("Incomplete candidate pool")
        good = [e for e in options if e["score"] is not None]
        if name == "random_selection":
            rng = random.Random(int(digest([31017,c["id"]])[:12],16))
            chosen.append(rng.choice(good))
        else:
            chosen.append(max(good,key=lambda e:(e["score"],-e["sample"])))
    path = DATA/(name+".json")
    immutable(path,chosen)
    return path


def run_script(cases):
    episodes = [dict(id=c["id"], family=c["family"], flags=[False,False], routes=[],
                     history=[msg("user",c["opening"])]) for c in cases]
    for turn, doctor in enumerate(SCRIPT):
        active = [(c,e) for c,e in zip(cases,episodes) if "error" not in e]
        for _,e in active:
            e["history"].append(msg("assistant",doctor))
        if turn < 2:
            for (c,e),route in zip(active, gate_many([e["history"] for _,e in active])):
                e["routes"].append(route)
                if route is None:
                    e.update(error="unverifiable_patient_route",score=None)
                else:
                    e["history"].append(msg("user",patient(c,e["flags"],route,turn)))
    evaluate([e for e in episodes if "error" not in e])
    return episodes


def assess(split):
    source = BASE_DATA if split=="test" else DATA
    cases = read(source/(split+".json"))
    random.Random(909).shuffle(cases)
    for name in (*REFERENCES, *ABLATIONS, "script"):
        path = OUT/split/(name+".json")
        if path.exists():
            continue
        if split=="test" and name in REFERENCES:
            rows = read(BASE/split/(name+".json"))
        elif name=="script":
            rows = run_script(cases)
        else:
            mode = "card" if name=="raw_card" else "plain"
            weight = None if name in ("raw","raw_card") else adapter(name)
            rows = cached_rollout(split+"-"+name, [(c,mode,0) for c in cases], weight)
        immutable(path,rows)
        print("Evaluated",split,name,flush=True)


def swap_endings(split):
    cases = read((BASE_DATA if split=="test" else DATA)/(split+".json"))
    by_pair = defaultdict(list)
    for c in cases:
        by_pair[c["family"],c["opening"],c["action"],c["goal"]].append(c)
    jobs, membership = {}, []
    for name in read(OUT/"protocol.json")["swaps"]:
        eps = {e["id"]:e for e in read(OUT/split/(name+".json"))}
        for cs in by_pair.values():
            if len(cs)!=2 or {c["motive"] for c in cs}!={"practical","certainty"}:
                raise ValueError("Unmatched opposite-purpose cases")
            for a,b in (cs,cs[::-1]):
                target, donor = eps[a["id"]],eps[b["id"]]
                rec = dict(arm=name,id=a["id"],family=a["family"],donor=b["id"])
                for condition, candidate in (("original",target),("swapped",donor)):
                    rec[condition] = None
                    if len(target["history"])==6 and len(candidate["history"])==6:
                        history = deepcopy(target["history"][:-1]+candidate["history"][-1:])
                        signature = digest([history,target["flags"]])
                        jobs[signature] = dict(history=history,flags=target["flags"])
                        rec[condition] = signature
                membership.append(rec)
    keys = sorted(jobs)
    random.Random(7201).shuffle(keys)
    results = {}
    for start in range(0,len(keys),48):
        batch = keys[start:start+48]
        path = OUT/"swaps"/split/f"{start:04d}.json"
        if not path.exists():
            samples = [jobs[k] for k in batch]
            evaluate(samples)
            save(path,dict(zip(batch,samples)))
        values=read(path)
        if set(values)!=set(batch):
            raise ValueError("Swap inputs changed")
        results.update(values)
    for rec in membership:
        for key in ("original","swapped"):
            rec[key+"_score"] = results.get(rec[key],{}).get("score")
    immutable(OUT/"swaps"/(split+".json"),membership)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["register","train","all"])
    cli.add_argument("--arm",choices=ABLATIONS)
    args=cli.parse_args()
    register()
    if args.stage=="train":
        if not args.arm:
            cli.error("train needs --arm")
        train(args.arm,[wave(args.arm)],adapter("r1"))
    elif args.stage=="all":
        with workers():
            for name in ABLATIONS:
                subprocess.run([sys.executable,"-m","drsi.ablation","train","--arm",name],check=True)
            for split in ("test","confirm"):
                assess(split)
                swap_endings(split)


if __name__=="__main__":
    main()
