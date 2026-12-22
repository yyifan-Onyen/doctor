"""Additional raw 20B doctor reference using the same simulation and blinded scoring."""
import argparse
import random

from .benchmark import digest
from .interview import SYSTEM, evaluate, gate_many, generate, msg, patient, row
from .study import DATA, HERE, OUT, filehash, immutable, read


def register():
    immutable(OUT/"oss-reference-protocol.json", dict(
        parent=filehash(OUT/"protocol.json"), source=filehash(HERE/"oss_reference.py"),
        model="Same frozen gpt-oss-20b used by the judge, distinct sessions.",
        decoding="Greedy final-channel generation with 176 output tokens per doctor turn.",
        splits=["dev","test"], arm="raw_20b"))


def run(split):
    cases = read(DATA/(split+".json"))
    random.Random(909).shuffle(cases)
    episodes = [dict(id=c["id"], family=c["family"], flags=[False,False], history=[msg("user",c["opening"])],
                     routes=[],generation=[]) for c in cases]
    for turn in range(3):
        active = [(i,e) for i,e in enumerate(episodes) if "error" not in e]
        requests=[row([msg("system",SYSTEM)]+e["history"],int(digest([e["id"],0,turn])[:7],16)) for _,e in active]
        for (_,e),out in zip(active,generate("reader",requests,max_tokens=176)):
            e["generation"].append(out)
            if out["finish"]!="stop" or not out["text"]:
                e.update(error="doctor_incomplete",score=None)
            else:
                e["history"].append(msg("assistant",out["text"]))
        if turn<2:
            active=[(i,e) for i,e in active if "error" not in e]
            for (i,e),route in zip(active,gate_many([e["history"] for _,e in active])):
                e["routes"].append(route)
                if route is None:
                    e.update(error="unverifiable_patient_route",score=None)
                else:
                    e["history"].append(msg("user",patient(cases[i],e["flags"],route,turn)))
    evaluate([e for e in episodes if "error" not in e])
    immutable(OUT/split/"raw_20b.json",episodes)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--register",action="store_true")
    args=p.parse_args()
    register()
    if not args.register:
        for split in ("dev","test"):
            if not (OUT/split/"raw_20b.json").exists():
                run(split)


if __name__=="__main__":
    main()
