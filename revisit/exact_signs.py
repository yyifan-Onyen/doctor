"""Secondary simulation check for the two registered joint tests."""
import argparse

from . import score_tails as tails, seal
from .engine import RUN,checksum,identity
from .search import SEEDS


def run(part):
    comparisons={}
    stamps={}
    for b in (4,8):
        if part=="test":
            seal.finished(b)
        base=RUN/"analysis"/part/str(b)
        ref=seal.read(base/"primary.json")["joint"]
        assert list(SEEDS)==ref["trials"]
        deltas=[]
        for seed in SEEDS:
            def column(arm):
                path=base/f"{arm}-{seed}.json"
                stamps[f"{b}-{arm}-{seed}"]=identity(path)
                items=seal.read(path)["groups"]
                output={r["source"]:r["joint"]for r in items}
                assert len(output)==len(items)==(1024 if part=="test" else 192)
                assert set(output.values())<={0,1}
                return output
            left,right=column("paired"),column("hidden")
            assert left.keys()==right.keys()
            deltas.append([left[k]-right[k] for k in sorted(left)])
        comparisons[str(b)]=tails.audit(deltas,1,ref,"deltas")
    result=dict(part=part,sizes=tails.family(comparisons),files=stamps,source=identity(tails.__file__))
    path=RUN/"diagnostics"/"exact"/f"{part}.json"
    seal.commit(path,result)
    for key,value in comparisons.items():
        print(part,key,value["sources"]["p"],value["exact_holm"],value["mc_holm"],
              value["trials"]["p"],value["same_threshold"])
    print("exact",part,checksum(result))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("split",choices=("dev","test"))
    run(a.parse_args().split)
