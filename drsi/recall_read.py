"""One-device author, two independent model checks, and frozen interviewer readouts."""
from argparse import ArgumentParser
import os

from revisit import recall_frames as frames,recall_modes as model
from revisit import recall_lock as lock,recall_stats as stats
from revisit import seal,swap_state as data
from revisit.engine import Engine,checksum


def run(step,b):
    tag=lock.verify()
    g=int(os.environ["CUDA_VISIBLE_DEVICES"])
    assert (g,b) in ((4,4),(5,8))
    if step=="author":
        frames.author(g,tag)
        frames.freeze_sample(tag)
    elif step in frames.JUDGES:
        frames.check_sample(tag)
        frames.rate(tag,step,g)
        print("Reader",step,checksum(frames.ratings(tag,step)))
    elif step=="assign":
        doc=frames.selection(tag)
        seal.commit(frames.ROOT/"assign.json",doc)
        print("Screened",doc["report"],len(doc["screened"]),len(doc["raw"]),checksum(doc))
    elif step=="predict":
        chosen=frames.selected(tag)
        rows=data.corpus("reserve")
        prompts=model.grid(rows,chosen)
        print("Requests",{k:len(v) for k,v in prompts.items()},flush=True)
        engine=Engine(b)
        for name in model.READS:
            engine.run(stats.SPLIT,name,prompts[name],alphabet="AB" if name in model.READS[:2] else "ABCD")
        lock.done(b)
    else:raise ValueError(step)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=("author",*frames.JUDGES,"assign","predict"))
    p.add_argument("size",type=int,choices=(4,8))
    a=p.parse_args()
    run(a.stage,a.size)
